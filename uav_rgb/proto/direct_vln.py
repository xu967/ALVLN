#!/usr/bin/env python3
"""T05 直接视觉-语言策略原型（第一版，py 侧探索，不进机载栈）。

一条从 RGB 帧 + 自然语言指令直接到 4 个高层动作 + 独立 STOP 意图的策略网络。
这是 T05 的"直接视觉语言策略"基线，不接仿真、不做闭环、不读任何真值运行时输入。

设计（对应 T05 任务书第 1 条）：
- 视觉：冻结的 DinoV3Encoder（proto/dino_encoder.py），只 forward，不训练、不进优化器、
  不进 student 的 state_dict；640x640 -> 1600 个 patch token（40x40，stride 16，dim 768）。
- 语言：本文件自建的编码器（不是复用仓库里任何旧模板 / teacher 指令编码）：
  小写分词 + 可学习词嵌入（dim 128）+ 双向 GRU（每方向 128，拼起来 256）。
  输出语言 token 序列 [B,L,256] 与句向量 [B,256]（对有效 token 做 mask 平均）。
- 融合：语言 token 序列（句向量放在第 0 个 query）对 1600 个 DINO patch token 做
  8 头、dim 256 的多头交叉注意力；取句向量 query 的输出（残差 + LayerNorm）作为融合向量。
- 时序：GRU（hidden 256），按 episode / clip 重置；hidden=None 即清零。
- 双头：4 个动作 logits（SAFE_NEUTRAL / FORWARD_SLOW / YAW_LEFT / YAW_RIGHT，softmax 只在
  这 4 类内）+ 1 个独立 STOP logit（sigmoid）。STOP 与 SAFE_NEUTRAL 不互斥，不放进同一个
  5 类 softmax：STOP 是"任务完成意图"，SAFE_NEUTRAL 是"这一帧不动"。
- 接口：forward(frames, instruction_tokens, hidden) 与 act(...)；只接受 RGB 帧和指令 token，
  不接收深度 / 位姿 / 目标坐标 / 任何真值标签。loss 在训练脚本里，不在模型里（模型没有真值入口）。

离线指标只作诊断，不能当闭环泛化指标。
"""
from __future__ import annotations

import contextlib
import re
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Iterable, Sequence

import torch
import torch.nn as nn

# 动作表与仿真侧 sim/3dgs/planner.py 的常量一致：0=SAFE_NEUTRAL, 1=FORWARD_SLOW,
# 2=YAW_LEFT, 3=YAW_RIGHT。SAFE_NEUTRAL 表示这一帧不动，不是任务完成。
ACTION_NAMES = ("SAFE_NEUTRAL", "FORWARD_SLOW", "YAW_LEFT", "YAW_RIGHT")
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
PAD_ID = 0
UNK_ID = 1
DEFAULT_MAX_INSTRUCTION_LEN = 32
DINO_SIZE = 640

# 小写 + 只保留字母数字词；标点一律当分隔符。与任何旧模板词表都不共享。
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize_instruction(text: str) -> list[str]:
    """指令文本 -> 小写词列表。空串 / 纯标点返回空列表。"""
    if not isinstance(text, str):
        raise TypeError(f"instruction 必须是 str，收到 {type(text).__name__}")
    return _TOKEN_RE.findall(text.lower())


def build_vocabulary(instructions: Iterable[str]) -> list[str]:
    """从训练集指令建词表：[<pad>, <unk>, ...按字母序的单词]。"""
    counts: Counter[str] = Counter()
    for text in instructions:
        counts.update(tokenize_instruction(text))
    return [PAD_TOKEN, UNK_TOKEN] + sorted(counts)


def encode_instruction(text: str, vocab: Sequence[str], max_len: int = DEFAULT_MAX_INSTRUCTION_LEN) -> list[int]:
    """指令文本 -> 定长 id 列表（<pad> 补齐，超长截断）。"""
    if max_len < 1:
        raise ValueError(f"max_len 必须 >= 1，收到 {max_len}")
    index = {word: i for i, word in enumerate(vocab)}
    if len(index) != len(vocab):
        raise ValueError("词表里有重复词")
    ids = [index.get(word, UNK_ID) for word in tokenize_instruction(text)]
    ids = ids[:max_len]
    return ids + [PAD_ID] * (max_len - len(ids))


@dataclass(frozen=True)
class DirectVLNConfig:
    """模型超参。默认值就是 T05 第一版的 256 维主干。"""

    model_dim: int = 256
    text_embed_dim: int = 128
    text_hidden: int = 128          # 双向，输出 2*text_hidden = model_dim
    text_layers: int = 1
    text_dropout: float = 0.1
    attn_heads: int = 8
    attn_dropout: float = 0.1
    temporal_hidden: int = 256
    dropout: float = 0.1
    num_actions: int = 4
    max_instruction_len: int = DEFAULT_MAX_INSTRUCTION_LEN
    visual_dim: int = 768
    image_size: int = DINO_SIZE

    def __post_init__(self):
        if self.model_dim % self.attn_heads != 0:
            raise ValueError(f"model_dim={self.model_dim} 不能被 attn_heads={self.attn_heads} 整除")
        if 2 * self.text_hidden != self.model_dim:
            raise ValueError(f"双向文本 GRU 输出 2*text_hidden={2 * self.text_hidden} 必须等于 model_dim={self.model_dim}")
        if self.temporal_hidden != self.model_dim:
            raise ValueError(f"时序 GRU hidden={self.temporal_hidden} 必须等于 model_dim={self.model_dim}")
        if self.num_actions != len(ACTION_NAMES):
            raise ValueError(f"num_actions={self.num_actions} 与动作表 {ACTION_NAMES} 不一致")
        if self.image_size % 16 != 0:
            raise ValueError(f"image_size={self.image_size} 不是 patch 16 的倍数")
        if self.max_instruction_len < 1:
            raise ValueError("max_instruction_len 必须 >= 1")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "DirectVLNConfig":
        return cls(**{k: v for k, v in data.items()})


class InstructionEncoder(nn.Module):
    """自建语言编码器：词嵌入 + 双向 GRU；输出 token 序列与 mask 句向量。"""

    def __init__(self, vocab_size: int, embed_dim: int = 128, hidden_dim: int = 128,
                 num_layers: int = 1, dropout: float = 0.1):
        super().__init__()
        if vocab_size < 2:
            raise ValueError(f"vocab_size 至少为 2（pad/unk），收到 {vocab_size}")
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_ID)
        self.dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(embed_dim, hidden_dim, num_layers=num_layers, batch_first=True,
                          bidirectional=True, dropout=dropout if num_layers > 1 else 0.0)
        self.output_dim = 2 * hidden_dim

    def forward(self, token_ids: torch.Tensor, token_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """token_ids [B,L] -> (语言 token 序列 [B,L,2H], 句向量 [B,2H])。"""
        embedded = self.dropout(self.embedding(token_ids))
        tokens, _ = self.gru(embedded)
        float_mask = token_mask.to(tokens.dtype).unsqueeze(-1)
        tokens = tokens * float_mask
        denom = float_mask.sum(dim=1).clamp(min=1.0)
        sentence = tokens.sum(dim=1) / denom
        return tokens, sentence


class LanguageConditionedAttention(nn.Module):
    """语言 query 对 1600 个视觉 patch token 的多头交叉注意力（8 头，dim 256）。"""

    def __init__(self, visual_dim: int = 768, model_dim: int = 256, num_heads: int = 8,
                 dropout: float = 0.1):
        super().__init__()
        self.visual_proj = nn.Sequential(nn.Linear(visual_dim, model_dim), nn.LayerNorm(model_dim))
        self.query_norm = nn.LayerNorm(model_dim)
        self.attn = nn.MultiheadAttention(model_dim, num_heads, dropout=dropout, batch_first=True)
        self.out_norm = nn.LayerNorm(model_dim)

    def forward(self, visual_tokens: torch.Tensor, lang_tokens: torch.Tensor,
                sentence: torch.Tensor) -> torch.Tensor:
        """visual [N,1600,768], lang [N,L,256], sentence [N,256] -> 融合向量 [N,256]。"""
        visual = self.visual_proj(visual_tokens)                      # [N,1600,256]
        queries = torch.cat([sentence.unsqueeze(1), lang_tokens], 1)  # [N,1+L,256]
        queries = self.query_norm(queries)
        attended, _ = self.attn(queries, visual, visual, need_weights=False)
        return self.out_norm(sentence + attended[:, 0])


class DirectVLN(nn.Module):
    """RGB 帧 + 指令 -> 4 动作 logits + 独立 STOP logit。

    encoder 是 DinoV3Encoder 实例（也可以是测试用的 stub，只要有 encode(images)->(tokens, grid)）。
    它作为普通属性保存，不是 nn.Module 子模块：不参与 parameters()/state_dict()/optimizer，
    也不随本模型的 .to() 移动（构造时就放在 device 上）。
    """

    def __init__(self, vocab: Sequence[str], config: DirectVLNConfig | None = None, *,
                 encoder=None, device="cuda", dino_weights: str | None = None,
                 dino_dtype="bfloat16"):
        super().__init__()
        self.config = config if config is not None else DirectVLNConfig()
        self.vocab = list(vocab)
        if len(self.vocab) < 2 or self.vocab[PAD_ID] != PAD_TOKEN or self.vocab[UNK_ID] != UNK_TOKEN:
            raise ValueError(f"词表前两位必须是 {PAD_TOKEN}/{UNK_TOKEN}")
        if len(set(self.vocab)) != len(self.vocab):
            raise ValueError("词表里有重复词")
        self.token_to_id = {word: i for i, word in enumerate(self.vocab)}
        self.device = torch.device(device)

        if encoder is None:
            # 延迟导入：只有真的要用 DINO 时才需要 transformers 和 343 MB 权重。
            from proto.dino_encoder import DEFAULT_WEIGHTS, DinoV3Encoder
            encoder = DinoV3Encoder(weights_path=dino_weights or DEFAULT_WEIGHTS,
                                    device=self.device, dtype=dino_dtype)
        self.encoder = encoder
        backbone = getattr(encoder, "model", None)
        if isinstance(backbone, nn.Module):
            backbone.requires_grad_(False)
            backbone.eval()
            trainable = [name for name, param in backbone.named_parameters() if param.requires_grad]
            if trainable:
                raise RuntimeError(f"DINO 主干没有完全冻结，仍有可训练参数：{trainable[:5]}")
        self._visual_dtype = getattr(encoder, "dtype", torch.float32)
        if not isinstance(self._visual_dtype, torch.dtype):
            self._visual_dtype = torch.float32

        cfg = self.config
        self.text_encoder = InstructionEncoder(len(self.vocab), cfg.text_embed_dim, cfg.text_hidden,
                                               cfg.text_layers, cfg.text_dropout)
        self.fusion = LanguageConditionedAttention(cfg.visual_dim, cfg.model_dim, cfg.attn_heads,
                                                   cfg.attn_dropout)
        self.temporal = nn.GRU(cfg.model_dim, cfg.temporal_hidden, batch_first=True)
        self.head_dropout = nn.Dropout(cfg.dropout)
        self.action_head = nn.Linear(cfg.temporal_hidden, cfg.num_actions)
        self.stop_head = nn.Linear(cfg.temporal_hidden, 1)
        # 只移动 student 自己的参数；encoder 是普通属性，已由 DinoV3Encoder 放到 device 上。
        self.to(self.device)

    # ------------------------------------------------------------ 输入检查
    def _autocast(self):
        """视觉主干是 bf16 时，整条前向都在 bf16 autocast 里（外层再套也安全）。"""
        if self._visual_dtype in (torch.bfloat16, torch.float16) and self.device.type == "cuda":
            return torch.autocast(device_type="cuda", dtype=self._visual_dtype)
        return contextlib.nullcontext()

    def _normalize_frames(self, frames) -> torch.Tensor:
        x = frames if isinstance(frames, torch.Tensor) else torch.as_tensor(frames)
        if x.ndim == 3:                                   # [H,W,3] 单帧
            x = x.unsqueeze(0).unsqueeze(0)
        elif x.ndim == 4:                                 # [B,C,H,W] 或 [B,H,W,3]
            x = x.unsqueeze(1)
        if x.ndim != 5:
            raise ValueError(f"frames 需要 [B,T,C,H,W] / [B,T,H,W,3]（4 维按 T=1，3 维按 B=T=1），收到 {tuple(x.shape)}")
        if x.shape[2] == 3:
            pass
        elif x.shape[-1] == 3:
            x = x.permute(0, 1, 4, 2, 3)
        else:
            raise ValueError(f"只接受 3 通道 RGB，收到 {tuple(x.shape)}")
        h, w = x.shape[3], x.shape[4]
        if h != self.config.image_size or w != self.config.image_size:
            raise ValueError(f"输入必须是 {self.config.image_size}x{self.config.image_size}，收到 {h}x{w}")
        if x.dtype not in (torch.uint8, torch.float32, torch.float16, torch.bfloat16):
            raise ValueError(f"frames dtype 只支持 uint8/float，收到 {x.dtype}")
        return x

    def _normalize_tokens(self, instruction_tokens, batch: int) -> torch.Tensor:
        t = instruction_tokens if isinstance(instruction_tokens, torch.Tensor) else torch.as_tensor(instruction_tokens)
        if t.ndim == 1:
            t = t.unsqueeze(0)
        if t.ndim != 2:
            raise ValueError(f"instruction_tokens 需要 [B,L] 或 [L]，收到 {tuple(t.shape)}")
        if t.shape[0] == 1 and batch > 1:
            t = t.expand(batch, -1)
        if t.shape[0] != batch:
            raise ValueError(f"instruction_tokens 的 batch={t.shape[0]} 与 frames batch={batch} 不一致")
        if t.dtype != torch.long:
            t = t.long()
        if int(t.min()) < 0 or int(t.max()) >= len(self.vocab):
            raise ValueError(f"instruction_tokens 超出词表范围 [0, {len(self.vocab)})")
        return t.to(self.device)

    def _normalize_hidden(self, hidden, batch: int, device: torch.device) -> torch.Tensor:
        expected = (1, batch, self.config.temporal_hidden)
        if hidden is None:
            return torch.zeros(expected, dtype=torch.float32, device=device)
        h = hidden if isinstance(hidden, torch.Tensor) else torch.as_tensor(hidden)
        if h.ndim == 2:
            h = h.unsqueeze(0)
        if tuple(h.shape) != expected:
            raise ValueError(f"hidden 形状应为 {expected}（或 [B,H]），收到 {tuple(h.shape)}")
        return h.float().to(device)

    def reset_hidden(self, batch_size: int = 1, device=None) -> torch.Tensor:
        """按 episode/clip 重置用的零初始状态。"""
        if batch_size < 1:
            raise ValueError(f"batch_size 必须 >= 1，收到 {batch_size}")
        return torch.zeros(1, batch_size, self.config.temporal_hidden, dtype=torch.float32,
                           device=device if device is not None else self.device)

    # ------------------------------------------------------------ 前向
    def forward(self, frames, instruction_tokens, hidden=None) -> dict:
        """frames [B,T,3,640,640]（uint8 或 [0,1] 浮点）+ token [B,L] + hidden [1,B,256]|None。

        返回 dict：action_logits [B,T,4]、stop_logit [B,T]、hidden [1,B,256]、
        fused [B,T,256]（语言融合向量，进 GRU 前）、temporal [B,T,256]（GRU 输出）、grid（DINO patch 网格）。
        hidden=None 表示每个 clip / episode 重置。
        """
        frames = self._normalize_frames(frames)
        batch, steps = frames.shape[0], frames.shape[1]
        token_ids = self._normalize_tokens(instruction_tokens, batch)
        token_mask = token_ids.ne(PAD_ID)

        with self._autocast():
            flat = frames.reshape(batch * steps, *frames.shape[2:])
            visual_tokens, grid = self.encoder.encode(flat)          # [N,1600,768]，冻结
            lang_tokens, sentence = self.text_encoder(token_ids, token_mask)
            if steps > 1:
                lang_tokens = lang_tokens.unsqueeze(1).expand(batch, steps, -1, -1).reshape(
                    batch * steps, lang_tokens.shape[1], lang_tokens.shape[2])
                sentence = sentence.unsqueeze(1).expand(batch, steps, -1).reshape(batch * steps, -1)
            fused = self.fusion(visual_tokens, lang_tokens, sentence)  # [N,256]
            fused = fused.view(batch, steps, -1).float()

        hidden_in = self._normalize_hidden(hidden, batch, fused.device)
        temporal, hidden_out = self.temporal(fused, hidden_in)
        temporal = self.head_dropout(temporal)
        action_logits = self.action_head(temporal)                     # [B,T,4]
        stop_logit = self.stop_head(temporal).squeeze(-1)              # [B,T]
        return {
            "action_logits": action_logits,
            "stop_logit": stop_logit,
            "hidden": hidden_out,
            "fused": fused,
            "temporal": temporal,
            "grid": grid,
        }

    @torch.no_grad()
    def act(self, frames, instruction_tokens, hidden=None) -> dict:
        """单步推理：返回动作、停止概率和要带回下一步的 hidden（不做闭环控制）。"""
        out = self.forward(frames, instruction_tokens, hidden)
        action_logits = out["action_logits"][:, -1].float()            # [B,4]
        stop_logit = out["stop_logit"][:, -1].float()                  # [B]
        action_prob = torch.softmax(action_logits, dim=-1)
        stop_prob = torch.sigmoid(stop_logit)
        action = action_prob.argmax(dim=-1)
        return {
            "action": action,
            "action_name": [ACTION_NAMES[i] for i in action.tolist()],
            "action_prob": action_prob,
            "action_logits": action_logits,
            "stop_prob": stop_prob,
            "stop": stop_prob >= 0.5,
            "stop_logit": stop_logit,
            "hidden": out["hidden"],
        }

    # ------------------------------------------------------------ 参数与 checkpoint
    def trainable_parameters(self):
        return (param for param in self.parameters() if param.requires_grad)

    def num_trainable_parameters(self) -> int:
        return sum(param.numel() for param in self.parameters() if param.requires_grad)

    def num_frozen_parameters(self) -> int:
        backbone = getattr(self.encoder, "model", None)
        if isinstance(backbone, nn.Module):
            return sum(param.numel() for param in backbone.parameters())
        return 0

    def checkpoint_state_dict(self) -> dict:
        """student 权重（不含冻结 DINO；DINO 通过路径 + sha256 记录在 checkpoint 元信息里）。"""
        state = self.state_dict()
        leaked = [key for key in state if key.startswith("encoder.")]
        if leaked:
            raise RuntimeError(f"state_dict 里混进了 encoder 参数：{leaked[:3]}")
        return {key: value.detach().cpu().clone() for key, value in state.items()}

    def describe(self) -> dict:
        return {
            "config": self.config.to_dict(),
            "vocab_size": len(self.vocab),
            "num_trainable_parameters": self.num_trainable_parameters(),
            "num_frozen_dino_parameters": self.num_frozen_parameters(),
            "frozen_dino_params_in_optimizer": 0,
            "action_names": list(ACTION_NAMES),
            "stop_head": "独立 sigmoid logit（不在 4 类 softmax 内）",
        }

    def __repr__(self):
        return (f"DirectVLN(dim={self.config.model_dim}, vocab={len(self.vocab)}, "
                f"trainable={self.num_trainable_parameters():,}, "
                f"frozen_dino={self.num_frozen_parameters():,})")


def load_policy_from_checkpoint(path: str, device="cuda", *, encoder=None, map_location="cpu"):
    """从 T05 checkpoint 恢复模型（vocab/config/dino 元信息都在里面）。"""
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    config = DirectVLNConfig.from_dict(ckpt["config"])
    dino = ckpt.get("dino", {})
    model = DirectVLN(ckpt["vocab"], config, encoder=encoder, device=device,
                      dino_weights=dino.get("weights_path"), dino_dtype=dino.get("dtype", "bfloat16"))
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()
    return model, ckpt
