#!/usr/bin/env python3
"""端到端直接视觉-语言导航策略（DirectVLN：支持 DINO+GRU、CLIP+因果 Transformer 与双流解耦 DirectVLN-v2）。

一条从原生 640x640 RGB 帧 + 自然语言指令直接输出飞行动作、局部测地子目标与独立 STOP 意图的机载网络，
运行时不读取任何真值深度、真值位姿、目标坐标、测地方位或特权标签。

支持三代同接口可控架构（共享统一 forward / act / checkpoint 接口）：
1. backbone="dino", temporal_arch="gru"（T05 基线 E0）。
2. backbone="clip", temporal_arch="gru" | "causal_transformer"（升级主线 E1..E10a）。
3. backbone="clip", joint_fusion=True, dual_stream=True（双流物理正交解耦主线 E10b / E10c）：
   - 语言解耦语义流（192 维）：纯零特权起点/终点子句分离 + 去 Z-score 伪热点的绝对余弦对比亲和图 + 显式 2D 射线编码；
   - 语言隔离几何运动流（64 维）：仅接收 raw_patches 与相机射线，按 3 方位列 x 3 俯仰带池化并在时序层计算帧间视觉光流差分，
     独立预测左/中/右三扇区障碍净空距离（结构上不受指令文本干扰）；
   - 状态完备因果时序层：融合 prev_action 嵌入（训练期 20% 置空防自回归复读）与单帧捷径 35% dropout（打破无记忆退化），
     内置测地子目标 8 桶头与到达进度头，支持单网安全门控直飞（路线 B）或驱动机载 46K 双帧深度局控器（路线 A）。
"""
from __future__ import annotations

import contextlib
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from proto.clip_encoder import (
    CLIP_ALIGNED_DIM,
    CLIP_RAW_DIM,
    CLIP_VISUAL_DIM,
    CLIP_VOCAB_SIZE,
    DEFAULT_CLIP_DIR,
    DEFAULT_CLIP_MAX_LEN,
    ClipMultimodalEncoder,
    clip_valid_mask,
    tokenize_clip_instruction,
)

ACTION_NAMES = ("SAFE_NEUTRAL", "FORWARD_SLOW", "YAW_LEFT", "YAW_RIGHT")
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
PAD_ID = 0
UNK_ID = 1
PREV_ACTION_NONE = 4
DEFAULT_MAX_INSTRUCTION_LEN = 32
DINO_SIZE = 640
GEOM_SUBSPACE_DIM = 64
SECTOR_MAX_DIST_M = 4.0

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_VALID_BACKBONES = ("dino", "clip")
_VALID_TEMPORAL = ("gru", "causal_transformer")
_FUSION_FRAME_CHUNK = 384


def tokenize_instruction(text: str) -> list[str]:
    """指令文本 -> 小写词列表。空串或纯标点返回空列表。"""
    if not isinstance(text, str):
        raise TypeError(f"instruction 必须是 str，收到 {type(text).__name__}")
    return _TOKEN_RE.findall(text.lower())


def build_vocabulary(instructions: Iterable[str]) -> list[str]:
    """从训练集指令建词表：[<pad>, <unk>, ...按字母序单词]。"""
    counts: Counter[str] = Counter()
    for text in instructions:
        counts.update(tokenize_instruction(text))
    return [PAD_TOKEN, UNK_TOKEN] + sorted(counts)


def encode_instruction(text: str, vocab: Sequence[str],
                       max_len: int = DEFAULT_MAX_INSTRUCTION_LEN) -> list[int]:
    """指令文本 -> 定长词表 id 列表（<pad> 补齐，超长截断）。"""
    if max_len < 1:
        raise ValueError(f"max_len 必须 >= 1，收到 {max_len}")
    index = {word: i for i, word in enumerate(vocab)}
    if len(index) != len(vocab):
        raise ValueError("词表里有重复词")
    ids = [index.get(word, UNK_ID) for word in tokenize_instruction(text)][:max_len]
    return ids + [PAD_ID] * (max_len - len(ids))


@dataclass(frozen=True)
class DirectVLNConfig:
    """模型超参。默认值保持 T05 第一版行为，新增字段控制 CLIP、长时序因果 Transformer 与双流解耦。"""

    model_dim: int = 256
    text_embed_dim: int = 128
    text_hidden: int = 128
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
    backbone: str = "dino"
    clip_image_size: int = 224
    temporal_arch: str = "gru"
    temporal_layers: int = 1
    max_history: int = 256
    stop_threshold: float = 0.5
    min_stop_steps: int = 0
    stop_confirm_streak: int = 1
    fov_deg: float = 60.0
    struct_dim: int = 48
    fusion_layers: int = 1
    goal_film: bool = False
    joint_fusion: bool = False
    dual_stream: bool = False
    ctrl_shortcut_dropout: float = 0.35
    clear_gate_m: float = 0.0
    yaw_hysteresis: float = 0.0
    min_stop_progress: float = 0.0
    use_onboard_student: bool = False

    def __post_init__(self):
        if self.backbone not in _VALID_BACKBONES:
            raise ValueError(f"backbone 必须是 {_VALID_BACKBONES} 之一，收到 {self.backbone!r}")
        if self.temporal_arch not in _VALID_TEMPORAL:
            raise ValueError(f"temporal_arch 必须是 {_VALID_TEMPORAL} 之一，收到 {self.temporal_arch!r}")
        if self.model_dim % self.attn_heads != 0:
            raise ValueError(f"model_dim={self.model_dim} 不能被 attn_heads={self.attn_heads} 整除")
        if self.dual_stream and self.model_dim <= GEOM_SUBSPACE_DIM:
            raise ValueError(f"dual_stream 要求 model_dim > {GEOM_SUBSPACE_DIM}，收到 {self.model_dim}")
        if self.backbone == "dino" and 2 * self.text_hidden != self.model_dim:
            raise ValueError(f"双向文本 GRU 输出 {2 * self.text_hidden} 必须等于 model_dim={self.model_dim}")
        if self.temporal_hidden != self.model_dim:
            raise ValueError(f"temporal_hidden={self.temporal_hidden} 必须等于 model_dim={self.model_dim}")
        if self.num_actions != len(ACTION_NAMES):
            raise ValueError(f"num_actions={self.num_actions} 与动作表 {ACTION_NAMES} 不一致")
        if self.backbone == "dino" and self.image_size % 16 != 0:
            raise ValueError(f"image_size={self.image_size} 不是 patch 16 的倍数")
        if self.backbone == "clip" and (self.clip_image_size < 224 or self.clip_image_size % 32 != 0):
            raise ValueError(f"clip_image_size={self.clip_image_size} 必须 >=224 且是 32 的倍数")
        if self.max_instruction_len < 1 or self.temporal_layers < 1 or self.max_history < 1:
            raise ValueError("max_instruction_len / temporal_layers / max_history 必须 >= 1")
        if self.struct_dim < 16 or self.fusion_layers < 1:
            raise ValueError("struct_dim >= 16 且 fusion_layers >= 1")
        if not (0.0 < float(self.stop_threshold) < 1.0):
            raise ValueError(f"stop_threshold 必须在 (0, 1) 内，收到 {self.stop_threshold}")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "DirectVLNConfig":
        valid_keys = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in data.items() if k in valid_keys})


class InstructionEncoder(nn.Module):
    """自建语言编码器（仅用于 DINO 基线对照 E0）：词嵌入 + 双向 GRU。"""

    def __init__(self, vocab_size: int, embed_dim: int = 128, hidden_dim: int = 128,
                 num_layers: int = 1, dropout: float = 0.1):
        super().__init__()
        if vocab_size < 2:
            raise ValueError(f"vocab_size 至少为 2（pad/unk），收到 {vocab_size}")
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_ID)
        self.dropout = nn.Dropout(dropout)
        gru_drop = dropout if num_layers > 1 else 0.0
        self.gru = nn.GRU(embed_dim, hidden_dim, num_layers=num_layers, batch_first=True,
                          bidirectional=True, dropout=gru_drop)
        self.output_dim = 2 * hidden_dim

    def forward(self, token_ids: torch.Tensor, token_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embedded = self.dropout(self.embedding(token_ids))
        tokens, _ = self.gru(embedded)
        float_mask = token_mask.to(tokens.dtype).unsqueeze(-1)
        tokens = tokens * float_mask
        sentence = tokens.sum(dim=1) / float_mask.sum(dim=1).clamp(min=1.0)
        return tokens, sentence


class LanguageConditionedAttention(nn.Module):
    """DINO 基线单句查询交叉注意力（保留原实现用于严格复现 E0）。"""

    def __init__(self, visual_dim: int = 768, model_dim: int = 256, num_heads: int = 8,
                 dropout: float = 0.1):
        super().__init__()
        self.visual_proj = nn.Sequential(nn.Linear(visual_dim, model_dim), nn.LayerNorm(model_dim))
        self.query_norm = nn.LayerNorm(model_dim)
        self.attn = nn.MultiheadAttention(model_dim, num_heads, dropout=dropout, batch_first=True)
        self.out_norm = nn.LayerNorm(model_dim)

    def forward(self, visual_tokens: torch.Tensor, lang_tokens: torch.Tensor,
                sentence: torch.Tensor) -> torch.Tensor:
        visual = self.visual_proj(visual_tokens)
        queries = self.query_norm(torch.cat([sentence.unsqueeze(1), lang_tokens], dim=1))
        attended, _ = self.attn(queries, visual, visual, need_weights=False)
        return self.out_norm(sentence + attended[:, 0])


def _camera_ray_features(grid_side: int, fov_deg: float, device: torch.device,
                         dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """为 GxG patch 计算水平相机射线几何特征 [1, P, 8] 及归一化平面坐标 u, v [1, P]。"""
    coords = (torch.arange(grid_side, device=device, dtype=torch.float32) + 0.5) / grid_side
    normed = 2.0 * coords - 1.0
    gv, gu = torch.meshgrid(normed, normed, indexing="ij")
    u = gu.reshape(1, -1)
    v = gv.reshape(1, -1)
    tan_half = math.tan(math.radians(fov_deg) * 0.5)
    az = torch.atan(u * tan_half)
    el = torch.atan(v * tan_half)
    radius = torch.sqrt((u * u + v * v).clamp(min=1e-8))
    geom = torch.stack([u, v, torch.sin(az), torch.cos(az), torch.sin(el), torch.cos(el),
                        radius, 1.0 - radius.clamp(max=1.0)], dim=-1)
    return geom.to(dtype), u.to(dtype), v.to(dtype)


class VisualGeometryStream(nn.Module):
    """完全不接收语言输入的视觉几何流：按 3 水平方位列 x 3 垂直俯仰带保留空间方位与近场结构。"""

    def __init__(self, raw_dim: int = CLIP_RAW_DIM, out_dim: int = GEOM_SUBSPACE_DIM,
                 fov_deg: float = 60.0, dropout: float = 0.1):
        super().__init__()
        self.fov_deg = float(fov_deg)
        self.out_dim = int(out_dim)
        slot_dim = 32
        self.patch_encoder = nn.Sequential(
            nn.LayerNorm(raw_dim + 8),
            nn.Linear(raw_dim + 8, slot_dim),
            nn.GELU(),
        )
        self.slot_proj = nn.Sequential(
            nn.Linear(9 * slot_dim, 2 * out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * out_dim, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(self, raw_patches: torch.Tensor, grid_side: int) -> torch.Tensor:
        rays, _u, _v = _camera_ray_features(grid_side, self.fov_deg, raw_patches.device, raw_patches.dtype)
        n_f = raw_patches.shape[0]
        feat = self.patch_encoder(torch.cat([raw_patches, rays.expand(n_f, -1, -1)], dim=-1))
        fmap = feat.transpose(1, 2).reshape(n_f, -1, grid_side, grid_side)
        slots = F.adaptive_avg_pool2d(fmap, output_size=(3, 3)).flatten(1)
        return self.slot_proj(slots)


class _CrossModalQueryLayer(nn.Module):
    def __init__(self, model_dim: int, num_heads: int, dropout: float):
        super().__init__()
        self.q_norm = nn.LayerNorm(model_dim)
        self.vis_attn = nn.MultiheadAttention(model_dim, num_heads, dropout=dropout, batch_first=True)
        self.t_norm = nn.LayerNorm(model_dim)
        self.txt_attn = nn.MultiheadAttention(model_dim, num_heads, dropout=dropout, batch_first=True)
        self.f_norm = nn.LayerNorm(model_dim)
        self.ffn = nn.Sequential(
            nn.Linear(model_dim, 2 * model_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * model_dim, model_dim),
            nn.Dropout(dropout),
        )

    def forward(self, queries: torch.Tensor, patches: torch.Tensor, words: torch.Tensor,
                token_mask: torch.Tensor) -> torch.Tensor:
        vis_out, _ = self.vis_attn(self.q_norm(queries), patches, patches, need_weights=False)
        queries = queries + vis_out
        txt_out, _ = self.txt_attn(
            self.t_norm(queries), words, words, key_padding_mask=~token_mask, need_weights=False)
        queries = queries + txt_out
        return queries + self.ffn(self.f_norm(queries))


def _maskclip_spatial_affinity(aligned_patches: torch.Tensor, dest_aligned: torch.Tensor,
                               eos_aligned: torch.Tensor, word_aligned: torch.Tensor,
                               token_mask: torch.Tensor, u: torch.Tensor,
                               v: torch.Tensor, grid_side: int) -> tuple[torch.Tensor, torch.Tensor]:
    """旧版单句 Z-score MaskCLIP 亲和图（仅保留给 dual_stream=False 的历史基线对照臂 E1..E10a）。"""
    sim_dest = torch.einsum("npd,nd->np", aligned_patches, dest_aligned)
    with torch.no_grad():
        sim_eos = torch.einsum("npd,nd->np", aligned_patches, eos_aligned)
        compute_dt = torch.bfloat16 if aligned_patches.is_cuda else aligned_patches.dtype
        word_sim = torch.bmm(
            aligned_patches.to(compute_dt),
            word_aligned.to(compute_dt).transpose(1, 2),
        ).float()
        word_sim = word_sim.masked_fill(~token_mask.unsqueeze(1), -1.0)
        sim_word_max = word_sim.max(dim=-1).values

    mean_s = sim_dest.mean(dim=-1, keepdim=True)
    std_s = sim_dest.std(dim=-1, keepdim=True).clamp(min=0.02)
    z_sim = ((sim_dest - mean_s) / std_s).clamp(-4.0, 4.0)
    grid_map = z_sim.view(-1, 1, grid_side, grid_side)
    smooth_z = F.avg_pool2d(grid_map, kernel_size=3, stride=1, padding=1).view(-1, grid_side * grid_side)
    close_ind = torch.sigmoid((z_sim - 1.2) * 3.0)

    attn = torch.softmax(smooth_z * 1.5, dim=-1)
    u_mean = (attn * u).sum(dim=-1)
    v_mean = (attn * v).sum(dim=-1)
    u_std = torch.sqrt(((attn * (u - u_mean.unsqueeze(-1)).pow(2)).sum(dim=-1)).clamp(min=1e-6))
    v_std = torch.sqrt(((attn * (v - v_mean.unsqueeze(-1)).pow(2)).sum(dim=-1)).clamp(min=1e-6))
    topk = max(1, aligned_patches.shape[1] // 10)
    top_sim = sim_dest.topk(topk, dim=-1).values.mean(dim=-1)
    max_sim = sim_dest.max(dim=-1).values
    max_z = smooth_z.max(dim=-1).values
    left_z = smooth_z.masked_fill(u >= -0.2, -4.0).max(dim=-1).values
    center_z = smooth_z.masked_fill(u.abs() > 0.35, -4.0).max(dim=-1).values
    right_z = smooth_z.masked_fill(u <= 0.2, -4.0).max(dim=-1).values
    close_area = close_ind.mean(dim=-1)

    patch_sims = torch.stack([sim_dest, z_sim, smooth_z, sim_eos, sim_word_max, close_ind], dim=-1)
    geom_stats = torch.stack([u_mean, v_mean, u_std, v_std, max_sim, top_sim, max_z,
                              left_z, center_z, right_z, left_z - right_z, close_area], dim=-1)
    return patch_sims, geom_stats


def _dual_phrase_spatial_affinity(aligned_patches: torch.Tensor, goal_vec: torch.Tensor,
                                  start_vec: torch.Tensor, has_goal: torch.Tensor,
                                  word_aligned: torch.Tensor, goal_word_mask: torch.Tensor,
                                  u: torch.Tensor, v: torch.Tensor,
                                  grid_side: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """去 Z-score 伪热点的起点/终点双短语绝对余弦对比亲和图：空指令或纯白墙输出严格归零。"""
    sim_goal = torch.einsum("npd,nd->np", aligned_patches, goal_vec) * has_goal
    sim_start = torch.einsum("npd,nd->np", aligned_patches, start_vec) * has_goal
    with torch.no_grad():
        compute_dt = torch.bfloat16 if aligned_patches.is_cuda else aligned_patches.dtype
        word_sim = torch.bmm(
            aligned_patches.to(compute_dt),
            word_aligned.to(compute_dt).transpose(1, 2),
        ).float()
        word_sim = word_sim.masked_fill(~goal_word_mask.unsqueeze(1), 0.0)
        sim_word_max = word_sim.max(dim=-1).values * has_goal.squeeze(-1).unsqueeze(-1)

    # 减去起点物体激活，抑制起飞后看到身旁起点家具就提前触发 STOP
    sim_contrast = (sim_goal - 0.45 * F.relu(sim_start - 0.18)) * has_goal
    cal_sim = ((sim_contrast - 0.19) * 14.0).clamp(-4.0, 4.0) * has_goal
    smooth_cal = F.avg_pool2d(
        cal_sim.view(-1, 1, grid_side, grid_side), kernel_size=3, stride=1, padding=1
    ).view(-1, grid_side * grid_side)
    close_ind = torch.sigmoid((sim_goal - 0.235) * 16.0) * has_goal

    attn = torch.softmax(smooth_cal * 1.5, dim=-1)
    u_mean = (attn * u).sum(dim=-1) * has_goal.squeeze(-1)
    v_mean = (attn * v).sum(dim=-1) * has_goal.squeeze(-1)
    u_std = torch.sqrt(((attn * (u - u_mean.unsqueeze(-1)).pow(2)).sum(dim=-1)).clamp(min=1e-6))
    v_std = torch.sqrt(((attn * (v - v_mean.unsqueeze(-1)).pow(2)).sum(dim=-1)).clamp(min=1e-6))
    topk = max(1, aligned_patches.shape[1] // 10)
    top_sim = sim_goal.topk(topk, dim=-1).values.mean(dim=-1)
    max_sim = sim_goal.max(dim=-1).values
    max_cal = smooth_cal.max(dim=-1).values
    left_c = smooth_cal.masked_fill(u >= -0.2, -4.0).max(dim=-1).values * has_goal.squeeze(-1)
    center_c = smooth_cal.masked_fill(u.abs() > 0.35, -4.0).max(dim=-1).values * has_goal.squeeze(-1)
    right_c = smooth_cal.masked_fill(u <= 0.2, -4.0).max(dim=-1).values * has_goal.squeeze(-1)
    close_area = close_ind.mean(dim=-1)

    patch_sims = torch.stack([sim_goal, sim_start, sim_contrast, smooth_cal, sim_word_max, close_ind], dim=-1)
    geom_stats = torch.stack([u_mean, v_mean, u_std, v_std, max_sim, top_sim, max_cal,
                              left_c, center_c, right_c, left_c - right_c, close_area], dim=-1)
    return patch_sims, geom_stats, smooth_cal


def _inner_content_mask(token_mask: torch.Tensor) -> torch.Tensor:
    """剔除 BOS(位置0) 与末尾 EOS，使词门控只落在真实词汇 token 上。"""
    bsz, seq_len = token_mask.shape
    lengths = token_mask.sum(dim=-1, keepdim=True)
    pos = torch.arange(seq_len, device=token_mask.device).unsqueeze(0).expand(bsz, -1)
    inner = token_mask & (pos > 0) & (pos < (lengths - 1))
    return torch.where(inner.any(dim=-1, keepdim=True), inner, token_mask)


class ClipJointPatchLanguageFusion(nn.Module):
    """4 层图文全词元联合自注意力融合器：dual_stream=True 时启用双短语解耦、卷积后 2D 射线重注入与几何流隔离。"""

    def __init__(self, visual_dim: int = CLIP_VISUAL_DIM, model_dim: int = 256,
                 num_heads: int = 8, dropout: float = 0.1, fov_deg: float = 60.0,
                 joint_layers: int = 4, *, dual_stream: bool = False):
        super().__init__()
        if visual_dim != CLIP_VISUAL_DIM:
            raise ValueError(f"CLIP 联合融合要求 visual_dim={CLIP_VISUAL_DIM}，收到 {visual_dim}")
        self.model_dim = model_dim
        self.fov_deg = float(fov_deg)
        self.dual_stream = bool(dual_stream)
        out_sem_dim = (model_dim - GEOM_SUBSPACE_DIM) if self.dual_stream else model_dim

        self.img_proj = nn.Sequential(
            nn.LayerNorm(visual_dim + 6 + 8),
            nn.Dropout(max(dropout, 0.12)),
            nn.Linear(visual_dim + 6 + 8, model_dim),
            nn.GELU(),
        )
        self.spatial_conv = nn.Conv2d(model_dim, model_dim, kernel_size=2, stride=2)
        self.spatial_norm = nn.LayerNorm(model_dim)
        self.post_conv_ray_proj = nn.Linear(8, model_dim) if self.dual_stream else None
        self.eos_proj = nn.Sequential(nn.Linear(CLIP_ALIGNED_DIM, model_dim), nn.LayerNorm(model_dim))
        self.txt_proj = nn.Sequential(nn.Linear(2 * CLIP_ALIGNED_DIM + 2, model_dim), nn.LayerNorm(model_dim))
        self.dest_gate = nn.Sequential(nn.Linear(model_dim, model_dim // 2), nn.GELU(), nn.Linear(model_dim // 2, 1))
        self.readout_queries = nn.Parameter(torch.randn(1, 2, model_dim) * 0.02)
        self.mod_embed = nn.Parameter(torch.zeros(3, model_dim))
        block = nn.TransformerEncoderLayer(
            model_dim, num_heads, 4 * model_dim, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True)
        self.joint_encoder = nn.TransformerEncoder(block, max(2, int(joint_layers)), enable_nested_tensor=False)
        self.joint_norm = nn.LayerNorm(model_dim)
        self.geom_mlp = nn.Sequential(nn.Linear(12, model_dim // 2), nn.GELU(), nn.Linear(model_dim // 2, model_dim))
        self.out_proj = nn.Sequential(
            nn.Linear(3 * model_dim, model_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(model_dim, out_sem_dim),
            nn.LayerNorm(out_sem_dim),
        )
        self.geom_stream = VisualGeometryStream(CLIP_RAW_DIM, GEOM_SUBSPACE_DIM, fov_deg, dropout) if self.dual_stream else None
        self.last_gate_logits: torch.Tensor | None = None
        self.last_gate_mask: torch.Tensor | None = None
        self.last_affinity_map: torch.Tensor | None = None

    def _resolve_dual_phrase_vectors(self, text_pack: dict[str, torch.Tensor],
                                     dest_raw: torch.Tensor,
                                     token_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        has_words = (token_mask.sum(dim=-1, keepdim=True) > 2).float()
        g_eos = text_pack.get("goal_eos_aligned")
        s_eos = text_pack.get("start_eos_aligned")
        g_wmask = text_pack.get("goal_token_mask")
        if g_eos is None:
            fallback_g = F.normalize(0.5 * text_pack["eos_aligned"].float() + 0.5 * dest_raw, dim=-1) * has_words
            zeros_s = torch.zeros_like(fallback_g)
            return fallback_g, zeros_s, has_words, _inner_content_mask(token_mask)
        g_eos_f = g_eos.float()
        has_g = ((g_eos_f.norm(dim=-1, keepdim=True) > 0.05).float()) * has_words
        pure_goal = F.normalize(0.65 * g_eos_f + 0.35 * dest_raw, dim=-1) * has_g
        pure_start = (s_eos.float() if s_eos is not None else torch.zeros_like(pure_goal)) * has_g
        resolved_wmask = g_wmask if g_wmask is not None else _inner_content_mask(token_mask)
        return pure_goal, pure_start, has_g, resolved_wmask

    def _encode_words(self, text_pack: dict[str, torch.Tensor]):
        word_raw = text_pack["word_raw"].float()
        word_aligned = text_pack["word_aligned"].float()
        eos_aligned = text_pack["eos_aligned"].float()
        token_mask = text_pack["token_mask"]
        bsz, seq_len, _ = word_raw.shape
        lengths = token_mask.sum(dim=-1, keepdim=True).clamp(min=1).float()
        positions = torch.arange(seq_len, device=word_raw.device, dtype=torch.float32).unsqueeze(0).expand(bsz, -1)
        rel_pos = (positions / lengths).clamp(max=1.0)
        gate_mask = _inner_content_mask(token_mask)

        pos_feats = torch.stack([rel_pos, 1.0 - rel_pos], dim=-1)
        words = self.txt_proj(torch.cat([word_raw, word_aligned, pos_feats], dim=-1))
        raw_gate = self.dest_gate(words).squeeze(-1)
        gate_logits = raw_gate.masked_fill(~gate_mask, -1e4)
        self.last_gate_logits = gate_logits
        self.last_gate_mask = gate_mask
        weights = torch.softmax(gate_logits, dim=-1).unsqueeze(-1)
        dest_raw = F.normalize((weights * word_aligned).sum(dim=1), dim=-1)
        if not self.dual_stream:
            goal_sem = F.normalize(eos_aligned + 0.65 * dest_raw, dim=-1)
            eos_tok = (self.eos_proj(eos_aligned) + self.mod_embed[1]).unsqueeze(1)
            zeros = torch.zeros_like(goal_sem)
            ones = torch.ones((bsz, 1), device=goal_sem.device, dtype=goal_sem.dtype)
            return words + self.mod_embed[2], goal_sem, zeros, ones, token_mask, eos_tok

        pure_goal, pure_start, has_g, g_wmask = self._resolve_dual_phrase_vectors(text_pack, dest_raw, token_mask)
        eos_tok = (self.eos_proj(pure_goal) + self.mod_embed[1]).unsqueeze(1)
        return words + self.mod_embed[2], pure_goal, pure_start, has_g, g_wmask, eos_tok

    def _pool_spatial_tokens(self, dense_tok: torch.Tensor, grid_side: int) -> torch.Tensor:
        if grid_side < 14 or grid_side % 2 != 0:
            return dense_tok + self.mod_embed[0]
        n_f = dense_tok.shape[0]
        fmap = dense_tok.transpose(1, 2).reshape(n_f, self.model_dim, grid_side, grid_side)
        pooled = self.spatial_conv(fmap).flatten(2).transpose(1, 2)
        normed = self.spatial_norm(pooled)
        if self.post_conv_ray_proj is not None:
            coarse_rays, _, _ = _camera_ray_features(grid_side // 2, self.fov_deg, normed.device, normed.dtype)
            normed = normed + self.post_conv_ray_proj(coarse_rays)
        return normed + self.mod_embed[0]

    def _fuse_frame_slice(self, vis_f: torch.Tensor, goal_sem: torch.Tensor, start_sem: torch.Tensor,
                          has_g: torch.Tensor, eos_aligned: torch.Tensor, word_aligned: torch.Tensor,
                          word_mask: torch.Tensor, txt_trim: torch.Tensor, eos_tok: torch.Tensor,
                          mask_trim: torch.Tensor, rays: torch.Tensor,
                          u: torch.Tensor, v: torch.Tensor, grid_side: int) -> torch.Tensor:
        n_f = vis_f.shape[0]
        raw_patches = vis_f[:, :, :CLIP_RAW_DIM]
        aligned_patches = vis_f[:, :, CLIP_RAW_DIM:]
        if self.dual_stream:
            patch_sims, geom_stats, aff_map = _dual_phrase_spatial_affinity(
                aligned_patches, goal_sem, start_sem, has_g, word_aligned, word_mask, u, v, grid_side)
            self.last_affinity_map = aff_map.detach()
        else:
            patch_sims, geom_stats = _maskclip_spatial_affinity(
                aligned_patches, goal_sem, eos_aligned, word_aligned, word_mask, u, v, grid_side)
            self.last_affinity_map = patch_sims[:, :, 2].detach()

        img_in = torch.cat([vis_f, patch_sims, rays.expand(n_f, -1, -1)], dim=-1)
        img_tok = self._pool_spatial_tokens(self.img_proj(img_in), grid_side)
        queries = self.readout_queries.expand(n_f, -1, -1)
        seq = torch.cat([queries, img_tok, eos_tok, txt_trim], dim=1)
        pad_prefix = mask_trim.new_zeros((n_f, 2 + img_tok.shape[1] + 1))
        pad_mask = torch.cat([pad_prefix, ~mask_trim], dim=1)
        enc = self.joint_norm(self.joint_encoder(seq, src_key_padding_mask=pad_mask))
        geom_embed = self.geom_mlp(geom_stats)
        sem_out = self.out_proj(torch.cat([enc[:, 0], enc[:, 1], geom_embed], dim=-1))
        if not self.dual_stream:
            return sem_out
        geom_out = self.geom_stream(raw_patches, grid_side)
        return torch.cat([sem_out, geom_out], dim=-1)

    def forward(self, visual_tokens: torch.Tensor, text_pack: dict[str, torch.Tensor], steps: int) -> torch.Tensor:
        txt_tok, goal_sem, start_sem, has_g, word_mask, eos_tok = self._encode_words(text_pack)
        eos_aligned = text_pack["eos_aligned"].float()
        word_aligned = text_pack["word_aligned"].float()
        token_mask = text_pack["token_mask"]
        bsz = txt_tok.shape[0]
        if steps > 1:
            txt_tok = txt_tok.unsqueeze(1).expand(bsz, steps, -1, -1).reshape(bsz * steps, txt_tok.shape[1], -1)
            goal_sem = goal_sem.unsqueeze(1).expand(bsz, steps, -1).reshape(bsz * steps, -1)
            start_sem = start_sem.unsqueeze(1).expand(bsz, steps, -1).reshape(bsz * steps, -1)
            has_g = has_g.unsqueeze(1).expand(bsz, steps, -1).reshape(bsz * steps, -1)
            eos_tok = eos_tok.unsqueeze(1).expand(bsz, steps, -1, -1).reshape(bsz * steps, 1, -1)
            eos_aligned = eos_aligned.unsqueeze(1).expand(bsz, steps, -1).reshape(bsz * steps, -1)
            word_aligned = word_aligned.unsqueeze(1).expand(bsz, steps, -1, -1).reshape(
                bsz * steps, word_aligned.shape[1], -1)
            word_mask = word_mask.unsqueeze(1).expand(bsz, steps, -1).reshape(bsz * steps, -1)
            token_mask = token_mask.unsqueeze(1).expand(bsz, steps, -1).reshape(bsz * steps, -1)

        vis_f = visual_tokens.float()
        n_frames, num_patches, _ = vis_f.shape
        grid_side = int(math.isqrt(num_patches))
        if grid_side * grid_side != num_patches:
            raise ValueError(f"视觉 patch 数 {num_patches} 不是完全平方数")
        rays, u, v = _camera_ray_features(grid_side, self.fov_deg, vis_f.device, vis_f.dtype)
        max_w = int(token_mask.sum(dim=-1).max().clamp(min=2).item())
        txt_trim = txt_tok[:, :max_w]
        mask_trim = token_mask[:, :max_w]

        chunks = []
        use_ckpt = self.training and torch.is_grad_enabled() and n_frames > _FUSION_FRAME_CHUNK
        for s in range(0, n_frames, _FUSION_FRAME_CHUNK):
            e = s + _FUSION_FRAME_CHUNK
            args_slice = (
                vis_f[s:e], goal_sem[s:e], start_sem[s:e], has_g[s:e],
                eos_aligned[s:e], word_aligned[s:e], word_mask[s:e],
                txt_trim[s:e], eos_tok[s:e], mask_trim[s:e],
                rays, u, v, grid_side,
            )
            part = (grad_checkpoint(self._fuse_frame_slice, *args_slice, use_reentrant=False)
                    if use_ckpt else self._fuse_frame_slice(*args_slice))
            chunks.append(part)
        fused = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)
        return fused.view(bsz, steps, self.model_dim)


class ClipSpatialLanguageFusion(nn.Module):
    """CLIP 空间语义对齐 + 终点词元门控 + 相机几何多查询跨模态融合（保留给 E1..E7b）。"""

    def __init__(self, visual_dim: int = CLIP_VISUAL_DIM, model_dim: int = 256,
                 num_heads: int = 8, dropout: float = 0.1, fov_deg: float = 60.0,
                 struct_dim: int = 48, fusion_layers: int = 1, goal_film: bool = False):
        super().__init__()
        if visual_dim != CLIP_VISUAL_DIM:
            raise ValueError(f"CLIP 融合要求 visual_dim={CLIP_VISUAL_DIM}（768+512），收到 {visual_dim}")
        self.model_dim = model_dim
        self.fov_deg = float(fov_deg)
        self.fusion_layers = int(fusion_layers)
        self.goal_film = bool(goal_film)
        self.word_proj = nn.Sequential(nn.Linear(CLIP_ALIGNED_DIM + 2, model_dim), nn.LayerNorm(model_dim))
        self.dest_gate = nn.Sequential(nn.Linear(model_dim, model_dim // 2), nn.GELU(), nn.Linear(model_dim // 2, 1))
        if self.goal_film:
            self.goal_proj = nn.Sequential(
                nn.Linear(2 * CLIP_ALIGNED_DIM + model_dim, model_dim),
                nn.LayerNorm(model_dim),
                nn.GELU(),
            )
            self.patch_film = nn.Linear(model_dim, 2 * model_dim)
        self.struct_bottleneck = nn.Sequential(
            nn.LayerNorm(CLIP_RAW_DIM),
            nn.Dropout(max(dropout, 0.15)),
            nn.Linear(CLIP_RAW_DIM, struct_dim),
            nn.GELU(),
        )
        self.patch_proj = nn.Sequential(nn.Linear(struct_dim + 6 + 8, model_dim), nn.LayerNorm(model_dim))
        self.role_queries = nn.Parameter(torch.randn(1, 4, model_dim) * 0.02)
        self.lang_cond = nn.Linear(model_dim, 4 * model_dim)
        self.query_norm = nn.LayerNorm(model_dim)
        self.vis_attn = nn.MultiheadAttention(model_dim, num_heads, dropout=dropout, batch_first=True)
        self.txt_attn = nn.MultiheadAttention(model_dim, num_heads, dropout=dropout, batch_first=True)
        self.extra_layers = nn.ModuleList([
            _CrossModalQueryLayer(model_dim, num_heads, dropout) for _ in range(max(0, fusion_layers - 1))
        ])
        self.geom_mlp = nn.Sequential(nn.Linear(12, model_dim // 2), nn.GELU(), nn.Linear(model_dim // 2, model_dim))
        out_in_dim = (6 * model_dim) if self.goal_film else (5 * model_dim)
        self.out_proj = nn.Sequential(
            nn.Linear(out_in_dim, model_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(model_dim, model_dim),
            nn.LayerNorm(model_dim),
        )
        self.last_affinity_map: torch.Tensor | None = None

    def _encode_destination(self, text_pack: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        word_raw = text_pack["word_raw"].float()
        word_aligned = text_pack["word_aligned"].float()
        eos_aligned = text_pack["eos_aligned"].float()
        token_mask = text_pack["token_mask"]
        bsz, seq_len, _ = word_raw.shape
        lengths = token_mask.sum(dim=-1, keepdim=True).clamp(min=1).float()
        positions = torch.arange(seq_len, device=word_raw.device, dtype=torch.float32).unsqueeze(0).expand(bsz, -1)
        rel_pos = (positions / lengths).clamp(max=1.0)
        is_content = token_mask.clone()
        is_content[:, 0] = False
        has_content = is_content.any(dim=-1, keepdim=True)
        gate_mask = torch.where(has_content, is_content, token_mask)

        pos_feats = torch.stack([rel_pos, 1.0 - rel_pos], dim=-1)
        words = self.word_proj(torch.cat([word_raw, pos_feats], dim=-1))
        gate_logits = self.dest_gate(words).squeeze(-1).masked_fill(~gate_mask, -1e4)
        weights = torch.softmax(gate_logits, dim=-1).unsqueeze(-1)
        dest_raw = F.normalize((weights * word_aligned).sum(dim=1), dim=-1)
        dest_context = (weights * words).sum(dim=1)
        if not self.goal_film:
            return words, dest_raw, dest_context
        goal_sem = F.normalize(eos_aligned + 0.65 * dest_raw, dim=-1)
        goal_cond = self.goal_proj(torch.cat([eos_aligned, dest_raw, dest_context], dim=-1))
        return words, goal_sem, goal_cond

    def forward(self, visual_tokens: torch.Tensor, text_pack: dict[str, torch.Tensor],
                steps: int) -> torch.Tensor:
        words, dest_aligned, dest_context = self._encode_destination(text_pack)
        eos_aligned = text_pack["eos_aligned"].float()
        word_aligned = text_pack["word_aligned"].float()
        token_mask = text_pack["token_mask"]
        bsz = words.shape[0]
        if steps > 1:
            words = words.unsqueeze(1).expand(bsz, steps, -1, -1).reshape(bsz * steps, words.shape[1], -1)
            dest_aligned = dest_aligned.unsqueeze(1).expand(bsz, steps, -1).reshape(bsz * steps, -1)
            dest_context = dest_context.unsqueeze(1).expand(bsz, steps, -1).reshape(bsz * steps, -1)
            eos_aligned = eos_aligned.unsqueeze(1).expand(bsz, steps, -1).reshape(bsz * steps, -1)
            word_aligned = word_aligned.unsqueeze(1).expand(bsz, steps, -1, -1).reshape(
                bsz * steps, word_aligned.shape[1], -1)
            token_mask = token_mask.unsqueeze(1).expand(bsz, steps, -1).reshape(bsz * steps, -1)

        vis_f = visual_tokens.float()
        num_patches = vis_f.shape[1]
        grid_side = int(math.isqrt(num_patches))
        if grid_side * grid_side != num_patches:
            raise ValueError(f"视觉 patch 数 {num_patches} 不是完全平方数")
        rays, u, v = _camera_ray_features(grid_side, self.fov_deg, vis_f.device, vis_f.dtype)
        raw_patches = vis_f[:, :, :CLIP_RAW_DIM]
        aligned_patches = vis_f[:, :, CLIP_RAW_DIM:]
        patch_sims, geom_stats = _maskclip_spatial_affinity(
            aligned_patches, dest_aligned, eos_aligned, word_aligned, token_mask, u, v, grid_side)
        self.last_affinity_map = patch_sims[:, :, 2].detach()

        struct_feats = self.struct_bottleneck(raw_patches)
        expanded_rays = rays.expand(vis_f.shape[0], -1, -1)
        patches = self.patch_proj(torch.cat([struct_feats, patch_sims, expanded_rays], dim=-1))
        if self.goal_film:
            gamma, beta = self.patch_film(dest_context).unsqueeze(1).chunk(2, dim=-1)
            patches = patches * (1.0 + 0.5 * torch.tanh(gamma)) + 0.5 * beta
        cond_queries = self.role_queries + self.lang_cond(dest_context).view(-1, 4, self.model_dim)
        queries = self.query_norm(cond_queries)
        vis_readout, _ = self.vis_attn(queries, patches, patches, need_weights=False)
        txt_readout, _ = self.txt_attn(
            vis_readout, words, words, key_padding_mask=~token_mask, need_weights=False)
        q_state = vis_readout + txt_readout
        for extra in self.extra_layers:
            q_state = extra(q_state, patches, words, token_mask)
        combined_queries = q_state.reshape(bsz * steps, 4 * self.model_dim)
        geom_embed = self.geom_mlp(geom_stats)
        out_parts = [combined_queries, geom_embed, dest_context] if self.goal_film else [combined_queries, geom_embed]
        fused = self.out_proj(torch.cat(out_parts, dim=-1))
        return fused.view(bsz, steps, self.model_dim)


def _alibi_slopes(num_heads: int, device: torch.device) -> torch.Tensor:
    ratio = 2.0 ** (-8.0 / num_heads)
    powers = torch.arange(1, num_heads + 1, device=device, dtype=torch.float32)
    return torch.pow(ratio, powers)


class _CausalTransformerBlock(nn.Module):
    def __init__(self, model_dim: int, num_heads: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(model_dim)
        self.attn = nn.MultiheadAttention(model_dim, num_heads, dropout=dropout, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(model_dim)
        self.ffn = nn.Sequential(
            nn.Linear(model_dim, 4 * model_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * model_dim, model_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        normed = self.norm1(x)
        attended, _ = self.attn(normed, normed, normed, attn_mask=attn_bias, need_weights=False)
        x = x + self.drop1(attended)
        return x + self.ffn(self.norm2(x))


class CausalALiBiTemporal(nn.Module):
    """长时序因果 ALiBi Transformer：保证全轨迹训练与逐步闭环推理状态严格等价，支持 prev_action 注入与连续滑窗截断。"""

    def __init__(self, model_dim: int = 256, num_heads: int = 8, num_layers: int = 4,
                 dropout: float = 0.1, max_history: int = 256, *, dual_stream: bool = False):
        super().__init__()
        self.model_dim = model_dim
        self.num_heads = num_heads
        self.max_history = max_history
        self.dual_stream = bool(dual_stream)
        self.spawn_delta = nn.Sequential(nn.Linear(model_dim, model_dim), nn.LayerNorm(model_dim))
        self.motion_delta = nn.Sequential(nn.Linear(model_dim, model_dim), nn.LayerNorm(model_dim))
        sem_dim = model_dim - GEOM_SUBSPACE_DIM
        self.prev_action_embed = nn.Embedding(5, sem_dim) if self.dual_stream else None
        if self.prev_action_embed is not None:
            nn.init.normal_(self.prev_action_embed.weight, std=0.02)
            with torch.no_grad():
                self.prev_action_embed.weight[PREV_ACTION_NONE].zero_()
        self.blocks = nn.ModuleList([
            _CausalTransformerBlock(model_dim, num_heads, dropout) for _ in range(num_layers)
        ])
        self.out_norm = nn.LayerNorm(model_dim)
        self.last_geom_pair: torch.Tensor | None = None

    def _build_bias(self, batch: int, seq_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        idx = torch.arange(seq_len, device=device)
        dist = (idx.unsqueeze(1) - idx.unsqueeze(0)).float()
        causal_invalid = dist < 0
        slopes = _alibi_slopes(self.num_heads, device).view(self.num_heads, 1, 1)
        bias = (-slopes * dist.abs().unsqueeze(0)).masked_fill(causal_invalid.unsqueeze(0), float("-inf"))
        return bias.repeat(batch, 1, 1).to(dtype)

    def _inject_prev_action(self, fused: torch.Tensor, prev_actions: torch.Tensor | None) -> torch.Tensor:
        if not self.dual_stream or self.prev_action_embed is None:
            return fused
        bsz, steps, _ = fused.shape
        if prev_actions is None:
            codes = torch.full((bsz, steps), PREV_ACTION_NONE, dtype=torch.long, device=fused.device)
        else:
            codes = prev_actions.to(device=fused.device, dtype=torch.long).clamp(0, PREV_ACTION_NONE)
        sem_part = fused[:, :, :-GEOM_SUBSPACE_DIM] + self.prev_action_embed(codes)
        return torch.cat([sem_part, fused[:, :, -GEOM_SUBSPACE_DIM:]], dim=-1)

    def _forward_dual_stream(self, fused: torch.Tensor, hidden: torch.Tensor | None,
                             prev_actions: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        """双流因果时序更新：先在纯视觉/语义空间计算无动作污染的帧间与起点差分，再注入 prev_action 并锚定真起点帧。"""
        bsz, new_steps, _dim = fused.shape
        has_hist = hidden is not None and hidden.shape[1] >= 3
        spawn_raw = hidden[:, :1, :] if has_hist else fused[:, :1, :]
        last_raw = hidden[:, 1:2, :] if has_hist else fused[:, :1, :]
        past_x = hidden[:, 2:, :] if has_hist else fused[:, :0, :]

        prev_raw = torch.cat([last_raw, fused[:, :-1, :]], dim=1)
        cur_g = fused[:, :, -GEOM_SUBSPACE_DIM:]
        prv_g = prev_raw[:, :, -GEOM_SUBSPACE_DIM:]
        self.last_geom_pair = torch.cat([cur_g, cur_g - prv_g], dim=-1)

        delta_from_spawn = self.spawn_delta(fused - spawn_raw)
        delta_from_prev = self.motion_delta(fused - prev_raw)
        step_x = self._inject_prev_action(fused, prev_actions) + 0.25 * delta_from_spawn + 0.35 * delta_from_prev
        x_seq = torch.cat([past_x, step_x], dim=1)
        if x_seq.shape[1] > self.max_history:
            x_seq = x_seq[:, -self.max_history:, :]

        bias = self._build_bias(bsz, x_seq.shape[1], x_seq.device, x_seq.dtype)
        x = x_seq
        for block in self.blocks:
            x = block(x, bias)
        out = self.out_norm(x)[:, -new_steps:, :]
        next_hidden = torch.cat([spawn_raw, fused[:, -1:, :], x_seq], dim=1).detach()
        return out, next_hidden

    def forward(self, fused: torch.Tensor, hidden: torch.Tensor | None = None,
                prev_actions: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        if self.dual_stream:
            return self._forward_dual_stream(fused, hidden, prev_actions)
        bsz, new_steps, _dim = fused.shape
        seq = fused if (hidden is None or hidden.shape[1] == 0) else torch.cat([hidden, fused], dim=1)
        if seq.shape[1] > self.max_history:
            # 保持连续滑窗尾段，避免把第 0 帧与第 t-254 帧硬拼在 ALiBi 相对距离 1 上
            seq = seq[:, -self.max_history:, :]

        total_len = seq.shape[1]
        prev_seq = torch.cat([seq[:, :1, :], seq[:, :-1, :]], dim=1)
        delta_from_spawn = self.spawn_delta(seq - seq[:, :1, :])
        delta_from_prev = self.motion_delta(seq - prev_seq)
        x = seq + 0.25 * delta_from_spawn + 0.35 * delta_from_prev
        bias = self._build_bias(bsz, total_len, x.device, x.dtype)
        for block in self.blocks:
            x = block(x, bias)
        out = self.out_norm(x)[:, -new_steps:, :]
        return out, seq.detach()


def _freeze_and_verify_backbone(encoder) -> torch.dtype:
    backbone = getattr(encoder, "model", None)
    if isinstance(backbone, nn.Module):
        backbone.requires_grad_(False)
        backbone.eval()
        trainable = [name for name, param in backbone.named_parameters() if param.requires_grad]
        if trainable:
            raise RuntimeError(f"视觉/语言主干未完全冻结，仍有可训练参数：{trainable[:5]}")
    dtype = getattr(encoder, "dtype", torch.float32)
    return dtype if isinstance(dtype, torch.dtype) else torch.float32


class DirectVLN(nn.Module):
    """RGB 帧 + 自然语言指令 -> 4 动作 logits + 独立 STOP logit（dual_stream 下同步内建子目标、进度与无语言三扇区净空头）。"""

    def __init__(self, vocab: Sequence[str], config: DirectVLNConfig | None = None, *,
                 encoder=None, device="cuda", dino_weights: str | None = None,
                 dino_dtype="bfloat16", clip_weights: str | None = None,
                 clip_dtype="bfloat16"):
        super().__init__()
        self.config = config if config is not None else DirectVLNConfig()
        self.vocab = list(vocab) if vocab else [PAD_TOKEN, UNK_TOKEN]
        if len(self.vocab) < 2 or self.vocab[PAD_ID] != PAD_TOKEN or self.vocab[UNK_ID] != UNK_TOKEN:
            raise ValueError(f"词表前两位必须是 {PAD_TOKEN}/{UNK_TOKEN}")
        if len(set(self.vocab)) != len(self.vocab):
            raise ValueError("词表里有重复词")
        self.token_to_id = {word: i for i, word in enumerate(self.vocab)}
        self.device = torch.device(device)
        self._clip_weights = clip_weights or DEFAULT_CLIP_DIR
        self._pending_prev_action: int | None = None

        if encoder is None and self.config.backbone == "dino":
            from proto.dino_encoder import DEFAULT_WEIGHTS, DinoV3Encoder
            encoder = DinoV3Encoder(weights_path=dino_weights or DEFAULT_WEIGHTS,
                                    image_size=self.config.image_size,
                                    device=self.device, dtype=dino_dtype)
        if encoder is None and self.config.backbone == "clip":
            encoder = ClipMultimodalEncoder(weights_path=self._clip_weights,
                                            input_size=self.config.image_size,
                                            clip_image_size=self.config.clip_image_size,
                                            device=self.device, dtype=clip_dtype)
        self.encoder = encoder
        self._visual_dtype = _freeze_and_verify_backbone(encoder)

        cfg = self.config
        self.ctrl_proj = None
        self.vis_stop_pre = None
        self.vis_stop_head = None
        self.subgoal_head = None
        self.progress_head = None
        self.sector_head = None
        if cfg.backbone == "dino":
            self.text_encoder = InstructionEncoder(len(self.vocab), cfg.text_embed_dim, cfg.text_hidden,
                                                   cfg.text_layers, cfg.text_dropout)
            self.fusion = LanguageConditionedAttention(cfg.visual_dim, cfg.model_dim, cfg.attn_heads,
                                                       cfg.attn_dropout)
            self.stop_pre = nn.Identity()
        if cfg.backbone == "clip" and cfg.joint_fusion:
            self.text_encoder = None
            self.fusion = ClipJointPatchLanguageFusion(
                cfg.visual_dim, cfg.model_dim, cfg.attn_heads, cfg.attn_dropout,
                fov_deg=cfg.fov_deg, joint_layers=max(3, cfg.fusion_layers),
                dual_stream=cfg.dual_stream)
            self.stop_pre = nn.Sequential(
                nn.LayerNorm(cfg.temporal_hidden),
                nn.Linear(cfg.temporal_hidden, cfg.temporal_hidden),
                nn.GELU(),
            )
        elif cfg.backbone == "clip":
            self.text_encoder = None
            self.fusion = ClipSpatialLanguageFusion(
                cfg.visual_dim, cfg.model_dim, cfg.attn_heads, cfg.attn_dropout,
                fov_deg=cfg.fov_deg, struct_dim=cfg.struct_dim,
                fusion_layers=cfg.fusion_layers, goal_film=cfg.goal_film)
            self.stop_pre = nn.Sequential(
                nn.LayerNorm(cfg.temporal_hidden),
                nn.Linear(cfg.temporal_hidden, cfg.temporal_hidden),
                nn.GELU(),
            )
        if cfg.backbone == "clip" and (cfg.goal_film or cfg.joint_fusion):
            self.ctrl_proj = nn.Sequential(
                nn.Linear(2 * cfg.model_dim, cfg.temporal_hidden),
                nn.LayerNorm(cfg.temporal_hidden),
                nn.GELU(),
            )
            self.vis_stop_pre = nn.Sequential(
                nn.LayerNorm(cfg.model_dim),
                nn.Linear(cfg.model_dim, cfg.temporal_hidden),
                nn.GELU(),
            )
            self.vis_stop_head = nn.Linear(cfg.temporal_hidden, 1)

        if cfg.dual_stream:
            self.subgoal_head = nn.Sequential(
                nn.LayerNorm(cfg.temporal_hidden),
                nn.Linear(cfg.temporal_hidden, cfg.temporal_hidden // 2),
                nn.GELU(),
                nn.Linear(cfg.temporal_hidden // 2, 8),
            )
            self.progress_head = nn.Sequential(
                nn.LayerNorm(cfg.temporal_hidden),
                nn.Linear(cfg.temporal_hidden, cfg.temporal_hidden // 2),
                nn.GELU(),
                nn.Linear(cfg.temporal_hidden // 2, 1),
            )
            # 严格语言隔离的三扇区障碍距离头：仅消费 [geom_t, geom_t - geom_{t-1}] (128 维)
            self.sector_head = nn.Sequential(
                nn.LayerNorm(2 * GEOM_SUBSPACE_DIM),
                nn.Linear(2 * GEOM_SUBSPACE_DIM, 64),
                nn.GELU(),
                nn.Linear(64, 3),
            )

        if cfg.temporal_arch == "gru":
            self.temporal = nn.GRU(cfg.model_dim, cfg.temporal_hidden, batch_first=True)
        if cfg.temporal_arch == "causal_transformer":
            self.temporal = CausalALiBiTemporal(cfg.model_dim, cfg.attn_heads, cfg.temporal_layers,
                                                cfg.dropout, max_history=cfg.max_history,
                                                dual_stream=cfg.dual_stream)

        self.head_dropout = nn.Dropout(cfg.dropout)
        self.action_head = nn.Linear(cfg.temporal_hidden, cfg.num_actions)
        self.stop_head = nn.Linear(cfg.temporal_hidden, 1)
        self.to(self.device)

    def set_prev_action(self, action_code: int | None) -> None:
        """供闭环适配器在单步推理前注入上一步自身执行的动作（零外部特权）。"""
        self._pending_prev_action = None if action_code is None else int(action_code)

    def predict_subgoal_logits(self, temporal: torch.Tensor) -> torch.Tensor | None:
        if self.subgoal_head is None:
            return None
        return self.subgoal_head(temporal.float())

    def predict_progress_logit(self, temporal: torch.Tensor) -> torch.Tensor | None:
        if self.progress_head is None:
            return None
        return self.progress_head(temporal.float()).squeeze(-1)

    def predict_sector_dists(self, fused: torch.Tensor | None = None) -> torch.Tensor | None:
        """输出左/中/右三扇区预测净空距离（米，[0, 4.0]），严格不受语言分支影响。"""
        if self.sector_head is None:
            return None
        geom_pair = getattr(self.temporal, "last_geom_pair", None)
        if geom_pair is None and fused is not None:
            g = fused.float()[..., -GEOM_SUBSPACE_DIM:]
            geom_pair = torch.cat([g, torch.zeros_like(g)], dim=-1)
        if geom_pair is None:
            return None
        return SECTOR_MAX_DIST_M * torch.sigmoid(self.sector_head(geom_pair.float()))

    def encode_instruction_ids(self, text: str) -> list[int]:
        """供闭环 Adapter 统一调用的指令分词接口。"""
        if self.config.backbone == "clip":
            return tokenize_clip_instruction(text, self.config.max_instruction_len, self._clip_weights)
        return encode_instruction(text, self.vocab, self.config.max_instruction_len)

    def token_mask_list(self, token_ids: Sequence[int]) -> list[bool]:
        if self.config.backbone == "clip":
            t = torch.as_tensor(token_ids, dtype=torch.long)
            return [bool(v) for v in clip_valid_mask(t).tolist()]
        return [int(v) != PAD_ID for v in token_ids]

    def _autocast(self):
        if self._visual_dtype in (torch.bfloat16, torch.float16) and self.device.type == "cuda":
            return torch.autocast(device_type="cuda", dtype=self._visual_dtype)
        return contextlib.nullcontext()

    def _normalize_frames(self, frames) -> torch.Tensor:
        x = frames if isinstance(frames, torch.Tensor) else torch.as_tensor(frames)
        if x.ndim == 3:
            x = x.unsqueeze(0).unsqueeze(0)
        if x.ndim == 4:
            x = x.unsqueeze(1)
        if x.ndim != 5:
            raise ValueError(f"frames 需要 5 维 [B,T,C,H,W] 或 [B,T,H,W,3]，收到 {tuple(x.shape)}")
        if x.shape[2] != 3 and x.shape[-1] == 3:
            x = x.permute(0, 1, 4, 2, 3)
        if x.shape[2] != 3:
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
        t = t.long()
        upper = CLIP_VOCAB_SIZE if self.config.backbone == "clip" else len(self.vocab)
        if int(t.min()) < 0 or int(t.max()) >= upper:
            raise ValueError(f"instruction_tokens 超出词表范围 [0, {upper})")
        return t.to(self.device)

    def _normalize_hidden(self, hidden, batch: int, device: torch.device) -> torch.Tensor:
        if self.config.temporal_arch == "causal_transformer":
            if hidden is None:
                return torch.zeros((batch, 0, self.config.temporal_hidden), dtype=torch.float32, device=device)
            h = hidden if isinstance(hidden, torch.Tensor) else torch.as_tensor(hidden)
            if h.ndim != 3 or h.shape[0] != batch or h.shape[2] != self.config.temporal_hidden:
                raise ValueError(f"因果 Transformer hidden 形状应为 ({batch}, T_hist, {self.config.temporal_hidden})，"
                                 f"收到 {tuple(h.shape)}")
            return h.float().to(device)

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
        if batch_size < 1:
            raise ValueError(f"batch_size 必须 >= 1，收到 {batch_size}")
        self._pending_prev_action = None
        target_dev = device if device is not None else self.device
        if self.config.temporal_arch == "causal_transformer":
            return torch.zeros(batch_size, 0, self.config.temporal_hidden, dtype=torch.float32, device=target_dev)
        return torch.zeros(1, batch_size, self.config.temporal_hidden, dtype=torch.float32, device=target_dev)

    def _fuse_modalities(self, visual_tokens: torch.Tensor, token_ids: torch.Tensor | None,
                         text_pack: dict[str, torch.Tensor] | None, batch: int, steps: int) -> torch.Tensor:
        if self.config.backbone == "clip":
            resolved_text = text_pack if text_pack is not None else self.encoder.encode_text_ids(token_ids)
            return self.fusion(visual_tokens, resolved_text, steps).float()

        token_mask = token_ids.ne(PAD_ID)
        lang_tokens, sentence = self.text_encoder(token_ids, token_mask)
        if steps > 1:
            lang_tokens = lang_tokens.unsqueeze(1).expand(batch, steps, -1, -1).reshape(
                batch * steps, lang_tokens.shape[1], lang_tokens.shape[2])
            sentence = sentence.unsqueeze(1).expand(batch, steps, -1).reshape(batch * steps, -1)
        fused = self.fusion(visual_tokens, lang_tokens, sentence)
        return fused.view(batch, steps, -1).float()

    def visual_stop_logit(self, fused: torch.Tensor) -> torch.Tensor:
        dropped_vis = self.head_dropout(fused)
        if self.vis_stop_head is None:
            return self.stop_head(self.stop_pre(dropped_vis)).squeeze(-1)
        return self.vis_stop_head(self.vis_stop_pre(dropped_vis)).squeeze(-1)

    def _ctrl_fused_input(self, fused: torch.Tensor) -> torch.Tensor:
        if not (self.config.dual_stream and self.training and self.config.ctrl_shortcut_dropout > 0.0):
            return fused
        keep_prob = 1.0 - float(self.config.ctrl_shortcut_dropout)
        keep = (torch.rand((fused.shape[0], 1, 1), device=fused.device) < keep_prob).to(fused.dtype)
        return fused * (keep / max(keep_prob, 1e-4))

    def _run_temporal_and_heads(self, fused: torch.Tensor, hidden, grid,
                                prev_actions: torch.Tensor | None = None) -> dict:
        batch = fused.shape[0]
        hidden_in = self._normalize_hidden(hidden, batch, fused.device)
        if isinstance(self.temporal, CausalALiBiTemporal):
            temporal, hidden_out = self.temporal(fused, hidden_in, prev_actions=prev_actions)
        else:
            temporal, hidden_out = self.temporal(fused, hidden_in)
        dropped_temp = self.head_dropout(temporal)
        temp_stop = self.stop_head(self.stop_pre(dropped_temp)).squeeze(-1)
        if self.ctrl_proj is None:
            action_logits = self.action_head(dropped_temp)
            stop_logit = temp_stop
        else:
            fused_ctrl = self._ctrl_fused_input(fused)
            ctrl_feat = self.head_dropout(self.ctrl_proj(torch.cat([fused_ctrl, temporal], dim=-1)))
            action_logits = self.action_head(ctrl_feat)
            vis_w = 0.35 if self.config.dual_stream else 0.70
            stop_logit = vis_w * self.visual_stop_logit(fused) + (1.0 - vis_w) * temp_stop
        return {
            "action_logits": action_logits,
            "stop_logit": stop_logit,
            "hidden": hidden_out,
            "fused": fused,
            "temporal": temporal,
            "grid": grid,
        }

    def forward_cached(self, visual_seq: torch.Tensor, token_ids: torch.Tensor | None = None,
                       text_pack: dict[str, torch.Tensor] | None = None, hidden=None,
                       prev_actions: torch.Tensor | None = None) -> dict:
        """训练加速入口：直接接收冻结主干预提特征 [B, T, P, V]，与 forward 共享全部可训练层。"""
        batch, steps, patches, vdim = visual_seq.shape
        flat_vis = visual_seq.reshape(batch * steps, patches, vdim).to(self.device)
        norm_ids = self._normalize_tokens(token_ids, batch) if token_ids is not None else None
        dev_text = None
        if text_pack is not None:
            dev_text = {k: v.to(self.device) for k, v in text_pack.items()}
        with self._autocast():
            fused = self._fuse_modalities(flat_vis, norm_ids, dev_text, batch, steps)
        return self._run_temporal_and_heads(fused, hidden, getattr(self.encoder, "grid", None), prev_actions=prev_actions)

    def forward(self, frames, instruction_tokens, hidden=None) -> dict:
        frames = self._normalize_frames(frames)
        batch, steps = frames.shape[0], frames.shape[1]
        token_ids = self._normalize_tokens(instruction_tokens, batch)
        prev_act = None
        if self._pending_prev_action is not None and steps == 1:
            prev_act = torch.full((batch, 1), self._pending_prev_action, dtype=torch.long, device=self.device)
            self._pending_prev_action = None
        with self._autocast():
            flat = frames.reshape(batch * steps, *frames.shape[2:])
            visual_tokens, grid = self.encoder.encode(flat)
            fused = self._fuse_modalities(visual_tokens, token_ids, None, batch, steps)
        return self._run_temporal_and_heads(fused, hidden, grid, prev_actions=prev_act)

    @torch.no_grad()
    def act(self, frames, instruction_tokens, hidden=None) -> dict:
        out = self.forward(frames, instruction_tokens, hidden)
        action_logits = out["action_logits"][:, -1].float()
        stop_logit = out["stop_logit"][:, -1].float()
        action_prob = torch.softmax(action_logits, dim=-1)
        stop_prob = torch.sigmoid(stop_logit)
        action = action_prob.argmax(dim=-1)
        result = {
            "action": action,
            "action_name": [ACTION_NAMES[i] for i in action.tolist()],
            "action_prob": action_prob,
            "action_logits": action_logits,
            "stop_prob": stop_prob,
            "stop": stop_prob >= float(self.config.stop_threshold),
            "stop_logit": stop_logit,
            "hidden": out["hidden"],
        }
        aff = getattr(self.fusion, "last_affinity_map", None)
        if aff is not None:
            result["affinity_map"] = aff[-1].float()
        if self.config.dual_stream:
            sub_logits = self.predict_subgoal_logits(out["temporal"][:, -1])
            prog_logit = self.predict_progress_logit(out["temporal"][:, -1])
            sec_dists = self.predict_sector_dists(out["fused"][:, -1])
            result["subgoal_logits"] = sub_logits
            result["subgoal_probs"] = torch.softmax(sub_logits, dim=-1)
            result["subgoal_bin"] = sub_logits.argmax(dim=-1)
            result["progress_prob"] = torch.sigmoid(prog_logit)
            result["sector_dists"] = sec_dists[:, -1] if (sec_dists is not None and sec_dists.ndim == 3) else sec_dists
        return result

    def trainable_parameters(self):
        return (param for param in self.parameters() if param.requires_grad)

    def num_trainable_parameters(self) -> int:
        return sum(param.numel() for param in self.parameters() if param.requires_grad)

    def num_frozen_parameters(self) -> int:
        backbone = getattr(self.encoder, "model", None)
        if isinstance(backbone, nn.Module):
            return sum(param.numel() for param in backbone.parameters())
        return int(getattr(self.encoder, "num_parameters", 0))

    def checkpoint_state_dict(self) -> dict:
        state = self.state_dict()
        leaked = [key for key in state if key.startswith("encoder.")]
        if leaked:
            raise RuntimeError(f"state_dict 里混进了 encoder 参数：{leaked[:3]}")
        return {key: value.detach().cpu().clone() for key, value in state.items()}

    def describe(self) -> dict:
        return {
            "config": self.config.to_dict(),
            "backbone": self.config.backbone,
            "temporal_arch": self.config.temporal_arch,
            "dual_stream": self.config.dual_stream,
            "vocab_size": CLIP_VOCAB_SIZE if self.config.backbone == "clip" else len(self.vocab),
            "num_trainable_parameters": self.num_trainable_parameters(),
            "num_frozen_dino_parameters": self.num_frozen_parameters(),
            "num_frozen_backbone_parameters": self.num_frozen_parameters(),
            "frozen_dino_params_in_optimizer": 0,
            "action_names": list(ACTION_NAMES),
            "stop_head": f"独立 sigmoid logit（阈值 {self.config.stop_threshold:.3f}，不在 4 类 softmax 内）",
        }

    def __repr__(self) -> str:
        return (f"DirectVLN(backbone={self.config.backbone}, temporal={self.config.temporal_arch}, "
                f"dual_stream={self.config.dual_stream}, dim={self.config.model_dim}, "
                f"trainable={self.num_trainable_parameters():,}, frozen={self.num_frozen_parameters():,})")


def load_policy_from_checkpoint(path: str, device="cuda", *, encoder=None, map_location="cpu"):
    """从 checkpoint 恢复 DirectVLN（自动识别 DINO 基线、CLIP 因果 Transformer 与双流 DirectVLN-v2）。"""
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    config = DirectVLNConfig.from_dict(ckpt["config"])
    dino = ckpt.get("dino", {})
    clip_meta = ckpt.get("clip", {})
    model = DirectVLN(
        ckpt.get("vocab") or [PAD_TOKEN, UNK_TOKEN],
        config,
        encoder=encoder,
        device=device,
        dino_weights=dino.get("weights_path"),
        dino_dtype=dino.get("dtype", "bfloat16"),
        clip_weights=clip_meta.get("weights_path"),
        clip_dtype=clip_meta.get("dtype", "bfloat16"),
    )
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()
    return model, ckpt
