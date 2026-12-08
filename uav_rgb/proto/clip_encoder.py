#!/usr/bin/env python3
"""冻结的本地 CLIP ViT-B/32 空间视觉与全序列词元编码器。

为端到端 DirectVLN 提供两项能力：
1. 视觉：原生 640x640 RGB 缩放至 224x224（7x7=49 patch）或扩展分辨率 448x448（14x14=196 patch，
   通过 interpolate_pos_encoding=True 插值位置编码），同时提取最后一层上下文特征 [768] 与
   MaskCLIP 值旁路对齐特征 [512]，拼接为 [B, G*G, 1280]，兼顾几何上下文与零样本语义对齐。
2. 语言：保留完整 BPE 词元序列 [B, L, 512]、跨模态投影词元 [B, L, 512] 与全局句向量 [B, 512]，
   彻底消除 75 集自建词表在未见场景 26.8% 的 <unk> 盲区。

主干参数完全冻结，不进入 student 的 state_dict 与优化器。
"""
from __future__ import annotations

import hashlib
import os
from functools import lru_cache

import torch
import torch.nn.functional as F

DEFAULT_CLIP_DIR = os.environ.get(
    "UAVRGB_CLIP_DIR",
    "/root/rivermind-data/uav_rgb/baselines/clip-vit-base-patch32/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
)
CLIP_PATCH_SIZE = 32
CLIP_RAW_DIM = 768
CLIP_ALIGNED_DIM = 512
CLIP_VISUAL_DIM = CLIP_RAW_DIM + CLIP_ALIGNED_DIM
CLIP_VOCAB_SIZE = 49408
BOS_TOKEN_ID = 49406
EOS_TOKEN_ID = 49407
DEFAULT_CLIP_MAX_LEN = 64
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
_DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
_STOPWORDS = frozenset({
    "a", "an", "the", "please", "take", "bring", "move", "carry", "fetch", "grab", "pick", "up",
    "and", "then", "go", "head", "fly", "proceed", "place", "put", "set", "deliver", "store",
    "hang", "leave", "return", "drop", "keep", "make", "use", "check", "checking", "after",
    "it", "them", "one", "some", "this", "that", "there", "here", "from", "to", "toward", "towards",
    "into", "onto", "for", "of", "in", "on", "at", "by", "with", "near", "nearby", "next", "under",
    "beneath", "below", "above", "over", "beside", "behind", "front", "between", "around", "area",
    "display", "displayed", "items", "item", "added", "comfort", "freshness", "needs", "airing",
    "is", "are", "be", "can", "so", "as", ".", ",", ";", ":", "!", "?", "-", "'s",
})
_CLAUSE_PIVOTS = frozenset({
    "place", "put", "set", "deliver", "store", "hang", "leave", "wipe", "return", "drop", "then", ";",
})
_DIR_PIVOTS = frozenset({"to", "toward", "towards", "onto", "into"})
_FROM_PIVOTS = frozenset({"from"})


@lru_cache(maxsize=2)
def load_clip_tokenizer(clip_dir: str = DEFAULT_CLIP_DIR):
    from transformers import CLIPTokenizer, logging
    logging.set_verbosity_error()
    return CLIPTokenizer.from_pretrained(clip_dir)


def _piece_roles(piece: str) -> tuple[bool, bool, bool, bool]:
    clean = piece.replace("</w>", "").lower()
    is_stop = (clean in _STOPWORDS) or not any(ch.isalnum() for ch in clean)
    is_clause = (clean in _CLAUSE_PIVOTS) or (piece in (";", ";</w>"))
    return is_stop, is_clause, (clean in _DIR_PIVOTS), (clean in _FROM_PIVOTS)


@lru_cache(maxsize=2)
def _bpe_role_tables(clip_dir: str = DEFAULT_CLIP_DIR) -> tuple[frozenset[int], frozenset[int], frozenset[int], frozenset[int]]:
    vocab = load_clip_tokenizer(clip_dir).get_vocab()
    stops, clauses, dirs, froms = set(), set(), set(), set()
    for piece, idx in vocab.items():
        s_flag, c_flag, d_flag, f_flag = _piece_roles(piece)
        if s_flag:
            stops.add(int(idx))
        if c_flag:
            clauses.add(int(idx))
        if d_flag:
            dirs.add(int(idx))
        if f_flag:
            froms.add(int(idx))
    return frozenset(stops), frozenset(clauses), frozenset(dirs), frozenset(froms)


def _first_valid_pivot(ids_row: list[int], is_content: torch.Tensor, eos_pos: int,
                       pivot_ids: frozenset[int]) -> int:
    for pos in range(1, eos_pos):
        if ids_row[pos] in pivot_ids and bool(is_content[:pos].any()) and bool(is_content[pos + 1:].any()):
            return pos
    return -1


def _first_dir_after_from(ids_row: list[int], is_content: torch.Tensor, eos_pos: int,
                          dir_ids: frozenset[int], from_ids: frozenset[int]) -> int:
    from_hits = [idx for idx in range(1, eos_pos) if ids_row[idx] in from_ids]
    if not from_hits:
        return -1
    f0 = from_hits[0]
    for pos in range(f0 + 1, eos_pos):
        if ids_row[pos] in dir_ids and bool(is_content[f0 + 1:pos].any()) and bool(is_content[pos + 1:].any()):
            return pos
    return -1


def _pad_subclause_ids(sub_tokens: list[int], seq_len: int) -> tuple[list[int], float]:
    if not sub_tokens:
        return [BOS_TOKEN_ID] + [EOS_TOKEN_ID] * (seq_len - 1), 0.0
    trimmed = sub_tokens[:max(1, seq_len - 2)]
    padded = [BOS_TOKEN_ID, *trimmed] + [EOS_TOKEN_ID] * (seq_len - 1 - len(trimmed))
    return padded, 1.0


def _split_one_token_row(ids_row: list[int], valid_row: torch.Tensor,
                         tables: tuple[frozenset[int], frozenset[int], frozenset[int], frozenset[int]]):
    stop_ids, clause_ids, dir_ids, from_ids = tables
    seq_len = len(ids_row)
    eos_pos = max(1, int(valid_row.sum().item()) - 1)
    if eos_pos <= 1:
        empty_ids, _ = _pad_subclause_ids([], seq_len)
        return torch.zeros(seq_len, dtype=torch.bool), empty_ids, empty_ids, 0.0, 0.0

    pos = torch.arange(seq_len)
    inner = (pos > 0) & (pos < eos_pos)
    is_content = torch.tensor([tok not in stop_ids for tok in ids_row], dtype=torch.bool) & inner
    piv = _first_valid_pivot(ids_row, is_content, eos_pos, clause_ids)
    if piv < 0:
        piv = _first_dir_after_from(ids_row, is_content, eos_pos, dir_ids, from_ids)
    if piv > 0:
        goal_mask = is_content & (pos > piv)
        goal_ids, has_g = _pad_subclause_ids(ids_row[piv + 1:eos_pos], seq_len)
        start_ids, has_s = _pad_subclause_ids(ids_row[1:piv], seq_len)
        return goal_mask, goal_ids, start_ids, has_g, has_s

    fallback_mask = is_content if bool(is_content.any()) else inner
    goal_ids, has_g = _pad_subclause_ids(ids_row[1:eos_pos], seq_len)
    empty_ids, _ = _pad_subclause_ids([], seq_len)
    return fallback_mask, goal_ids, empty_ids, has_g, 0.0


def split_clip_clauses(token_ids: torch.Tensor, clip_dir: str = DEFAULT_CLIP_DIR) -> dict[str, torch.Tensor]:
    """纯零特权 BPE 句法切分：从指令 token_ids 分离起点子句与终点子句及终点实词掩码。"""
    tables = _bpe_role_tables(clip_dir)
    cpu_ids = token_ids.detach().cpu()
    valid = clip_valid_mask(cpu_ids)
    g_masks, g_ids_list, s_ids_list, has_g_list, has_s_list = [], [], [], [], []
    for row_idx, ids_row in enumerate(cpu_ids.tolist()):
        gm, gi, si, hg, hs = _split_one_token_row(ids_row, valid[row_idx], tables)
        g_masks.append(gm)
        g_ids_list.append(gi)
        s_ids_list.append(si)
        has_g_list.append(hg)
        has_s_list.append(hs)
    dev = token_ids.device
    return {
        "goal_token_mask": torch.stack(g_masks).to(dev),
        "goal_ids": torch.tensor(g_ids_list, dtype=torch.long, device=dev),
        "start_ids": torch.tensor(s_ids_list, dtype=torch.long, device=dev),
        "has_goal": torch.tensor(has_g_list, dtype=torch.float32, device=dev),
        "has_start": torch.tensor(has_s_list, dtype=torch.float32, device=dev),
    }


def tokenize_clip_instruction(text: str, max_len: int = DEFAULT_CLIP_MAX_LEN,
                              clip_dir: str = DEFAULT_CLIP_DIR) -> list[int]:
    """自然语言指令 -> 定长 CLIP BPE token id 列表（首个 EOS 之后均为填充）。"""
    if not isinstance(text, str):
        raise TypeError(f"instruction 必须是 str，收到 {type(text).__name__}")
    if max_len < 4:
        raise ValueError(f"CLIP max_len 至少为 4，收到 {max_len}")
    tokenizer = load_clip_tokenizer(clip_dir)
    encoded = tokenizer(
        text.strip(),
        padding="max_length",
        max_length=max_len,
        truncation=True,
    )
    return [int(idx) for idx in encoded["input_ids"]]


def clip_valid_mask(token_ids: torch.Tensor) -> torch.Tensor:
    """从 CLIP token_ids 恢复精确 attention_mask：首个 EOS 含在内为有效，后续 EOS 为填充。"""
    eos_hits = token_ids.eq(EOS_TOKEN_ID).cumsum(dim=-1)
    return eos_hits.le(1)


def clip_dir_sha256(clip_dir: str = DEFAULT_CLIP_DIR, chunk_bytes: int = 1 << 20) -> str:
    """对本地 CLIP 目录下的 config 与权重计算稳定指纹。"""
    target = os.path.join(clip_dir, "pytorch_model.bin")
    if not os.path.isfile(target):
        target = os.path.join(clip_dir, "model.safetensors")
    if not os.path.isfile(target):
        return "missing"
    digest = hashlib.sha256()
    with open(target, "rb") as handle:
        for block in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(block)
    return digest.hexdigest()


class ClipMultimodalEncoder:
    """冻结的 CLIP 视觉-语言双塔编码器（含 MaskCLIP 密集空间对齐特征）。"""

    def __init__(self, weights_path: str = DEFAULT_CLIP_DIR, *, input_size: int = 640,
                 clip_image_size: int = 448, device: str | torch.device = "cuda",
                 dtype: str | torch.dtype = "bfloat16"):
        if clip_image_size % CLIP_PATCH_SIZE != 0 or clip_image_size < 224:
            raise ValueError(f"clip_image_size={clip_image_size} 必须是 >=224 且为 32 的倍数")
        if input_size <= 0:
            raise ValueError(f"input_size 必须为正整数，收到 {input_size}")
        resolved_dtype = _DTYPES.get(dtype) if isinstance(dtype, str) else dtype
        if resolved_dtype not in _DTYPES.values():
            raise ValueError(f"不支持的 dtype：{dtype}")
        if not os.path.isdir(weights_path):
            raise FileNotFoundError(f"找不到本地 CLIP 目录：{weights_path}")

        from transformers import CLIPModel, logging
        from proto.dino_encoder import PatchGrid
        logging.set_verbosity_error()
        self.weights_path = os.fspath(weights_path)
        self.input_size = int(input_size)
        self.clip_image_size = int(clip_image_size)
        self.dtype = resolved_dtype
        self.device = torch.device(device)
        grid_side = self.clip_image_size // CLIP_PATCH_SIZE
        stride = max(1, self.input_size // grid_side)
        self.grid = PatchGrid(grid_side, grid_side, stride, self.input_size, self.input_size)

        self.model = CLIPModel.from_pretrained(self.weights_path, torch_dtype=self.dtype)
        self.model.to(self.device)
        self.model.eval()
        self.model.requires_grad_(False)
        self.tokenizer = load_clip_tokenizer(self.weights_path)
        self._mean = torch.tensor(CLIP_MEAN, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self._std = torch.tensor(CLIP_STD, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)

    def _to_bchw(self, images) -> torch.Tensor:
        x = torch.as_tensor(images)
        if x.ndim == 3:
            x = x.unsqueeze(0)
        if x.ndim != 4:
            raise ValueError(f"输入应为 [B,3,H,W] 或 [B,H,W,3]，收到 {tuple(x.shape)}")
        if x.shape[-1] == 3 and x.shape[1] != 3:
            x = x.permute(0, 3, 1, 2)
        if x.shape[1] != 3:
            raise ValueError(f"只接受 3 通道 RGB，收到 {tuple(x.shape)}")
        if x.shape[-2:] != (self.input_size, self.input_size):
            raise ValueError(f"输入必须是 {self.input_size}x{self.input_size}，收到 {tuple(x.shape[-2:])}")
        if x.dtype == torch.uint8:
            return x.to(device=self.device, dtype=torch.float32) / 255.0
        x = x.to(device=self.device, dtype=torch.float32)
        low, high = float(x.min()), float(x.max())
        if low < -1e-4 or high > 1.0 + 1e-4:
            raise ValueError(f"浮点输入应在 [0,1]，实测 [{low:.3f}, {high:.3f}]")
        return x

    def _maskclip_patches(self, penultimate: torch.Tensor) -> torch.Tensor:
        """绕过末层全局自注意力混叠，直接将各局部 patch 投影进 512 维图文公共余弦空间。"""
        vision = self.model.vision_model
        last_block = vision.encoder.layers[-1]
        normed = last_block.layer_norm1(penultimate)
        attn = last_block.self_attn
        bypassed = attn.out_proj(attn.v_proj(normed)) + penultimate
        bypassed = bypassed + last_block.mlp(last_block.layer_norm2(bypassed))
        patch_hidden = vision.post_layernorm(bypassed[:, 1:])
        projected = self.model.visual_projection(patch_hidden)
        return F.normalize(projected.float(), dim=-1).to(penultimate.dtype)

    @torch.no_grad()
    def encode(self, images):
        """RGB 图像 -> ([B, G*G, 1280] 空间特征, PatchGrid)。"""
        x = self._to_bchw(images)
        if x.shape[-1] != self.clip_image_size:
            x = F.interpolate(
                x,
                size=(self.clip_image_size, self.clip_image_size),
                mode="bilinear",
                antialias=True,
                align_corners=False,
            )
        pixels = ((x - self._mean) / self._std).to(self.dtype)
        interpolate_pos = self.clip_image_size != 224
        out = self.model.vision_model(
            pixel_values=pixels,
            interpolate_pos_encoding=interpolate_pos,
            output_hidden_states=True,
        )
        raw_patches = out.last_hidden_state[:, 1:]
        aligned_patches = self._maskclip_patches(out.hidden_states[-2])
        combined = torch.cat([raw_patches, aligned_patches], dim=-1)
        return combined, self.grid

    def _encode_eos_only(self, sub_ids: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        sub_mask = clip_valid_mask(sub_ids)
        sub_out = self.model.text_model(input_ids=sub_ids, attention_mask=sub_mask.long())
        proj = F.normalize(self.model.text_projection(sub_out.pooler_output).float(), dim=-1)
        return proj * active.unsqueeze(-1)

    @torch.no_grad()
    def encode_text_ids(self, token_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        """CLIP token_ids [B, L] -> 词元序列特征、对齐词元特征、整句/起止子句 EOS 向量与终点词掩码。"""
        ids = token_ids.to(device=self.device, dtype=torch.long)
        mask = clip_valid_mask(ids)
        out = self.model.text_model(input_ids=ids, attention_mask=mask.long())
        word_raw = out.last_hidden_state
        word_aligned = F.normalize(self.model.text_projection(word_raw).float(), dim=-1)
        eos_aligned = F.normalize(self.model.text_projection(out.pooler_output).float(), dim=-1)
        clauses = split_clip_clauses(ids, self.weights_path)
        goal_eos = self._encode_eos_only(clauses["goal_ids"], clauses["has_goal"])
        start_eos = self._encode_eos_only(clauses["start_ids"], clauses["has_start"])
        float_mask = mask.to(word_raw.dtype).unsqueeze(-1)
        return {
            "word_raw": (word_raw * float_mask).float(),
            "word_aligned": (word_aligned * mask.float().unsqueeze(-1)),
            "eos_aligned": eos_aligned,
            "token_mask": mask,
            "goal_eos_aligned": goal_eos,
            "start_eos_aligned": start_eos,
            "goal_token_mask": clauses["goal_token_mask"],
        }

    def __repr__(self) -> str:
        grid = f"{self.grid.grid_h}x{self.grid.grid_w}"
        return (f"ClipMultimodalEncoder(in={self.input_size}, clip={self.clip_image_size}, "
                f"grid={grid}, device={self.device}, dtype={self.dtype})")
