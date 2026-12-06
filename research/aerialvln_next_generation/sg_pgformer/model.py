"""SG-PGFormer 核心模型：相机射线几何编码 + 单调阶段门控跨模态定位 + ALiBi 因果时序解码 + 解耦动作/终止头。"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .geometry import build_PatchRayGrid, gravity_aligned_ray_features

START_ACTION_TOKEN = 8  # 0..7 为官方上一步动作，8 为轨迹起始步 t=0 的占位符


@dataclass
class SGPGConfig:
    arch: str = "sg_pgformer"
    d_model: int = 384
    d_slot: int = 96
    n_layers: int = 4
    n_heads: int = 8
    dropout: float = 0.1
    grid_h: int = 7
    grid_w: int = 7
    fov_deg: float = 90.0
    max_text_tokens: int = 225
    max_frames: int = 520
    prev_action_dropout: float = 0.20
    use_spatial_patches: bool = True
    use_ray_pe: bool = True
    use_stage_gate: bool = True
    use_alibi: bool = True
    coupled_stop: bool = False
    short_text_77: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PolicyOutput:
    motion_logits: torch.Tensor       # [B, T, 7]（coupled_stop=True 时为 [B, T, 8]）
    stop_logit: torch.Tensor          # [B, T]
    progress_pred: torch.Tensor       # [B, T] in [0, 1]
    bearing_pred: torch.Tensor        # [B, T, 2] 单位向量 (sin, cos)
    dist_pred: torch.Tensor           # [B, T] log1p(d_xy)
    attn_map: torch.Tensor            # [B, T, H_g, W_g] 空间跨模态注意力热力图
    stage_weights: torch.Tensor       # [B, T, L] 指令词级阶段激活权重
    stage_center: torch.Tensor        # [B, T] 单调阶段中心 mu_t in [0, 1]


def _alibi_slopes(n_heads: int, device: torch.device) -> torch.Tensor:
    ratio = 2.0 ** (-8.0 / n_heads)
    powers = torch.arange(1, n_heads + 1, device=device, dtype=torch.float32)
    return ratio ** powers


def build_causal_alibi_bias(t_len: int, n_heads: int, device: torch.device, use_alibi: bool = True) -> torch.Tensor:
    """构造 [n_heads, T, T] 浮点注意力偏置：未来步严格置 -inf，历史步按相对距离线性衰减。"""
    idx = torch.arange(t_len, device=device)
    rel = idx[:, None] - idx[None, :]  # >= 0 为过去与当前，< 0 为未来
    future = rel < 0
    bias = torch.zeros((n_heads, t_len, t_len), device=device, dtype=torch.float32)
    if use_alibi:
        slopes = _alibi_slopes(n_heads, device)[:, None, None]
        bias = -slopes * rel.clamp_min(0).float().unsqueeze(0)
    return bias.masked_fill(future.unsqueeze(0), float("-inf"))


class CausalCrossBlock(nn.Module):
    """单层因果时序自注意力 + 全长指令交叉注意力 + 前馈网络。"""

    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        self.n_heads = n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        causal_bias: torch.Tensor,
        txt_h: torch.Tensor,
        txt_pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        b = x.shape[0]
        attn_mask = causal_bias.repeat(b, 1, 1)
        q1 = self.norm1(x)
        s_out, _ = self.self_attn(q1, q1, q1, attn_mask=attn_mask, need_weights=False)
        x = x + self.drop(s_out)
        q2 = self.norm2(x)
        c_out, _ = self.cross_attn(q2, txt_h, txt_h, key_padding_mask=txt_pad_mask, need_weights=False)
        x = x + self.drop(c_out)
        return x + self.ffn(self.norm3(x))


class SGPGFormer(nn.Module):
    """阶段门控空间补丁几何 Transformer。"""

    def __init__(self, cfg: SGPGConfig):
        super().__init__()
        self.cfg = cfg
        d, ds = cfg.d_model, cfg.d_slot
        self.register_buffer("base_rays", build_PatchRayGrid(cfg.grid_h, cfg.grid_w, cfg.fov_deg), persistent=False)

        self.txt_proj = nn.Linear(512, d)
        self.txt_rel_mlp = nn.Sequential(nn.Linear(2, d), nn.GELU(), nn.Linear(d, d))
        self.txt_norm = nn.LayerNorm(d)

        self.patch_proj = nn.Linear(512, ds)
        self.ray_proj = nn.Sequential(nn.Linear(6, ds), nn.GELU(), nn.Linear(ds, ds))
        self.row_emb = nn.Parameter(torch.zeros(cfg.grid_h, ds))
        self.col_emb = nn.Parameter(torch.zeros(cfg.grid_w, ds))
        nn.init.normal_(self.row_emb, std=0.02)
        nn.init.normal_(self.col_emb, std=0.02)
        self.patch_norm = nn.LayerNorm(ds)

        self.prev_act_emb = nn.Embedding(9, d)
        self.frame_summary_proj = nn.Linear(ds, d)
        self.stage_step_head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 2))
        self.txt_score_proj = nn.Linear(d, 1)
        self.query_to_slot = nn.Linear(d, ds)
        self.patch_k = nn.Linear(ds, ds, bias=False)
        self.patch_v = nn.Linear(ds, ds)

        # 7 个水平方位列槽 + 2 个俯仰高度行槽（上/下视场）+ 1 个指令聚焦目标槽 = 10 个有序几何槽
        n_slots = cfg.grid_w + 2 + 1
        self.slot_fusion = nn.Sequential(nn.Linear(n_slots * ds, d), nn.GELU(), nn.LayerNorm(d))
        self.abs_pos_emb = nn.Embedding(cfg.max_frames, d) if not cfg.use_alibi else None
        self.in_drop = nn.Dropout(cfg.dropout)

        self.blocks = nn.ModuleList([CausalCrossBlock(d, cfg.n_heads, cfg.dropout) for _ in range(cfg.n_layers)])
        self.out_norm = nn.LayerNorm(d)

        out_dim = 8 if cfg.coupled_stop else 7
        self.motion_head = nn.Linear(d, out_dim)
        self.stop_head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.progress_head = nn.Linear(d, 1)
        self.bearing_head = nn.Linear(d, 2)
        self.dist_head = nn.Linear(d, 1)

    def _effective_text_mask(self, txt_mask: torch.Tensor) -> torch.Tensor:
        mask = txt_mask.bool().clone()
        if self.cfg.short_text_77 and mask.shape[1] > 75:
            mask[:, 75:] = False
        empty = ~mask.any(dim=1)
        if empty.any():
            mask[empty, 0] = True
        return mask

    def _encode_text(self, txt_tokens: torch.Tensor, txt_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, l_len, _ = txt_tokens.shape
        lengths = txt_mask.sum(dim=1, keepdim=True).clamp_min(1).float()
        pos_idx = torch.arange(l_len, device=txt_tokens.device, dtype=torch.float32).unsqueeze(0).expand(b, -1)
        rel_pos = (pos_idx / (lengths - 1.0).clamp_min(1.0)).clamp(0.0, 1.0)
        rel_feat = torch.stack([rel_pos, torch.sin(math.pi * rel_pos)], dim=-1)
        txt_h = self.txt_norm(self.txt_proj(txt_tokens) + self.txt_rel_mlp(rel_feat))
        return txt_h, rel_pos

    def _encode_patches(self, patches: torch.Tensor, imu_rp: torch.Tensor) -> torch.Tensor:
        src = patches
        if not self.cfg.use_spatial_patches:
            src = patches.mean(dim=2, keepdim=True).expand_as(patches)
        ray_f = gravity_aligned_ray_features(self.base_rays, imu_rp)
        if not self.cfg.use_ray_pe:
            ray_f = torch.zeros_like(ray_f)
        grid_2d = (self.row_emb[:, None, :] + self.col_emb[None, :, :]).reshape(1, 1, -1, self.cfg.d_slot)
        return self.patch_norm(self.patch_proj(src) + self.ray_proj(ray_f) + grid_2d)

    def _apply_prev_action(self, prev_actions: torch.Tensor) -> torch.Tensor:
        acts = prev_actions.clamp(0, START_ACTION_TOKEN)
        if self.training and self.cfg.prev_action_dropout > 0.0:
            drop = torch.rand_like(acts, dtype=torch.float32) < self.cfg.prev_action_dropout
            acts = torch.where(drop, torch.full_like(acts, START_ACTION_TOKEN), acts)
        return self.prev_act_emb(acts)

    def _stage_and_spatial_slots(
        self,
        patch_h: torch.Tensor,
        prev_emb: torch.Tensor,
        txt_h: torch.Tensor,
        txt_rel_pos: torch.Tensor,
        txt_mask: torch.Tensor,
        frame_pad_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t_len, n_p, ds = patch_h.shape
        gh, gw = self.cfg.grid_h, self.cfg.grid_w
        valid_f = (~frame_pad_mask).float().unsqueeze(-1)
        summary = self.frame_summary_proj(patch_h.mean(dim=2)) + prev_emb
        raw_step = self.stage_step_head(summary)
        delta_mu = F.softplus(raw_step[..., 0:1]) * 0.035 * valid_f
        mu = 1.0 - torch.exp(-torch.cumsum(delta_mu, dim=1)).squeeze(-1)
        sigma = (0.08 + 0.35 * torch.sigmoid(raw_step[..., 1])).clamp(0.08, 0.45)

        diff = txt_rel_pos.unsqueeze(1) - mu.unsqueeze(-1)
        prior = -0.5 * (diff / sigma.unsqueeze(-1)) ** 2 if self.cfg.use_stage_gate else torch.zeros_like(diff)
        base_score = self.txt_score_proj(txt_h).squeeze(-1).unsqueeze(1)
        stage_logits = (base_score + prior).masked_fill(~txt_mask.unsqueeze(1), -1e4)
        stage_w = torch.softmax(stage_logits, dim=-1)
        q_txt = torch.einsum("btl,bld->btd", stage_w, txt_h)

        q_slot = self.query_to_slot(q_txt)
        pk = self.patch_k(patch_h)
        pv = self.patch_v(patch_h)
        p_logits = torch.einsum("btd,btpd->btp", q_slot, pk) / math.sqrt(ds)
        attn = torch.softmax(p_logits, dim=-1)
        grounded_tok = torch.einsum("btp,btpd->btd", attn, pv).unsqueeze(2)

        mod = (pv * (1.0 + torch.sigmoid(p_logits).unsqueeze(-1))).reshape(b, t_len, gh, gw, ds)
        attn_2d = attn.reshape(b, t_len, gh, gw)
        col_w = attn_2d / attn_2d.sum(dim=2, keepdim=True).clamp_min(1e-6)
        az_slots = (mod * col_w.unsqueeze(-1)).sum(dim=2)  # [B, T, W_g, d_slot]
        mid = gh // 2
        upper_slot = mod[:, :, :mid, :, :].mean(dim=(2, 3)).unsqueeze(2)
        lower_slot = mod[:, :, -mid:, :, :].mean(dim=(2, 3)).unsqueeze(2)

        cat_slots = torch.cat([az_slots, upper_slot, lower_slot, grounded_tok], dim=2).reshape(b, t_len, -1)
        return self.slot_fusion(cat_slots), q_txt, attn_2d, stage_w, mu

    def forward(
        self,
        patches: torch.Tensor,
        txt_tokens: torch.Tensor,
        txt_mask: torch.Tensor,
        prev_actions: torch.Tensor,
        imu_rp: torch.Tensor | None = None,
        frame_pad_mask: torch.Tensor | None = None,
    ) -> PolicyOutput:
        b, t_len = patches.shape[:2]
        device = patches.device
        if imu_rp is None:
            imu_rp = torch.zeros((b, t_len, 2), device=device, dtype=patches.dtype)
        if frame_pad_mask is None:
            frame_pad_mask = torch.zeros((b, t_len), device=device, dtype=torch.bool)

        eff_txt_mask = self._effective_text_mask(txt_mask)
        txt_h, txt_rel = self._encode_text(txt_tokens, eff_txt_mask)
        patch_h = self._encode_patches(patches, imu_rp)
        prev_emb = self._apply_prev_action(prev_actions)
        fused, q_txt, attn_2d, stage_w, mu = self._stage_and_spatial_slots(
            patch_h, prev_emb, txt_h, txt_rel, eff_txt_mask, frame_pad_mask
        )

        x = fused + prev_emb + q_txt
        if self.abs_pos_emb is not None:
            pos_ids = torch.arange(t_len, device=device).clamp_max(self.cfg.max_frames - 1)
            x = x + self.abs_pos_emb(pos_ids).unsqueeze(0)
        x = self.in_drop(x)

        causal_bias = build_causal_alibi_bias(t_len, self.cfg.n_heads, device, use_alibi=self.cfg.use_alibi)
        txt_pad = ~eff_txt_mask
        for blk in self.blocks:
            x = blk(x, causal_bias, txt_h, txt_pad)
        h = self.out_norm(x)

        motion_logits = self.motion_head(h)
        stop_logit = motion_logits[..., 0] if self.cfg.coupled_stop else self.stop_head(h).squeeze(-1)
        progress_pred = torch.sigmoid(self.progress_head(h).squeeze(-1))
        bearing_pred = F.normalize(self.bearing_head(h), dim=-1)
        dist_pred = self.dist_head(h).squeeze(-1)
        return PolicyOutput(
            motion_logits=motion_logits,
            stop_logit=stop_logit,
            progress_pred=progress_pred,
            bearing_pred=bearing_pred,
            dist_pred=dist_pred,
            attn_map=attn_2d,
            stage_weights=stage_w,
            stage_center=mu,
        )


def compose_official_probs(
    out: PolicyOutput,
    coupled_stop: bool = False,
    stop_threshold: float = 0.50,
    min_progress: float = 0.35,
) -> tuple[torch.Tensor, torch.Tensor]:
    """将模型输出统一映射为官方 8 动作概率分布 [B, T, 8] 与预测动作 [B, T] (0..7)。"""
    if coupled_stop or out.motion_logits.shape[-1] == 8:
        probs8 = torch.softmax(out.motion_logits, dim=-1)
        return probs8, probs8.argmax(dim=-1)
    motion_probs = torch.softmax(out.motion_logits, dim=-1)
    raw_stop_p = torch.sigmoid(out.stop_logit)
    gate = (out.progress_pred >= min_progress).float()
    stop_p = (raw_stop_p * (0.25 + 0.75 * gate)).clamp(0.0, 0.999)
    probs8 = torch.cat([stop_p.unsqueeze(-1), (1.0 - stop_p).unsqueeze(-1) * motion_probs], dim=-1)
    best_motion = motion_probs.argmax(dim=-1) + 1
    should_stop = (raw_stop_p >= stop_threshold) & (out.progress_pred >= min_progress)
    preds = torch.where(should_stop, torch.zeros_like(best_motion), best_motion)
    return probs8, preds
