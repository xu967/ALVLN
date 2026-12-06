"""同特征、同指标协议下的公开开源架构基线实现（Seq2Seq / Official-CMA / Pooled-Transformer）。

所有基线共享与 SG-PGFormer 完全一致的 forward 签名与 PolicyOutput 输出结构，通过表驱动注册表
MODEL_BUILDERS 统一调度，杜绝不同脚本间的超参、数据划分或评估口径偏差。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import PolicyOutput, SGPGConfig, SGPGFormer, START_ACTION_TOKEN, build_causal_alibi_bias


def _dummy_maps(b: int, t_len: int, l_len: int, gh: int, gw: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    attn_2d = torch.full((b, t_len, gh, gw), 1.0 / (gh * gw), device=device)
    stage_w = torch.full((b, t_len, l_len), 1.0 / max(l_len, 1), device=device)
    mu = torch.linspace(0.0, 1.0, t_len, device=device).unsqueeze(0).expand(b, -1)
    return attn_2d, stage_w, mu


class Seq2SeqPolicy(nn.Module):
    """VLN 经典开源基线（Anderson et al. / AerialVLN Seq2Seq）：BiGRU 文本编码 + 视觉均值 + GRU 序列解码。"""

    def __init__(self, cfg: SGPGConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.txt_gru = nn.GRU(512, d // 2, batch_first=True, bidirectional=True)
        self.vis_proj = nn.Sequential(nn.Linear(512, d), nn.LayerNorm(d), nn.GELU())
        self.act_emb = nn.Embedding(9, d)
        self.dec_gru = nn.GRU(2 * d, d, num_layers=2, batch_first=True, dropout=cfg.dropout)
        self.txt_attn = nn.Linear(d, d, bias=False)
        self.fuse = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.LayerNorm(d))
        self.motion_head = nn.Linear(d, 8 if cfg.coupled_stop else 7)
        self.stop_head = nn.Linear(d, 1)
        self.progress_head = nn.Linear(d, 1)
        self.bearing_head = nn.Linear(d, 2)
        self.dist_head = nn.Linear(d, 1)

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
        l_len = txt_tokens.shape[1]
        txt_h, _ = self.txt_gru(txt_tokens)
        vis_vec = self.vis_proj(patches.mean(dim=2))
        prev_e = self.act_emb(prev_actions.clamp(0, START_ACTION_TOKEN))
        dec_out, _ = self.dec_gru(torch.cat([vis_vec, prev_e], dim=-1))

        scores = torch.einsum("btd,bld->btl", self.txt_attn(dec_out), txt_h) / math.sqrt(self.cfg.d_model)
        scores = scores.masked_fill(~txt_mask.bool().unsqueeze(1), -1e4)
        stage_w = torch.softmax(scores, dim=-1)
        ctx = torch.einsum("btl,bld->btd", stage_w, txt_h)
        h = self.fuse(torch.cat([dec_out, ctx], dim=-1))

        motion_logits = self.motion_head(h)
        stop_logit = motion_logits[..., 0] if self.cfg.coupled_stop else self.stop_head(h).squeeze(-1)
        attn_2d, _, mu = _dummy_maps(b, t_len, l_len, self.cfg.grid_h, self.cfg.grid_w, patches.device)
        return PolicyOutput(
            motion_logits=motion_logits,
            stop_logit=stop_logit,
            progress_pred=torch.sigmoid(self.progress_head(h).squeeze(-1)),
            bearing_pred=F.normalize(self.bearing_head(h), dim=-1),
            dist_pred=self.dist_head(h).squeeze(-1),
            attn_map=attn_2d,
            stage_weights=stage_w,
            stage_center=mu,
        )


class OfficialCMAPolicy(nn.Module):
    """AerialVLN 官方同构跨模态注意力基线（Liu et al., ICCV 2023 CMA）：
    BiGRU 文本编码 -> 一阶历史状态 GRU -> 文本注意力 -> 7x7 空间视觉注意力 -> 二阶决策 GRU。
    """

    def __init__(self, cfg: SGPGConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.txt_gru = nn.GRU(512, d // 2, batch_first=True, bidirectional=True)
        self.patch_proj = nn.Sequential(nn.Linear(512, d), nn.LayerNorm(d))
        self.act_emb = nn.Embedding(9, d)
        self.state_gru = nn.GRU(2 * d, d, batch_first=True)
        self.txt_q = nn.Linear(d, d, bias=False)
        self.vis_q = nn.Linear(2 * d, d)
        self.decision_gru = nn.GRU(3 * d, d, batch_first=True)
        self.norm = nn.LayerNorm(d)
        self.motion_head = nn.Linear(d, 8 if cfg.coupled_stop else 7)
        self.stop_head = nn.Linear(d, 1)
        self.progress_head = nn.Linear(d, 1)
        self.bearing_head = nn.Linear(d, 2)
        self.dist_head = nn.Linear(d, 1)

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
        txt_h, _ = self.txt_gru(txt_tokens)
        patch_h = self.patch_proj(patches)
        vis_mean = patch_h.mean(dim=2)
        prev_e = self.act_emb(prev_actions.clamp(0, START_ACTION_TOKEN))
        h1, _ = self.state_gru(torch.cat([vis_mean, prev_e], dim=-1))

        t_scores = torch.einsum("btd,bld->btl", self.txt_q(h1), txt_h) / math.sqrt(self.cfg.d_model)
        t_scores = t_scores.masked_fill(~txt_mask.bool().unsqueeze(1), -1e4)
        stage_w = torch.softmax(t_scores, dim=-1)
        txt_ctx = torch.einsum("btl,bld->btd", stage_w, txt_h)

        vq = self.vis_q(torch.cat([h1, txt_ctx], dim=-1))
        v_scores = torch.einsum("btd,btpd->btp", vq, patch_h) / math.sqrt(self.cfg.d_model)
        v_attn = torch.softmax(v_scores, dim=-1)
        vis_ctx = torch.einsum("btp,btpd->btd", v_attn, patch_h)

        h2, _ = self.decision_gru(torch.cat([h1, txt_ctx, vis_ctx], dim=-1))
        h = self.norm(h2)
        motion_logits = self.motion_head(h)
        stop_logit = motion_logits[..., 0] if self.cfg.coupled_stop else self.stop_head(h).squeeze(-1)
        _, _, mu = _dummy_maps(b, t_len, txt_tokens.shape[1], self.cfg.grid_h, self.cfg.grid_w, patches.device)
        return PolicyOutput(
            motion_logits=motion_logits,
            stop_logit=stop_logit,
            progress_pred=torch.sigmoid(self.progress_head(h).squeeze(-1)),
            bearing_pred=F.normalize(self.bearing_head(h), dim=-1),
            dist_pred=self.dist_head(h).squeeze(-1),
            attn_map=v_attn.reshape(b, t_len, self.cfg.grid_h, self.cfg.grid_w),
            stage_weights=stage_w,
            stage_center=mu,
        )


class PooledTransformerPolicy(nn.Module):
    """复现整改前的旧基线（全局均值视觉 + 77 词截断 + 绝对步位置编码 + 耦合 8 类动作头），用于同框架严格消融对照。"""

    def __init__(self, cfg: SGPGConfig):
        super().__init__()
        legacy_cfg = SGPGConfig(
            arch="pooled_tf",
            d_model=cfg.d_model,
            d_slot=cfg.d_slot,
            n_layers=cfg.n_layers,
            n_heads=cfg.n_heads,
            dropout=cfg.dropout,
            max_frames=cfg.max_frames,
            use_spatial_patches=False,
            use_ray_pe=False,
            use_stage_gate=False,
            use_alibi=False,
            coupled_stop=True,
            short_text_77=True,
            prev_action_dropout=1.0,
        )
        self.inner = SGPGFormer(legacy_cfg)
        self.cfg = legacy_cfg

    def forward(
        self,
        patches: torch.Tensor,
        txt_tokens: torch.Tensor,
        txt_mask: torch.Tensor,
        prev_actions: torch.Tensor,
        imu_rp: torch.Tensor | None = None,
        frame_pad_mask: torch.Tensor | None = None,
    ) -> PolicyOutput:
        zero_prev = torch.full_like(prev_actions, START_ACTION_TOKEN)
        return self.inner(patches, txt_tokens, txt_mask, zero_prev, imu_rp=imu_rp, frame_pad_mask=frame_pad_mask)


MODEL_BUILDERS = {
    "sg_pgformer": SGPGFormer,
    "cma": OfficialCMAPolicy,
    "seq2seq": Seq2SeqPolicy,
    "pooled_tf": PooledTransformerPolicy,
}
