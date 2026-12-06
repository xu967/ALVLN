"""SG-PGFormer 诊断可视化器：机载跨模态注意力热力图 + 长指令阶段高亮 + 动作概率条 + 终止曲线。

直接解决用户指出的「看不出飞行目的、看不出语言是否有效指导决策、看不出何时该停」三大可视化痛点。
纯 Pillow + NumPy 绘制，不依赖 GUI 显示服务器。
"""
from __future__ import annotations

import os
import textwrap

import numpy as np
from PIL import Image, ImageDraw

from .encoder import decode_jpeg_rgb
from .geometry import OFFICIAL_ACTION_NAMES

SHORT_ACTION_LABELS = {
    0: "STOP",
    1: "FWD",
    2: "LEFT",
    3: "RIGHT",
    4: "UP",
    5: "DOWN",
    6: "MV_L",
    7: "MV_R",
}


def _active_clause(instruction: str, mu: float) -> str:
    words = instruction.split()
    if not words:
        return ""
    n = len(words)
    center = int(round(float(np.clip(mu, 0.0, 1.0)) * (n - 1)))
    lo = max(0, center - 5)
    hi = min(n, center + 6)
    return " ".join(words[lo:hi])


def _jet_colormap(norm_val: np.ndarray) -> np.ndarray:
    """将 [0, 1] 浮点矩阵映射为暖色显著性 RGB (uint8)。"""
    x = np.clip(norm_val, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


def overlay_attention_heatmap(rgb: np.ndarray, attn_grid: np.ndarray, out_hw: int = 256) -> Image.Image:
    base = Image.fromarray(rgb).resize((out_hw, out_hw), Image.BILINEAR)
    grid = np.asarray(attn_grid, dtype=np.float32)
    span = float(grid.max() - grid.min())
    norm = (grid - float(grid.min())) / span if span > 1e-6 else np.zeros_like(grid)
    up = np.asarray(
        Image.fromarray((norm * 255.0).astype(np.uint8)).resize((out_hw, out_hw), Image.BICUBIC),
        dtype=np.float32,
    ) / 255.0
    heat = _jet_colormap(up)
    alpha = (0.18 + 0.45 * up)[..., None]
    blended = np.clip(np.asarray(base, dtype=np.float32) * (1.0 - alpha) + heat * alpha, 0, 255).astype(np.uint8)
    return Image.fromarray(blended)


def render_episode_diagnostic_panel(
    rgb_frames: list[np.ndarray],
    instruction: str,
    gt_actions: np.ndarray,
    pred_actions: np.ndarray,
    probs8: np.ndarray,
    stop_probs: np.ndarray,
    progress_preds: np.ndarray,
    attn_maps: np.ndarray,
    stage_centers: np.ndarray,
    out_png_path: str,
    stop_threshold: float = 0.50,
) -> str:
    """将一条航线的首帧、分叉/中段帧、进圈前帧与终止帧排成四键诊断大图并落盘。"""
    t_len = len(rgb_frames)
    if t_len == 0:
        raise ValueError("rgb_frames 不能为空")
    key_steps = sorted({0, t_len // 3, (2 * t_len) // 3, t_len - 1})
    while len(key_steps) < 4:
        key_steps.append(t_len - 1)
    key_steps = key_steps[:4]

    width, height = 1160, 760
    canvas = Image.new("RGB", (width, height), (18, 22, 30))
    draw = ImageDraw.Draw(canvas)

    draw.rectangle([16, 14, width - 16, 118], fill=(28, 34, 46), outline=(64, 78, 104))
    wrapped = textwrap.wrap(f"Instruction ({len(instruction.split())} words): {instruction}", width=132)[:4]
    for idx, line in enumerate(wrapped):
        draw.text((28, 24 + idx * 21), line, fill=(232, 238, 248))

    for col, step in enumerate(key_steps):
        x0 = 20 + col * 282
        y0 = 132
        vis = overlay_attention_heatmap(rgb_frames[step], attn_maps[step], out_hw=264)
        canvas.paste(vis, (x0, y0))
        gt_name = OFFICIAL_ACTION_NAMES.get(int(gt_actions[step]), "?")
        pr_name = OFFICIAL_ACTION_NAMES.get(int(pred_actions[step]), "?")
        match_col = (88, 214, 141) if gt_actions[step] == pred_actions[step] else (241, 148, 138)
        clause = _active_clause(instruction, float(stage_centers[step]))[:36]
        draw.text((x0 + 4, y0 + 268), f"t={step}/{t_len - 1}  mu={stage_centers[step]:.2f}", fill=(190, 205, 228))
        draw.text((x0 + 4, y0 + 285), f"Stage: {clause}", fill=(245, 196, 85))
        draw.text((x0 + 4, y0 + 302), f"Pred: {pr_name} | GT: {gt_name}", fill=match_col)

        bar_y = y0 + 324
        for a_id in range(8):
            p_val = float(probs8[step, a_id])
            by = bar_y + a_id * 17
            short = SHORT_ACTION_LABELS[a_id]
            draw.text((x0 + 4, by), short, fill=(168, 178, 196))
            bw = int(round(p_val * 165))
            color = (245, 176, 65) if a_id == 0 else ((82, 190, 128) if a_id == gt_actions[step] else (93, 173, 226))
            draw.rectangle([x0 + 58, by + 3, x0 + 58 + max(bw, 2), by + 13], fill=color)
            draw.text((x0 + 228, by), f"{p_val:.2f}", fill=(210, 218, 230))

    # 底部全航线 STOP 概率与预测进度曲线，直观展示软终止门控与阈值线
    cx0, cy0, cw, ch = 60, 615, width - 90, 120
    draw.rectangle([cx0, cy0, cx0 + cw, cy0 + ch], fill=(24, 30, 42), outline=(64, 78, 104))
    th_y = cy0 + int((1.0 - stop_threshold) * ch)
    draw.line([(cx0, th_y), (cx0 + cw, th_y)], fill=(231, 76, 60), width=1)
    draw.text((cx0 + 8, cy0 + 6), f"Amber=stop_prob  Cyan=progress_pred  RedLine=stop_thresh({stop_threshold:.2f})", fill=(205, 215, 230))
    if t_len > 1:
        sp_pts = [(cx0 + int(i * cw / (t_len - 1)), cy0 + int((1.0 - float(stop_probs[i])) * ch)) for i in range(t_len)]
        pr_pts = [(cx0 + int(i * cw / (t_len - 1)), cy0 + int((1.0 - float(progress_preds[i])) * ch)) for i in range(t_len)]
        draw.line(pr_pts, fill=(72, 201, 176), width=2)
        draw.line(sp_pts, fill=(245, 176, 65), width=2)

    os.makedirs(os.path.dirname(os.path.abspath(out_png_path)), exist_ok=True)
    canvas.save(out_png_path)
    return out_png_path


def load_episode_rgb_frames(npz_path: str, max_frames: int) -> list[np.ndarray]:
    with np.load(npz_path, allow_pickle=True) as z:
        jpegs = z["rgb_jpeg"][:max_frames]
    return [decode_jpeg_rgb(b) for b in jpegs]
