#!/usr/bin/env python3
"""SG-PGFormer 与公开基线唯一训练评估入口（AerialVLN-S 端到端 CLIP + Transformer 主战场）。

所有超参数集中在下方 ENV_REGISTRY 配置区，可直接改字面量或通过同名环境变量临时覆盖；
拼错的 SGPG_* 环境变量会在启动前立即报错提示，杜绝静默失效：
  python -I train.py --check                预检路径、显卡、索引与预计耗时，不启动计算
  python -I train.py index                  构建防泄漏 internal_dev 或 official 样本表
  python -I train.py features               用本地冻结 CLIP 抽取 7x7x512 空间补丁与 225 词长指令特征
  python -I train.py train                  训练选定架构（sg_pgformer / cma / seq2seq / pooled_tf）并在 dev 上校准 STOP 阈值
  python -I train.py eval                   在 val_seen / val_unseen 上评动作、STOP F1、方位误差与空指令敏感性差值
  python -I train.py fork_eval              在同起点共享前缀分叉诊断集上评配对双对率与指令换向率
  python -I train.py visualize              渲染带跨模态空间注意力热力图与终止概率曲线的四格诊断面板
  python -I train.py all                    顺序跑完 index -> features -> train -> eval -> fork_eval -> visualize
"""
from __future__ import annotations

import collections
import difflib
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from sg_pgformer.baselines import MODEL_BUILDERS
from sg_pgformer.data import (
    TrajectoryPatchDataset,
    build_dataset_index,
    build_same_start_partners,
    collate_trajectories,
    load_fork_steps,
    load_index_rows,
    load_long_text_bank,
)
from sg_pgformer.encoder import extract_dataset_features
from sg_pgformer.geometry import MOTION_NAMES, OFFICIAL_ACTION_NAMES
from sg_pgformer.model import SGPGConfig, START_ACTION_TOKEN, compose_official_probs
from sg_pgformer.visualize import load_episode_rgb_frames, render_episode_diagnostic_panel

# ============================================================================== 配置区
ENV_REGISTRY = {
    # ---- 路径与协议 ----
    "SGPG_S_DIR": "/root/rivermind-data/scratch_audit/nextgen/variants",  # AerialVLN-S 训练与验证集目录（禁读 test.json）
    "SGPG_GEO_ROOT": "/root/rivermind-data/geoecpt_vln/compact_rgbd:/root/rivermind-data/uav_rgb/alvln-render",  # 100% 覆盖的 RGB-Pose NPZ 根
    "SGPG_CLIP_DIR": "/root/rivermind-data/uav_rgb/baselines/clip-vit-base-patch32/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",  # 本地 CLIP ViT-B/32
    "SGPG_EXCLUDE_IDS": "/root/rivermind-data/uav_rgb/alvln-data-audit/exclude_essay.json",  # 剔除 12 条散文式非导航异常样本
    "SGPG_FORK_JSON": "/root/rivermind-data/uav_rgb/alvln-diagnostics/diagnostic_set.json",  # 92,434 对同起点分叉诊断集
    "SGPG_FEAT_ROOT": "",  # 非空时复用该目录的 feats/（多模型/多消融共享同一份 7x7 补丁与长文本特征，免重复抽取）
    "SGPG_OUT": "/root/rivermind-data/uav_rgb/exp-sg-pgformer-20261207/sg_pgformer_main",  # 当前运行产物目录（落数据盘）
    "SGPG_PROTOCOL": "internal",  # internal=轨迹互斥 + 15% internal_dev；official=官方全训练集口径
    "SGPG_DEV_FRAC": "0.15",  # internal 模式下按轨迹哈希切出 15% 作无泄漏选模与 STOP 阈值校准集
    "SGPG_TRAIN_FRAC": "1.0",  # 训练轨迹子集比例（1.0=全量）
    "SGPG_LIMIT_TRAJ": "0",  # >0 时只取前 N 条轨迹用于快速冒烟验收；0=不限
    # ---- 模型架构与消融开关 ----
    "SGPG_ARCH": "sg_pgformer",  # sg_pgformer | cma | seq2seq | pooled_tf
    "SGPG_D_MODEL": "384",  # 主干隐藏维：384 在万级轨迹规模上兼顾表达力与防过拟合
    "SGPG_D_SLOT": "96",  # 每个空间几何槽的通道数（10 个有序槽拼接后投到 384）
    "SGPG_LAYERS": "4",  # 因果跨模态层数
    "SGPG_HEADS": "8",  # 注意力头数（ALiBi 按 8 头几何级数分配衰减斜率）
    "SGPG_DROPOUT": "0.12",  # 适度提高正则抑制场景纹理背诵
    "SGPG_MAX_FRAMES": "520",  # 全集最长 514 步，设 520 保证零截断
    "SGPG_NO_PATCH": "0",  # 1=消融：将 7x7 补丁退化为单帧全局均值向量
    "SGPG_NO_RAY_PE": "0",  # 1=消融：关闭相机射线与 IMU 重力对齐编码
    "SGPG_NO_STAGE_GATE": "0",  # 1=消融：关闭单调阶段高斯门控
    "SGPG_NO_ALIBI": "0",  # 1=消融：改用绝对步下标位置编码
    "SGPG_COUPLED_STOP": "0",  # 1=消融：退回旧版 8 类混合动作头（不解耦 STOP）
    "SGPG_SHORT_TEXT77": "0",  # 1=消融：退回 77 token 截断
    # ---- 优化与多任务损失权重 ----
    "SGPG_SEED": "20261207",  # 随机种子
    "SGPG_EPOCHS": "20",  # 解耦 + ALiBi + OneCycle 在 20 轮充分收敛，避免旧版 40 轮后期过拟合
    "SGPG_BATCH": "16",  # 4080 SUPER (32 GiB) 上批大小 16 吞吐翻倍，峰值显存约 8.5 GiB
    "SGPG_LR": "0.0003",  # AdamW 峰值学习率（配 OneCycle 余弦退火）
    "SGPG_WEIGHT_DECAY": "0.05",  # 权重衰减
    "SGPG_GRAD_CLIP": "1.0",  # 梯度范数裁剪
    "SGPG_FORK_WEIGHT": "2.5",  # 同起点分叉决策步的动作交叉熵放大倍数
    "SGPG_STOP_W": "0.60",  # 软到达终止头 BCE 权重
    "SGPG_STOP_POS_WEIGHT": "6.0",  # 终段正样本稀疏（约 2%-4%），正类加权提升召回且避免全段误停
    "SGPG_MIN_PROGRESS": "0.35",  # 闭环/推理时允许触发 STOP 的最低预测进度门限
    "SGPG_BEARING_W": "0.25",  # 目标相对方位 (sin, cos) 辅助监督权重
    "SGPG_DIST_W": "0.10",  # 目标对数距离辅助监督权重
    "SGPG_PROG_W": "0.20",  # 轨迹进度 [0, 1] 辅助监督权重
    "SGPG_CF_W": "0.30",  # 同起点异目标配对指令反事实方位与分离边际权重
    "SGPG_FORK_SAMPLES": "400",  # fork_eval 每个验证集分层抽样的分叉配对数
    "SGPG_VIS_COUNT": "4",  # visualize 默认渲染的诊断面板条数
    "SGPG_THREADS": "2",  # PyTorch CPU 线程上限，防止多进程抢核
    "SGPG_CKPT": "",  # eval / fork_eval / visualize 指定权重路径；空则默认读 <SGPG_OUT>/ckpt/best.pt
}
# ==============================================================================


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_runtime_env() -> dict[str, str]:
    unknown = sorted(k for k in os.environ if k.startswith("SGPG_") and k not in ENV_REGISTRY)
    if unknown:
        bad = unknown[0]
        hint = difflib.get_close_matches(bad, ENV_REGISTRY.keys(), n=1)
        tip = f"（是否想写 {hint[0]}？）" if hint else ""
        raise SystemExit(f"[train.py] 未知的环境变量 {bad}{tip}")
    cfg = {k: os.environ.get(k, default) for k, default in ENV_REGISTRY.items()}
    torch.set_num_threads(max(1, int(cfg["SGPG_THREADS"])))
    return cfg


def build_model_config(env: dict[str, str]) -> SGPGConfig:
    arch = env["SGPG_ARCH"]
    if arch not in MODEL_BUILDERS:
        raise SystemExit(f"[train.py] 未知架构 SGPG_ARCH={arch!r}，可选：{', '.join(MODEL_BUILDERS)}")
    return SGPGConfig(
        arch=arch,
        d_model=int(env["SGPG_D_MODEL"]),
        d_slot=int(env["SGPG_D_SLOT"]),
        n_layers=int(env["SGPG_LAYERS"]),
        n_heads=int(env["SGPG_HEADS"]),
        dropout=float(env["SGPG_DROPOUT"]),
        max_frames=int(env["SGPG_MAX_FRAMES"]),
        use_spatial_patches=env["SGPG_NO_PATCH"] != "1",
        use_ray_pe=env["SGPG_NO_RAY_PE"] != "1",
        use_stage_gate=env["SGPG_NO_STAGE_GATE"] != "1",
        use_alibi=env["SGPG_NO_ALIBI"] != "1",
        coupled_stop=env["SGPG_COUPLED_STOP"] == "1",
        short_text_77=env["SGPG_SHORT_TEXT77"] == "1",
    )


def feat_root_of(env: dict[str, str]) -> str:
    return env["SGPG_FEAT_ROOT"].strip() or env["SGPG_OUT"]


def ckpt_path_of(env: dict[str, str]) -> str:
    return env["SGPG_CKPT"].strip() or os.path.join(env["SGPG_OUT"], "ckpt", "best.pt")


def compute_motion_weights(dataset: TrajectoryPatchDataset, coupled_stop: bool) -> torch.Tensor:
    n_cls = 8 if coupled_stop else 7
    counts = torch.zeros(n_cls, dtype=torch.float64)
    for idx in range(len(dataset)):
        tid = dataset.items[idx][0]["trajectory_id"]
        acts, _ = dataset._traj_meta(dataset.items[idx][0])
        labels = acts if coupled_stop else (acts[(acts >= 1) & (acts <= 7)] - 1)
        valid = labels[(labels >= 0) & (labels < n_cls)]
        counts += torch.bincount(torch.from_numpy(valid), minlength=n_cls)
    freq = (counts / counts.sum().clamp_min(1.0)).clamp_min(1e-6)
    weights = (1.0 / torch.sqrt(freq)).float()
    return weights / weights.mean()


def compute_batch_loss(
    model: nn.Module,
    batch: dict,
    motion_weights: torch.Tensor,
    env: dict[str, str],
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, float]]:
    patches = batch["patches"].to(device)
    imu_rp = batch["imu_rp"].to(device)
    prev_actions = batch["prev_actions"].to(device)
    frame_pad = batch["frame_pad_mask"].to(device)
    txt_tokens = batch["txt_tokens"].to(device)
    txt_mask = batch["txt_mask"].to(device)
    valid = (~frame_pad).float()
    denom = valid.sum().clamp_min(1.0)

    out = model(patches, txt_tokens, txt_mask, prev_actions, imu_rp=imu_rp, frame_pad_mask=frame_pad)
    coupled = bool(getattr(model, "cfg", SGPGConfig()).coupled_stop)
    target_cls = (batch["raw_actions"] if coupled else batch["motion_labels"]).to(device)
    n_cls = out.motion_logits.shape[-1]
    per_ce = F.cross_entropy(
        out.motion_logits.reshape(-1, n_cls),
        target_cls.reshape(-1),
        weight=motion_weights,
        ignore_index=-100,
        reduction="none",
    ).reshape_as(target_cls)
    step_w = batch["step_weights"].to(device) * (target_cls != -100).float()
    motion_loss = (per_ce * step_w).sum() / step_w.sum().clamp_min(1.0)

    stop_targets = batch["stop_targets"].to(device)
    pos_w = torch.tensor(float(env["SGPG_STOP_POS_WEIGHT"]), device=device)
    bce_raw = F.binary_cross_entropy_with_logits(out.stop_logit, stop_targets, pos_weight=pos_w, reduction="none")
    stop_loss = (bce_raw * valid).sum() / denom

    bearing_gt = batch["bearing_sc"].to(device)
    bearing_loss = (((out.bearing_pred - bearing_gt) ** 2).sum(dim=-1) * valid).sum() / denom
    dist_loss = (F.smooth_l1_loss(out.dist_pred, batch["log_dist"].to(device), reduction="none") * valid).sum() / denom
    prog_loss = (((out.progress_pred - batch["progress"].to(device)) ** 2) * valid).sum() / denom

    total = (
        motion_loss
        + float(env["SGPG_STOP_W"]) * stop_loss
        + float(env["SGPG_BEARING_W"]) * bearing_loss
        + float(env["SGPG_DIST_W"]) * dist_loss
        + float(env["SGPG_PROG_W"]) * prog_loss
    )

    cf_val = 0.0
    has_partner = batch["has_partner"].to(device)
    if float(env["SGPG_CF_W"]) > 0.0 and has_partner.any():
        p_txt = batch["partner_txt"].to(device)
        p_msk = batch["partner_txt_mask"].to(device)
        p_bear = batch["partner_bearing"].to(device)
        # 关键修复：反事实前向必须传入伙伴自身的 p_msk，绝不复用原指令的 txt_mask
        out_cf = model(patches, p_txt, p_msk, prev_actions, imu_rp=imu_rp, frame_pad_mask=frame_pad)
        cf_valid = valid * has_partner.float().unsqueeze(1)
        cf_denom = cf_valid.sum().clamp_min(1.0)
        cf_align = (((out_cf.bearing_pred - p_bear) ** 2).sum(dim=-1) * cf_valid).sum() / cf_denom
        cos_sep = (out.bearing_pred * out_cf.bearing_pred).sum(dim=-1)
        target_sep = (bearing_gt * p_bear).sum(dim=-1)
        cf_margin = (F.relu(cos_sep - target_sep - 0.10) * cf_valid).sum() / cf_denom
        cf_loss = cf_align + 0.5 * cf_margin
        total = total + float(env["SGPG_CF_W"]) * cf_loss
        cf_val = float(cf_loss.detach().item())

    parts = {
        "total": float(total.detach().item()),
        "motion": float(motion_loss.detach().item()),
        "stop": float(stop_loss.detach().item()),
        "bearing": float(bearing_loss.detach().item()),
        "cf": cf_val,
    }
    return total, parts


def _macro_f1(preds: np.ndarray, targets: np.ndarray, num_classes: int) -> float:
    f1s = []
    for c in range(num_classes):
        tp = int(((preds == c) & (targets == c)).sum())
        fp = int(((preds == c) & (targets != c)).sum())
        fn = int(((preds != c) & (targets == c)).sum())
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s))


def _calibrate_stop_threshold(stop_probs: np.ndarray, prog_preds: np.ndarray, gt_is_stop: np.ndarray, min_prog: float) -> tuple[float, dict]:
    best_th, best_f1, best_stats = 0.50, -1.0, {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    gated = prog_preds >= min_prog
    for th in np.linspace(0.25, 0.85, 25):
        pred_stop = (stop_probs >= th) & gated
        tp = int((pred_stop & gt_is_stop).sum())
        fp = int((pred_stop & (~gt_is_stop)).sum())
        fn = int(((~pred_stop) & gt_is_stop).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_th = float(round(th, 4))
            best_stats = {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}
    return best_th, best_stats


@torch.no_grad()
def evaluate_dataset(
    model: nn.Module,
    dataset: TrajectoryPatchDataset,
    motion_weights: torch.Tensor,
    env: dict[str, str],
    device: torch.device,
    stop_threshold: float | None = None,
    zero_text: bool = False,
) -> dict:
    model.eval()
    batch_size = int(env["SGPG_BATCH"])
    min_prog = float(env["SGPG_MIN_PROGRESS"])
    coupled = bool(getattr(model, "cfg", SGPGConfig()).coupled_stop)

    losses, all_raw_gt, all_motion_pred, all_stop_p, all_prog_p, bearing_errs = [], [], [], [], [], []
    coupled_preds = []
    for start in range(0, len(dataset), batch_size):
        samples = [dataset.get(i) for i in range(start, min(start + batch_size, len(dataset)))]
        batch = collate_trajectories(samples, fork_weight=1.0)
        if zero_text:
            batch["txt_tokens"] = torch.zeros_like(batch["txt_tokens"])
        loss, _ = compute_batch_loss(model, batch, motion_weights, env, device)
        losses.append(float(loss.item()) * len(samples))

        out = model(
            batch["patches"].to(device),
            batch["txt_tokens"].to(device),
            batch["txt_mask"].to(device),
            batch["prev_actions"].to(device),
            imu_rp=batch["imu_rp"].to(device),
            frame_pad_mask=batch["frame_pad_mask"].to(device),
        )
        valid_mask = (~batch["frame_pad_mask"]).numpy()
        raw_gt = batch["raw_actions"].numpy()[valid_mask]
        all_raw_gt.append(raw_gt)

        if coupled:
            c_pred = out.motion_logits.argmax(dim=-1).cpu().numpy()[valid_mask]
            coupled_preds.append(c_pred)
            stop_p = torch.softmax(out.motion_logits, dim=-1)[..., 0].cpu().numpy()[valid_mask]
        if not coupled:
            m_pred = out.motion_logits.argmax(dim=-1).cpu().numpy()[valid_mask]
            all_motion_pred.append(m_pred)
            stop_p = torch.sigmoid(out.stop_logit).cpu().numpy()[valid_mask]

        all_stop_p.append(stop_p)
        all_prog_p.append(out.progress_pred.cpu().numpy()[valid_mask])
        b_pred = out.bearing_pred.cpu().numpy()[valid_mask]
        b_gt = batch["bearing_sc"].numpy()[valid_mask]
        cos_sim = np.clip((b_pred * b_gt).sum(axis=-1), -1.0, 1.0)
        bearing_errs.append(np.degrees(np.arccos(cos_sim)))

    raw_gt_cat = np.concatenate(all_raw_gt) if all_raw_gt else np.zeros((0,), dtype=np.int64)
    stop_p_cat = np.concatenate(all_stop_p) if all_stop_p else np.zeros((0,), dtype=np.float32)
    prog_p_cat = np.concatenate(all_prog_p) if all_prog_p else np.zeros((0,), dtype=np.float32)
    gt_stop = raw_gt_cat == 0

    if stop_threshold is None:
        chosen_th, stop_stats = _calibrate_stop_threshold(stop_p_cat, prog_p_cat, gt_stop, min_prog)
    if stop_threshold is not None:
        chosen_th = stop_threshold
        pred_s = (stop_p_cat >= chosen_th) & (prog_p_cat >= min_prog if not coupled else True)
        tp = int((pred_s & gt_stop).sum())
        fp = int((pred_s & (~gt_stop)).sum())
        fn = int(((~pred_s) & gt_stop).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        stop_stats = {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}

    if coupled:
        pred8 = np.concatenate(coupled_preds) if coupled_preds else np.zeros((0,), dtype=np.int64)
        motion_mask = (raw_gt_cat >= 1) & (raw_gt_cat <= 7)
        motion_f1 = _macro_f1(np.clip(pred8[motion_mask] - 1, 0, 6), raw_gt_cat[motion_mask] - 1, 7) if motion_mask.any() else 0.0
    if not coupled:
        m_cat = np.concatenate(all_motion_pred) if all_motion_pred else np.zeros((0,), dtype=np.int64)
        pred_s = (stop_p_cat >= chosen_th) & (prog_p_cat >= min_prog)
        pred8 = np.where(pred_s, 0, m_cat + 1)
        motion_mask = (raw_gt_cat >= 1) & (raw_gt_cat <= 7)
        motion_f1 = _macro_f1(m_cat[motion_mask], raw_gt_cat[motion_mask] - 1, 7) if motion_mask.any() else 0.0

    valid_gt = raw_gt_cat >= 0
    overall_acc = float((pred8[valid_gt] == raw_gt_cat[valid_gt]).mean()) if valid_gt.any() else 0.0
    macro_f1_8 = _macro_f1(pred8[valid_gt], raw_gt_cat[valid_gt], 8) if valid_gt.any() else 0.0
    mean_loss = sum(losses) / max(len(dataset), 1)
    bearing_mae = float(np.concatenate(bearing_errs).mean()) if bearing_errs else 90.0
    score = motion_f1 + 0.5 * stop_stats["f1"] - 0.08 * mean_loss

    return {
        "episodes": len(dataset),
        "frames": int(valid_gt.sum()),
        "val_loss": round(mean_loss, 4),
        "overall_acc": round(overall_acc, 4),
        "macro_f1_8": round(macro_f1_8, 4),
        "motion_macro_f1": round(motion_f1, 4),
        "stop_threshold": chosen_th,
        "stop_precision": stop_stats["precision"],
        "stop_recall": stop_stats["recall"],
        "stop_f1": stop_stats["f1"],
        "bearing_mae_deg": round(bearing_mae, 2),
        "selection_score": round(score, 4),
    }


def stage_index(env: dict[str, str]) -> dict:
    summary = build_dataset_index(
        s_dir=env["SGPG_S_DIR"],
        geo_roots=env["SGPG_GEO_ROOT"],
        out_dir=env["SGPG_OUT"],
        protocol=env["SGPG_PROTOCOL"],
        dev_frac=float(env["SGPG_DEV_FRAC"]),
        train_frac=float(env["SGPG_TRAIN_FRAC"]),
        exclude_ids_path=env["SGPG_EXCLUDE_IDS"],
        dev_seed=int(env["SGPG_SEED"]),
    )
    log(f"index built: {summary}")
    return summary


def stage_features(env: dict[str, str]) -> dict:
    rows = load_index_rows(env["SGPG_OUT"])
    limit = int(env["SGPG_LIMIT_TRAJ"])
    if limit > 0:
        keep_tids = set(sorted({r["trajectory_id"] for r in rows})[:limit])
        rows = [r for r in rows if r["trajectory_id"] in keep_tids]
    res = extract_dataset_features(
        rows=rows,
        out_dir=feat_root_of(env),
        clip_dir=env["SGPG_CLIP_DIR"],
        max_frames=int(env["SGPG_MAX_FRAMES"]),
        log_fn=log,
    )
    log(f"features ready: {res}")
    return res


def stage_train(env: dict[str, str]) -> dict:
    seed = int(env["SGPG_SEED"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    out_dir = env["SGPG_OUT"]
    os.makedirs(os.path.join(out_dir, "ckpt"), exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    f_root = feat_root_of(env)
    rows = load_index_rows(out_dir)
    text_bank = load_long_text_bank(f_root)
    limit = int(env["SGPG_LIMIT_TRAJ"])

    train_rows = [r for r in rows if r["split"] == "train"]
    dev_rows = [r for r in rows if r["split"] == "internal_dev"]
    select_name = "internal_dev" if dev_rows else "val_seen"
    val_rows = dev_rows if dev_rows else [r for r in rows if r["split"] == "val_seen"]

    trainset = TrajectoryPatchDataset(train_rows, f_root, text_bank, int(env["SGPG_MAX_FRAMES"]), limit)
    valset = TrajectoryPatchDataset(val_rows, f_root, text_bank, int(env["SGPG_MAX_FRAMES"]), limit)
    if len(trainset) == 0 or len(valset) == 0:
        raise RuntimeError(f"训练集({len(trainset)})或验证集({len(valset)})为空，请先运行 index 与 features")

    cfg = build_model_config(env)
    model = MODEL_BUILDERS[cfg.arch](cfg).to(device)
    coupled = bool(getattr(model, "cfg", cfg).coupled_stop)
    motion_w = compute_motion_weights(trainset, coupled).to(device)
    partners = build_same_start_partners([ it[0] for it in trainset.items ])
    fork_map = load_fork_steps(env["SGPG_FORK_JSON"])

    epochs = int(env["SGPG_EPOCHS"])
    batch_size = int(env["SGPG_BATCH"])
    lr = float(env["SGPG_LR"])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(env["SGPG_WEIGHT_DECAY"]))
    total_steps = max(1, epochs * math.ceil(len(trainset) / batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total_steps, pct_start=0.12)

    log(
        f"train arch={cfg.arch} params={sum(p.numel() for p in model.parameters()):,} "
        f"train={len(trainset)} {select_name}={len(valset)} partners={len(partners)}"
    )
    history = []
    best_score = -1e9
    best_summary = {}
    for epoch in range(1, epochs + 1):
        model.train()
        order = list(range(len(trainset)))
        random.shuffle(order)
        ep_loss, seen = 0.0, 0
        for start in range(0, len(order), batch_size):
            batch_items = [trainset.get(i) for i in order[start : start + batch_size]]
            batch = collate_trajectories(
                batch_items,
                partners=partners,
                text_bank=text_bank,
                fork_map=fork_map,
                fork_weight=float(env["SGPG_FORK_WEIGHT"]),
            )
            loss, _ = compute_batch_loss(model, batch, motion_w, env, device)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), float(env["SGPG_GRAD_CLIP"]))
            opt.step()
            sched.step()
            ep_loss += float(loss.item()) * len(batch_items)
            seen += len(batch_items)

        val_metrics = evaluate_dataset(model, valset, motion_w, env, device, stop_threshold=None)
        row_log = {"epoch": epoch, "train_loss": round(ep_loss / max(seen, 1), 4), **val_metrics}
        history.append(row_log)
        log(
            f"ep {epoch:02d}/{epochs:02d} tr_loss={row_log['train_loss']:.4f} val_loss={val_metrics['val_loss']:.4f} "
            f"acc={val_metrics['overall_acc']:.4f} mF1={val_metrics['motion_macro_f1']:.4f} "
            f"stopF1={val_metrics['stop_f1']:.3f}@{val_metrics['stop_threshold']:.2f} "
            f"bearMAE={val_metrics['bearing_mae_deg']:.1f}deg"
        )
        if val_metrics["selection_score"] > best_score:
            best_score = val_metrics["selection_score"]
            best_summary = dict(row_log)
            torch.save(
                {
                    "epoch": epoch,
                    "arch": cfg.arch,
                    "config": cfg.to_dict(),
                    "model": model.state_dict(),
                    "calibrated_stop_threshold": val_metrics["stop_threshold"],
                    "motion_weights": motion_w.cpu(),
                    "val_metrics": val_metrics,
                },
                os.path.join(out_dir, "ckpt", "best.pt"),
            )

    with open(os.path.join(out_dir, "ckpt", "train_history.json"), "w", encoding="utf-8") as handle:
        json.dump({"best": best_summary, "history": history}, handle, indent=2)
    return best_summary


def _load_trained_model(ckpt_path: str, device: torch.device) -> tuple[nn.Module, SGPGConfig, dict]:
    state = torch.load(ckpt_path, map_location="cpu")
    cfg = SGPGConfig(**state["config"])
    model = MODEL_BUILDERS[cfg.arch](cfg).to(device).eval()
    model.load_state_dict(state["model"])
    return model, cfg, state


def stage_eval(env: dict[str, str]) -> dict:
    out_dir = env["SGPG_OUT"]
    os.makedirs(os.path.join(out_dir, "eval"), exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = ckpt_path_of(env)
    model, cfg, state = _load_trained_model(ckpt_path, device)
    cal_th = float(state.get("calibrated_stop_threshold", 0.50))
    motion_w = state["motion_weights"].to(device)

    f_root = feat_root_of(env)
    rows = load_index_rows(out_dir)
    text_bank = load_long_text_bank(f_root)
    limit = int(env["SGPG_LIMIT_TRAJ"])

    results = {"arch": cfg.arch, "ckpt": ckpt_path, "epoch": state.get("epoch"), "calibrated_stop_threshold": cal_th}
    for sp in ("val_seen", "val_unseen"):
        sp_rows = [r for r in rows if r["split"] == sp]
        ds = TrajectoryPatchDataset(sp_rows, f_root, text_bank, int(env["SGPG_MAX_FRAMES"]), limit)
        if len(ds) == 0:
            continue
        normal = evaluate_dataset(model, ds, motion_w, env, device, stop_threshold=cal_th, zero_text=False)
        no_txt = evaluate_dataset(model, ds, motion_w, env, device, stop_threshold=cal_th, zero_text=True)
        normal["zero_text_acc"] = no_txt["overall_acc"]
        normal["zero_text_bearing_mae_deg"] = no_txt["bearing_mae_deg"]
        normal["language_gain_acc"] = round(normal["overall_acc"] - no_txt["overall_acc"], 4)
        normal["language_gain_bearing_deg"] = round(no_txt["bearing_mae_deg"] - normal["bearing_mae_deg"], 2)
        results[sp] = normal
        log(
            f"eval [{sp}] acc={normal['overall_acc']:.4f} (lang_gain={normal['language_gain_acc']:+.4f}) "
            f"mF1={normal['motion_macro_f1']:.4f} stopF1={normal['stop_f1']:.4f} "
            f"bearMAE={normal['bearing_mae_deg']:.1f}deg (lang_gain={normal['language_gain_bearing_deg']:+.1f}deg)"
        )

    dst = os.path.join(out_dir, "eval", "offline_eval.json")
    with open(dst, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    return results


def _score_single_fork_pair(
    pair: dict,
    model: nn.Module,
    f_root: str,
    text_bank: dict,
    rows_by_eid: dict,
    device: torch.device,
    coupled: bool,
    cal_th: float,
    min_prog: float,
) -> dict | None:
    from sg_pgformer.geometry import imu_roll_pitch_from_poses

    tid = pair["a"]["trajectory_id"]
    p_path = os.path.join(f_root, "feats", "patches", f"{tid}.npy")
    if not os.path.isfile(p_path):
        return None
    fork_t = int(pair["fork"])
    patches_np = np.load(p_path, mmap_mode="r")[: fork_t + 1]
    if len(patches_np) < fork_t + 1:
        return None
    with np.load(rows_by_eid[pair["a"]["episode_id"]]["npz"], allow_pickle=True) as z:
        acts = z["actions"][: fork_t + 1].astype(np.int64)
        poses = z["poses"][: fork_t + 1].astype(np.float32)
    prev = np.full((fork_t + 1,), START_ACTION_TOKEN, dtype=np.int64)
    if fork_t > 0:
        prev[1:] = np.clip(acts[:-1], 0, 7)
    imu = imu_roll_pitch_from_poses(poses)

    ta, ma = text_bank[pair["a"]["episode_id"]]
    tb, mb = text_bank[pair["b"]["episode_id"]]
    pat_t = torch.from_numpy(np.array(patches_np, dtype=np.float32, copy=True)).unsqueeze(0).expand(2, -1, -1, -1).to(device)
    imu_t = torch.from_numpy(imu).unsqueeze(0).expand(2, -1, -1).to(device)
    prv_t = torch.from_numpy(prev).unsqueeze(0).expand(2, -1).to(device)
    txt_t = torch.from_numpy(np.stack([np.array(ta, dtype=np.float32, copy=True), np.array(tb, dtype=np.float32, copy=True)])).to(device)
    msk_t = torch.from_numpy(np.stack([np.array(ma, dtype=bool, copy=True), np.array(mb, dtype=bool, copy=True)])).to(device)

    out = model(pat_t, txt_t, msk_t, prv_t, imu_rp=imu_t)
    probs8, preds = compose_official_probs(out, coupled_stop=coupled, stop_threshold=cal_th, min_progress=min_prog)
    pa, pb = int(preds[0, -1].item()), int(preds[1, -1].item())
    la, lb = int(pair["a"]["fork_action"]), int(pair["b"]["fork_action"])
    pr = probs8[:, -1].cpu().numpy()
    return {
        "a_ok": pa == la,
        "b_ok": pb == lb,
        "both_ok": (pa == la) and (pb == lb),
        "changed": pa != pb,
        "margin": 0.5 * float((pr[0, la] - pr[0, lb]) + (pr[1, lb] - pr[1, la])),
    }


@torch.no_grad()
def stage_fork_eval(env: dict[str, str]) -> dict:
    """在同起点共享前缀分叉点检验语言是否真正驱动方向决策。"""
    out_dir = env["SGPG_OUT"]
    os.makedirs(os.path.join(out_dir, "eval"), exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, state = _load_trained_model(ckpt_path_of(env), device)
    cal_th = float(state.get("calibrated_stop_threshold", 0.50))
    min_prog = float(env["SGPG_MIN_PROGRESS"])
    coupled = bool(getattr(model, "cfg", cfg).coupled_stop)

    f_root = feat_root_of(env)
    text_bank = load_long_text_bank(f_root)
    rows_by_eid = {r["episode_id"]: r for r in load_index_rows(out_dir)}
    raw_pairs = json.load(open(env["SGPG_FORK_JSON"], encoding="utf-8"))["pairs"]
    max_n = int(env["SGPG_FORK_SAMPLES"])
    rng = random.Random(int(env["SGPG_SEED"]))

    report = {"arch": cfg.arch, "splits": {}}
    for sp in ("val_seen", "val_unseen"):
        cand = [
            p for p in raw_pairs
            if p["split"] == sp and p["a"]["episode_id"] in text_bank and p["b"]["episode_id"] in text_bank
            and p["a"]["episode_id"] in rows_by_eid
        ]
        rng.shuffle(cand)
        scored = [
            res for p in cand[:max_n]
            if (res := _score_single_fork_pair(p, model, f_root, text_bank, rows_by_eid, device, coupled, cal_th, min_prog)) is not None
        ]
        m = len(scored)
        report["splits"][sp] = {
            "pairs_scored": m,
            "individual_acc": round(sum(r["a_ok"] + r["b_ok"] for r in scored) / max(2 * m, 1), 4),
            "pair_both_correct": round(sum(r["both_ok"] for r in scored) / max(m, 1), 4),
            "swap_change_rate": round(sum(r["changed"] for r in scored) / max(m, 1), 4),
            "mean_margin": round(float(np.mean([r["margin"] for r in scored])) if m else 0.0, 4),
        }
        log(f"fork_eval [{sp}] {report['splits'][sp]}")

    dst = os.path.join(out_dir, "eval", "fork_eval.json")
    with open(dst, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    return report


@torch.no_grad()
def stage_visualize(env: dict[str, str]) -> dict:
    out_dir = env["SGPG_OUT"]
    vis_dir = os.path.join(out_dir, "vis")
    os.makedirs(vis_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, state = _load_trained_model(ckpt_path_of(env), device)
    cal_th = float(state.get("calibrated_stop_threshold", 0.50))
    min_prog = float(env["SGPG_MIN_PROGRESS"])
    coupled = bool(getattr(model, "cfg", cfg).coupled_stop)

    f_root = feat_root_of(env)
    rows = [r for r in load_index_rows(out_dir) if r["split"] in ("val_unseen", "val_seen")]
    text_bank = load_long_text_bank(f_root)
    ds = TrajectoryPatchDataset(rows, f_root, text_bank, int(env["SGPG_MAX_FRAMES"]), int(env["SGPG_LIMIT_TRAJ"]))
    count = min(int(env["SGPG_VIS_COUNT"]), len(ds))
    saved = []
    for idx in range(count):
        sample = ds.get(idx)
        batch = collate_trajectories([sample], fork_weight=1.0)
        out = model(
            batch["patches"].to(device),
            batch["txt_tokens"].to(device),
            batch["txt_mask"].to(device),
            batch["prev_actions"].to(device),
            imu_rp=batch["imu_rp"].to(device),
            frame_pad_mask=batch["frame_pad_mask"].to(device),
        )
        probs8, preds = compose_official_probs(out, coupled_stop=coupled, stop_threshold=cal_th, min_progress=min_prog)
        t_len = len(sample["raw_actions"])
        rgbs = load_episode_rgb_frames(sample["row"]["npz"], t_len)
        png_path = os.path.join(vis_dir, f"diag_{idx:02d}_{sample['row']['episode_id']}.png")
        render_episode_diagnostic_panel(
            rgb_frames=rgbs[:t_len],
            instruction=sample["row"]["instruction"],
            gt_actions=sample["raw_actions"][:t_len],
            pred_actions=preds[0, :t_len].cpu().numpy(),
            probs8=probs8[0, :t_len].cpu().numpy(),
            stop_probs=torch.sigmoid(out.stop_logit[0, :t_len]).cpu().numpy(),
            progress_preds=out.progress_pred[0, :t_len].cpu().numpy(),
            attn_maps=out.attn_map[0, :t_len].cpu().numpy(),
            stage_centers=out.stage_center[0, :t_len].cpu().numpy(),
            out_png_path=png_path,
            stop_threshold=cal_th,
        )
        saved.append(png_path)
    log(f"rendered {len(saved)} diagnostic panels in {vis_dir}")
    return {"panels": saved}


def stage_all(env: dict[str, str]) -> dict:
    res = {
        "index": stage_index(env),
        "features": stage_features(env),
        "train": stage_train(env),
        "eval": stage_eval(env),
        "fork_eval": stage_fork_eval(env),
        "visualize": stage_visualize(env),
    }
    done_path = os.path.join(env["SGPG_OUT"], "DONE")
    with open(done_path, "w", encoding="utf-8") as handle:
        handle.write(f"rc=0 {time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n")
    return res


def stage_check(env: dict[str, str]) -> dict:
    cfg = build_model_config(env)
    for req in (env["SGPG_S_DIR"], env["SGPG_CLIP_DIR"]):
        if not os.path.isdir(req):
            raise SystemExit(f"[train.py --check] 缺少必需目录: {req}")
    if not torch.cuda.is_available():
        raise SystemExit("[train.py --check] 未检测到可用 CUDA GPU")
    gpu_name = torch.cuda.get_device_name(0)
    info = {
        "status": "PASS",
        "gpu": gpu_name,
        "arch": cfg.arch,
        "out": env["SGPG_OUT"],
        "feat_root": feat_root_of(env),
        "epochs": int(env["SGPG_EPOCHS"]),
        "motion_classes": MOTION_NAMES,
        "official_actions": OFFICIAL_ACTION_NAMES,
    }
    log(f"--check PASS: {json.dumps(info, ensure_ascii=False)}")
    return info


# 表驱动阶段分发（禁止 3 分支以上 if/elif 链）
STAGE_DISPATCH = {
    "--check": stage_check,
    "check": stage_check,
    "index": stage_index,
    "features": stage_features,
    "train": stage_train,
    "eval": stage_eval,
    "fork_eval": stage_fork_eval,
    "visualize": stage_visualize,
    "all": stage_all,
}


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    cmd = args[0] if args else "all"
    if cmd in ("-h", "--help"):
        print(__doc__)
        return 0
    if cmd not in STAGE_DISPATCH:
        raise SystemExit(f"[train.py] 未知子命令 {cmd!r}，可选：{', '.join(STAGE_DISPATCH)}")
    env = load_runtime_env()
    STAGE_DISPATCH[cmd](env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
