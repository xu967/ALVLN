#!/usr/bin/env python3
"""DirectVLN 端到端视觉语言导航训练与同超参多实验并行消融入口。

运行方式（仓库根，使用 vlm-venv）：
  PY=/root/rivermind-data/uav_rgb/envs/vlm-venv/bin/python
  $PY proto/train_direct_vln.py --mode overfit --out <exp>/overfit
  $PY proto/train_direct_vln.py --mode train --out <exp>
  $PY proto/train_direct_vln.py --mode parallel_ablation --out <exp_suite>

设计原则：
1. 全部默认超参集中在下方配置区；单组训练与多组并行消融共用同一套数据加载、损失与评测逻辑。
2. parallel_ablation 模式先在大显存 GPU 上一次性批量提取冻结主干特征（DINO640 / CLIP224 / CLIP448 / 文本库），
   再以严格锁定的同一组超参数并行启动 E0..E5 六组单因素递进实验，绝不为凑并行数修改任何对比超参。
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from proto import direct_vln as dv  # noqa: E402
from proto import direct_vln_data as dvd  # noqa: E402
from proto.clip_encoder import (  # noqa: E402
    CLIP_VISUAL_DIM,
    DEFAULT_CLIP_DIR,
    DEFAULT_CLIP_MAX_LEN,
    clip_dir_sha256,
    tokenize_clip_instruction,
)
from proto.dino_encoder import DEFAULT_WEIGHTS, DinoV3Encoder  # noqa: E402

# ====================================================================== 配置区
DATA_ROOT = "/root/rivermind-data/uav_rgb"
DEFAULT_TRAIN_ROOT = DATA_ROOT + "/t5-640-batch-20261204-0205/collect_train"
DEFAULT_VAL_ROOT = DATA_ROOT + "/t5-640-batch-20261204-0205/collect_val"
DEFAULT_DAGGER_ROOT = DATA_ROOT + "/t5-640-dagger-20261207/collect_dagger"
DEFAULT_DAGGER_R2_ROOT = DATA_ROOT + "/t5-640-dagger-r2-e8c-20261207"
DEFAULT_E8C_INIT_CKPT = DATA_ROOT + "/exp-direct-clip-tf-ablation-v5-20261207/E8b_v5_tau050/best.pt"
DEFAULT_CACHE_DIR = DATA_ROOT + "/cache/direct-vln-feats-v1"

IMAGE_SIZE = 640              # 原生正方形相机输入尺寸
CLIP_LEN = 16                 # 基线 GRU 的截断窗口长度（复现 16 帧清零问题）
CLIP_STRIDE = 8               # 基线窗口滑动步长
BATCH_CLIPS = 8               # 单步批大小；并行消融与单跑统一保持 8，不因并行缩减
STEPS_PER_EPOCH = 25          # 每轮 25 步 x 8 序列 = 200 轨迹采样（约 2.6 遍训练集），及时捕捉泛化峰值
EPOCHS = 16                   # 16 轮共约 42 遍训练集，配合余弦退火与早停防止小样本背诵
LR = 2e-4                     # AdamW 初始学习率；DINO 与 CLIP 头在该学习率下均稳定收敛
MIN_LR = 2e-5                 # 余弦退火末段学习率
WEIGHT_DECAY = 0.01           # 权重衰减
GRAD_CLIP = 1.0               # 梯度裁剪上限
STOP_LOSS_WEIGHT = 1.0        # STOP 损失总权重
AUX_STOP_POS_WEIGHT = 10.0    # 与 compass.py NEAR_POS_WEIGHT 对齐，使到达区概率稳定在 0.65-0.95 区间
MAX_TRAIN_MINUTES = 32.0      # 单组训练墙钟上限
PATIENCE = 6                  # 早停容忍轮数
MIN_DELTA = 1e-3              # 早停最小提升阈值
OVERFIT_STEPS = 80
OVERFIT_BATCH = 4
SEED = 0                      # 全局随机种子
THREADS = 8
MIN_FREE_GPU_MB = 2000        # 显存门禁
SELECT_METRIC = "action_macro_f1"   # 单跑默认保持旧契约；并行消融统一锁定 combined
PARALLEL_MAX_JOBS = 3         # 非位姿图臂按 3 进程同超参并行，峰值显存 < 8 GiB（遵守 6.11 规范）
PARALLEL_PG_MAX_JOBS = int(os.environ.get("UAVRGB_DIRECT_PG_JOBS", "3"))   # mmap 共享内存下 3 进程同超参并行约 25 GiB / 32 GiB 显存
NAV_BALANCED_PRIOR = (0.90, 1.05, 1.025, 1.025)   # 均衡动作先验，防止 DAgger 高频转向标签叠加 1.8x 转向偏置压垮 FORWARD_SLOW
PREV_ACTION_DROPOUT = 0.35    # 训练期以 35% 概率将 prev_action 置为 PREV_ACTION_NONE(4)，抑制 Teacher-Forcing 自回归惯性依赖

# 同超参单因素递进消融表：相邻两臂只变动一个算法或数据自变量，其余超参全部锁定在 PARALLEL_LOCKED_ARGS
PARALLEL_LOCKED_ARGS = {
    "seed": SEED,
    "batch_size": BATCH_CLIPS,
    "steps_per_epoch": STEPS_PER_EPOCH,
    "epochs": EPOCHS,
    "patience": PATIENCE,
    "lr": LR,
    "weight_decay": WEIGHT_DECAY,
    "grad_clip": GRAD_CLIP,
    "action_weighting": "nav_balanced",
    "select_metric": "combined",
}

ABLATION_ARMS = {
    # E0：原版基线锚点（DINOv3 + 75集自建词表 + 16帧清零 GRU + 固定0.5 STOP阈值）
    "E0_dino_gru16": {
        "backbone": "dino", "clip_image_size": 224, "temporal_arch": "gru", "temporal_layers": 1,
        "full_episode": False, "aux_supervision": False, "calibrate_stop": False,
        "use_dagger": False, "use_paraphrases": False,
    },
    # E1：单因素替换视觉语言表示为冻结 CLIP(224, 7x7) + 完整 BPE 词元与终点门控空间融合（检验语言盲区根因）
    "E1_clip224_gru16": {
        "backbone": "clip", "clip_image_size": 224, "temporal_arch": "gru", "temporal_layers": 1,
        "full_episode": False, "aux_supervision": False, "calibrate_stop": False,
        "use_dagger": False, "use_paraphrases": False,
    },
    # E2：单因素替换 16帧清零 GRU 为 4层全轨迹因果 ALiBi Transformer（检验长程失忆与 >16步摆头根因）
    "E2_clip224_causal_tf": {
        "backbone": "clip", "clip_image_size": 224, "temporal_arch": "causal_transformer", "temporal_layers": 4,
        "full_episode": True, "aux_supervision": False, "calibrate_stop": False,
        "use_dagger": False, "use_paraphrases": False,
    },
    # E3：单因素扩大视觉输入至 448x448（14x14=196 空间 patch，4倍空间密度，检验远距小目标感知增益）
    "E3_clip448_causal_tf": {
        "backbone": "clip", "clip_image_size": 448, "temporal_arch": "causal_transformer", "temporal_layers": 4,
        "full_episode": True, "aux_supervision": False, "calibrate_stop": False,
        "use_dagger": False, "use_paraphrases": False,
    },
    # E4：单因素加入训练期稠密方位/逼近度辅助监督与验证集首越界 STOP 阈值校准（解决 STOP 0/13 与早停冲突）
    "E4_clip448_causal_tf_auxstop": {
        "backbone": "clip", "clip_image_size": 448, "temporal_arch": "causal_transformer", "temporal_layers": 4,
        "full_episode": True, "aux_supervision": True, "calibrate_stop": True,
        "use_dagger": False, "use_paraphrases": False,
    },
    # E5：单因素加入同航线池 45集 DAgger 偏航纠错轨迹与路由多句式同义指令（解决闭环自主纠错与新句式泛化）
    "E5_clip448_causal_tf_auxstop_dagger": {
        "backbone": "clip", "clip_image_size": 448, "temporal_arch": "causal_transformer", "temporal_layers": 4,
        "struct_dim": 48, "fusion_layers": 1, "full_episode": True, "aux_supervision": True, "calibrate_stop": True,
        "use_dagger": True, "use_paraphrases": True, "use_pose_graph": False,
    },
    # E6a：严格同网络结构（4.80M 参数），单因素加入跨房间测地位姿图因果轨迹联合训练（突破隔墙遮挡与房间拓扑瓶颈）
    "E6a_clip448_causal_tf_posegraph": {
        "backbone": "clip", "clip_image_size": 448, "temporal_arch": "causal_transformer", "temporal_layers": 4,
        "struct_dim": 48, "fusion_layers": 1, "full_episode": True, "aux_supervision": True, "calibrate_stop": True,
        "use_dagger": True, "use_paraphrases": True, "use_pose_graph": True,
    },
    # E6b：在多房间覆盖充足前提下解锁完整 256 维房间结构瓶颈与双层跨模态交互
    "E6b_clip448_deepfusion_posegraph": {
        "backbone": "clip", "clip_image_size": 448, "temporal_arch": "causal_transformer", "temporal_layers": 4,
        "struct_dim": 256, "fusion_layers": 2, "full_episode": True, "aux_supervision": True, "calibrate_stop": True,
        "use_dagger": True, "use_paraphrases": True, "use_pose_graph": True,
    },
    # E6：单因素验证 Goal-FiLM 全局句义注入 + 帧级/时序解耦到达头（不使用位姿图，零 839992 样本，检验纯架构提升）
    "E6_clip448_goal_film": {
        "backbone": "clip", "clip_image_size": 448, "temporal_arch": "causal_transformer", "temporal_layers": 4,
        "struct_dim": 48, "fusion_layers": 1, "goal_film": True, "full_episode": True,
        "aux_supervision": True, "calibrate_stop": True,
        "use_dagger": True, "use_paraphrases": True, "use_pose_graph": False, "pg_contrastive": False,
    },
    # E7a：单因素加入 1:1:1 同位姿多目标对比边际损失与同近景真假目标 STOP 对比（严格保持 48 维单层融合同参数规模）
    "E7a_clip448_posegraph_48d": {
        "backbone": "clip", "clip_image_size": 448, "temporal_arch": "causal_transformer", "temporal_layers": 4,
        "struct_dim": 48, "fusion_layers": 1, "goal_film": True, "full_episode": True,
        "aux_supervision": True, "calibrate_stop": True,
        "use_dagger": True, "use_paraphrases": True, "use_pose_graph": True, "pg_contrastive": True,
    },
    # E7b：完整端到端方案（CLIP-448 + 双层 256维 Goal-FiLM 融合 + 4层因果 ALiBi Transformer + 同位姿多目标对比与解耦停机）
    "E7b_clip448_deep_contrastive_vln": {
        "backbone": "clip", "clip_image_size": 448, "temporal_arch": "causal_transformer", "temporal_layers": 4,
        "struct_dim": 256, "fusion_layers": 2, "goal_film": True, "full_episode": True,
        "aux_supervision": True, "calibrate_stop": True,
        "use_dagger": True, "use_paraphrases": True, "use_pose_graph": True, "pg_contrastive": True,
    },
    # E8a：4 层全词元图文联合自注意力融合器（不使用位姿图，零 839992 样本，单因素检验联合注意力与自适应分位停机校准）
    "E8a_clip448_joint_fusion_traj": {
        "backbone": "clip", "clip_image_size": 448, "temporal_arch": "causal_transformer", "temporal_layers": 4,
        "fusion_layers": 4, "joint_fusion": True, "full_episode": True,
        "aux_supervision": True, "calibrate_stop": True,
        "use_dagger": True, "use_paraphrases": True, "use_pose_graph": False, "pg_gpu_warmup_steps": 0,
    },
    # E8b：本文高精度端到端模型（CLIP-448 + 4层全词元联合注意力 + GPU连续米级方位/同图异目标预对齐 + 4层因果ALiBi Transformer + 验证集高精确率停机门限）
    "E8b_clip448_joint_grounded_vln": {
        "backbone": "clip", "clip_image_size": 448, "temporal_arch": "causal_transformer", "temporal_layers": 4,
        "fusion_layers": 4, "joint_fusion": True, "full_episode": True,
        "aux_supervision": True, "calibrate_stop": True,
        "use_dagger": True, "use_paraphrases": True, "use_pose_graph": True, "pg_gpu_warmup_steps": 5600,
    },
    # E8c：同上架构，使用与 E0 基线完全一致的标准 0.50（logit>=0）零调参停机门限（高召回峰值模型）
    "E8c_clip448_joint_grounded_tau050": {
        "backbone": "clip", "clip_image_size": 448, "temporal_arch": "causal_transformer", "temporal_layers": 4,
        "fusion_layers": 4, "joint_fusion": True, "full_episode": True,
        "aux_supervision": True, "calibrate_stop": False,
        "use_dagger": True, "use_paraphrases": True, "use_pose_graph": True, "pg_gpu_warmup_steps": 5600,
    },
    # E9a：单因素加入 E8c 第二轮在线闭环恢复 DAgger 轨迹（保持与 E8c 完全一致的损失权重与 tau=0.50）
    "E9a_clip448_e8c_online_dagger_r2": {
        "backbone": "clip", "clip_image_size": 448, "temporal_arch": "causal_transformer", "temporal_layers": 4,
        "fusion_layers": 4, "joint_fusion": True, "full_episode": True,
        "aux_supervision": True, "calibrate_stop": False,
        "use_dagger": True, "use_dagger_r2": True, "use_paraphrases": True,
        "use_pose_graph": True, "pg_gpu_warmup_steps": 5600,
        "corner_focus": False, "pg_spatial_only": False, "init_from_e8c": False,
    },
    # E9b：在 E9a 基础上单因素启用窄角防擦碰监督（解耦 T=1 45° 宽桶前飞偏置 + 视觉净空头 + 近墙/纠错难例加权 + 连续转向防回摆边际）
    "E9b_clip448_e8c_dagger_r2_corner_focus": {
        "backbone": "clip", "clip_image_size": 448, "temporal_arch": "causal_transformer", "temporal_layers": 4,
        "fusion_layers": 4, "joint_fusion": True, "full_episode": True,
        "aux_supervision": True, "calibrate_stop": False,
        "use_dagger": True, "use_dagger_r2": True, "use_paraphrases": True,
        "use_pose_graph": True, "pg_gpu_warmup_steps": 5600,
        "corner_focus": True, "pg_spatial_only": True, "init_from_e8c": False,
    },
    # E9c：直接从 E8c 收敛权重热启动执行第二轮在线闭环 DAgger + 窄角防擦碰微调（严格锁定同一组 PARALLEL_LOCKED_ARGS 超参）
    "E9c_clip448_e8c_warmstart_dagger_r2": {
        "backbone": "clip", "clip_image_size": 448, "temporal_arch": "causal_transformer", "temporal_layers": 4,
        "fusion_layers": 4, "joint_fusion": True, "full_episode": True,
        "aux_supervision": True, "calibrate_stop": False,
        "use_dagger": True, "use_dagger_r2": True, "use_paraphrases": True,
        "use_pose_graph": True, "pg_gpu_warmup_steps": 0,
        "corner_focus": True, "pg_spatial_only": True, "init_from_e8c": True,
    },
    # E10a：P0 数据/标签/泄漏根因清洗对照臂（剔除 839992 位姿图泄漏 + 真像素翻转特征 + 视场内 STOP=1 + 纯测地监督 + 协议匹配停机校准）
    "E10a_clip448_p0_clean_control": {
        "backbone": "clip", "clip_image_size": 448, "temporal_arch": "causal_transformer", "temporal_layers": 4,
        "fusion_layers": 4, "joint_fusion": True, "full_episode": True,
        "aux_supervision": True, "calibrate_stop": True,
        "use_dagger": True, "use_dagger_r2": True, "use_paraphrases": True,
        "use_pose_graph": True, "pg_gpu_warmup_steps": 4000,
        "corner_focus": False, "pg_spatial_only": False, "dual_stream": False,
        "subgoal_focus": False, "use_onboard_student": False,
    },
    # E10b（路线 B）：单 PyTorch 双流物理正交解耦 DirectVLN-v2（起止双短语去伪热点 + 无污染因果差分 + 无语言三扇区净空门控 + 软进度2步停机校准）
    "E10b_clip448_dualstream_v2": {
        "backbone": "clip", "clip_image_size": 448, "temporal_arch": "causal_transformer", "temporal_layers": 4,
        "fusion_layers": 4, "joint_fusion": True, "full_episode": True,
        "aux_supervision": True, "calibrate_stop": True,
        "use_dagger": True, "use_dagger_r2": True, "use_paraphrases": True,
        "use_pose_graph": True, "pg_gpu_warmup_steps": 4000,
        "corner_focus": True, "pg_spatial_only": True, "dual_stream": True,
        "subgoal_focus": False, "use_onboard_student": False,
    },
    # E10c（路线 A）：全机载零特权双层耦合（高层 DirectVLN-v2 专精绕墙测地子目标与软进度到达选模 + 底层 46K 双帧光流与三扇区深度安全飞控器）
    "E10c_clip448_geosubgoal_onboard": {
        "backbone": "clip", "clip_image_size": 448, "temporal_arch": "causal_transformer", "temporal_layers": 4,
        "fusion_layers": 4, "joint_fusion": True, "full_episode": True,
        "aux_supervision": True, "calibrate_stop": True,
        "use_dagger": True, "use_dagger_r2": True, "use_paraphrases": True,
        "use_pose_graph": True, "pg_gpu_warmup_steps": 4000,
        "corner_focus": True, "pg_spatial_only": True, "dual_stream": True,
        "subgoal_focus": True, "use_onboard_student": True,
    },
}
# ==============================================================================


def utc_now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def sha256_file(path: str, chunk_bytes: int = 1 << 20) -> str:
    import hashlib
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: str, payload) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def append_jsonl(path: str, payload) -> None:
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        handle.flush()


def prepare_out_dir(path: str, *, allow_existing: bool, protected=()) -> str:
    path = os.path.abspath(path)
    if os.path.exists(path) and not os.path.isdir(path):
        raise SystemExit(f"输出路径不是目录：{path}")
    if os.path.isdir(path):
        entries = sorted(os.listdir(path))
        if entries and not allow_existing:
            raise SystemExit(f"输出目录已存在且非空，请换新目录：{path}")
        blocked = [name for name in protected if os.path.exists(os.path.join(path, name))]
        if blocked:
            raise SystemExit(f"输出目录已有 {blocked[0]}，拒绝覆盖：{path}")
    os.makedirs(path, exist_ok=True)
    return path


def nvidia_used_mb() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL)
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


def gpu_snapshot(require_free_mb: int) -> dict:
    if not torch.cuda.is_available():
        raise SystemExit("要求 CUDA，但 torch.cuda.is_available()=False")
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    snapshot = {
        "device": torch.cuda.get_device_name(0),
        "total_mb": round(total_bytes / 2 ** 20),
        "free_mb_at_start": round(free_bytes / 2 ** 20),
        "used_mb_at_start": nvidia_used_mb(),
        "min_free_gate_mb": require_free_mb,
    }
    if snapshot["free_mb_at_start"] < require_free_mb:
        raise SystemExit(f"空闲显存 {snapshot['free_mb_at_start']} MB < 门禁 {require_free_mb} MB")
    return snapshot


def env_snapshot() -> dict:
    info = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "numpy": np.__version__,
        "hostname": os.uname().nodename,
    }
    try:
        import transformers
        info["transformers"] = transformers.__version__
    except Exception:
        info["transformers"] = None
    return info


def git_provenance() -> dict:
    try:
        head = subprocess.check_output(
            ["git", "-C", ROOT, "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(
            ["git", "-C", ROOT, "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL).strip())
        return {"head": head, "dirty_worktree": dirty}
    except Exception as exc:
        return {"head": None, "dirty_worktree": None, "error": str(exc)}


def class_weights_from_counts(counts: dict, num_actions: int = 4, *, mode: str = "inverse") -> list[float]:
    values = np.asarray([counts[dv.ACTION_NAMES[i]] for i in range(num_actions)], dtype=np.float64)
    total = values.sum()
    if total <= 0 or (values == 0).any():
        raise SystemExit(f"训练集动作类别统计非法：{counts}")
    if mode == "nav_balanced":
        weights = np.asarray(NAV_BALANCED_PRIOR[:num_actions], dtype=np.float64)
        return [float(w) for w in (weights / weights.mean())]
    weights = total / (num_actions * values)
    if mode == "sqrt_inverse":
        weights = np.sqrt(weights)
    elif mode != "inverse":
        raise ValueError(f"Unknown action weighting: {mode}")
    weights = weights / weights.mean()
    return [float(w) for w in weights]


def pos_weight_from_stops(stats: dict, *, aux_mode: bool = False) -> float:
    if aux_mode:
        return float(AUX_STOP_POS_WEIGHT)
    positives = stats["stop_positive"]
    negatives = stats["stop_negative"]
    if positives <= 0:
        raise SystemExit("训练集没有 STOP 正例")
    return float(negatives / positives)


def selection_score(metrics: dict, metric: str) -> float | None:
    macro_f1 = (metrics.get("action") or {}).get("macro_f1")
    stop_auc = (metrics.get("stop") or {}).get("auc")
    if metric == "action_macro_f1":
        return None if macro_f1 is None else float(macro_f1)
    if metric == "stop_auc":
        return None if stop_auc is None else float(stop_auc)
    if metric == "combined":
        if metrics.get("use_onboard_student"):
            sub_f1 = (metrics.get("subgoal") or {}).get("macro_f1")
            primary_f1 = sub_f1 if sub_f1 is not None else macro_f1
        else:
            primary_f1 = macro_f1
        if primary_f1 is None or stop_auc is None:
            return None
        return 0.5 * float(primary_f1) + 0.5 * float(stop_auc)
    raise ValueError(f"Unknown select metric: {metric}")


def label_stats(episodes: list[dvd.Episode]) -> dict:
    actions = np.concatenate([ep.actions for ep in episodes]) if episodes else np.zeros(0, dtype=np.int64)
    stops = np.concatenate([ep.stops for ep in episodes]) if episodes else np.zeros(0, dtype=np.float32)
    goal_stops = np.concatenate([ep.Goal_stops for ep in episodes]) if episodes else np.zeros(0, dtype=np.float32)
    counts = {dv.ACTION_NAMES[i]: int((actions == i).sum()) for i in range(len(dv.ACTION_NAMES))}
    frames = int(actions.size)
    positives = int(stops.sum())
    return {
        "episodes": len(episodes),
        "frames": frames,
        "action_counts": counts,
        "action_rates": {name: (count / frames if frames else None) for name, count in counts.items()},
        "stop_positive": positives,
        "stop_negative": frames - positives,
        "stop_positive_rate": (positives / frames if frames else None),
        "goal_stop_positive": int(goal_stops.sum()),
        "episode_length_min": int(min(len(ep) for ep in episodes)) if episodes else 0,
        "episode_length_max": int(max(len(ep) for ep in episodes)) if episodes else 0,
    }


def attach_tokens_for_backbone(episodes: list[dvd.Episode], vocab: list[str], backbone: str,
                               max_len: int, clip_dir: str) -> None:
    for ep in episodes:
        if backbone == "clip":
            ep.token_ids = tokenize_clip_instruction(ep.text, max_len, clip_dir)
        else:
            ep.token_ids = dv.encode_instruction(ep.text, vocab, max_len)


def _decode_one_png(path: str) -> torch.Tensor:
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        if rgb.size != (IMAGE_SIZE, IMAGE_SIZE):
            raise SystemExit(f"帧尺寸不是 {IMAGE_SIZE}：{path} size={rgb.size}")
        array = np.array(rgb, dtype=np.uint8, copy=True)
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def load_frames(episodes: list[dvd.Episode], threads: int, tag: str) -> list[torch.Tensor]:
    store = []
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=threads) as pool:
        for ep in episodes:
            store.append(torch.stack(list(pool.map(_decode_one_png, ep.frame_files))))
    gib = sum(int(t.numel()) for t in store) / 2 ** 30
    print(f"[data] {tag} 常驻 {len(store)} 集 / {gib:.2f} GiB，{time.monotonic() - started:.1f}s", flush=True)
    return store


class AuxSupervisionHeads(nn.Module):
    """仅训练期使用的稠密空间-进度辅助头：驱动视觉融合与因果状态学习目标方向、逼近度与避障余量。"""

    def __init__(self, model_dim: int = 256):
        super().__init__()
        self.fused_bearing = nn.Linear(model_dim, 8)
        self.fused_goal_vec = nn.Linear(model_dim, 2)
        self.fused_log_path = nn.Linear(model_dim, 1)
        self.fused_clear = nn.Linear(model_dim, 1)
        self.temp_bearing = nn.Linear(model_dim, 8)
        self.temp_sincos = nn.Linear(model_dim, 2)
        self.temp_close = nn.Linear(model_dim, 1)
        self.temp_clear = nn.Linear(model_dim, 1)

    def pg_metric_loss(self, fused_flat: torch.Tensor, pg_batch: dict) -> torch.Tensor:
        """参考 compass.py：米级目标相对向量与对数剩余路径随目标连续变化，迅速打破离散三分类鞍点。"""
        loss_bf = F.cross_entropy(self.fused_bearing(fused_flat), pg_batch["bearings"].squeeze(1))
        loss_gv = F.smooth_l1_loss(self.fused_goal_vec(fused_flat), pg_batch["goal_vec"])
        loss_lp = F.smooth_l1_loss(self.fused_log_path(fused_flat).squeeze(-1), pg_batch["log_path"])
        return loss_bf + 1.2 * loss_gv + 0.8 * loss_lp

    def loss(self, out: dict, batch: dict, valid: torch.Tensor) -> torch.Tensor:
        dev = out["temporal"].device
        fused = out["fused"].float().reshape(-1, out["fused"].shape[-1])[valid]
        temp = out["temporal"].float().reshape(-1, out["temporal"].shape[-1])[valid]
        bearings = batch["bearings"].reshape(-1).to(dev)[valid]
        sincos = batch["sincos"].reshape(-1, 2).to(dev)[valid]
        closeness = batch["closeness"].reshape(-1).to(dev)[valid]
        clearance = batch["clearance"].reshape(-1).to(dev)[valid]

        has_bin = bearings.ne(dvd.UNKNOWN_BEARING)
        loss_bf = F.cross_entropy(self.fused_bearing(fused)[has_bin], bearings[has_bin]) if has_bin.any() else temp.sum() * 0.0
        loss_bt = F.cross_entropy(self.temp_bearing(temp)[has_bin], bearings[has_bin]) if has_bin.any() else temp.sum() * 0.0
        loss_sc = F.smooth_l1_loss(self.temp_sincos(temp), sincos)
        loss_cl = F.mse_loss(torch.sigmoid(self.temp_close(temp).squeeze(-1)), closeness)
        loss_cr = F.smooth_l1_loss(torch.sigmoid(self.temp_clear(temp).squeeze(-1)), clearance)
        loss_cf = F.smooth_l1_loss(torch.sigmoid(self.fused_clear(fused).squeeze(-1)), clearance)
        return 0.35 * (loss_bf + loss_bt) + 0.50 * loss_sc + 0.65 * loss_cl + 0.30 * (loss_cr + loss_cf)


def build_clip_index(episodes: list[dvd.Episode], clip_len: int, stride: int) -> list[tuple[int, int]]:
    clips = []
    for index, ep in enumerate(episodes):
        length = len(ep)
        if length <= clip_len:
            clips.append((index, 0))
            continue
        starts = list(range(0, length - clip_len + 1, stride))
        if starts[-1] != length - clip_len:
            starts.append(length - clip_len)
        clips.extend((index, s) for s in starts)
    return clips


def _pick_episode_text(ep: dvd.Episode, rng: random.Random, use_paraphrases: bool) -> str:
    if use_paraphrases and len(ep.paraphrases) > 1:
        return ep.paraphrases[rng.randrange(len(ep.paraphrases))]
    return ep.text


def _stack_text_pack(texts: list[str], text_bank: dict) -> dict[str, torch.Tensor]:
    entries = [text_bank[t] for t in texts]
    pack = {
        "word_raw": torch.stack([e["word_raw"] for e in entries]).float(),
        "word_aligned": torch.stack([e["word_aligned"] for e in entries]).float(),
        "eos_aligned": torch.stack([e["eos_aligned"] for e in entries]).float(),
        "token_mask": torch.stack([e["token_mask"] for e in entries]),
    }
    if all("goal_eos_aligned" in e for e in entries):
        pack["goal_eos_aligned"] = torch.stack([e["goal_eos_aligned"] for e in entries]).float()
        pack["start_eos_aligned"] = torch.stack([e["start_eos_aligned"] for e in entries]).float()
        pack["goal_token_mask"] = torch.stack([e["goal_token_mask"] for e in entries])
    return pack


def _swap_left_right_actions(act_t: torch.Tensor) -> torch.Tensor:
    out = act_t.clone()
    out[act_t == 2] = 3
    out[act_t == 3] = 2
    return out


def _mirror_cached_or_rgb(vis_seg: torch.Tensor, act_seg: torch.Tensor,
                          bb_seg: torch.Tensor, sc_seg: torch.Tensor, *,
                          vis_flip_seg: torch.Tensor | None = None,
                          prev_act_seg: torch.Tensor | None = None,
                          sec_seg: torch.Tensor | None = None):
    """对不含左右方位词的样本做零畸变水平镜像增广：严禁直接翻转 3D ViT 缓存特征张量，仅使用真像素翻转缓存或 4D RGB 像素。"""
    can_flip = (vis_flip_seg is not None) or (vis_seg.ndim == 4)
    if not can_flip:
        return vis_seg, act_seg, bb_seg, sc_seg, prev_act_seg, sec_seg
    vis_m = vis_flip_seg if vis_flip_seg is not None else vis_seg.flip(dims=[-1])
    act_m = _swap_left_right_actions(act_seg)
    prev_m = _swap_left_right_actions(prev_act_seg) if prev_act_seg is not None else None
    bb_m = bb_seg.clone()
    valid_b = bb_seg < 8
    bb_m[valid_b] = (8 - bb_seg[valid_b]) % 8
    sc_m = sc_seg.clone()
    sc_m[:, 1] = -sc_m[:, 1]
    sec_m = sec_seg[:, [2, 1, 0]] if sec_seg is not None else None
    return vis_m, act_m, bb_m, sc_m, prev_m, sec_m


def _apply_prev_action_dropout(prev_seg: torch.Tensor, rng: random.Random | None,
                               drop_prob: float) -> torch.Tensor:
    if rng is None or drop_prob <= 0.0:
        return prev_seg
    mask = torch.tensor([rng.random() < drop_prob for _ in range(int(prev_seg.numel()))], dtype=torch.bool)
    return torch.where(mask, torch.full_like(prev_seg, dv.PREV_ACTION_NONE), prev_seg)


def _resolve_sample_tokens(ep: dvd.Episode, chosen_text: str, text_bank: dict | None,
                           backbone: str, vocab: list[str] | None, max_len: int, clip_dir: str) -> torch.Tensor:
    if text_bank is not None and chosen_text in text_bank:
        return torch.tensor(text_bank[chosen_text]["token_ids"], dtype=torch.long)
    if chosen_text == ep.text and ep.token_ids:
        return torch.tensor(ep.token_ids, dtype=torch.long)
    if backbone == "clip":
        return torch.tensor(tokenize_clip_instruction(chosen_text, max_len, clip_dir), dtype=torch.long)
    return torch.tensor(dv.encode_instruction(chosen_text, vocab, max_len), dtype=torch.long)


def collate_sequence_batch(store: list[torch.Tensor], episodes: list[dvd.Episode],
                           samples: list[tuple[int, int, int]], *,
                           flip_store: list[torch.Tensor] | None = None,
                           prev_action_dropout: float = 0.0,
                           use_paraphrases: bool = False, rng: random.Random | None = None,
                           text_bank: dict | None = None, aux_stop_target: bool = False,
                           backbone: str = "dino", vocab: list[str] | None = None,
                           max_len: int = 32, clip_dir: str = DEFAULT_CLIP_DIR) -> dict:
    """统一拼装定长 clip 或变长全轨迹 batch（含零畸变真镜像特征、prev_action、三扇区净空与纯测地辅助标签）。"""
    max_t = max(seg_len for _, _, seg_len in samples)
    feat_tail = store[0].shape[1:]
    vis_batch = torch.zeros((len(samples), max_t, *feat_tail), dtype=store[0].dtype)
    actions = torch.zeros((len(samples), max_t), dtype=torch.long)
    prev_actions = torch.full((len(samples), max_t), dv.PREV_ACTION_NONE, dtype=torch.long)
    stops = torch.zeros((len(samples), max_t), dtype=torch.float32)
    bearings = torch.full((len(samples), max_t), dvd.UNKNOWN_BEARING, dtype=torch.long)
    sincos = torch.zeros((len(samples), max_t, 2), dtype=torch.float32)
    closeness = torch.zeros((len(samples), max_t), dtype=torch.float32)
    clearance = torch.zeros((len(samples), max_t), dtype=torch.float32)
    raw_clearance = torch.full((len(samples), max_t), 1.5, dtype=torch.float32)
    sector_dists = torch.full((len(samples), max_t, 3), 1.5, dtype=torch.float32)
    disagreed = torch.zeros((len(samples), max_t), dtype=torch.float32)
    stop_disagreed = torch.zeros((len(samples), max_t), dtype=torch.float32)
    valid = torch.zeros((len(samples), max_t), dtype=torch.bool)
    texts, token_rows = [], []

    for row_idx, (ep_idx, start, seg_len) in enumerate(samples):
        ep = episodes[ep_idx]
        end = min(len(ep), start + seg_len)
        actual = end - start
        chosen_text = _pick_episode_text(ep, rng, use_paraphrases) if rng is not None else ep.text
        vis_seg = store[ep_idx][start:end]
        vis_flip_seg = flip_store[ep_idx][start:end] if flip_store is not None else None
        act_seg = torch.from_numpy(ep.actions[start:end])
        raw_prev = ep.prev_actions[start:end] if getattr(ep, "prev_actions", np.zeros(0)).size >= end else np.zeros(actual, dtype=np.int64)
        prev_seg = torch.from_numpy(raw_prev)
        bb_seg = torch.from_numpy(ep.bearing_bins[start:end])
        sc_seg = torch.from_numpy(ep.goal_sincos[start:end])
        sec_seg = (torch.from_numpy(ep.sector_dists[start:end])
                   if getattr(ep, "sector_dists", np.zeros((0, 3))).shape[0] >= end
                   else torch.full((actual, 3), 1.5, dtype=torch.float32))
        lower_words = set(dv.tokenize_instruction(chosen_text))
        if rng is not None and not (lower_words & {"left", "right"}) and rng.random() < 0.5:
            vis_seg, act_seg, bb_seg, sc_seg, prev_seg, sec_seg = _mirror_cached_or_rgb(
                vis_seg, act_seg, bb_seg, sc_seg,
                vis_flip_seg=vis_flip_seg, prev_act_seg=prev_seg, sec_seg=sec_seg)

        vis_batch[row_idx, :actual] = vis_seg
        actions[row_idx, :actual] = act_seg
        prev_actions[row_idx, :actual] = _apply_prev_action_dropout(prev_seg, rng, prev_action_dropout)
        stop_arr = ep.Goal_stops if aux_stop_target else ep.stops
        stops[row_idx, :actual] = torch.from_numpy(stop_arr[start:end])
        bearings[row_idx, :actual] = bb_seg
        sincos[row_idx, :actual] = sc_seg
        closeness[row_idx, :actual] = torch.from_numpy(ep.closeness[start:end])
        clearance[row_idx, :actual] = torch.from_numpy(ep.clearance[start:end])
        sector_dists[row_idx, :actual] = sec_seg
        if ep.raw_clearance_m.size >= end:
            raw_clearance[row_idx, :actual] = torch.from_numpy(ep.raw_clearance_m[start:end])
        if ep.disagreed.size >= end:
            disagreed[row_idx, :actual] = torch.from_numpy(ep.disagreed[start:end])
        if ep.stop_disagreed.size >= end:
            stop_disagreed[row_idx, :actual] = torch.from_numpy(ep.stop_disagreed[start:end])
        valid[row_idx, :actual] = True

        texts.append(chosen_text)
        token_rows.append(_resolve_sample_tokens(
            ep, chosen_text, text_bank, backbone, vocab, max_len, clip_dir))

    batch = {
        "visual": vis_batch,
        "tokens": torch.stack(token_rows),
        "actions": actions,
        "prev_actions": prev_actions,
        "stops": stops,
        "bearings": bearings,
        "sincos": sincos,
        "closeness": closeness,
        "clearance": clearance,
        "raw_clearance": raw_clearance,
        "sector_dists": sector_dists,
        "disagreed": disagreed,
        "stop_disagreed": stop_disagreed,
        "valid": valid,
    }
    if text_bank is not None and backbone == "clip":
        batch["text_pack"] = _stack_text_pack(texts, text_bank)
    return batch


def collate_pose_graph_contrastive(pg_sampler, rng: random.Random, text_bank: dict,
                                   count: int = 32) -> dict:
    """打包 32 个同位姿多目标对比样本（仅使用真像素翻转缓存做无畸变镜像）。"""
    items = pg_sampler.sample_contrastive_items(rng, target_count=count)
    vis_rows, act_rows, stop_rows, bb_rows, sc_rows, cl_rows, sec_rows, tok_rows, texts = [], [], [], [], [], [], [], [], []
    for it in items:
        vis_s = it["visual"]
        vis_f = it.get("visual_flip")
        act_s = torch.tensor([it["action"]], dtype=torch.long)
        bb_s = torch.tensor([it["bearing"]], dtype=torch.long)
        sc_s = torch.tensor([it["sincos"]], dtype=torch.float32)
        sec_s = it.get("sector_dists", torch.full((1, 3), 1.5, dtype=torch.float32))
        words = set(dv.tokenize_instruction(it["text"]))
        if not (words & {"left", "right"}) and rng.random() < 0.5:
            vis_s, act_s, bb_s, sc_s, _, sec_s = _mirror_cached_or_rgb(
                vis_s, act_s, bb_s, sc_s, vis_flip_seg=vis_f, sec_seg=sec_s)
        vis_rows.append(vis_s)
        act_rows.append(act_s)
        stop_rows.append(torch.tensor([it["stop"]], dtype=torch.float32))
        bb_rows.append(bb_s)
        sc_rows.append(sc_s)
        cl_rows.append(torch.tensor([it["closeness"]], dtype=torch.float32))
        sec_rows.append(sec_s)
        texts.append(it["text"])
        tok_rows.append(torch.tensor(text_bank[it["text"]]["token_ids"], dtype=torch.long))
    return {
        "visual": torch.stack(vis_rows),
        "tokens": torch.stack(tok_rows),
        "text_pack": _stack_text_pack(texts, text_bank),
        "actions": torch.stack(act_rows),
        "prev_actions": torch.full((len(items), 1), dv.PREV_ACTION_NONE, dtype=torch.long),
        "stops": torch.stack(stop_rows),
        "bearings": torch.stack(bb_rows),
        "sincos": torch.stack(sc_rows),
        "closeness": torch.stack(cl_rows),
        "clearance": torch.full((len(items), 1), 0.65, dtype=torch.float32),
        "sector_dists": torch.stack(sec_rows),
        "valid": torch.ones((len(items), 1), dtype=torch.bool),
    }
def _pack_pg_items(items: list[dict], text_bank: dict) -> dict:
    """保持同位姿三元组与同近景真假对的图像严格逐像素一致（不做独立随机镜像）。"""
    texts = [it["text"] for it in items]
    return {
        "visual": torch.stack([it["visual"] for it in items]),
        "tokens": torch.stack([torch.tensor(text_bank[t]["token_ids"], dtype=torch.long) for t in texts]),
        "text_pack": _stack_text_pack(texts, text_bank),
        "actions": torch.tensor([[it["action"]] for it in items], dtype=torch.long),
        "stops": torch.tensor([[it["stop"]] for it in items], dtype=torch.float32),
        "bearings": torch.tensor([[it["bearing"]] for it in items], dtype=torch.long),
        "sincos": torch.tensor([[it["sincos"]] for it in items], dtype=torch.float32),
        "closeness": torch.tensor([[it["closeness"]] for it in items], dtype=torch.float32),
        "clearance": torch.full((len(items), 1), 0.65, dtype=torch.float32),
        "valid": torch.ones((len(items), 1), dtype=torch.bool),
    }


def _triplet_margin_loss(trip_logits: torch.Tensor, margin: float = 1.0) -> torch.Tensor:
    """对同一位姿图上的 (FORWARD=1, LEFT=2, RIGHT=3) 三条异目标指令同时施加样本内与跨指令边际损失。"""
    intra_f = F.relu(margin - (trip_logits[:, 0, 1:2] - trip_logits[:, 0, [0, 2, 3]])).mean()
    intra_l = F.relu(margin - (trip_logits[:, 1, 2:3] - trip_logits[:, 1, [0, 1, 3]])).mean()
    intra_r = F.relu(margin - (trip_logits[:, 2, 3:4] - trip_logits[:, 2, [0, 1, 2]])).mean()
    cross_f = F.relu(margin - (trip_logits[:, 0:1, 1] - trip_logits[:, [1, 2], 1])).mean()
    cross_l = F.relu(margin - (trip_logits[:, 1:2, 2] - trip_logits[:, [0, 2], 2])).mean()
    cross_r = F.relu(margin - (trip_logits[:, 2:3, 3] - trip_logits[:, [0, 1], 3])).mean()
    return (intra_f + intra_l + intra_r + cross_f + cross_l + cross_r) / 6.0


def _compute_pg_contrastive_loss(model: dv.DirectVLN, pg_sampler, rng: random.Random,
                                 text_bank: dict, aux_heads: AuxSupervisionHeads | None) -> torch.Tensor:
    """多房间同位姿对比监督：训练空间-语言转向与帧级真假目标停机头，绝不污染 T=1 时序停机头。"""
    triplets, near_pairs = pg_sampler.sample_balanced_contrastive_batch(rng, num_triplets=48, num_near_pairs=16)
    n_trip = len(triplets)
    pg_batch = _pack_pg_items([*triplets, *near_pairs], text_bank)
    pg_out = _forward_batch(model, pg_batch, True)
    act_logits = pg_out["action_logits"][:, 0].float()
    vis_stop = model.visual_stop_logit(pg_out["fused"])[:, 0].float()
    dev = act_logits.device

    trip_targets = pg_batch["actions"][:n_trip, 0].to(dev)
    ce_trip = F.cross_entropy(act_logits[:n_trip], trip_targets)
    margin_trip = _triplet_margin_loss(act_logits[:n_trip].view(-1, 3, 4))
    far_stop = F.binary_cross_entropy_with_logits(vis_stop[:n_trip], torch.zeros_like(vis_stop[:n_trip]))
    near_vis = vis_stop[n_trip:].view(-1, 2)
    near_bce = F.binary_cross_entropy_with_logits(vis_stop[n_trip:], pg_batch["stops"][n_trip:, 0].to(dev))
    near_margin = F.relu(1.5 - (near_vis[:, 0] - near_vis[:, 1])).mean()
    valid_all = pg_batch["valid"].reshape(-1).to(dev)
    aux_pg = aux_heads.loss(pg_out, pg_batch, valid_all) if aux_heads is not None else ce_trip * 0.0
    return ce_trip + 0.85 * margin_trip + 0.45 * (far_stop + near_bce + 0.5 * near_margin) + 0.45 * aux_pg


def _dest_gate_word_loss(model: dv.DirectVLN, text_pack: dict | None, ref: torch.Tensor) -> torch.Tensor:
    """用零特权 BPE 切分出的终点词掩码直接监督 dest_gate，消除对起点家具与停用词的误锁死。"""
    if text_pack is None or "goal_token_mask" not in text_pack:
        return ref.sum() * 0.0
    gate_logits = getattr(getattr(model, "fusion", None), "last_gate_logits", None)
    if gate_logits is None:
        return ref.sum() * 0.0
    target_mask = text_pack["goal_token_mask"].to(device=gate_logits.device, dtype=torch.float32)
    if target_mask.shape != gate_logits.shape:
        return ref.sum() * 0.0
    denom = target_mask.sum(dim=-1, keepdim=True)
    has_g = (denom.squeeze(-1) > 0.5)
    if not bool(has_g.any()):
        return ref.sum() * 0.0
    q = target_mask[has_g] / denom[has_g].clamp(min=1.0)
    log_p = F.log_softmax(gate_logits[has_g].float(), dim=-1)
    return -(q * log_p).sum(dim=-1).mean()


def _pg_subgoal_progress_loss(model: dv.DirectVLN, pg_out: dict,
                              pg_batch: dict) -> tuple[torch.Tensor, float, float]:
    """在多房间同位姿双目标对上直接监督机载 subgoal_head(8桶测地方位+同图异目标边际) 与 progress_head。"""
    temp_flat = pg_out["temporal"][:, 0].float()
    sub_logits = model.predict_subgoal_logits(temp_flat)
    prog_logit = model.predict_progress_logit(temp_flat)
    if sub_logits is None or prog_logit is None:
        return temp_flat.sum() * 0.0, 0.0, 0.0
    bb = pg_batch["bearings"][:, 0]
    has_b = bb < 8
    loss_sub = (F.cross_entropy(sub_logits[has_b], bb[has_b], label_smoothing=0.05)
                if bool(has_b.any()) else temp_flat.sum() * 0.0)
    k = int(pg_batch["pair_count"].item())
    z1, z2 = sub_logits[:k], sub_logits[k:]
    b1, b2 = bb[:k].clamp(0, 7), bb[k:].clamp(0, 7)
    diff_b = ((bb[:k] < 8) & (bb[k:] < 8) & (b1 != b2)).float()
    s1 = z1.gather(1, b1.unsqueeze(1)).squeeze(1) - z2.gather(1, b1.unsqueeze(1)).squeeze(1)
    s2 = z2.gather(1, b2.unsqueeze(1)).squeeze(1) - z1.gather(1, b2.unsqueeze(1)).squeeze(1)
    sub_pair_margin = ((F.relu(1.0 - s1) + F.relu(1.0 - s2)) * diff_b).sum() / diff_b.sum().clamp(min=1.0)
    loss_prog = F.smooth_l1_loss(torch.sigmoid(prog_logit), pg_batch["closeness"][:, 0].float())

    preds_b = sub_logits.detach().argmax(-1)
    sub_acc = float((preds_b[has_b] == bb[has_b]).float().mean()) if bool(has_b.any()) else 0.0
    both_b = float((((preds_b[:k] == b1) & (preds_b[k:] == b2)).float() * diff_b).sum() / diff_b.sum().clamp(min=1.0))
    return (0.95 * loss_sub + 0.55 * sub_pair_margin + 0.75 * loss_prog), sub_acc, both_b


def _pg_stop_contrast_loss(vis_stop: torch.Tensor, stops: torch.Tensor, k: int) -> torch.Tensor:
    stop_bce = F.binary_cross_entropy_with_logits(vis_stop, stops, pos_weight=vis_stop.new_tensor(9.0))
    s1, s2 = stops[:k], stops[k:]
    pos_first = (s1 > 0.5) & (s2 < 0.5)
    pos_second = (s2 > 0.5) & (s1 < 0.5)
    m1 = F.relu(2.2 - (vis_stop[:k] - vis_stop[k:])) * pos_first.float()
    m2 = F.relu(2.2 - (vis_stop[k:] - vis_stop[:k])) * pos_second.float()
    denom = (pos_first.float().sum() + pos_second.float().sum()).clamp(min=1.0)
    return stop_bce + 0.55 * ((m1.sum() + m2.sum()) / denom)


def _pg_dual_extra_loss(model: dv.DirectVLN, pg_out: dict, pg_batch: dict) -> tuple[torch.Tensor, float, float]:
    ref = pg_out["fused"]
    if not getattr(model.config, "dual_stream", False):
        return ref.sum() * 0.0, 0.0, 0.0
    loss_gate = _dest_gate_word_loss(model, pg_batch.get("text_pack"), ref)
    sub_prog_loss, sub_acc, sub_both = _pg_subgoal_progress_loss(model, pg_out, pg_batch)
    pred_sec = model.predict_sector_dists(pg_out["fused"])
    if pred_sec is None or "sector_dists" not in pg_batch:
        return (0.35 * loss_gate + sub_prog_loss), sub_acc, sub_both
    loss_sec = F.smooth_l1_loss(pred_sec, pg_batch["sector_dists"].to(pred_sec.device))
    return (0.35 * loss_gate + 0.45 * loss_sec + sub_prog_loss), sub_acc, sub_both


def _gpu_pg_step_loss(model: dv.DirectVLN, aux_heads: AuxSupervisionHeads | None,
                      pg_batch: dict) -> tuple[torch.Tensor, float, float]:
    """GPU 常驻同位姿双目标对损失：同时监督动作/方位对比边际、同图真假到达对比与无语言三扇区净空。"""
    pg_out = model.forward_cached(pg_batch["visual"], None, pg_batch["text_pack"])
    act_logits = pg_out["action_logits"][:, 0].float()
    vis_stop = model.visual_stop_logit(pg_out["fused"])[:, 0].float()
    fused_flat = pg_out["fused"][:, 0].float()
    acts = pg_batch["actions"][:, 0]
    stops = pg_batch["stops"][:, 0]

    pg_act_w = act_logits.new_tensor(NAV_BALANCED_PRIOR)
    act_ce = F.cross_entropy(act_logits, acts, weight=pg_act_w)
    k = int(pg_batch["pair_count"].item())
    z1, z2 = act_logits[:k], act_logits[k:]
    a1, a2 = acts[:k], acts[k:]
    diff = (a1 != a2).float()
    s1_own = z1.gather(1, a1.unsqueeze(1)).squeeze(1)
    s2_on_a1 = z2.gather(1, a1.unsqueeze(1)).squeeze(1)
    s2_own = z2.gather(1, a2.unsqueeze(1)).squeeze(1)
    s1_on_a2 = z1.gather(1, a2.unsqueeze(1)).squeeze(1)
    pair_margin = ((F.relu(1.0 - (s1_own - s2_on_a1)) + F.relu(1.0 - (s2_own - s1_on_a2))) * diff).sum() / diff.sum().clamp(min=1.0)
    stop_loss = _pg_stop_contrast_loss(vis_stop, stops, k)
    metric_aux = aux_heads.pg_metric_loss(fused_flat, pg_batch) if aux_heads is not None else act_ce * 0.0
    dual_extra, sub_acc, sub_both = _pg_dual_extra_loss(model, pg_out, pg_batch)

    if getattr(model.config, "dual_stream", False):
        # 双流模式下预热期冻结时序层与动作头，直接热身融合层、8桶子目标头、软进度头、帧级到达对比与三扇区几何头
        total = 0.65 * stop_loss + metric_aux + dual_extra
        return total, sub_acc, sub_both
    preds = act_logits.detach().argmax(-1)
    acc = float((preds == acts).float().mean())
    both_ok = float((((preds[:k] == a1) & (preds[k:] == a2) & (a1 != a2)).float().sum() / diff.sum().clamp(min=1.0)))
    total = act_ce + 0.65 * pair_margin + 0.65 * stop_loss + metric_aux + dual_extra
    return total, acc, both_ok


def _gpu_pg_spatial_loss(model: dv.DirectVLN, aux_heads: AuxSupervisionHeads | None,
                         pg_batch: dict) -> torch.Tensor:
    """轨迹微调期对融合层、机载 8 桶测地子目标头、软进度头、同图真假到达与三扇区净空施加多房间正则，不覆盖 ±12° 转向头。"""
    pg_out = model.forward_cached(pg_batch["visual"], None, pg_batch["text_pack"])
    vis_stop = model.visual_stop_logit(pg_out["fused"])[:, 0].float()
    fused_flat = pg_out["fused"][:, 0].float()
    stops = pg_batch["stops"][:, 0]
    k = int(pg_batch["pair_count"].item())
    stop_loss = _pg_stop_contrast_loss(vis_stop, stops, k)
    dual_extra, _, _ = _pg_dual_extra_loss(model, pg_out, pg_batch)
    if aux_heads is None:
        return stop_loss + dual_extra
    metric_aux = aux_heads.pg_metric_loss(fused_flat, pg_batch)
    b_logits = aux_heads.fused_bearing(fused_flat)
    bb = pg_batch["bearings"][:, 0]
    z1, z2 = b_logits[:k], b_logits[k:]
    b1, b2 = bb[:k].clamp(0, 7), bb[k:].clamp(0, 7)
    diff = ((bb[:k] < 8) & (bb[k:] < 8) & (b1 != b2)).float()
    s1 = z1.gather(1, b1.unsqueeze(1)).squeeze(1) - z2.gather(1, b1.unsqueeze(1)).squeeze(1)
    s2 = z2.gather(1, b2.unsqueeze(1)).squeeze(1) - z1.gather(1, b2.unsqueeze(1)).squeeze(1)
    pair_margin = ((F.relu(1.0 - s1) + F.relu(1.0 - s2)) * diff).sum() / diff.sum().clamp(min=1.0)
    return 0.65 * stop_loss + 0.65 * pair_margin + metric_aux + dual_extra


def _collect_spatial_warmup_params(model: dv.DirectVLN, aux_heads: AuxSupervisionHeads | None) -> list:
    if getattr(model.config, "dual_stream", False):
        # 冻结 temporal/ctrl_proj/action_head 防单帧旁路，同时预热 fusion、subgoal_head、progress_head、vis_stop 与 sector_head
        modules = [
            model.fusion, model.subgoal_head, model.progress_head,
            model.vis_stop_pre, model.vis_stop_head, model.sector_head, aux_heads,
        ]
    else:
        modules = [model.fusion, model.ctrl_proj, model.action_head, model.vis_stop_pre, model.vis_stop_head, aux_heads]
    params = []
    for mod in modules:
        if mod is not None:
            params.extend(p for p in mod.parameters() if p.requires_grad)
    return params


def run_pg_grounding_warmup(model: dv.DirectVLN, aux_heads: AuxSupervisionHeads | None,
                            gpu_pg_bank, steps: int, seed: int) -> None:
    """在轨迹微调前用 70 秒 GPU 向量化迭代完成跨房间图文空间语义对齐（不触碰时序与轨迹停机头）。"""
    if gpu_pg_bank is None or steps <= 0:
        return
    model.train()
    if aux_heads is not None:
        aux_heads.train()
    params = _collect_spatial_warmup_params(model, aux_heads)
    opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-4, total_steps=steps, pct_start=0.06)
    gen = torch.Generator(device=gpu_pg_bank.device).manual_seed(seed + 777)
    t0 = time.monotonic()
    acc_buf, pair_buf, loss_buf = [], [], []

    for step in range(1, steps + 1):
        pg_batch = gpu_pg_bank.sample_paired_gpu_batch(gen, step, pair_count=192)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss, acc, both_ok = _gpu_pg_step_loss(model, aux_heads, pg_batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        loss_buf.append(float(loss.detach()))
        acc_buf.append(acc)
        pair_buf.append(both_ok)
        if step % 800 == 0 or step == steps:
            print(f"[pg-warmup {step:4d}/{steps}] loss={np.mean(loss_buf):.3f} "
                  f"act_acc={np.mean(acc_buf):.3f} same_pose_both={np.mean(pair_buf):.3f} "
                  f"({time.monotonic() - t0:.1f}s)", flush=True)
            loss_buf.clear()
            acc_buf.clear()
            pair_buf.clear()


def _forward_batch(model: dv.DirectVLN, batch: dict, use_cached: bool) -> dict:
    if use_cached:
        return model.forward_cached(
            batch["visual"], batch["tokens"], batch.get("text_pack"),
            prev_actions=batch.get("prev_actions"),
        )
    return model(batch["visual"], batch["tokens"])


def _dual_stream_builtin_loss(model: dv.DirectVLN | None, out: dict, batch: dict,
                              valid: torch.Tensor, *, subgoal_focus: bool = False) -> torch.Tensor:
    """监督双流 DirectVLN-v2 内建的测地子目标 8 桶头、到达进度头、无语言三扇区净空头与终点词门控。"""
    ref = out["temporal"]
    if model is None or not getattr(model.config, "dual_stream", False):
        return ref.sum() * 0.0
    dev = ref.device
    temp_valid = ref.float().reshape(-1, ref.shape[-1])[valid]
    sub_logits = model.predict_subgoal_logits(temp_valid)
    prog_logit = model.predict_progress_logit(temp_valid)
    bearings = batch["bearings"].reshape(-1).to(dev)[valid]
    closeness = batch["closeness"].reshape(-1).to(dev)[valid]
    has_bin = bearings.ne(dvd.UNKNOWN_BEARING)

    loss_sub = (F.cross_entropy(sub_logits[has_bin], bearings[has_bin], label_smoothing=0.05)
                if (sub_logits is not None and bool(has_bin.any())) else ref.sum() * 0.0)
    loss_prog = (F.smooth_l1_loss(torch.sigmoid(prog_logit), closeness)
                 if prog_logit is not None else ref.sum() * 0.0)
    pred_sec = model.predict_sector_dists(out["fused"])
    if pred_sec is not None and "sector_dists" in batch:
        sec_true = batch["sector_dists"].reshape(-1, 3).to(dev)[valid]
        loss_sec = F.smooth_l1_loss(pred_sec.reshape(-1, 3)[valid], sec_true)
    else:
        loss_sec = ref.sum() * 0.0
    loss_gate = _dest_gate_word_loss(model, batch.get("text_pack"), ref)
    w_sub = 1.45 if subgoal_focus else 0.75
    return w_sub * loss_sub + 0.85 * loss_prog + 0.55 * loss_sec + 0.35 * loss_gate


def _committed_turn_oscillation_loss(action_logits_seq: torch.Tensor, actions_seq: torch.Tensor,
                                     valid_seq: torch.Tensor) -> torch.Tensor:
    """连续同侧转弯步惩罚反向偏航 logit，抑制窄走廊拐角 2<->3 二周期原地摆头。"""
    if action_logits_seq.shape[1] < 2:
        return action_logits_seq.sum() * 0.0
    cur_logits = action_logits_seq[:, 1:].float()
    cur_act = actions_seq[:, 1:]
    prev_act = actions_seq[:, :-1]
    commit_mask = valid_seq[:, 1:] & valid_seq[:, :-1] & (cur_act == prev_act) & ((cur_act == 2) | (cur_act == 3))
    if not commit_mask.any():
        return cur_logits.sum() * 0.0
    sel_logits = cur_logits[commit_mask]
    sel_true = cur_act[commit_mask]
    sel_opp = 5 - sel_true
    true_s = sel_logits.gather(1, sel_true.unsqueeze(1)).squeeze(1)
    opp_s = sel_logits.gather(1, sel_opp.unsqueeze(1)).squeeze(1)
    return F.relu(1.25 - (true_s - opp_s)).mean()


def loss_parts(out: dict, batch: dict, class_weights: torch.Tensor, pos_weight: torch.Tensor,
               stop_loss_weight: float, aux_heads: AuxSupervisionHeads | None = None,
               *, corner_focus: bool = False, model: dv.DirectVLN | None = None,
               subgoal_focus: bool = False) -> dict:
    device = out["action_logits"].device
    valid = batch["valid"].reshape(-1).to(device)
    action_logits = out["action_logits"].float().reshape(-1, len(dv.ACTION_NAMES))[valid]
    stop_logit = out["stop_logit"].float().reshape(-1)[valid]
    actions = batch["actions"].reshape(-1).to(device)[valid]
    stops = batch["stops"].reshape(-1).to(device)[valid]

    if corner_focus:
        raw_clear = batch["raw_clearance"].reshape(-1).to(device)[valid]
        disagreed = batch["disagreed"].reshape(-1).to(device)[valid]
        stop_dis = batch["stop_disagreed"].reshape(-1).to(device)[valid]
        low_clear = (0.55 - raw_clear).clamp(min=0.0) / 0.55
        act_w = 1.0 + 1.50 * low_clear + 1.25 * disagreed
        act_w = act_w / act_w.mean().clamp(min=1e-6)
        per_act = F.cross_entropy(action_logits, actions, weight=class_weights, reduction="none")
        osc_pen = _committed_turn_oscillation_loss(
            out["action_logits"], batch["actions"].to(device), batch["valid"].to(device))
        action_loss = (per_act * act_w).mean() + 0.35 * osc_pen
        stop_w = 1.0 + 2.0 * stop_dis
        stop_w = stop_w / stop_w.mean().clamp(min=1e-6)
        per_stop = F.binary_cross_entropy_with_logits(stop_logit, stops, pos_weight=pos_weight, reduction="none")
        stop_loss = (per_stop * stop_w).mean()
    else:
        action_loss = F.cross_entropy(action_logits, actions, weight=class_weights)
        stop_loss = F.binary_cross_entropy_with_logits(stop_logit, stops, pos_weight=pos_weight)
    ext_aux = aux_heads.loss(out, batch, valid) if aux_heads is not None else action_loss * 0.0
    builtin_aux = _dual_stream_builtin_loss(model, out, batch, valid, subgoal_focus=subgoal_focus)
    aux_loss = ext_aux + builtin_aux
    act_scale = 0.55 if subgoal_focus else 1.0
    total = act_scale * action_loss + stop_loss_weight * stop_loss + aux_loss
    return {
        "total": total,
        "action_loss": action_loss.detach(),
        "stop_loss": stop_loss.detach(),
        "aux_loss": aux_loss.detach(),
        "frames": int(valid.sum()),
        "correct": int((action_logits.detach().argmax(-1) == actions).sum()),
    }


def binary_auc(scores, labels) -> float | None:
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    positives = scores[labels == 1]
    negatives = scores[labels == 0]
    if positives.size == 0 or negatives.size == 0:
        return None
    neg_sorted = np.sort(negatives)
    less = np.searchsorted(neg_sorted, positives, side="left")
    equal = np.searchsorted(neg_sorted, positives, side="right") - less
    return float((less.sum() + 0.5 * equal.sum()) / (positives.size * negatives.size))


def binary_pr_auc(scores, labels) -> float | None:
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    total_pos = int((labels == 1).sum())
    if total_pos == 0:
        return None
    order = np.argsort(-scores)
    sorted_labels = labels[order]
    tps = np.cumsum(sorted_labels == 1)
    ranks = np.arange(1, len(sorted_labels) + 1)
    precisions = tps / ranks
    return float(precisions[sorted_labels == 1].sum() / total_pos)


def compute_metrics(action_logits: torch.Tensor, stop_logit: torch.Tensor, actions: torch.Tensor,
                    stops: torch.Tensor, class_weights: torch.Tensor, pos_weight: torch.Tensor,
                    stop_loss_weight: float, *, threshold: float = 0.5) -> dict:
    action_logits = action_logits.float().cpu()
    stop_logit = stop_logit.float().cpu()
    actions = actions.long().cpu()
    stops = stops.float().cpu()
    cw_cpu = class_weights.detach().float().cpu()
    pw_cpu = pos_weight.detach().float().cpu()
    preds = action_logits.argmax(-1)

    action_loss = F.cross_entropy(action_logits, actions)
    action_loss_w = F.cross_entropy(action_logits, actions, weight=cw_cpu)
    stop_loss = F.binary_cross_entropy_with_logits(stop_logit, stops)
    stop_loss_w = F.binary_cross_entropy_with_logits(stop_logit, stops, pos_weight=pw_cpu)

    supports = np.bincount(actions.numpy(), minlength=len(dv.ACTION_NAMES))
    predicted = np.bincount(preds.numpy(), minlength=len(dv.ACTION_NAMES))
    confusion = np.bincount(actions.numpy() * len(dv.ACTION_NAMES) + preds.numpy(),
                            minlength=len(dv.ACTION_NAMES) ** 2).reshape(len(dv.ACTION_NAMES), len(dv.ACTION_NAMES))
    per_class, f1_values = {}, []
    for idx, name in enumerate(dv.ACTION_NAMES):
        tp_c = int(confusion[idx, idx])
        sup = int(supports[idx])
        pred_c = int(predicted[idx])
        prec = (tp_c / pred_c) if pred_c > 0 else None
        rec = (tp_c / sup) if sup > 0 else None
        f1 = (2.0 * prec * rec / (prec + rec)) if (sup > 0 and prec and rec) else (0.0 if sup > 0 else None)
        if sup > 0:
            f1_values.append(f1)
        per_class[name] = {"support": sup, "predicted": pred_c, "true_positive": tp_c,
                           "precision": prec, "recall": rec, "f1": f1}

    stop_pred = (torch.sigmoid(stop_logit) >= threshold).long()
    stop_true = stops.long()
    tp = int(((stop_pred == 1) & (stop_true == 1)).sum())
    fp = int(((stop_pred == 1) & (stop_true == 0)).sum())
    fn = int(((stop_pred == 0) & (stop_true == 1)).sum())
    tn = int(((stop_pred == 0) & (stop_true == 0)).sum())
    stop_prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    stop_rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    stop_f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
    probs_np = torch.sigmoid(stop_logit).numpy()

    return {
        "frames": int(actions.numel()),
        "action": {
            "accuracy": float((preds == actions).float().mean()),
            "macro_f1": float(np.mean(f1_values)) if f1_values else None,
            "macro_f1_classes": len(f1_values),
            "confusion": confusion.tolist(),
            "per_class": per_class,
        },
        "stop": {
            "threshold": float(threshold),
            "positive": int(stop_true.sum()),
            "negative": int((1 - stop_true).sum()),
            "true_positive": tp, "false_positive": fp, "false_negative": fn, "true_negative": tn,
            "precision": stop_prec, "recall": stop_rec, "f1": stop_f1,
            "auc": binary_auc(probs_np, stop_true.numpy()),
            "pr_auc": binary_pr_auc(probs_np, stop_true.numpy()),
            "confusion": [[tn, fp], [fn, tp]],
        },
        "loss": {
            "action_ce": float(action_loss),
            "action_ce_weighted": float(action_loss_w),
            "stop_bce": float(stop_loss),
            "stop_bce_weighted": float(stop_loss_w),
            "total_weighted": float(action_loss_w + stop_loss_weight * stop_loss_w),
        },
    }


def _compute_subgoal_metrics(sub_logits: torch.Tensor, bearings: torch.Tensor) -> dict:
    valid = bearings < 8
    if not bool(valid.any()):
        return {"frames": 0, "accuracy": None, "adjacent_accuracy": None, "macro_f1": None}
    y = bearings[valid].long().numpy()
    p = sub_logits[valid].float().argmax(-1).numpy()
    circ_diff = np.minimum((p - y) % 8, (y - p) % 8)
    f1s = []
    for b_cls in range(8):
        sup = int((y == b_cls).sum())
        pred_c = int((p == b_cls).sum())
        tp_c = int(((y == b_cls) & (p == b_cls)).sum())
        if sup > 0:
            f1_c = (2.0 * tp_c / (sup + pred_c)) if (sup + pred_c) > 0 else 0.0
            f1s.append(f1_c)
    return {
        "frames": int(y.size),
        "accuracy": float((p == y).mean()),
        "adjacent_accuracy": float((circ_diff <= 1).mean()),
        "macro_f1": float(np.mean(f1s)) if f1s else None,
    }


def _first_confirmed_stop_step(probs: np.ndarray, threshold: float,
                               min_steps: int = 5, streak_needed: int = 1,
                               progress: np.ndarray | None = None,
                               min_progress: float = 0.0) -> int | None:
    streak = 0
    max_prog = 0.0
    for idx, val in enumerate(probs):
        if progress is not None and idx < len(progress):
            max_prog = max(max_prog, float(progress[idx]))
        prog_ok = (min_progress <= 0.0) or (progress is None) or (max_prog >= min_progress)
        eligible = (idx >= min_steps) and prog_ok and (float(val) >= threshold)
        streak = (streak + 1) if eligible else 0
        if streak >= streak_needed:
            return idx
    return None


def _episode_first_crossing_stats(ep_probs: list[np.ndarray], episodes: list[dvd.Episode],
                                  threshold: float, min_steps: int = 5, streak_needed: int = 1,
                                  ep_progress: list[np.ndarray] | None = None,
                                  min_progress: float = 0.0) -> dict:
    goal_hits, premature_stops, missed_stops = 0, 0, 0
    stoppable_eps = sum(1 for ep in episodes if ep.stops.sum() > 0)
    for ep_i, (probs, ep) in enumerate(zip(ep_probs, episodes)):
        prog_arr = ep_progress[ep_i] if (ep_progress is not None and ep_i < len(ep_progress)) else None
        first_t = _first_confirmed_stop_step(
            probs, threshold, min_steps=min_steps, streak_needed=streak_needed,
            progress=prog_arr, min_progress=min_progress)
        if first_t is None:
            missed_stops += int(ep.stops.sum() > 0)
            continue
        in_goal = bool(ep.dist_to_goal[first_t] <= 1.05 or ep.stops[first_t] > 0.5)
        goal_hits += int(in_goal)
        premature_stops += int(not in_goal)
    return {
        "threshold": float(threshold),
        "min_stop_steps": min_steps,
        "stop_confirm_streak": streak_needed,
        "min_stop_progress": float(min_progress),
        "stoppable_episodes": stoppable_eps,
        "total_episodes": len(episodes),
        "episode_goal_stop_hits": goal_hits,
        "episode_goal_stop_rate": goal_hits / max(stoppable_eps, 1),
        "episode_premature_stops": premature_stops,
        "episode_premature_stop_rate": premature_stops / max(len(episodes), 1),
        "episode_missed_stops": missed_stops,
    }


def calibrate_stop_threshold(ep_probs: list[np.ndarray], all_stop_logits: torch.Tensor,
                             all_stops: torch.Tensor, episodes: list[dvd.Episode], *,
                             min_steps: int = 5, streak_needed: int = 1,
                             ep_progress: list[np.ndarray] | None = None,
                             min_progress: float = 0.0) -> tuple[float, dict]:
    """按与 DirectDinoAdapter 完全一致的最小步数、连帧确认与软进度门控规则，在固定网格与经验分位点联合校准 STOP 阈值。"""
    best_tau = 0.50
    best_obj = -1e9
    best_diag = _episode_first_crossing_stats(
        ep_probs, episodes, 0.50, min_steps=min_steps, streak_needed=streak_needed,
        ep_progress=ep_progress, min_progress=min_progress)
    probs_flat = torch.sigmoid(all_stop_logits.float()).cpu().numpy()
    true_flat = all_stops.long().cpu().numpy()
    fixed_grid = {round(step / 100.0, 3) for step in range(28, 86, 2)}
    quant_grid = {round(float(q), 4) for q in np.quantile(probs_flat, np.linspace(0.84, 0.995, 28))}
    candidates = [t for t in sorted(fixed_grid | quant_grid) if 0.26 <= t <= 0.84]

    for tau in candidates:
        ep_stat = _episode_first_crossing_stats(
            ep_probs, episodes, tau, min_steps=min_steps, streak_needed=streak_needed,
            ep_progress=ep_progress, min_progress=min_progress)
        pred = (probs_flat >= tau).astype(np.int64)
        tp = int(((pred == 1) & (true_flat == 1)).sum())
        fp = int(((pred == 1) & (true_flat == 0)).sum())
        fn = int(((pred == 0) & (true_flat == 1)).sum())
        frame_f1 = (2.0 * tp / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
        obj = (2.0 * ep_stat["episode_goal_stop_hits"]
               - 1.15 * ep_stat["episode_premature_stops"]
               + 1.0 * frame_f1)
        if obj > best_obj and ep_stat["episode_goal_stop_hits"] > 0:
            best_obj = obj
            best_tau = float(tau)
            best_diag = {**ep_stat, "frame_f1_at_tau": frame_f1}
    return best_tau, best_diag


def _collect_eval_slice(row_i: int, ep_idx: int, start: int, seg_len: int,
                        out: dict, model: dv.DirectVLN, episodes: list[dvd.Episode],
                        bufs: dict) -> None:
    logits_row = out["action_logits"][row_i, :seg_len].float().cpu()
    slogit_row = out["stop_logit"][row_i, :seg_len].float().cpu()
    bufs["act"].append(logits_row)
    bufs["stop"].append(slogit_row)
    bufs["y_act"].append(torch.from_numpy(episodes[ep_idx].actions[start:start + seg_len]))
    bufs["y_stop"].append(torch.from_numpy(episodes[ep_idx].stops[start:start + seg_len]))
    bufs["y_bb"].append(torch.from_numpy(episodes[ep_idx].bearing_bins[start:start + seg_len]))
    bufs["steps"].append(torch.arange(start, start + seg_len))
    bufs["ep_prob"][ep_idx].append(torch.sigmoid(slogit_row).numpy())
    if getattr(model.config, "dual_stream", False):
        temp_seg = out["temporal"][row_i, :seg_len]
        sub_l = model.predict_subgoal_logits(temp_seg)
        prog_l = model.predict_progress_logit(temp_seg)
        if sub_l is not None:
            bufs["sub"].append(sub_l.float().cpu())
        if prog_l is not None:
            bufs["ep_prog"][ep_idx].append(torch.sigmoid(prog_l.float()).cpu().numpy())


@torch.no_grad()
def evaluate_protocol(model: dv.DirectVLN, episodes: list[dvd.Episode], store: list[torch.Tensor],
                      class_weights: torch.Tensor, pos_weight: torch.Tensor, stop_loss_weight: float,
                      *, full_episode: bool, use_cached: bool = False, text_bank: dict | None = None,
                      clip_len: int = CLIP_LEN, batch_size: int = BATCH_CLIPS,
                      threshold: float | None = None) -> tuple[dict, dict]:
    """支持 16 帧切块清零与全轨迹因果延续两种验证协议，同步评测子目标方位、无教师动作依赖度与协议一致停机命中率。"""
    model.eval()
    active_tau = float(model.config.stop_threshold if threshold is None else threshold)
    if full_episode:
        samples = [(idx, 0, min(len(ep), model.config.max_history)) for idx, ep in enumerate(episodes)]
    else:
        samples = [(idx, s, min(clip_len, len(ep) - s))
                   for idx, ep in enumerate(episodes) for s in range(0, len(ep), clip_len)]

    bufs = {
        "act": [], "stop": [], "y_act": [], "y_stop": [], "y_bb": [], "steps": [], "sub": [],
        "no_prev_act": [],
        "ep_prob": {i: [] for i in range(len(episodes))},
        "ep_prog": {i: [] for i in range(len(episodes))},
    }
    is_dual = bool(getattr(model.config, "dual_stream", False))

    for offset in range(0, len(samples), batch_size):
        chunk = samples[offset:offset + batch_size]
        batch = collate_sequence_batch(
            store, episodes, chunk, text_bank=text_bank, backbone=model.config.backbone,
            vocab=model.vocab, max_len=model.config.max_instruction_len)
        out = _forward_batch(model, batch, use_cached)
        for row_i, (ep_idx, start, seg_len) in enumerate(chunk):
            _collect_eval_slice(row_i, ep_idx, start, seg_len, out, model, episodes, bufs)
        if is_dual and use_cached:
            batch_np = dict(batch, prev_actions=torch.full_like(batch["prev_actions"], dv.PREV_ACTION_NONE))
            out_np = _forward_batch(model, batch_np, True)
            bufs["no_prev_act"].extend(
                out_np["action_logits"][r_i, :s_len].float().cpu()
                for r_i, (_, _, s_len) in enumerate(chunk)
            )

    cat_act = torch.cat(bufs["act"])
    cat_stop = torch.cat(bufs["stop"])
    cat_y_act = torch.cat(bufs["y_act"])
    cat_y_stop = torch.cat(bufs["y_stop"])
    cat_y_bb = torch.cat(bufs["y_bb"])
    cat_steps = torch.cat(bufs["steps"])

    metrics = compute_metrics(
        cat_act, cat_stop, cat_y_act, cat_y_stop, class_weights, pos_weight,
        stop_loss_weight, threshold=active_tau)
    metrics["use_onboard_student"] = bool(getattr(model.config, "use_onboard_student", False))
    if bufs["sub"]:
        metrics["subgoal"] = _compute_subgoal_metrics(torch.cat(bufs["sub"]), cat_y_bb)
    if bufs["no_prev_act"]:
        np_preds = torch.cat(bufs["no_prev_act"]).argmax(-1)
        metrics["closed_loop_proxy"] = {
            "no_teacher_prev_action_acc": float((np_preds == cat_y_act).float().mean()),
        }
    preds = cat_act.argmax(-1)
    early_mask = cat_steps < 16
    late_mask = cat_steps >= 16
    metrics["horizon_stratified"] = {
        "steps_0_15_frames": int(early_mask.sum()),
        "steps_0_15_acc": float((preds[early_mask] == cat_y_act[early_mask]).float().mean()) if early_mask.any() else None,
        "steps_16_plus_frames": int(late_mask.sum()),
        "steps_16_plus_acc": float((preds[late_mask] == cat_y_act[late_mask]).float().mean()) if late_mask.any() else None,
    }
    ep_probs = [np.concatenate(bufs["ep_prob"][i]) for i in range(len(episodes))]
    ep_prog = ([np.concatenate(bufs["ep_prog"][i]) for i in range(len(episodes))]
               if is_dual and all(bufs["ep_prog"][i] for i in range(len(episodes))) else None)
    min_st = int(getattr(model.config, "min_stop_steps", 5)) or 5
    streak_n = max(1, int(getattr(model.config, "stop_confirm_streak", 1)))
    min_pg = float(getattr(model.config, "min_stop_progress", 0.0))
    metrics["episode_stop_sim"] = _episode_first_crossing_stats(
        ep_probs, episodes, active_tau, min_steps=min_st, streak_needed=streak_n,
        ep_progress=ep_prog, min_progress=min_pg)
    metrics["episodes"] = len(episodes)
    metrics["evaluation"] = {
        "protocol": "full_episode_causal" if full_episode else "non_overlapping_clip_chunks",
        "clip_len": None if full_episode else clip_len,
        "hidden_reset_per_chunk": not full_episode,
    }
    raw_pack = {"ep_probs": ep_probs, "ep_progress": ep_prog, "stop_logits": cat_stop, "stops": cat_y_stop,
                "action_logits": cat_act, "actions": cat_y_act}
    return metrics, raw_pack


@torch.no_grad()
def evaluate(model, episodes: list, store: list, class_weights: torch.Tensor,
             pos_weight: torch.Tensor, stop_loss_weight: float, device,
             clip_len: int = CLIP_LEN, batch_clips: int = BATCH_CLIPS) -> dict:
    """兼容旧接口的单步/切块验证函数。"""
    is_full = model.config.temporal_arch == "causal_transformer"
    metrics, _ = evaluate_protocol(
        model, episodes, store, class_weights, pos_weight, stop_loss_weight,
        full_episode=is_full, use_cached=(store[0].ndim == 3), clip_len=clip_len, batch_size=batch_clips)
    return metrics


def _build_step_samples(episodes: list[dvd.Episode], clip_index: list[tuple[int, int]],
                        rng: random.Random, batch_size: int, clip_len: int,
                        full_episode: bool, max_history: int) -> list[tuple[int, int, int]]:
    if not full_episode:
        return [clip_index[rng.randrange(len(clip_index))][:2] + (clip_len,) for _ in range(batch_size)]
    samples = []
    for _ in range(batch_size):
        ep_idx = rng.randrange(len(episodes))
        ep_len = len(episodes[ep_idx])
        jitter = rng.randint(0, 2) if ep_len > 24 else 0
        seg_len = min(ep_len - jitter, max_history)
        samples.append((ep_idx, jitter, seg_len))
    return samples


def _compute_combined_loss(model: dv.DirectVLN, batch: dict, use_cached: bool,
                           class_weights: torch.Tensor, pos_weight: torch.Tensor,
                           stop_loss_weight: float, aux_heads: AuxSupervisionHeads | None,
                           pg_sampler, rng: random.Random, text_bank: dict | None,
                           pg_contrastive: bool = False, gpu_pg_bank=None,
                           gpu_gen: torch.Generator | None = None, step_idx: int = 0,
                           corner_focus: bool = False, pg_spatial_only: bool = False,
                           subgoal_focus: bool = False) -> tuple[torch.Tensor, dict]:
    out = _forward_batch(model, batch, use_cached)
    parts = loss_parts(out, batch, class_weights, pos_weight, stop_loss_weight, aux_heads,
                       corner_focus=corner_focus, model=model, subgoal_focus=subgoal_focus)
    if gpu_pg_bank is not None and gpu_gen is not None:
        pg_batch = gpu_pg_bank.sample_paired_gpu_batch(gpu_gen, step_idx, pair_count=96)
        if pg_spatial_only:
            pg_loss = _gpu_pg_spatial_loss(model, aux_heads, pg_batch)
            return 0.65 * parts["total"] + 0.35 * pg_loss, parts
        pg_loss, _acc, _both = _gpu_pg_step_loss(model, aux_heads, pg_batch)
        return 0.60 * parts["total"] + 0.40 * pg_loss, parts
    if pg_sampler is None or text_bank is None:
        return parts["total"], parts
    if pg_contrastive:
        pg_loss = _compute_pg_contrastive_loss(model, pg_sampler, rng, text_bank, aux_heads)
        return 0.50 * parts["total"] + 0.50 * pg_loss, parts
    pg_batch = collate_pose_graph_contrastive(pg_sampler, rng, text_bank, count=32)
    pg_out = _forward_batch(model, pg_batch, True)
    pg_parts = loss_parts(pg_out, pg_batch, class_weights, pos_weight, stop_loss_weight, aux_heads,
                          model=model, subgoal_focus=subgoal_focus)
    return 0.5 * parts["total"] + 0.5 * pg_parts["total"], parts


def train_epoch(model: dv.DirectVLN, episodes: list[dvd.Episode], store: list[torch.Tensor],
                clip_index: list[tuple[int, int]], class_weights: torch.Tensor,
                pos_weight: torch.Tensor, optimizer, rng: random.Random,
                stop_loss_weight: float, batch_size: int, clip_len: int, grad_clip: float, *,
                steps_per_epoch: int, full_episode: bool, use_cached: bool,
                use_paraphrases: bool, text_bank: dict | None,
                aux_heads: AuxSupervisionHeads | None, trainable_params: list,
                flip_store: list[torch.Tensor] | None = None,
                pg_sampler=None, pg_contrastive: bool = False,
                gpu_pg_bank=None, gpu_gen: torch.Generator | None = None,
                corner_focus: bool = False, pg_spatial_only: bool = False,
                subgoal_focus: bool = False) -> dict:
    model.train()
    if aux_heads is not None:
        aux_heads.train()
    totals = {"loss": 0.0, "action_loss": 0.0, "stop_loss": 0.0, "aux_loss": 0.0, "frames": 0, "correct": 0}
    started = time.monotonic()
    prev_drop = PREV_ACTION_DROPOUT if getattr(model.config, "dual_stream", False) else 0.0

    for step_idx in range(steps_per_epoch):
        samples = _build_step_samples(
            episodes, clip_index, rng, batch_size, clip_len, full_episode, model.config.max_history)
        batch = collate_sequence_batch(
            store, episodes, samples, flip_store=flip_store, prev_action_dropout=prev_drop,
            use_paraphrases=use_paraphrases, rng=rng,
            text_bank=text_bank, aux_stop_target=(aux_heads is not None),
            backbone=model.config.backbone, vocab=model.vocab,
            max_len=model.config.max_instruction_len)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            total_loss, parts = _compute_combined_loss(
                model, batch, use_cached, class_weights, pos_weight,
                stop_loss_weight, aux_heads, pg_sampler, rng, text_bank,
                pg_contrastive, gpu_pg_bank, gpu_gen, step_idx,
                corner_focus=corner_focus, pg_spatial_only=pg_spatial_only,
                subgoal_focus=subgoal_focus)
        total_loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip)
        optimizer.step()
        totals["loss"] += float(parts["total"].detach()) * parts["frames"]
        totals["action_loss"] += float(parts["action_loss"]) * parts["frames"]
        totals["stop_loss"] += float(parts["stop_loss"]) * parts["frames"]
        totals["aux_loss"] += float(parts["aux_loss"]) * parts["frames"]
        totals["frames"] += parts["frames"]
        totals["correct"] += parts["correct"]

    seconds = time.monotonic() - started
    frames = max(totals["frames"], 1)
    return {
        "steps": steps_per_epoch,
        "frames": totals["frames"],
        "seconds": seconds,
        "loss": totals["loss"] / frames,
        "action_loss": totals["action_loss"] / frames,
        "stop_loss": totals["stop_loss"] / frames,
        "aux_loss": totals["aux_loss"] / frames,
        "action_accuracy": totals["correct"] / frames,
        "frames_per_second": totals["frames"] / max(seconds, 1e-9),
    }


def backbone_meta(model: dv.DirectVLN, dino_sha: str, clip_sha: str) -> tuple[dict, dict]:
    dino_info = {
        "weights_path": str(getattr(model.encoder, "weights_path", DEFAULT_WEIGHTS)),
        "sha256": dino_sha,
        "num_parameters": int(model.num_frozen_parameters()) if model.config.backbone == "dino" else 0,
        "frozen": True,
        "dtype": "bfloat16",
    }
    clip_info = {
        "weights_path": str(getattr(model, "_clip_weights", DEFAULT_CLIP_DIR)),
        "sha256": clip_sha,
        "clip_image_size": model.config.clip_image_size,
        "num_parameters": int(model.num_frozen_parameters()) if model.config.backbone == "clip" else 0,
        "frozen": True,
        "dtype": "bfloat16",
    }
    return dino_info, clip_info


def save_checkpoint(path: str, model: dv.DirectVLN, meta: dict, dino_info: dict, clip_info: dict,
                    aux_heads: AuxSupervisionHeads | None = None) -> str:
    payload = {
        "format": "t05.direct-vln.checkpoint.v2",
        "saved_at": utc_now(),
        "torch_version": torch.__version__,
        "config": model.config.to_dict(),
        "vocab": list(model.vocab),
        "model_state": model.checkpoint_state_dict(),
        "dino": dino_info,
        "clip": clip_info,
        "meta": meta,
    }
    if aux_heads is not None:
        payload["aux_heads_state"] = {k: v.detach().cpu().clone() for k, v in aux_heads.state_dict().items()}
    torch.save(payload, path)
    return sha256_file(path)


def _infer_single_text(model: dv.DirectVLN, frame_or_feat: torch.Tensor, text: str,
                       use_cached: bool, text_bank: dict | None) -> tuple[list[float], float]:
    tok_ids = torch.tensor([model.encode_instruction_ids(text)], dtype=torch.long)
    if use_cached:
        tpack = _stack_text_pack([text], text_bank) if (text_bank and text in text_bank) else None
        out = model.forward_cached(frame_or_feat.unsqueeze(0).unsqueeze(0), tok_ids, tpack)
        return out["action_logits"][0, -1].float().cpu().tolist(), float(out["stop_logit"][0, -1].float().cpu())
    res = model.act(frame_or_feat.unsqueeze(0), tok_ids)
    return res["action_logits"][0].tolist(), float(res["stop_logit"][0])


def _pairwise_logit_stats(logits: list[list[float]], stop_logits: list[float]) -> tuple[list[float], list[float], list[float], int, int]:
    max_abs, l2s, stop_diffs = [], [], []
    flips, pairs = 0, 0
    for left in range(len(logits)):
        for right in range(left + 1, len(logits)):
            diff = np.asarray(logits[left]) - np.asarray(logits[right])
            max_abs.append(float(np.abs(diff).max()))
            l2s.append(float(np.linalg.norm(diff)))
            stop_diffs.append(abs(stop_logits[left] - stop_logits[right]))
            flips += int(np.argmax(logits[left]) != np.argmax(logits[right]))
            pairs += 1
    return max_abs, l2s, stop_diffs, flips, pairs


@torch.no_grad()
def run_language_check(model: dv.DirectVLN, episodes: list[dvd.Episode], store: list[torch.Tensor],
                       output_path: str, *, checkpoint: str | None, frames_to_check: int = 8,
                       use_cached: bool = False, text_bank: dict | None = None) -> dict:
    """同一视觉轨迹片段换不同目标指令与空指令，量化动作切换率与 logits 敏感度。"""
    model.eval()
    count = len(episodes)
    indices = [min(count - 1, (pos * count) // frames_to_check) for pos in range(frames_to_check)]
    texts_all = [ep.text for ep in episodes]
    pair_max_abs, pair_l2, pair_stop_diff = [], [], []
    argmax_changes, pairs, zero_changes = 0, 0, 0
    records = []

    for ep_idx in indices:
        ep = episodes[ep_idx]
        mid = len(ep) // 2
        probe_texts = [ep.text, *[t for t in dict.fromkeys(texts_all) if t != ep.text][:4]]
        pairs_out = [_infer_single_text(model, store[ep_idx][mid], t, use_cached, text_bank) for t in probe_texts]
        logits = [item[0] for item in pairs_out]
        stop_logits = [item[1] for item in pairs_out]
        if text_bank is not None and "" in text_bank and use_cached:
            z_logits, _ = _infer_single_text(model, store[ep_idx][mid], "", True, text_bank)
            zero_changes += int(int(np.argmax(z_logits)) != int(np.argmax(logits[0])))
        ma, l2, sd, fl, pr = _pairwise_logit_stats(logits, stop_logits)
        pair_max_abs.extend(ma)
        pair_l2.extend(l2)
        pair_stop_diff.extend(sd)
        argmax_changes += fl
        pairs += pr
        records.append({
            "episode": ep.path,
            "frame_index": mid,
            "texts": probe_texts,
            "action_names": [dv.ACTION_NAMES[int(np.argmax(r))] for r in logits],
            "stop_logit": stop_logits,
        })

    summary = {
        "pairs": pairs,
        "mean_pairwise_max_abs_action_logit_diff": float(np.mean(pair_max_abs)),
        "max_pairwise_max_abs_action_logit_diff": float(np.max(pair_max_abs)),
        "mean_pairwise_action_logit_l2": float(np.mean(pair_l2)),
        "mean_pairwise_stop_logit_absdiff": float(np.mean(pair_stop_diff)),
        "max_pairwise_stop_logit_absdiff": float(np.max(pair_stop_diff)),
        "argmax_change_fraction": argmax_changes / max(pairs, 1),
        "zero_instruction_flip_fraction": zero_changes / max(len(indices), 1),
    }
    passed = bool(summary["max_pairwise_max_abs_action_logit_diff"] > 1e-3
                  and summary["max_pairwise_stop_logit_absdiff"] > 1e-3)
    report = {
        "checked_at": utc_now(),
        "checkpoint": checkpoint,
        "frames_checked": len(indices),
        "verdict": {
            "passed": passed,
            "action_logits_change": bool(summary["max_pairwise_max_abs_action_logit_diff"] > 1e-3),
            "stop_logits_change": bool(summary["max_pairwise_stop_logit_absdiff"] > 1e-3),
        },
        "summary": summary,
        "frames": records,
    }
    write_json(output_path, report)
    return report


def _build_model_and_stores(args, train_eps: list[dvd.Episode], val_eps: list[dvd.Episode],
                            vocab: list[str], device: torch.device):
    max_len = DEFAULT_CLIP_MAX_LEN if args.backbone == "clip" else dv.DEFAULT_MAX_INSTRUCTION_LEN
    vdim = CLIP_VISUAL_DIM if args.backbone == "clip" else 768
    is_dual = bool(getattr(args, "dual_stream", False))
    onboard_stu = bool(getattr(args, "use_onboard_student", False))
    config = dv.DirectVLNConfig(
        model_dim=LOCKED_MODEL_DIM if hasattr(args, "model_dim") else 256,
        attn_heads=args.attn_heads,
        temporal_hidden=args.model_dim,
        text_hidden=args.model_dim // 2,
        dropout=args.dropout,
        attn_dropout=args.dropout,
        text_dropout=args.dropout,
        max_instruction_len=max_len,
        visual_dim=vdim,
        image_size=IMAGE_SIZE,
        backbone=args.backbone,
        clip_image_size=args.clip_image_size,
        temporal_arch=args.temporal_arch,
        temporal_layers=args.temporal_layers,
        struct_dim=args.struct_dim,
        fusion_layers=args.fusion_layers,
        goal_film=args.goal_film,
        joint_fusion=args.joint_fusion,
        dual_stream=is_dual,
        use_onboard_student=onboard_stu,
        min_stop_steps=6 if is_dual else (5 if (args.calibrate_stop or args.aux_supervision) else 0),
        stop_confirm_streak=2 if is_dual else 1,
        min_stop_progress=0.45 if is_dual else 0.0,
        clear_gate_m=0.62 if (is_dual and not onboard_stu) else 0.0,
        yaw_hysteresis=0.14 if (is_dual and not onboard_stu) else 0.0,
    )
    attach_tokens_for_backbone(train_eps, vocab, args.backbone, max_len, args.clip_dir)
    attach_tokens_for_backbone(val_eps, vocab, args.backbone, max_len, args.clip_dir)

    if args.feature_cache:
        meta = json.load(open(os.path.join(args.feature_cache, "cache_meta.json"), encoding="utf-8"))
        variant = "dino640" if args.backbone == "dino" else f"clip{args.clip_image_size}"
        train_store = dvd.load_cached_visual_store(args.feature_cache, variant, train_eps)
        flip_dir = os.path.join(args.feature_cache, f"{variant}_flip")
        flip_store = (dvd.load_cached_visual_store(args.feature_cache, f"{variant}_flip", train_eps)
                      if os.path.isdir(flip_dir) and dvd._missing_cache_count(flip_dir, train_eps) == 0 else None)
        val_store = dvd.load_cached_visual_store(args.feature_cache, variant, val_eps)
        text_bank = (torch.load(os.path.join(args.feature_cache, "clip_text_bank.pt"),
                                map_location="cpu", weights_only=False)
                     if args.backbone == "clip" else None)
        wpath = meta["dino_weights"] if args.backbone == "dino" else meta["clip_dir"]
        nparam = meta["dino_num_parameters"] if args.backbone == "dino" else meta["clip_num_parameters"]
        stub = dvd.CachedBackboneStub(wpath, nparam)
        model = dv.DirectVLN(vocab, config, encoder=stub, device=device,
                             dino_weights=args.dino_weights, clip_weights=args.clip_dir)
        return model, train_store, flip_store, val_store, text_bank, meta["dino_sha256"], meta["clip_sha256"]

    train_store = load_frames(train_eps, args.threads, "train")
    val_store = load_frames(val_eps, args.threads, "val")
    model = dv.DirectVLN(vocab, config, device=device, dino_weights=args.dino_weights,
                         dino_dtype=args.dino_dtype, clip_weights=args.clip_dir)
    d_sha = DinoV3Encoder.sha256(args.dino_weights) if os.path.isfile(args.dino_weights) else "none"
    c_sha = clip_dir_sha256(args.clip_dir)
    return model, train_store, None, val_store, None, d_sha, c_sha


LOCKED_MODEL_DIM = 256


def run_train(args) -> int:
    if args.arm:
        preset = ABLATION_ARMS[args.arm]
        for k, v in preset.items():
            setattr(args, k, v)
    out_dir = prepare_out_dir(args.out, allow_existing=args.allow_existing,
                              protected=("best.pt", "last.pt", "curves.jsonl", "val_metrics.json", "run_summary.json"))
    gpu = gpu_snapshot(args.min_free_gpu_mb)
    drop_coll = bool(args.use_dagger)
    train_eps = dvd.scan_episodes(
        args.train_root, "train", tag="train", drop_collision_frames=drop_coll, relabel_braking=drop_coll)
    if args.use_dagger:
        dag_eps = dvd.scan_episodes(
            args.dagger_root, "train", tag="dagger", drop_collision_frames=True, relabel_braking=True)
        train_eps = train_eps + dag_eps
    if args.use_dagger_r2:
        dag_r2_eps = dvd.scan_episodes(
            args.dagger_r2_root, "train", tag="dagger_r2",
            drop_collision_frames=True, relabel_braking=True, drop_spin_stalls=True)
        train_eps = train_eps + dag_r2_eps
    val_eps = dvd.scan_episodes(args.val_root, "val", tag="val")

    vocab = dv.build_vocabulary([ep.text for ep in train_eps]) if args.backbone == "dino" else [dv.PAD_TOKEN, dv.UNK_TOKEN]
    train_stats = label_stats(train_eps)
    val_stats = label_stats(val_eps)

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    use_cached = bool(args.feature_cache)
    model, train_store, flip_store, val_store, text_bank, dino_sha, clip_sha = _build_model_and_stores(
        args, train_eps, val_eps, vocab, device)
    aux_heads = AuxSupervisionHeads(model.config.model_dim).to(device) if args.aux_supervision else None
    init_path = args.init_ckpt or (DEFAULT_E8C_INIT_CKPT if args.init_from_e8c else "")
    if init_path:
        if not os.path.isfile(init_path):
            raise SystemExit(f"热启动权重不存在：{init_path}")
        init_payload = torch.load(init_path, map_location="cpu", weights_only=False)
        model.load_state_dict(init_payload["model_state"], strict=True)
        if aux_heads is not None and "aux_heads_state" in init_payload:
            aux_heads.load_state_dict(init_payload["aux_heads_state"], strict=False)
        print(f"[{args.arm or 'train'}] 已从 {init_path} 加载热启动权重", flush=True)
    pg_sampler = None
    gpu_pg_bank = None
    if args.use_pose_graph and args.feature_cache and (args.pg_gpu_warmup_steps > 0 or args.pg_spatial_only):
        from proto import pose_graph_data as pgd
        pgd.ensure_pose_graph_cache(args.feature_cache, args.clip_dir, device=args.device, text_bank=text_bank)
        gpu_pg_bank = pgd.GpuPoseGraphBank(args.feature_cache, text_bank, device)
        run_pg_grounding_warmup(model, aux_heads, gpu_pg_bank, args.pg_gpu_warmup_steps, args.seed)
    elif args.use_pose_graph and args.feature_cache:
        from proto import pose_graph_data as pgd
        pgd.ensure_pose_graph_cache(args.feature_cache, args.clip_dir, device=args.device, text_bank=text_bank)
        pg_sampler = pgd.PoseGraphRolloutSampler(args.feature_cache)

    cw_list = class_weights_from_counts(train_stats["action_counts"], mode=args.action_weighting)
    pw_val = pos_weight_from_stops(train_stats, aux_mode=args.aux_supervision)
    class_weights = torch.tensor(cw_list, dtype=torch.float32, device=device)
    pos_weight = torch.tensor(pw_val, dtype=torch.float32, device=device)

    trainable_params = list(model.trainable_parameters())
    if aux_heads is not None:
        trainable_params.extend(p for p in aux_heads.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1), eta_min=MIN_LR)
    clip_index = build_clip_index(train_eps, args.clip_len, args.clip_stride)
    dino_info, clip_info = backbone_meta(model, dino_sha, clip_sha)

    curves_path = os.path.join(out_dir, "curves.jsonl")
    best_path = os.path.join(out_dir, "best.pt")
    last_path = os.path.join(out_dir, "last.pt")
    best_score, best_epoch, stale_epochs = None, -1, 0
    stop_reason = "epochs"
    epoch_records = []
    started = time.monotonic()

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        rng = random.Random(args.seed + epoch * 100003)
        gpu_gen = torch.Generator(device=device).manual_seed(args.seed + epoch * 10007) if gpu_pg_bank is not None else None
        tr_epoch = train_epoch(
            model, train_eps, train_store, clip_index, class_weights, pos_weight, optimizer, rng,
            args.stop_loss_weight, args.batch_size, args.clip_len, args.grad_clip,
            steps_per_epoch=args.steps_per_epoch, full_episode=args.full_episode,
            use_cached=use_cached, use_paraphrases=args.use_paraphrases,
            text_bank=text_bank, aux_heads=aux_heads, trainable_params=trainable_params,
            flip_store=flip_store, pg_sampler=pg_sampler, pg_contrastive=args.pg_contrastive,
            gpu_pg_bank=gpu_pg_bank, gpu_gen=gpu_gen,
            corner_focus=args.corner_focus, pg_spatial_only=args.pg_spatial_only,
            subgoal_focus=args.subgoal_focus)
        scheduler.step()
        peak_mb = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)

        val_metrics, _ = evaluate_protocol(
            model, val_eps, val_store, class_weights, pos_weight, args.stop_loss_weight,
            full_episode=args.full_episode, use_cached=use_cached, text_bank=text_bank,
            clip_len=args.clip_len, batch_size=args.batch_size)
        score = selection_score(val_metrics, args.select_metric)
        improved = score is not None and (best_score is None or score > best_score + args.min_delta)
        if improved:
            best_score, best_epoch, stale_epochs = score, epoch, 0
            save_checkpoint(best_path, model, {"epoch": epoch, "score": score}, dino_info, clip_info, aux_heads=aux_heads)
        else:
            stale_epochs += 1

        rec = {
            "epoch": epoch, "arm": args.arm, "train": tr_epoch,
            "val_acc": val_metrics["action"]["accuracy"],
            "val_macro_f1": val_metrics["action"]["macro_f1"],
            "val_subgoal_acc": (val_metrics.get("subgoal") or {}).get("accuracy"),
            "val_subgoal_macro_f1": (val_metrics.get("subgoal") or {}).get("macro_f1"),
            "val_no_prev_acc": (val_metrics.get("closed_loop_proxy") or {}).get("no_teacher_prev_action_acc"),
            "val_stop_auc": val_metrics["stop"]["auc"],
            "val_stop_pr_auc": val_metrics["stop"]["pr_auc"],
            "selection_score": score, "best_score": best_score, "best_epoch": best_epoch,
            "lr": round(optimizer.param_groups[0]["lr"], 7),
            "gpu_peak_alloc_mb": peak_mb, "epoch_seconds": round(time.monotonic() - ep_t0, 2),
        }
        epoch_records.append(rec)
        append_jsonl(curves_path, rec)
        save_checkpoint(last_path, model, {"epoch": epoch, "score": score}, dino_info, clip_info, aux_heads=aux_heads)
        sub_tag = f" subF1={rec['val_subgoal_macro_f1']:.4f}" if rec["val_subgoal_macro_f1"] is not None else ""
        print(f"[{args.arm or 'train'} ep {epoch:02d}/{args.epochs}] "
              f"loss={tr_epoch['loss']:.4f} val_acc={rec['val_acc']:.4f} "
              f"mF1={rec['val_macro_f1']:.4f}{sub_tag} stopAUC={rec['val_stop_auc']:.4f} "
              f"peak={peak_mb}MB ({rec['epoch_seconds']}s)", flush=True)

        if (time.monotonic() - started) / 60.0 > args.max_minutes:
            stop_reason = "time_budget"
            break
        if args.patience > 0 and stale_epochs >= args.patience:
            stop_reason = "early_stop"
            break

    best_ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(best_ckpt["model_state"], strict=True)

    # 同时输出全集因果协议与 16 帧切块清零协议的对照诊断，并在需要时校准 STOP 阈值
    causal_val, raw_pack = evaluate_protocol(
        model, val_eps, val_store, class_weights, pos_weight, args.stop_loss_weight,
        full_episode=True, use_cached=use_cached, text_bank=text_bank,
        clip_len=args.clip_len, batch_size=args.batch_size)
    stop_cal_diag = causal_val["episode_stop_sim"]
    if args.calibrate_stop:
        cal_min_st = int(getattr(model.config, "min_stop_steps", 5)) or 5
        cal_streak = max(1, int(getattr(model.config, "stop_confirm_streak", 1)))
        cal_min_pg = float(getattr(model.config, "min_stop_progress", 0.0))
        best_tau, stop_cal_diag = calibrate_stop_threshold(
            raw_pack["ep_probs"], raw_pack["stop_logits"], raw_pack["stops"], val_eps,
            min_steps=cal_min_st, streak_needed=cal_streak,
            ep_progress=raw_pack.get("ep_progress"), min_progress=cal_min_pg)
        model.config = dataclasses.replace(
            model.config, stop_threshold=best_tau, min_stop_steps=cal_min_st, stop_confirm_streak=cal_streak)
        save_checkpoint(best_path, model, {"epoch": best_epoch, "score": best_score,
                                           "calibrated_stop_threshold": best_tau}, dino_info, clip_info,
                        aux_heads=aux_heads)
        causal_val, _ = evaluate_protocol(
            model, val_eps, val_store, class_weights, pos_weight, args.stop_loss_weight,
            full_episode=True, use_cached=use_cached, text_bank=text_bank,
            clip_len=args.clip_len, batch_size=args.batch_size, threshold=best_tau)

    chunk16_val, _ = evaluate_protocol(
        model, val_eps, val_store, class_weights, pos_weight, args.stop_loss_weight,
        full_episode=False, use_cached=use_cached, text_bank=text_bank,
        clip_len=args.clip_len, batch_size=args.batch_size, threshold=model.config.stop_threshold)
    primary_val = causal_val if args.full_episode else chunk16_val
    lang_report = run_language_check(
        model, val_eps, val_store, os.path.join(out_dir, "language_check.json"),
        checkpoint=best_path, frames_to_check=args.langcheck_frames,
        use_cached=use_cached, text_bank=text_bank)

    best_sha = sha256_file(best_path)
    total_sec = round(time.monotonic() - started, 2)
    val_payload = {
        "checked_at": utc_now(),
        "arm": args.arm,
        "checkpoint": {"path": best_path, "sha256": best_sha, "epoch": best_epoch},
        "denominators": {
            "val_episodes": val_stats["episodes"], "val_frames": val_stats["frames"],
            "stop_positive": val_stats["stop_positive"], "stop_negative": val_stats["stop_negative"],
        },
        "metrics": primary_val,
        "causal_full_episode_metrics": causal_val,
        "chunk16_reset_metrics": chunk16_val,
        "stop_calibration": stop_cal_diag,
        "language_check": lang_report["summary"],
        "model": model.describe(),
    }
    write_json(os.path.join(out_dir, "val_metrics.json"), val_payload)
    write_json(os.path.join(out_dir, "train_config.json"), {
        "created_at": utc_now(), "arm": args.arm, "args": vars(args), "model": model.describe(),
        "train_data": train_stats, "val_data": val_stats, "class_weights": dict(zip(dv.ACTION_NAMES, cw_list)),
        "pos_weight": pw_val, "gpu": gpu, "env": env_snapshot(), "git": git_provenance(),
    })
    summary = {
        "mode": "train", "arm": args.arm, "out": out_dir,
        "best_checkpoint": {"path": best_path, "sha256": best_sha, "epoch": best_epoch},
        "select_metric": args.select_metric, "best_selection_score": best_score,
        "stop_threshold": model.config.stop_threshold,
        "best_val": {
            "action_accuracy": primary_val["action"]["accuracy"],
            "action_macro_f1": primary_val["action"]["macro_f1"],
            "subgoal_accuracy": (primary_val.get("subgoal") or {}).get("accuracy"),
            "subgoal_adjacent_accuracy": (primary_val.get("subgoal") or {}).get("adjacent_accuracy"),
            "subgoal_macro_f1": (primary_val.get("subgoal") or {}).get("macro_f1"),
            "no_teacher_prev_action_acc": (primary_val.get("closed_loop_proxy") or {}).get("no_teacher_prev_action_acc"),
            "stop_precision": primary_val["stop"]["precision"],
            "stop_recall": primary_val["stop"]["recall"],
            "stop_f1": primary_val["stop"]["f1"],
            "stop_auc": primary_val["stop"]["auc"],
            "stop_pr_auc": primary_val["stop"]["pr_auc"],
        },
        "causal_horizon": causal_val["horizon_stratified"],
        "episode_stop_sim": causal_val["episode_stop_sim"],
        "language_summary": lang_report["summary"],
        "epochs_run": len(epoch_records), "stop_reason": stop_reason, "total_seconds": total_sec,
        "trainable_parameters": model.num_trainable_parameters(),
    }
    write_json(os.path.join(out_dir, "run_summary.json"), summary)
    with open(os.path.join(out_dir, "DONE"), "w", encoding="utf-8") as fh:
        fh.write(f"rc=0 finished_at={utc_now()}\n")
    print(f"TRAIN_DONE {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return 0 if lang_report["verdict"]["passed"] else 3


def run_parallel_ablation(args) -> int:
    """同超参多实验并行消融：1) GPU 批量预提冻结特征；2) 6 臂同超参并行训练；3) 输出单因素因果归因表。"""
    suite_dir = prepare_out_dir(args.out, allow_existing=True, protected=("ablation_summary.json",))
    gpu = gpu_snapshot(args.min_free_gpu_mb)
    t0 = time.monotonic()
    print(f"[suite] 启动同超参并行消融：{suite_dir} | GPU={gpu['device']} ({gpu['free_mb_at_start']} MB free)", flush=True)

    arm_names = [a.strip() for a in args.arms.split(",") if a.strip()] if args.arms else list(ABLATION_ARMS)
    train_eps = dvd.scan_episodes(args.train_root, "train", tag="train", with_sector_dists=False)
    val_eps = dvd.scan_episodes(args.val_root, "val", tag="val", with_sector_dists=False)
    dagger_eps = dvd.scan_episodes(
        args.dagger_root, "train", tag="dagger", drop_collision_frames=True, with_sector_dists=False)
    if any(ABLATION_ARMS[a].get("use_dagger_r2") for a in arm_names):
        r2_eps = dvd.scan_episodes(
            args.dagger_r2_root, "train", tag="dagger_r2",
            drop_collision_frames=True, drop_spin_stalls=True, with_sector_dists=False)
        dagger_eps = dagger_eps + r2_eps
    need_dino = any(ABLATION_ARMS[a]["backbone"] == "dino" for a in arm_names)
    need_c224 = any(ABLATION_ARMS[a]["backbone"] == "clip" and ABLATION_ARMS[a].get("clip_image_size") == 224
                    for a in arm_names)
    cache_meta = dvd.build_all_feature_caches(
        args.feature_cache or DEFAULT_CACHE_DIR, [*train_eps, *val_eps], dagger_eps,
        dino_weights=args.dino_weights, clip_dir=args.clip_dir, device=args.device,
        need_dino=need_dino, need_clip224=need_c224)
    cache_sec = round(time.monotonic() - t0, 2)
    print(f"[suite] 冻结主干特征缓存就绪（耗时 {cache_sec}s），并行启动指定同超参实验组", flush=True)

    cache_dir = args.feature_cache or DEFAULT_CACHE_DIR
    has_pg = any(ABLATION_ARMS[a].get("use_pose_graph") for a in arm_names)
    if has_pg:
        from proto import pose_graph_data as pgd
        pgd.ensure_pose_graph_cache(cache_dir, args.clip_dir, device=args.device)
    torch.cuda.empty_cache()

    def _launch_one(arm_name: str) -> dict:
        arm_out = os.path.join(suite_dir, arm_name)
        os.makedirs(arm_out, exist_ok=True)
        log_path = os.path.join(arm_out, "train.log")
        cmd = [
            sys.executable, os.path.abspath(__file__),
            "--mode", "train", "--arm", arm_name, "--out", arm_out, "--allow-existing",
            "--train-root", args.train_root, "--val-root", args.val_root,
            "--dagger-root", args.dagger_root, "--dagger-r2-root", args.dagger_r2_root,
            "--feature-cache", cache_dir,
            *(["--init-ckpt", args.init_ckpt] if (args.init_ckpt and ABLATION_ARMS[arm_name].get("init_from_e8c")) else []),
            "--seed", str(PARALLEL_LOCKED_ARGS["seed"]),
            "--batch-size", str(PARALLEL_LOCKED_ARGS["batch_size"]),
            "--steps-per-epoch", str(PARALLEL_LOCKED_ARGS["steps_per_epoch"]),
            "--epochs", str(PARALLEL_LOCKED_ARGS["epochs"]),
            "--patience", str(PARALLEL_LOCKED_ARGS["patience"]),
            "--lr", str(PARALLEL_LOCKED_ARGS["lr"]),
            "--weight-decay", str(PARALLEL_LOCKED_ARGS["weight_decay"]),
            "--grad-clip", str(PARALLEL_LOCKED_ARGS["grad_clip"]),
            "--action-weighting", PARALLEL_LOCKED_ARGS["action_weighting"],
            "--select-metric", PARALLEL_LOCKED_ARGS["select_metric"],
        ]
        child_env = os.environ.copy()
        child_env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        with open(log_path, "w", encoding="utf-8") as log_fh:
            res = subprocess.run(cmd, cwd=ROOT, env=child_env, stdout=log_fh, stderr=subprocess.STDOUT, check=False)
        if res.returncode not in (0, 3):
            raise RuntimeError(f"实验臂 {arm_name} 失败 rc={res.returncode}，详见 {log_path}")
        return json.load(open(os.path.join(arm_out, "run_summary.json"), encoding="utf-8"))

    max_jobs = PARALLEL_PG_MAX_JOBS if has_pg else PARALLEL_MAX_JOBS
    ordered_arms = sorted(arm_names, key=lambda name: int(ABLATION_ARMS[name].get("pg_gpu_warmup_steps", 0)))
    t_train0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=min(max_jobs, len(ordered_arms))) as pool:
        results = list(pool.map(_launch_one, ordered_arms))
    parallel_sec = round(time.monotonic() - t_train0, 2)

    report = {
        "created_at": utc_now(),
        "suite_dir": suite_dir,
        "locked_hyperparameters": PARALLEL_LOCKED_ARGS,
        "cache_meta": cache_meta,
        "cache_seconds": cache_sec,
        "parallel_train_seconds": parallel_sec,
        "total_wall_seconds": round(time.monotonic() - t0, 2),
        "arms": {row["arm"]: row for row in results},
    }
    write_json(os.path.join(suite_dir, "ablation_summary.json"), report)
    with open(os.path.join(suite_dir, "DONE"), "w", encoding="utf-8") as fh:
        fh.write(f"rc=0 finished_at={utc_now()}\n")
    print(f"[suite] 全部 {len(results)} 组并行消融完成：训练墙钟 {parallel_sec}s，汇总写入 {suite_dir}/ablation_summary.json",
          flush=True)
    return 0


def run_overfit(args) -> int:
    out_dir = prepare_out_dir(args.out, allow_existing=False)
    gpu = gpu_snapshot(args.min_free_gpu_mb)
    train_eps = dvd.scan_episodes(args.train_root, "train")
    val_eps = dvd.scan_episodes(args.val_root, "val")
    selected = sorted([ep for ep in train_eps if ep.stops.sum() > 0], key=len)[:4]
    vocab = dv.build_vocabulary([ep.text for ep in train_eps]) if args.backbone == "dino" else [dv.PAD_TOKEN, dv.UNK_TOKEN]

    device = torch.device(args.device)
    model, store, _flip_store, val_store, text_bank, d_sha, c_sha = _build_model_and_stores(
        args, selected, val_eps, vocab, device)
    stats = label_stats(selected)
    cw = torch.tensor(class_weights_from_counts(stats["action_counts"], mode=args.action_weighting),
                      dtype=torch.float32, device=device)
    pw = torch.tensor(pos_weight_from_stops(stats), dtype=torch.float32, device=device)
    clip_index = build_clip_index(selected, args.clip_len, args.clip_stride)
    opt = torch.optim.AdamW(model.trainable_parameters(), lr=args.lr, weight_decay=args.weight_decay)
    rng = random.Random(args.seed)

    for _ in range(args.overfit_steps):
        samples = _build_step_samples(selected, clip_index, rng, args.overfit_batch,
                                      args.clip_len, args.full_episode, model.config.max_history)
        batch = collate_sequence_batch(store, selected, samples, text_bank=text_bank,
                                       backbone=model.config.backbone, vocab=vocab,
                                       max_len=model.config.max_instruction_len)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = _forward_batch(model, batch, bool(args.feature_cache))
            parts = loss_parts(out, batch, cw, pw, args.stop_loss_weight)
        parts["total"].backward()
        torch.nn.utils.clip_grad_norm_(list(model.trainable_parameters()), args.grad_clip)
        opt.step()

    final_m, _ = evaluate_protocol(model, selected, store, cw, pw, args.stop_loss_weight,
                                   full_episode=args.full_episode, use_cached=bool(args.feature_cache),
                                   text_bank=text_bank)
    ckpt_path = os.path.join(out_dir, "checkpoint.pt")
    dino_info, clip_info = backbone_meta(model, d_sha, c_sha)
    save_checkpoint(ckpt_path, model, {"mode": "overfit", "gpu": gpu}, dino_info, clip_info)
    lang = run_language_check(model, val_eps, val_store, os.path.join(out_dir, "language_check.json"),
                              checkpoint=ckpt_path, use_cached=bool(args.feature_cache), text_bank=text_bank)
    write_json(os.path.join(out_dir, "metrics.json"), {"final": final_m, "language_check": lang["verdict"]})
    return 0


def run_langcheck(args) -> int:
    out_dir = prepare_out_dir(args.out, allow_existing=False)
    model, _ckpt = dv.load_policy_from_checkpoint(args.ckpt, device=args.device, map_location="cpu")
    val_eps = dvd.scan_episodes(args.val_root, "val")
    attach_tokens_for_backbone(val_eps, model.vocab, model.config.backbone,
                               model.config.max_instruction_len, args.clip_dir)
    val_store = load_frames(val_eps, args.threads, "langcheck-val")
    rep = run_language_check(model, val_eps, val_store, os.path.join(out_dir, "language_check.json"),
                             checkpoint=args.ckpt, frames_to_check=args.langcheck_frames)
    return 0 if rep["verdict"]["passed"] else 3


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="DirectVLN 训练与同超参多实验并行消融入口")
    parser.add_argument("--mode", choices=("train", "overfit", "langcheck", "parallel_ablation"), required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--arm", choices=tuple(ABLATION_ARMS), default=None)
    parser.add_argument("--arms", default="", help="parallel_ablation 可选指定子集，空=全部 6 臂")
    parser.add_argument("--train-root", default=DEFAULT_TRAIN_ROOT)
    parser.add_argument("--val-root", default=DEFAULT_VAL_ROOT)
    parser.add_argument("--dagger-root", default=DEFAULT_DAGGER_ROOT)
    parser.add_argument("--dagger-r2-root", default=DEFAULT_DAGGER_R2_ROOT)
    parser.add_argument("--init-ckpt", default="")
    parser.add_argument("--feature-cache", default="")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dino-weights", default=DEFAULT_WEIGHTS)
    parser.add_argument("--dino-dtype", default="bfloat16")
    parser.add_argument("--clip-dir", default=DEFAULT_CLIP_DIR)
    parser.add_argument("--backbone", choices=("dino", "clip"), default="dino")
    parser.add_argument("--clip-image-size", type=int, default=224)
    parser.add_argument("--temporal-arch", choices=("gru", "causal_transformer"), default="gru")
    parser.add_argument("--temporal-layers", type=int, default=1)
    parser.add_argument("--struct-dim", type=int, default=48)
    parser.add_argument("--fusion-layers", type=int, default=1)
    parser.add_argument("--goal-film", action="store_true")
    parser.add_argument("--joint-fusion", action="store_true")
    parser.add_argument("--full-episode", action="store_true")
    parser.add_argument("--aux-supervision", action="store_true")
    parser.add_argument("--calibrate-stop", action="store_true")
    parser.add_argument("--use-dagger", action="store_true")
    parser.add_argument("--use-dagger-r2", action="store_true")
    parser.add_argument("--use-paraphrases", action="store_true")
    parser.add_argument("--use-pose-graph", action="store_true")
    parser.add_argument("--pg-contrastive", action="store_true")
    parser.add_argument("--pg-gpu-warmup-steps", type=int, default=0)
    parser.add_argument("--corner-focus", action="store_true")
    parser.add_argument("--pg-spatial-only", action="store_true")
    parser.add_argument("--init-from-e8c", action="store_true")
    parser.add_argument("--dual-stream", action="store_true")
    parser.add_argument("--subgoal-focus", action="store_true")
    parser.add_argument("--use-onboard-student", action="store_true")
    parser.add_argument("--model-dim", type=int, default=LOCKED_MODEL_DIM)
    parser.add_argument("--attn-heads", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--threads", type=int, default=THREADS)
    parser.add_argument("--clip-len", type=int, default=CLIP_LEN)
    parser.add_argument("--clip-stride", type=int, default=CLIP_STRIDE)
    parser.add_argument("--batch-size", type=int, default=BATCH_CLIPS)
    parser.add_argument("--steps-per-epoch", type=int, default=STEPS_PER_EPOCH)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--grad-clip", type=float, default=GRAD_CLIP)
    parser.add_argument("--action-weighting", choices=("inverse", "sqrt_inverse", "nav_balanced"), default="inverse")
    parser.add_argument("--stop-loss-weight", type=float, default=STOP_LOSS_WEIGHT)
    parser.add_argument("--max-minutes", type=float, default=MAX_TRAIN_MINUTES)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--min-delta", type=float, default=MIN_DELTA)
    parser.add_argument("--select-metric", choices=("action_macro_f1", "stop_auc", "combined"),
                        default=SELECT_METRIC)
    parser.add_argument("--min-free-gpu-mb", type=int, default=MIN_FREE_GPU_MB)
    parser.add_argument("--allow-existing", action="store_true")
    parser.add_argument("--overfit-steps", type=int, default=OVERFIT_STEPS)
    parser.add_argument("--overfit-batch", type=int, default=OVERFIT_BATCH)
    parser.add_argument("--ckpt", default=None)
    parser.add_argument("--langcheck-frames", type=int, default=8)
    args = parser.parse_args(argv)
    if args.mode == "langcheck" and not args.ckpt:
        parser.error("--mode langcheck 需要 --ckpt")
    if args.device != "cuda":
        parser.error("只支持 device=cuda")
    return args


_MODE_RUNNERS = {
    "overfit": run_overfit,
    "train": run_train,
    "langcheck": run_langcheck,
    "parallel_ablation": run_parallel_ablation,
}


def main(argv=None) -> int:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    return _MODE_RUNNERS[args.mode](args)


if __name__ == "__main__":
    sys.exit(main())
