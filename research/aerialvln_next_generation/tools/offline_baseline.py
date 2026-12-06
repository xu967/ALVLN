#!/usr/bin/env python3
"""AerialVLN-S 离线动作预测基线：GeoECPT 真实 RGB 帧 + 冻结 CLIP + 因果 Transformer。

只做离线单步动作诊断，不做闭环，也不产生官方 SR。目的是在拿到模拟器之前先用真实
AerialVLN 图像验证「数据对齐 -> 特征 -> 时序策略 -> 指标」整条链路，并给后续闭环模型
一个可复现的下界。

阶段（可单独跑，产物都落在 OUT 下）：
  index     从 AerialVLN-S 标注与 GeoECPT NPZ 建样本表
  features  用冻结 CLIP 抽图像/指令特征
  train     训练因果 Transformer 动作头
  eval      在 val_seen / val_unseen 的 GeoECPT 覆盖集上评估
  all       index -> features -> train -> eval

跑法：
  PY=/root/rivermind-data/uav_rgb/envs/airvln/bin/python
  $PY tools/offline_baseline.py index
  $PY tools/offline_baseline.py features
  setsid nohup $PY tools/offline_baseline.py train > $OUT/train.log 2>&1 < /dev/null &
  $PY tools/offline_baseline.py eval --ckpt $OUT/ckpt/best.pt
"""
from __future__ import annotations

import argparse
import collections
import glob
import io
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

# 多进程训练时默认线程数会让 collate 慢 10 倍以上；每个进程限 2 线程
torch.set_num_threads(int(os.environ.get("ALVLN_THREADS", 2)))
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

# ============================================================== 配置区
# 路径
S_DIR = "/root/rivermind-data/scratch_audit/nextgen/variants"          # AerialVLN-S 标注
# 可给多个根，用 os.pathsep 分隔；后渲染的轨迹补在 GeoECPT 后面
GEO_ROOT = os.environ.get("ALVLN_GEO_ROOT",
                          "/root/rivermind-data/geoecpt_vln/compact_rgbd")  # NPZ 根目录
CLIP_DIR = ("/root/rivermind-data/uav_rgb/baselines/clip-vit-base-patch32/"
            "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268")                # 本地 CLIP ViT-B/32
OUT = os.environ.get("ALVLN_OUT", "/root/rivermind-data/uav_rgb/alvln-offline-baseline")  # 产物放数据盘

# 数据
MAX_FRAMES = int(os.environ.get("ALVLN_MAX_FRAMES", 512))  # 全量 S 最长 514 步，全量训练时设 520
VAL_SEEN_SPLIT = "val_seen"
VAL_UNSEEN_SPLIT = "val_unseen"
# official: 官方口径，train 全量（含与 val_seen 共享的轨迹）；internal: 轨迹互斥 + 内部 dev
PROTOCOL = os.environ.get("ALVLN_PROTOCOL", "internal")
DEV_FRAC = float(os.environ.get("ALVLN_DEV_FRAC", 0.0))   # >0 时从 train 按轨迹划内部 dev
DEV_SEED = int(os.environ.get("ALVLN_DEV_SEED", 20261206))
SELECT_MAX = int(os.environ.get("ALVLN_SELECT_MAX", 0))  # >0 时每轮只用前 N 条 dev 选模，最终评估仍用全量
TRAIN_FRAC = float(os.environ.get("ALVLN_TRAIN_FRAC", 1.0))  # 数据规模对照，按轨迹哈希嵌套取前 f
EXCLUDE_IDS = os.environ.get("ALVLN_EXCLUDE_IDS", "")     # JSON 列表，排除的 episode_id
INPUT_ABLATION = os.environ.get("ALVLN_INPUT_ABLATION", "none")  # none/text/image/last_frame
FORK_WEIGHT = float(os.environ.get("ALVLN_FORK_WEIGHT", 0.0))  # >1 时提高分叉步的动作损失权重
FORK_INDEX = os.environ.get("ALVLN_FORK_INDEX",
                            "/root/rivermind-data/uav_rgb/alvln-diagnostics/diagnostic_set.json")

# 特征
IMG_BATCH = 96            # CLIP B/32 224px，fp16；4080 上约 1.6 GB 峰值
JPEG_WORKERS = 12         # 解码是 CPU 瓶颈，12 线程够喂满 GPU

# 模型
D_MODEL = int(os.environ.get("ALVLN_D", 384))   # 特征 512 -> 384；再宽在这个数据量上只会过拟合
N_LAYERS = int(os.environ.get("ALVLN_LAYERS", 4))
N_HEADS = 8
DROPOUT = 0.1
MAX_LEN = MAX_FRAMES + 1  # 指令 token + 帧

# 训练
EPOCHS = int(os.environ.get("ALVLN_EPOCHS", 40))  # 默认 40；1905 个 episode-instruction，批 8，约 9500 步
BATCH = 8
LR = float(os.environ.get("ALVLN_LR", 3e-4))       # DAgger 微调时调低，避免覆盖 V1 权重
WEIGHT_DECAY = 0.05
GRAD_CLIP = 1.0
SEED = int(os.environ.get("ALVLN_SEED", 20261205))
STOP_BCE_W = float(os.environ.get("ALVLN_W_STOP", 0.2))  # 0 表示只用八类动作里的 STOP 类，独立 STOP 头不训练
INIT_CKPT = os.environ.get("ALVLN_INIT_CKPT", "")        # 非空时从该 checkpoint 权重继续训练（DAgger）
EXTRA_INDEX = os.environ.get("ALVLN_EXTRA_INDEX", "")    # 追加训练样本 JSONL（DAgger 采集的帧）
CLASS_WEIGHT_POWER = 0.5  # 1/sqrt(频率) 后再归一化；STOP 只占约 1%

# v2 辅助监督：几何阶段标签（相对目标方位、距离、路径进度）与配对指令反事实
AUX_ENABLE = os.environ.get("ALVLN_AUX", "1") == "1"
CF_ENABLE = os.environ.get("ALVLN_CF", "1") == "1"
AUX_BEARING_W = float(os.environ.get("ALVLN_W_BEARING", 0.2))   # 固定帧 1.07% 的指令敏感性说明动作头几乎不用语言
AUX_DISTANCE_W = float(os.environ.get("ALVLN_W_DIST", 0.1))
AUX_PROGRESS_W = float(os.environ.get("ALVLN_W_PROG", 0.1))
CF_BEARING_W = float(os.environ.get("ALVLN_W_CF", 0.2))         # 同帧、配对指令、配对目标的方位损失
ORACLE_CF = os.environ.get("ALVLN_ORACLE_CF", "0") == "1"       # 配对指令下用几何控制器生成动作标签
ORACLE_W = float(os.environ.get("ALVLN_W_ORACLE", 0.5))
ORACLE_MASK = os.environ.get("ALVLN_ORACLE_MASK", "all")        # all / first8 / aligned
SELECT = os.environ.get("ALVLN_SELECT", "loss")                 # loss / acc
TOKEN_TEXT = os.environ.get("ALVLN_TOKEN_TEXT", "0") == "1"     # 77 个 CLIP 文本 token，不做池化
TEXT_FILE = os.environ.get("ALVLN_TEXT_FILE", "text.npy")       # 可换成微调文本编码器抽出的 text_ft.npy
TEXT_LEN = 77

ACTION_NAMES = {0: "STOP", 1: "FORWARD", 2: "LEFT", 3: "RIGHT",
                4: "UP", 5: "DOWN", 6: "MOVE_LEFT", 7: "MOVE_RIGHT"}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def ensure_dirs():
    for sub in ("", "index", "feats/img", "feats", "ckpt", "eval"):
        os.makedirs(os.path.join(OUT, sub), exist_ok=True)


# ------------------------------------------------------------------ index
def load_split(split):
    with open(os.path.join(S_DIR, f"AerialVLN-S_{split}.json")) as handle:
        return json.load(handle)["episodes"]


def geo_paths():
    out = {}
    for root in GEO_ROOT.split(os.pathsep):
        for path in glob.glob(os.path.join(root, "env_*", "*.npz")):
            out.setdefault(os.path.basename(path)[:-4], path)
    return out


def build_index():
    ensure_dirs()
    geo = geo_paths()
    train = load_split("train")
    val_seen = load_split(VAL_SEEN_SPLIT)
    val_unseen = load_split(VAL_UNSEEN_SPLIT)
    seen_traj = {e["trajectory_id"] for e in val_seen}
    unseen_traj = {e["trajectory_id"] for e in val_unseen}
    exclude = set()
    if EXCLUDE_IDS:
        with open(EXCLUDE_IDS) as handle:
            exclude = set(json.load(handle))
        log(f"excluded episode ids {len(exclude)} from {EXCLUDE_IDS}")
    rows = []

    def add(episodes, split, allowed):
        kept = [e for e in episodes
                if e["trajectory_id"] in allowed and e["trajectory_id"] in geo
                and e["episode_id"] not in exclude]
        for e in kept:
            rows.append({
                "episode_id": e["episode_id"],
                "trajectory_id": e["trajectory_id"],
                "scene_id": int(e["scene_id"]),
                "split": split,
                "instruction": e["instruction"]["instruction_text"],
                "npz": geo[e["trajectory_id"]],
                "n_actions": len(e["actions"]),
                "goal": e["goals"][0]["position"],
                "start_position": e["start_position"],
            })
        return kept

    if PROTOCOL == "official":
        train_ok = set(geo)
    else:
        train_ok = set(geo) - seen_traj - unseen_traj
    # 内部 dev：按 trajectory 确定性分组，只从可训练轨迹里划
    dev_traj = set()
    if DEV_FRAC > 0:
        import hashlib
        candidates = sorted({e["trajectory_id"] for e in train if e["trajectory_id"] in train_ok})
        for tid in candidates:
            h = hashlib.sha256(f"{DEV_SEED}:{tid}".encode()).hexdigest()
            if int(h[:8], 16) / 0xFFFFFFFF < DEV_FRAC:
                dev_traj.add(tid)
        log(f"internal dev trajectories {len(dev_traj)}/{len(candidates)}")
    # 数据规模对照：dev 固定，train 按轨迹哈希排序后取前 TRAIN_FRAC 比例，保证嵌套
    subset_ok = set(train_ok)
    if TRAIN_FRAC < 1.0:
        import hashlib
        candidates = sorted({e["trajectory_id"] for e in train
                             if e["trajectory_id"] in train_ok and e["trajectory_id"] not in dev_traj})
        order = sorted(candidates, key=lambda t: hashlib.sha256(
            f"subset:{DEV_SEED}:{t}".encode()).hexdigest())
        keep_n = max(1, int(round(TRAIN_FRAC * len(order))))
        subset_ok = set(order[:keep_n]) | dev_traj
        log(f"train subset {TRAIN_FRAC:.2f}: {keep_n}/{len(order)} train trajectories")
    for e in train:
        if e["trajectory_id"] in subset_ok and e["trajectory_id"] in geo and e["episode_id"] not in exclude:
            rows.append({
                "episode_id": e["episode_id"],
                "trajectory_id": e["trajectory_id"],
                "scene_id": int(e["scene_id"]),
                "split": "internal_dev" if e["trajectory_id"] in dev_traj else "train",
                "instruction": e["instruction"]["instruction_text"],
                "npz": geo[e["trajectory_id"]],
                "n_actions": len(e["actions"]),
                "goal": e["goals"][0]["position"],
                "start_position": e["start_position"],
            })
    add(val_seen, "val_seen", set(geo))
    add(val_unseen, "val_unseen", set(geo))

    counts = collections.Counter((r["split"], r["trajectory_id"]) for r in rows)
    per_split = collections.Counter(r["split"] for r in rows)
    traj_per_split = collections.defaultdict(set)
    for r in rows:
        traj_per_split[r["split"]].add(r["trajectory_id"])

    with open(os.path.join(OUT, "index", "samples.jsonl"), "w") as handle:
        for r in rows:
            handle.write(json.dumps(r) + "\n")

    summary = {
        "schema": "alvln.offline_baseline.index.v1",
        "protocol": PROTOCOL,
        "dev_frac": DEV_FRAC,
        "train_frac": TRAIN_FRAC,
        "max_frames": MAX_FRAMES,
        "input_ablation": INPUT_ABLATION,
        "note": ("official: all train trajectories included (may overlap val_seen)"
                 if PROTOCOL == "official" else
                 "trajectory-disjoint: trajectories in val_seen/val_unseen are excluded from train"),
        "episodes": dict(per_split),
        "trajectories": {k: len(v) for k, v in traj_per_split.items()},
        "train_episodes_per_trajectory": dict(collections.Counter(counts[k] for k in counts if k[0] == "train").most_common()),
        "val_seen_scenes": sorted({r["scene_id"] for r in rows if r["split"] == "val_seen"}),
        "val_unseen_scenes": sorted({r["scene_id"] for r in rows if r["split"] == "val_unseen"}),
        "total_rows": len(rows),
    }
    with open(os.path.join(OUT, "index", "summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
    log(f"index rows={len(rows)} episodes={dict(per_split)} trajectories={summary['trajectories']}")
    return summary


# --------------------------------------------------------------- features
def load_rows():
    with open(os.path.join(OUT, "index", "samples.jsonl")) as handle:
        return [json.loads(line) for line in handle]


def load_text_map(token_text=None):
    """episode_id -> pooled vector, or (77x512 tokens, mask) when token text is used."""
    token_text = TOKEN_TEXT if token_text is None else token_text
    with open(os.path.join(OUT, "feats", "text_ids.json")) as handle:
        ids = json.load(handle)
    if token_text:
        arr = np.load(os.path.join(OUT, "feats", "text_tokens.npy"))
        mask = np.load(os.path.join(OUT, "feats", "text_token_mask.npy"))
        return {eid: (arr[i], mask[i]) for i, eid in enumerate(ids)}
    vecs = np.load(os.path.join(OUT, "feats", TEXT_FILE))
    return {eid: vecs[i] for i, eid in enumerate(ids)}


def text_pair(entry, device=None):
    """Turn a pooled vector or (tokens, mask) entry into batched tensors."""
    if isinstance(entry, tuple):
        tokens = torch.from_numpy(np.asarray(entry[0], dtype=np.float32)).unsqueeze(0)
        mask = torch.from_numpy(np.asarray(entry[1], dtype=bool)).unsqueeze(0)
    else:
        tokens = torch.from_numpy(np.asarray(entry, dtype=np.float32)).unsqueeze(0)
        mask = None
    if device is not None:
        tokens = tokens.to(device)
        mask = mask.to(device) if mask is not None else None
    return tokens, mask


def _decode_jpeg(payload):
    return np.asarray(Image.open(io.BytesIO(payload)).convert("RGB"))


# CLIP ViT-B/32 官方归一化参数；帧本来已是 224x224，跳过 PIL resize（实测 processor
# 每张约 14 ms，是这里的瓶颈）。
CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)


def to_pixel_values(images):
    x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float().div_(255.0)
    return (x - CLIP_MEAN) / CLIP_STD


def pose_yaw(poses):
    """Yaw from quaternions stored as [x, y, z, qx, qy, qz, qw]."""
    qx, qy, qz, qw = poses[:, 3], poses[:, 4], poses[:, 5], poses[:, 6]
    return np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def aux_labels(poses, goal):
    """Per-frame supervision: sin/cos of goal bearing, log distance, path progress.

    Labels come from the expert poses and are used only in training; the policy
    never receives poses, goals or coordinates as input.
    """
    yaw = pose_yaw(poses)
    dx = float(goal[0]) - poses[:, 0]
    dy = float(goal[1]) - poses[:, 1]
    bearing = np.arctan2(dy, dx) - yaw
    bearing = (bearing + np.pi) % (2 * np.pi) - np.pi
    dist = np.hypot(dx, dy)
    steps = np.linalg.norm(np.diff(poses[:, :3], axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(steps)])
    progress = cum / cum[-1] if cum[-1] > 0 else np.zeros_like(cum)
    return np.stack([np.sin(bearing), np.cos(bearing), np.log1p(dist), progress],
                    axis=1).astype(np.float32)


def oracle_actions(poses, goal, stop_radius=2.0, turn_deg=15.0):
    """Greedy 8-action labels toward a goal, used only on counterfactual samples.

    Same action semantics as the AirSim adapter: x/y in meters, z down, yaw in
    radians, UP decreases z. This is a training-time teacher; inference never
    sees poses or goals.
    """
    yaw = pose_yaw(poses)
    dx = float(goal[0]) - poses[:, 0]
    dy = float(goal[1]) - poses[:, 1]
    dz = float(goal[2]) - poses[:, 2]
    bearing = (np.arctan2(dy, dx) - yaw + np.pi) % (2 * np.pi) - np.pi
    dist = np.hypot(dx, dy)
    turn = np.radians(turn_deg)
    acts = np.full(len(poses), 1, dtype=np.int64)
    acts[bearing > turn] = 3          # RIGHT
    acts[bearing < -turn] = 2         # LEFT
    aligned = np.abs(bearing) <= turn
    acts[aligned & (dz < -1.0)] = 4   # goal above -> UP
    acts[aligned & (dz > 1.0)] = 5    # goal below -> DOWN
    acts[(dist <= stop_radius) & (np.abs(dz) <= 1.0)] = 0
    return acts


def build_partner_map(rows, max_start_m=1.0, min_goal_m=10.0):
    """Same-start, different-goal counterfactual instruction for each sample."""
    cells = collections.defaultdict(list)
    for r in rows:
        sp = r["start_position"]
        cells[(r["scene_id"], round(sp[0] / 2), round(sp[1] / 2), round(sp[2] / 2))].append(r)
    out = {}
    for group in cells.values():
        for a in group:
            best = None
            for b in group:
                if b["episode_id"] == a["episode_id"]:
                    continue
                if math.dist(a["start_position"], b["start_position"]) > max_start_m:
                    continue
                gap = math.dist(a["goal"], b["goal"])
                if gap < min_goal_m:
                    continue
                if best is None or gap > best[0]:
                    best = (gap, b)
            if best is not None:
                out[a["episode_id"]] = {"episode_id": best[1]["episode_id"],
                                        "goal": best[1]["goal"], "gap_m": float(best[0])}
    return out


def extract_features():
    ensure_dirs()
    from transformers import CLIPModel, CLIPProcessor

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = CLIPModel.from_pretrained(CLIP_DIR).to(device).eval()
    if device.type == "cuda":
        model = model.half()
    processor = CLIPProcessor.from_pretrained(CLIP_DIR)
    log(f"CLIP on {device} ({'fp16' if device.type == 'cuda' else 'fp32'})")

    rows = load_rows()
    by_traj = collections.defaultdict(list)
    for r in rows:
        by_traj[r["trajectory_id"]].append(r)

    # 指令特征：按 episode 存，避免同一轨迹多条指令重复算
    text_ids, text_vecs = [], []
    with torch.no_grad():
        for batch_start in range(0, len(rows), 64):
            batch = rows[batch_start:batch_start + 64]
            inputs = processor(text=[r["instruction"] for r in batch], return_tensors="pt",
                               padding=True, truncation=True, max_length=77).to(device)
            feats = model.get_text_features(**inputs).float().cpu().numpy().astype(np.float16)
            text_ids.extend(r["episode_id"] for r in batch)
            text_vecs.append(feats)
    text_vecs = np.concatenate(text_vecs)
    np.save(os.path.join(OUT, "feats", "text.npy"), text_vecs)
    with open(os.path.join(OUT, "feats", "text_ids.json"), "w") as handle:
        json.dump(text_ids, handle)
    log(f"text features {text_vecs.shape}")

    # 图像特征：每条轨迹一个 .npy
    for n, (traj, trows) in enumerate(sorted(by_traj.items()), 1):
        dst = os.path.join(OUT, "feats", "img", traj + ".npy")
        if os.path.exists(dst):
            continue
        with np.load(trows[0]["npz"], allow_pickle=True) as z:
            jpegs = z["rgb_jpeg"][:MAX_FRAMES]
        with ThreadPoolExecutor(JPEG_WORKERS) as pool:
            imgs = list(pool.map(_decode_jpeg, jpegs))
        feats = []
        with torch.no_grad():
            for start in range(0, len(imgs), IMG_BATCH):
                batch = to_pixel_values(imgs[start:start + IMG_BATCH]).to(device)
                out = model.get_image_features(pixel_values=batch.half())
                feats.append(out.float().cpu().numpy().astype(np.float16))
        np.save(dst, np.concatenate(feats))
        if n % 100 == 0:
            log(f"image features {n}/{len(by_traj)}")


def extract_token_features():
    """Last-layer CLIP text tokens (77 x 512) for every sample, no pooling."""
    ensure_dirs()
    from transformers import CLIPModel, CLIPProcessor

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CLIPModel.from_pretrained(CLIP_DIR).to(device).eval()
    processor = CLIPProcessor.from_pretrained(CLIP_DIR)
    rows = load_rows()
    tokens, masks = [], []
    with torch.no_grad():
        for start in range(0, len(rows), 128):
            batch = [r["instruction"] for r in rows[start:start + 128]]
            inputs = processor(text=batch, return_tensors="pt", padding="max_length",
                               truncation=True, max_length=TEXT_LEN).to(device)
            out = model.text_model(input_ids=inputs["input_ids"],
                                   attention_mask=inputs["attention_mask"]).last_hidden_state
            tokens.append(out.cpu().numpy().astype(np.float16))
            masks.append(inputs["attention_mask"].cpu().numpy().astype(bool))
    np.save(os.path.join(OUT, "feats", "text_tokens.npy"), np.concatenate(tokens))
    np.save(os.path.join(OUT, "feats", "text_token_mask.npy"), np.concatenate(masks))
    with open(os.path.join(OUT, "feats", "text_ids.json"), "w") as handle:
        json.dump([r["episode_id"] for r in rows], handle)
    log(f"token features {np.concatenate(tokens).shape}")


# ------------------------------------------------------------------ model
class TemporalPolicy(nn.Module):
    def __init__(self, d=D_MODEL, layers=N_LAYERS, heads=N_HEADS, dropout=DROPOUT,
                 n_actions=8, max_len=MAX_LEN, aux=False, token_text=False):
        super().__init__()
        self.img_proj = nn.Linear(512, d)
        self.txt_proj = nn.Linear(512, d)
        self.pos = nn.Embedding(max_len, d)
        self.token_text = token_text
        if token_text:
            self.text_pos = nn.Embedding(TEXT_LEN, d)
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, norm_first=True,
                                           batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.norm = nn.LayerNorm(d)
        self.action_head = nn.Linear(d, n_actions)
        self.stop_head = nn.Linear(d, 1)
        self.aux = aux
        if aux:
            self.bearing_head = nn.Linear(d, 2)   # sin/cos of goal bearing
            self.dist_head = nn.Linear(d, 1)      # log1p(2D distance to goal)
            self.progress_head = nn.Linear(d, 1)  # fraction of expert path covered

    def forward(self, img, txt, key_padding_mask=None, txt_mask=None, return_aux=False,
                return_state=False):
        b, t, _ = img.shape
        if self.token_text:
            length = txt.shape[1]
            x = torch.cat([self.txt_proj(txt) + self.text_pos.weight[:length].unsqueeze(0),
                           self.img_proj(img) + self.pos.weight[:t].unsqueeze(0)], dim=1)
            x = self.drop(x)
            total = length + t
            mask = torch.zeros(total, total, dtype=torch.bool, device=x.device)
            mask[:length, length:] = True          # text tokens never see frames
            mask[length:, length:] = torch.triu(
                torch.ones(t, t, dtype=torch.bool, device=x.device), diagonal=1)
            parts = []
            parts.append(~txt_mask.bool() if txt_mask is not None
                         else torch.zeros(b, length, dtype=torch.bool, device=x.device))
            parts.append(key_padding_mask.bool() if key_padding_mask is not None
                         else torch.zeros(b, t, dtype=torch.bool, device=x.device))
            pad = torch.cat(parts, dim=1)
            h = self.encoder(x, mask=mask, src_key_padding_mask=pad)
            raw = h[:, length:]
        else:
            x = torch.cat([self.txt_proj(txt).unsqueeze(1), self.img_proj(img)], dim=1)
            x = self.drop(x + self.pos.weight[: t + 1].unsqueeze(0))
            causal = torch.triu(torch.ones(t + 1, t + 1, device=x.device, dtype=torch.bool),
                                diagonal=1)
            if key_padding_mask is not None:
                # 帧 mask 长度 t；前面多一个指令 token，永远有效
                key_padding_mask = torch.cat(
                    [torch.zeros(b, 1, dtype=torch.bool, device=x.device), key_padding_mask], dim=1)
            h = self.encoder(x, mask=causal, src_key_padding_mask=key_padding_mask)
            raw = h[:, 1:]
        # 保持 v1 的路径：动作头接 LayerNorm，STOP 头接原始输出；否则旧 checkpoint 的 STOP 指标会变
        normed = self.norm(raw)
        logits, stop = self.action_head(normed), self.stop_head(raw).squeeze(-1)
        if return_state:
            return logits, stop, normed
        if return_aux:
            if not self.aux:
                raise RuntimeError("checkpoint has no auxiliary heads")
            normed = self.norm(raw)
            return logits, stop, (self.bearing_head(normed), self.dist_head(normed).squeeze(-1),
                                  self.progress_head(normed).squeeze(-1))
        return logits, stop


class SampleSet:
    def __init__(self, rows, text_map):
        self.rows = []
        for r in rows:
            path = os.path.join(OUT, "feats", "img", r["trajectory_id"] + ".npy")
            if os.path.exists(path) and r["episode_id"] in text_map:
                self.rows.append((r, path, text_map[r["episode_id"]]))
        self.cache = {}

    def __len__(self):
        return len(self.rows)

    def get(self, i):
        row, path, entry = self.rows[i]
        if path not in self.cache:
            with np.load(row["npz"], allow_pickle=True) as z:
                actions = torch.from_numpy(z["actions"].astype(np.int64))
                poses = z["poses"].astype(np.float32)
            self.cache[path] = (np.load(path), actions, poses)
        feats, actions, poses = self.cache[path]
        t = min(len(feats), len(actions))
        feats_t = feats[:t].astype(np.float32)
        if INPUT_ABLATION == "image":
            feats_t = np.zeros_like(feats_t)
        elif INPUT_ABLATION == "last_frame" and len(feats_t):
            feats_t = feats_t.copy()
            feats_t[-1] = 0.0
        elif INPUT_ABLATION == "history" and len(feats_t):
            # 只保留历史帧：当前位置用上一帧，第一步全零
            shifted = np.zeros_like(feats_t)
            shifted[1:] = feats_t[:-1]
            feats_t = shifted
        if isinstance(entry, tuple):
            txt_np = np.asarray(entry[0], dtype=np.float32)
            if INPUT_ABLATION == "text":
                txt_np = np.zeros_like(txt_np)
            txt = torch.from_numpy(txt_np)
            txt_mask = torch.from_numpy(np.asarray(entry[1], dtype=bool))
        else:
            txt_np = np.asarray(entry, dtype=np.float32)
            if INPUT_ABLATION == "text":
                txt_np = np.zeros_like(txt_np)
            txt = torch.from_numpy(txt_np)
            txt_mask = None
        return (torch.from_numpy(feats_t), txt, actions[:t],
                poses[:t], row, txt_mask)


def collate(batch, partners=None):
    lengths = [len(x[0]) for x in batch]
    tmax = max(lengths)
    imgs = torch.zeros(len(batch), tmax, 512)
    txts = torch.stack([x[1] for x in batch])
    labels = torch.full((len(batch), tmax), -100, dtype=torch.long)
    aux = torch.zeros(len(batch), tmax, 4)
    aux_partner = torch.zeros(len(batch), tmax, 4) if partners is not None else None
    partner_mask = torch.zeros(len(batch), dtype=torch.bool)
    oracle = torch.full((len(batch), tmax), -100, dtype=torch.long)
    rows = []
    for i, (feats, _, actions, poses, row, _) in enumerate(batch):
        n = min(len(feats), len(actions), tmax)
        imgs[i, :n] = feats[:n]
        labels[i, :n] = actions[:n]
        if n:
            aux[i, :n] = torch.from_numpy(aux_labels(poses[:n], row["goal"]))
            partner = partners.get(row["episode_id"]) if partners is not None else None
            if partner is not None:
                aux_partner[i, :n] = torch.from_numpy(aux_labels(poses[:n], partner["goal"]))
                o = oracle_actions(poses[:n], partner["goal"])
                if ORACLE_MASK == "first8":
                    o[8:] = -100
                elif ORACLE_MASK == "aligned":
                    yaw = pose_yaw(poses[:n])
                    bearing = (np.arctan2(float(partner["goal"][1]) - poses[:n, 1],
                                          float(partner["goal"][0]) - poses[:n, 0])
                               - yaw + np.pi) % (2 * np.pi) - np.pi
                    o[np.abs(bearing) > np.radians(60)] = -100
                oracle[i, :n] = torch.from_numpy(o)
                partner_mask[i] = True
        rows.append(row)
    mask = labels == -100
    txt_mask = (torch.stack([x[5] for x in batch])
                if batch[0][5] is not None else None)
    return imgs, txts, labels, mask, aux, aux_partner, partner_mask, oracle, rows, txt_mask


def aux_losses(pred, target, valid):
    bearing, dist, progress = pred
    bearing = F.normalize(bearing, dim=-1)
    per_bearing = ((bearing - target[..., :2]) ** 2).sum(-1)
    denom = valid.sum().clamp_min(1)
    loss_b = (per_bearing * valid).sum() / denom
    loss_d = (F.smooth_l1_loss(dist, target[..., 2], reduction="none") * valid).sum() / denom
    loss_p = (((progress - target[..., 3]) ** 2) * valid).sum() / denom
    return AUX_BEARING_W * loss_b + AUX_DISTANCE_W * loss_d + AUX_PROGRESS_W * loss_p


def bearing_loss(pred, target, valid):
    pred = F.normalize(pred, dim=-1)
    per = ((pred - target) ** 2).sum(-1)
    return (per * valid).sum() / valid.sum().clamp_min(1)


def class_weights(samples):
    counts = torch.zeros(8, dtype=torch.float64)
    for i in range(len(samples)):
        acts = samples.get(i)[2]
        acts = acts[acts >= 0]   # DAgger 的不可恢复状态用 -100 标记，不计入类别频率
        counts += torch.bincount(acts, minlength=8)
    freq = counts / counts.sum()
    w = (1.0 / freq.clamp_min(1e-8)) ** CLASS_WEIGHT_POWER
    return (w / w.mean()).float(), counts.tolist()


def load_fork_map():
    if FORK_WEIGHT <= 0:
        return {}
    with open(FORK_INDEX) as handle:
        pairs = json.load(handle)["pairs"]
    out = collections.defaultdict(set)
    for p in pairs:
        out[p["a"]["episode_id"]].add(int(p["fork"]))
        out[p["b"]["episode_id"]].add(int(p["fork"]))
    return out


def train():
    ensure_dirs()
    torch.manual_seed(SEED)
    random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = load_rows()
    if EXTRA_INDEX:
        with open(EXTRA_INDEX) as handle:
            extra = [json.loads(line) for line in handle if line.strip()]
        rows = rows + extra
        log(f"extra training rows {len(extra)} from {EXTRA_INDEX}")
    text_map = load_text_map()

    train_rows = [r for r in rows if r["split"] == "train"]
    dev_rows = [r for r in rows if r["split"] == "internal_dev"]
    select_split = "internal_dev" if dev_rows else "val_seen"
    val_rows = dev_rows if dev_rows else [r for r in rows if r["split"] == "val_seen"]
    if SELECT_MAX > 0 and len(val_rows) > SELECT_MAX:
        val_rows = val_rows[:SELECT_MAX]
    trainset = SampleSet(train_rows, text_map)
    valset = SampleSet(val_rows, text_map)
    trajs = {r["trajectory_id"] for r in train_rows}
    valid_steps = sum(min(r["n_actions"], MAX_FRAMES) for r in train_rows)
    log(f"train samples {len(trainset)} trajectories {len(trajs)} valid_steps {valid_steps} "
        f"select_split {select_split} ({len(valset)}) protocol {PROTOCOL}")

    weights, counts = class_weights(trainset)
    log(f"action counts {dict(enumerate(counts))} weights {weights.tolist()}")
    partners = build_partner_map(train_rows) if (AUX_ENABLE and CF_ENABLE) else {}
    log(f"counterfactual partners: {len(partners)}/{len(train_rows)} train samples")
    fork_map = load_fork_map()
    if FORK_WEIGHT > 0:
        log(f"fork-weighted loss weight {FORK_WEIGHT}; episodes with fork steps {len(fork_map)}")
    model = TemporalPolicy(aux=AUX_ENABLE, token_text=TOKEN_TEXT).to(device)
    if INIT_CKPT:
        init = torch.load(INIT_CKPT, map_location="cpu")
        model.load_state_dict(init["model"])
        log(f"initialized from {INIT_CKPT} (epoch {init.get('epoch')})")
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    steps_per_epoch = math.ceil(len(trainset) / BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * steps_per_epoch,
                                                pct_start=0.1)
    weights = weights.to(device)

    best = -1.0 if SELECT == "acc" else 1e9
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = list(range(len(trainset)))
        random.shuffle(order)
        total, seen = 0.0, 0
        for start in range(0, len(order), BATCH):
            batch = [trainset.get(i) for i in order[start:start + BATCH]]
            (imgs, txts, labels, mask, aux, aux_partner, partner_mask,
             oracle, rows, txt_mask) = collate(batch, partners)
            imgs, txts, labels = imgs.to(device), txts.to(device), labels.to(device)
            mask, aux = mask.to(device), aux.to(device)
            aux_partner, partner_mask = aux_partner.to(device), partner_mask.to(device)
            oracle = oracle.to(device)
            if txt_mask is not None:
                txt_mask = txt_mask.to(device)
            if model.aux:
                logits, stop_logit, aux_pred = model(imgs, txts, key_padding_mask=mask,
                                                     txt_mask=txt_mask, return_aux=True)
            else:
                logits, stop_logit = model(imgs, txts, key_padding_mask=mask, txt_mask=txt_mask)
            if FORK_WEIGHT > 0:
                per = F.cross_entropy(logits.reshape(-1, 8), labels.reshape(-1),
                                      weight=weights, ignore_index=-100, reduction="none")
                per = per.reshape(labels.shape)
                step_w = torch.ones_like(labels, dtype=torch.float)
                for bi, row in enumerate(rows):
                    for t in fork_map.get(row["episode_id"], ()):
                        if t < labels.shape[1] and labels[bi, t] >= 0:
                            step_w[bi, t] = FORK_WEIGHT
                valid_w = step_w * (labels != -100).float()
                loss = (per * step_w).sum() / valid_w.sum().clamp_min(1.0)
            else:
                loss = F.cross_entropy(logits.reshape(-1, 8), labels.reshape(-1),
                                       weight=weights, ignore_index=-100)
            stop_target = (labels == 0).float()
            stop_mask = (labels != -100).float()
            loss = loss + STOP_BCE_W * F.binary_cross_entropy_with_logits(
                stop_logit, stop_target, weight=stop_mask)
            valid = ~mask
            if model.aux:
                loss = loss + aux_losses(aux_pred, aux, valid)
                if partner_mask.any():
                    txt_partner = torch.zeros_like(txts)
                    for i, row in enumerate(rows):
                        partner = partners.get(row["episode_id"])
                        if partner is not None:
                            entry = text_map[partner["episode_id"]]
                            vec = entry[0] if isinstance(entry, tuple) else entry
                            txt_partner[i] = torch.from_numpy(
                                np.asarray(vec, dtype=np.float32)).to(device)
                    logits_cf, _, aux_cf = model(imgs, txt_partner, key_padding_mask=mask,
                                                 txt_mask=txt_mask, return_aux=True)
                    cf_valid = valid & partner_mask.unsqueeze(1)
                    loss = loss + CF_BEARING_W * bearing_loss(
                        aux_cf[0], aux_partner[..., :2], cf_valid)
                    if ORACLE_CF:
                        loss = loss + ORACLE_W * F.cross_entropy(
                            logits_cf.reshape(-1, 8), oracle.reshape(-1),
                            weight=weights, ignore_index=-100)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
            sched.step()
            total += float(loss) * len(batch)
            seen += len(batch)
        train_loss = total / max(seen, 1)
        val_loss, metrics = evaluate_model(model, valset, device, weights)
        log(f"epoch {epoch:02d} train_loss {train_loss:.4f} val_loss {val_loss:.4f} "
            f"acc {metrics['accuracy']:.4f} macro_f1 {metrics['macro_f1']:.4f} "
            f"stop_p {metrics['stop_precision']:.3f} stop_r {metrics['stop_recall']:.3f}")
        state = {"model": model.state_dict(), "config": {"d": D_MODEL, "layers": N_LAYERS,
                 "heads": N_HEADS, "max_len": MAX_LEN, "aux": AUX_ENABLE,
                 "cf": CF_ENABLE, "seed": SEED,
                 "oracle_cf": ORACLE_CF, "oracle_w": ORACLE_W, "oracle_mask": ORACLE_MASK,
                 "select": SELECT, "token_text": TOKEN_TEXT, "text_file": TEXT_FILE,
                 "aux_weights": {"bearing": AUX_BEARING_W, "distance": AUX_DISTANCE_W,
                                 "progress": AUX_PROGRESS_W, "cf": CF_BEARING_W},
                 "stop_w": STOP_BCE_W, "lr": LR, "init_ckpt": INIT_CKPT,
                 "extra_index": EXTRA_INDEX, "epochs": EPOCHS,
                 "protocol": PROTOCOL, "max_frames": MAX_FRAMES,
                 "dev_frac": DEV_FRAC, "train_frac": TRAIN_FRAC,
                 "select_split": select_split,
                 "input_ablation": INPUT_ABLATION,
                 "exclude_ids": EXCLUDE_IDS}, "epoch": epoch}
        torch.save(state, os.path.join(OUT, "ckpt", "last.pt"))
        score = metrics["accuracy"] if SELECT == "acc" else val_loss
        if SELECT == "none":
            better = False   # 官方口径：轮数事先固定，不用 val 选模
        elif SELECT == "acc":
            better = score > best
        else:
            better = score < best
        if better:
            best = score
            torch.save(state, os.path.join(OUT, "ckpt", "best.pt"))
    if SELECT == "none":
        torch.save(state, os.path.join(OUT, "ckpt", "best.pt"))
    if torch.cuda.is_available():
        log(f"gpu peak memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    log("training done")


@torch.no_grad()
def evaluate_model(model, dataset, device, weights=None):
    model.eval()
    total, seen = 0.0, 0
    tp = fp = fn = 0
    correct = total_steps = 0
    confusion = [[0] * 8 for _ in range(8)]
    per_class_correct = collections.Counter()
    per_class_total = collections.Counter()
    per_class_pred = collections.Counter()
    final_stop_hit = final_stop_total = 0
    aux_sum = {"bearing_deg": 0.0, "dist_m": 0.0, "progress": 0.0}
    aux_count = 0
    for start in range(0, len(dataset), BATCH):
        batch = [dataset.get(i) for i in range(start, min(start + BATCH, len(dataset)))]
        imgs, txts, labels, mask, aux, _, _, _, _, txt_mask = collate(batch)
        imgs, txts, labels, mask = imgs.to(device), txts.to(device), labels.to(device), mask.to(device)
        aux = aux.to(device)
        if txt_mask is not None:
            txt_mask = txt_mask.to(device)
        if model.aux:
            logits, stop_logit, aux_pred = model(imgs, txts, key_padding_mask=mask,
                                                 txt_mask=txt_mask, return_aux=True)
        else:
            logits, stop_logit = model(imgs, txts, key_padding_mask=mask, txt_mask=txt_mask)
        loss = F.cross_entropy(logits.reshape(-1, 8), labels.reshape(-1),
                               weight=weights, ignore_index=-100)
        total += float(loss) * len(batch)
        seen += len(batch)
        pred = logits.argmax(-1)
        valid = labels != -100
        correct += int((pred[valid] == labels[valid]).sum())
        total_steps += int(valid.sum())
        for c in range(8):
            m = valid & (labels == c)
            per_class_total[c] += int(m.sum())
            per_class_correct[c] += int((pred[m] == c).sum())
            per_class_pred[c] += int((valid & (pred == c)).sum())
            for p in range(8):
                confusion[c][p] += int(((labels == c) & (pred == p) & valid).sum())
        if model.aux:
            ang_p = torch.atan2(aux_pred[0][..., 0], aux_pred[0][..., 1])
            ang_t = torch.atan2(aux[..., 0], aux[..., 1])
            diff = (ang_p - ang_t + math.pi) % (2 * math.pi) - math.pi
            aux_sum["bearing_deg"] += float((diff.abs() * valid).sum()) * 180.0 / math.pi
            dp = torch.expm1(aux_pred[1])
            dt = torch.expm1(aux[..., 2])
            aux_sum["dist_m"] += float(((dp - dt).abs() * valid).sum())
            aux_sum["progress"] += float(((aux_pred[2] - aux[..., 3]).abs() * valid).sum())
            aux_count += int(valid.sum())
        stop_p = (torch.sigmoid(stop_logit) > 0.5) & valid
        stop_t = (labels == 0) & valid
        tp += int((stop_p & stop_t).sum())
        fp += int((stop_p & ~stop_t).sum())
        fn += int((~stop_p & stop_t).sum())
        for i in range(len(batch)):
            n = int(valid[i].sum())
            if n == 0:
                continue
            final_stop_total += 1
            final_stop_hit += int(pred[i, n - 1].item() == 0)
    eps = 1e-9
    f1s = []
    for c in range(8):
        if per_class_total[c] == 0:
            continue
        precision = per_class_correct[c] / max(per_class_pred[c], 1)
        recall = per_class_correct[c] / max(per_class_total[c], 1)
        f1s.append(2 * precision * recall / max(precision + recall, eps))
    metrics = {
        "accuracy": correct / max(total_steps, 1),
        "macro_f1": float(np.mean(f1s)) if f1s else 0.0,
        "stop_precision": tp / max(tp + fp, 1),
        "stop_recall": tp / max(tp + fn, 1),
        "final_step_stop_rate": final_stop_hit / max(final_stop_total, 1),
        "per_class_acc": {ACTION_NAMES[c]: per_class_correct[c] / max(per_class_total[c], 1)
                          for c in range(8)},
        "per_class_support": dict(per_class_total),
        "confusion": {"rows_true_cols_pred": confusion, "labels": [ACTION_NAMES[c] for c in range(8)]},
        "steps": total_steps,
    }
    if model.aux and aux_count:
        metrics["aux"] = {
            "bearing_mae_deg": round(aux_sum["bearing_deg"] / aux_count, 4),
            "distance_mae_m": round(aux_sum["dist_m"] / aux_count, 4),
            "progress_mae": round(aux_sum["progress"] / aux_count, 6),
        }
    return total / max(seen, 1), metrics


def counterfactual_text(ckpt_path, tag=""):
    """Same frames, two instructions: the episode's own vs a same-start different-goal partner.

    Unlike a random shuffle, the partner instruction is a plausible command for
    this very start pose. If the per-frame argmax does not change, the policy
    cannot be reading the instruction. Fixed features make this deterministic;
    closed-loop runs are not comparable step by step because rendering varies.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = load_rows()
    state = torch.load(ckpt_path, map_location="cpu")
    cfg = state.get("config", {})
    text_map = load_text_map(cfg.get("token_text", False))
    model = TemporalPolicy(d=cfg.get("d", D_MODEL), layers=cfg.get("layers", N_LAYERS),
                           heads=cfg.get("heads", N_HEADS), aux=cfg.get("aux", False),
                           token_text=cfg.get("token_text", False)).to(device).eval()
    model.load_state_dict(state["model"])

    report = {"schema": "alvln.offline_baseline.counterfactual_text.v1", "ckpt": ckpt_path,
              "note": "fixed GeoECPT frames; partner = same start (<=1 m), different goal (>=10 m)",
              "splits": {}}
    for split in ("val_seen", "val_unseen"):
        episodes = {e["episode_id"]: e for e in load_split(split)}
        subset = [r for r in rows if r["split"] == split]
        by_scene = collections.defaultdict(list)
        for r in subset:
            by_scene[r["scene_id"]].append(r)
        per_episode = []
        changed = frames = correct_true = correct_partner = 0
        for r in subset:
            a = episodes.get(r["episode_id"])
            if a is None or r["episode_id"] not in text_map:
                continue
            best = None
            for other in by_scene[r["scene_id"]]:
                b = episodes.get(other["episode_id"])
                if b is None or b["episode_id"] == a["episode_id"] or other["episode_id"] not in text_map:
                    continue
                if math.dist(a["start_position"], b["start_position"]) > 1.0:
                    continue
                gap = math.dist(a["goals"][0]["position"], b["goals"][0]["position"])
                if gap >= 10.0 and (best is None or gap > best[0]):
                    best = (gap, other)
            if best is None:
                continue
            img_path = os.path.join(OUT, "feats", "img", r["trajectory_id"] + ".npy")
            if not os.path.exists(img_path):
                continue
            feats = np.load(img_path).astype(np.float32)
            with np.load(r["npz"], allow_pickle=True) as z:
                actions = z["actions"].astype(np.int64)
            t = min(len(feats), len(actions))
            img = torch.from_numpy(feats[:t]).unsqueeze(0).to(device)
            txt_a, mask_a = text_pair(text_map[a["episode_id"]], device)
            txt_b, mask_b = text_pair(text_map[best[1]["episode_id"]], device)
            with torch.no_grad():
                logits_a, _ = model(img, txt_a, txt_mask=mask_a)
                logits_b, _ = model(img, txt_b, txt_mask=mask_b)
            pred_a = logits_a[0].argmax(-1).cpu().numpy()
            pred_b = logits_b[0].argmax(-1).cpu().numpy()
            n_changed = int((pred_a != pred_b).sum())
            changed += n_changed
            frames += t
            correct_true += int((pred_a == actions[:t]).sum())
            correct_partner += int((pred_b == actions[:t]).sum())
            per_episode.append({
                "episode_id": a["episode_id"],
                "partner_episode_id": best[1]["episode_id"],
                "goal_gap_m": round(best[0], 4),
                "frames": t,
                "changed_steps": n_changed,
                "changed_rate": round(n_changed / max(t, 1), 6),
                "accuracy_true_instruction": round(float((pred_a == actions[:t]).mean()), 6),
                "accuracy_partner_instruction": round(float((pred_b == actions[:t]).mean()), 6),
            })
        report["splits"][split] = {
            "episodes": len(per_episode),
            "frames": frames,
            "changed_steps": changed,
            "changed_rate": round(changed / max(frames, 1), 6),
            "accuracy_true_instruction": round(correct_true / max(frames, 1), 6),
            "accuracy_partner_instruction": round(correct_partner / max(frames, 1), 6),
            "per_episode": per_episode,
        }
        log(f"counterfactual {split}: episodes {len(per_episode)} frames {frames} "
            f"changed {changed} ({changed / max(frames, 1):.4f})")
    path = os.path.join(OUT, "eval", f"counterfactual_text{tag}.json")
    with open(path, "w") as handle:
        json.dump(report, handle, indent=2)
    log(f"counterfactual report {path}")


def evaluate(ckpt_path, shuffle_text=False, tag=""):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = load_rows()
    state = torch.load(ckpt_path, map_location="cpu")
    cfg = state.get("config", {})
    text_map = load_text_map(cfg.get("token_text", False))
    model = TemporalPolicy(d=cfg.get("d", D_MODEL), layers=cfg.get("layers", N_LAYERS),
                           heads=cfg.get("heads", N_HEADS), aux=cfg.get("aux", False),
                           token_text=cfg.get("token_text", False)).to(device)
    model.load_state_dict(state["model"])
    report = {"schema": "alvln.offline_baseline.eval.v1", "ckpt": ckpt_path,
              "note": "offline single-step action metrics; NOT closed-loop SR",
              "shuffle_text": shuffle_text, "protocol": PROTOCOL}
    train_trajs = {r["trajectory_id"] for r in rows if r["split"] == "train"}
    for split in ("val_seen", "val_unseen"):
        subset = [r for r in rows if r["split"] == split]
        split_text = text_map
        if shuffle_text:
            rng = random.Random(SEED)
            ids = [r["episode_id"] for r in subset]
            vals = [text_map[i] for i in ids]
            rng.shuffle(vals)
            split_text = dict(text_map)
            split_text.update(dict(zip(ids, vals)))
        ds = SampleSet(subset, split_text)
        loss, metrics = evaluate_model(model, ds, device)
        shared = sum(1 for r in subset if r["trajectory_id"] in train_trajs)
        report[split] = {"episodes": len(ds), "loss": loss, **metrics,
                         "instructions_shared_with_train": shared}
        disjoint = [r for r in subset if r["trajectory_id"] not in train_trajs]
        if disjoint:
            dds = SampleSet(disjoint, split_text)
            dl, dm = evaluate_model(model, dds, device)
            report[split + "_disjoint"] = {"episodes": len(dds), "loss": dl, **dm}
        log(f"{split}: episodes {len(ds)} acc {metrics['accuracy']:.4f} "
            f"macro_f1 {metrics['macro_f1']:.4f} stop_p {metrics['stop_precision']:.3f} "
            f"stop_r {metrics['stop_recall']:.3f} final_stop {metrics['final_step_stop_rate']:.3f}")
    name = ("report_shuffle" if shuffle_text else "report") + tag + ".json"
    path = os.path.join(OUT, "eval", name)
    with open(path, "w") as handle:
        json.dump(report, handle, indent=2)
    log(f"eval report {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["index", "features", "features_tokens", "train", "eval", "all"])
    parser.add_argument("--ckpt", default=os.path.join(OUT, "ckpt", "best.pt"))
    parser.add_argument("--shuffle-text", action="store_true",
                        help="把同一 split 内的指令特征随机错配，检验模型是否真的用了语言")
    parser.add_argument("--counterfactual-text", action="store_true",
                        help="同起点不同目标的配对指令，在固定帧上比较逐帧 argmax 是否变化")
    parser.add_argument("--tag", default="", help="报告文件名后缀，例如 _last")
    args = parser.parse_args()
    if args.stage in ("index", "all"):
        build_index()
    if args.stage in ("features", "all"):
        extract_features()
    if args.stage in ("features_tokens", "all"):
        extract_token_features()
    if args.stage in ("train", "all"):
        train()
    if args.stage in ("eval", "all"):
        evaluate(args.ckpt, shuffle_text=args.shuffle_text, tag=args.tag)
        if args.counterfactual_text:
            counterfactual_text(args.ckpt, tag=args.tag)


if __name__ == "__main__":
    main()
