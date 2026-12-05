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

# ============================================================== 配置区
# 路径
S_DIR = "/root/rivermind-data/scratch_audit/nextgen/variants"          # AerialVLN-S 标注
GEO_ROOT = "/root/rivermind-data/geoecpt_vln/compact_rgbd"             # 1886 条轨迹 NPZ
CLIP_DIR = ("/root/rivermind-data/uav_rgb/baselines/clip-vit-base-patch32/"
            "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268")                # 本地 CLIP ViT-B/32
OUT = "/root/rivermind-data/uav_rgb/alvln-offline-baseline"            # 产物放数据盘

# 数据
MAX_FRAMES = 512          # 轨迹最长 345 步；512 够覆盖全部，再长就只取前 512
VAL_SEEN_SPLIT = "val_seen"
VAL_UNSEEN_SPLIT = "val_unseen"

# 特征
IMG_BATCH = 96            # CLIP B/32 224px，fp16；4080 上约 1.6 GB 峰值
JPEG_WORKERS = 12         # 解码是 CPU 瓶颈，12 线程够喂满 GPU

# 模型
D_MODEL = 384             # 特征 512 -> 384；再宽在这个数据量上只会过拟合
N_LAYERS = 4
N_HEADS = 8
DROPOUT = 0.1
MAX_LEN = MAX_FRAMES + 1  # 指令 token + 帧

# 训练
EPOCHS = int(os.environ.get("ALVLN_EPOCHS", 40))  # 默认 40；1905 个 episode-instruction，批 8，约 9500 步
BATCH = 8
LR = 3e-4
WEIGHT_DECAY = 0.05
GRAD_CLIP = 1.0
SEED = 20261205
CLASS_WEIGHT_POWER = 0.5  # 1/sqrt(频率) 后再归一化；STOP 只占约 1%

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
    for path in glob.glob(os.path.join(GEO_ROOT, "env_*", "*.npz")):
        out[os.path.basename(path)[:-4]] = path
    return out


def build_index():
    ensure_dirs()
    geo = geo_paths()
    train = load_split("train")
    val_seen = load_split(VAL_SEEN_SPLIT)
    val_unseen = load_split(VAL_UNSEEN_SPLIT)
    seen_traj = {e["trajectory_id"] for e in val_seen}
    unseen_traj = {e["trajectory_id"] for e in val_unseen}
    rows = []

    def add(episodes, split, allowed):
        kept = [e for e in episodes if e["trajectory_id"] in allowed and e["trajectory_id"] in geo]
        for e in kept:
            rows.append({
                "episode_id": e["episode_id"],
                "trajectory_id": e["trajectory_id"],
                "scene_id": int(e["scene_id"]),
                "split": split,
                "instruction": e["instruction"]["instruction_text"],
                "npz": geo[e["trajectory_id"]],
                "n_actions": len(e["actions"]),
            })
        return kept

    train_ok = set(geo) - seen_traj - unseen_traj
    add(train, "train", train_ok)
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
        "note": "trajectory-disjoint: GeoECPT trajectories in val_seen/val_unseen are excluded from train",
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


def _decode_jpeg(payload):
    return np.asarray(Image.open(io.BytesIO(payload)).convert("RGB"))


# CLIP ViT-B/32 官方归一化参数；帧本来已是 224x224，跳过 PIL resize（实测 processor
# 每张约 14 ms，是这里的瓶颈）。
CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)


def to_pixel_values(images):
    x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float().div_(255.0)
    return (x - CLIP_MEAN) / CLIP_STD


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


# ------------------------------------------------------------------ model
class TemporalPolicy(nn.Module):
    def __init__(self, d=D_MODEL, layers=N_LAYERS, heads=N_HEADS, dropout=DROPOUT,
                 n_actions=8, max_len=MAX_LEN):
        super().__init__()
        self.img_proj = nn.Linear(512, d)
        self.txt_proj = nn.Linear(512, d)
        self.pos = nn.Embedding(max_len, d)
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, norm_first=True,
                                           batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.norm = nn.LayerNorm(d)
        self.action_head = nn.Linear(d, n_actions)
        self.stop_head = nn.Linear(d, 1)

    def forward(self, img, txt, key_padding_mask=None):
        b, t, _ = img.shape
        x = torch.cat([self.txt_proj(txt).unsqueeze(1), self.img_proj(img)], dim=1)
        x = self.drop(x + self.pos.weight[: t + 1].unsqueeze(0))
        causal = torch.triu(torch.ones(t + 1, t + 1, device=x.device, dtype=torch.bool), diagonal=1)
        if key_padding_mask is not None:
            # 帧 mask 长度 t；前面多一个指令 token，永远有效
            key_padding_mask = torch.cat(
                [torch.zeros(b, 1, dtype=torch.bool, device=x.device), key_padding_mask], dim=1)
        h = self.encoder(x, mask=causal, src_key_padding_mask=key_padding_mask)
        return self.action_head(self.norm(h[:, 1:])), self.stop_head(h[:, 1:]).squeeze(-1)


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
        row, path, txt = self.rows[i]
        if path not in self.cache:
            with np.load(row["npz"], allow_pickle=True) as z:
                actions = torch.from_numpy(z["actions"].astype(np.int64))
            self.cache[path] = (np.load(path), actions)
        feats, actions = self.cache[path]
        t = min(len(feats), len(actions))
        return (torch.from_numpy(feats[:t].astype(np.float32)),
                torch.from_numpy(np.asarray(txt, dtype=np.float32)), actions[:t], row)


def collate(batch):
    lengths = [len(x[0]) for x in batch]
    tmax = max(lengths)
    imgs = torch.zeros(len(batch), tmax, 512)
    txts = torch.stack([x[1] for x in batch])
    labels = torch.full((len(batch), tmax), -100, dtype=torch.long)
    for i, (feats, _, actions, _) in enumerate(batch):
        n = min(len(feats), len(actions), tmax)
        imgs[i, :n] = feats[:n]
        labels[i, :n] = actions[:n]
    mask = labels == -100
    return imgs, txts, labels, mask


def class_weights(samples):
    counts = torch.zeros(8, dtype=torch.float64)
    for i in range(len(samples)):
        counts += torch.bincount(samples.get(i)[2], minlength=8)
    freq = counts / counts.sum()
    w = (1.0 / freq.clamp_min(1e-8)) ** CLASS_WEIGHT_POWER
    return (w / w.mean()).float(), counts.tolist()


def train():
    ensure_dirs()
    torch.manual_seed(SEED)
    random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = load_rows()
    text_vecs = np.load(os.path.join(OUT, "feats", "text.npy"))
    with open(os.path.join(OUT, "feats", "text_ids.json")) as handle:
        text_ids = json.load(handle)
    text_map = {eid: text_vecs[i] for i, eid in enumerate(text_ids)}

    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val_seen"]
    trainset = SampleSet(train_rows, text_map)
    valset = SampleSet(val_rows, text_map)
    log(f"train samples {len(trainset)} val_seen {len(valset)}")

    weights, counts = class_weights(trainset)
    log(f"action counts {dict(enumerate(counts))} weights {weights.tolist()}")
    model = TemporalPolicy().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    steps_per_epoch = math.ceil(len(trainset) / BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * steps_per_epoch,
                                                pct_start=0.1)
    weights = weights.to(device)

    best = 1e9
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = list(range(len(trainset)))
        random.shuffle(order)
        total, seen = 0.0, 0
        for start in range(0, len(order), BATCH):
            batch = [trainset.get(i) for i in order[start:start + BATCH]]
            imgs, txts, labels, mask = collate(batch)
            imgs, txts, labels, mask = imgs.to(device), txts.to(device), labels.to(device), mask.to(device)
            logits, stop_logit = model(imgs, txts, key_padding_mask=mask)
            loss = F.cross_entropy(logits.reshape(-1, 8), labels.reshape(-1),
                                   weight=weights, ignore_index=-100)
            stop_target = (labels == 0).float()
            stop_mask = (labels != -100).float()
            loss = loss + 0.2 * F.binary_cross_entropy_with_logits(
                stop_logit, stop_target, weight=stop_mask)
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
                 "heads": N_HEADS, "max_len": MAX_LEN}, "epoch": epoch}
        torch.save(state, os.path.join(OUT, "ckpt", "last.pt"))
        if val_loss < best:
            best = val_loss
            torch.save(state, os.path.join(OUT, "ckpt", "best.pt"))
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
    for start in range(0, len(dataset), BATCH):
        batch = [dataset.get(i) for i in range(start, min(start + BATCH, len(dataset)))]
        imgs, txts, labels, mask = collate(batch)
        imgs, txts, labels, mask = imgs.to(device), txts.to(device), labels.to(device), mask.to(device)
        logits, stop_logit = model(imgs, txts, key_padding_mask=mask)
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
    return total / max(seen, 1), metrics


def counterfactual_text(ckpt_path):
    """Same frames, two instructions: the episode's own vs a same-start different-goal partner.

    Unlike a random shuffle, the partner instruction is a plausible command for
    this very start pose. If the per-frame argmax does not change, the policy
    cannot be reading the instruction. Fixed features make this deterministic;
    closed-loop runs are not comparable step by step because rendering varies.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = load_rows()
    text_vecs = np.load(os.path.join(OUT, "feats", "text.npy"))
    with open(os.path.join(OUT, "feats", "text_ids.json")) as handle:
        text_ids = json.load(handle)
    text_map = {eid: text_vecs[i] for i, eid in enumerate(text_ids)}
    state = torch.load(ckpt_path, map_location="cpu")
    cfg = state.get("config", {})
    model = TemporalPolicy(d=cfg.get("d", D_MODEL), layers=cfg.get("layers", N_LAYERS),
                           heads=cfg.get("heads", N_HEADS)).to(device).eval()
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
            txt_a = torch.from_numpy(text_map[a["episode_id"]].astype(np.float32)).unsqueeze(0).to(device)
            txt_b = torch.from_numpy(text_map[best[1]["episode_id"]].astype(np.float32)).unsqueeze(0).to(device)
            with torch.no_grad():
                logits_a, _ = model(img, txt_a)
                logits_b, _ = model(img, txt_b)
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
    path = os.path.join(OUT, "eval", "counterfactual_text.json")
    with open(path, "w") as handle:
        json.dump(report, handle, indent=2)
    log(f"counterfactual report {path}")


def evaluate(ckpt_path, shuffle_text=False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = load_rows()
    text_vecs = np.load(os.path.join(OUT, "feats", "text.npy"))
    with open(os.path.join(OUT, "feats", "text_ids.json")) as handle:
        text_ids = json.load(handle)
    text_map = {eid: text_vecs[i] for i, eid in enumerate(text_ids)}
    state = torch.load(ckpt_path, map_location="cpu")
    cfg = state.get("config", {})
    model = TemporalPolicy(d=cfg.get("d", D_MODEL), layers=cfg.get("layers", N_LAYERS),
                           heads=cfg.get("heads", N_HEADS)).to(device)
    model.load_state_dict(state["model"])
    report = {"schema": "alvln.offline_baseline.eval.v1", "ckpt": ckpt_path,
              "note": "offline single-step action metrics; NOT closed-loop SR",
              "shuffle_text": shuffle_text}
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
        report[split] = {"episodes": len(ds), "loss": loss, **metrics}
        log(f"{split}: episodes {len(ds)} acc {metrics['accuracy']:.4f} "
            f"macro_f1 {metrics['macro_f1']:.4f} stop_p {metrics['stop_precision']:.3f} "
            f"stop_r {metrics['stop_recall']:.3f} final_stop {metrics['final_step_stop_rate']:.3f}")
    name = "report_shuffle.json" if shuffle_text else "report.json"
    path = os.path.join(OUT, "eval", name)
    with open(path, "w") as handle:
        json.dump(report, handle, indent=2)
    log(f"eval report {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["index", "features", "train", "eval", "all"])
    parser.add_argument("--ckpt", default=os.path.join(OUT, "ckpt", "best.pt"))
    parser.add_argument("--shuffle-text", action="store_true",
                        help="把同一 split 内的指令特征随机错配，检验模型是否真的用了语言")
    parser.add_argument("--counterfactual-text", action="store_true",
                        help="同起点不同目标的配对指令，在固定帧上比较逐帧 argmax 是否变化")
    args = parser.parse_args()
    if args.stage in ("index", "all"):
        build_index()
    if args.stage in ("features", "all"):
        extract_features()
    if args.stage in ("train", "all"):
        train()
    if args.stage in ("eval", "all"):
        evaluate(args.ckpt, shuffle_text=args.shuffle_text)
        if args.counterfactual_text:
            counterfactual_text(args.ckpt)


if __name__ == "__main__":
    main()
