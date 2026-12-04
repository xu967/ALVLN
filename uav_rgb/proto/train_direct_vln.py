#!/usr/bin/env python3
"""T05 直接视觉-语言策略训练（第一版）。

三个模式（同一份数据/模型/指标口径）：
  overfit   4 集 ~200 帧，50-100 步拟合，验证 loss 显著下降 + 动作/STOP 能记住；
            结束时自动跑语言干预检查。
  train     75 集训练 / 15 集验证，按 epoch 记录曲线，早停看 `--select-metric`
            （默认 val 动作 macro-F1，可选 stop_auc / combined）；结束时用 best checkpoint
            跑语言干预检查并落 val_metrics.json。
  langcheck 对已有 checkpoint 单独重跑语言干预检查。

训练契约（对应 T05 任务书）：
- 输入只有 640x640 RGB 帧 + 指令 token；不读深度/位姿/目标坐标/final/oracle。
- 冻结 DinoV3Encoder 只 forward；优化器只包含 student 头与语言编码器。
- 动作 CE（按类别频率加权，权重记录）+ STOP BCEWithLogits（pos_weight 按训练集负正比记录）。
- clip 采样：长度 16、stride 8，每个 clip 的 GRU 初始状态清零；短集用 valid mask 屏蔽补齐帧。
- 验证按不重叠 16 帧 chunk，每个 chunk 清零 GRU；指标带分母；这里全是离线单步诊断，
  不是闭环成功率，也不是泛化指标。
- 产物目录由调用方给（新时间戳目录），脚本拒绝覆盖已有的 checkpoint/曲线。

跑法（仓库根，vlm-venv）：
  PY=/root/rivermind-data/uav_rgb/envs/vlm-venv/bin/python
  $PY proto/train_direct_vln.py --mode overfit --out <exp>/overfit
  $PY proto/train_direct_vln.py --mode train --out <exp>
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from proto import direct_vln as dv  # noqa: E402
from proto.dino_encoder import DEFAULT_WEIGHTS, DinoV3Encoder  # noqa: E402

# ---------------------------------------------------------------- 训练配置区
# 这些是 T05 第一版的默认值；命令行只覆盖需要动的项。
DATA_ROOT = "/root/rivermind-data/uav_rgb"
DEFAULT_TRAIN_ROOT = DATA_ROOT + "/t5-640-batch-20261204-0205/collect_train"
DEFAULT_VAL_ROOT = DATA_ROOT + "/t5-640-batch-20261204-0205/collect_val"
IMAGE_SIZE = 640
CLIP_LEN = 16
CLIP_STRIDE = 8
BATCH_CLIPS = 8            # 8 clip x 16 帧 = 128 帧/步；实测 DINO 峰值约 5.0 GB
EPOCHS = 8
LR = 2e-4
WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0
STOP_LOSS_WEIGHT = 1.0
MAX_TRAIN_MINUTES = 32.0   # 正式训练墙钟上限（含每个 epoch 的验证）；到点保存 last.pt 后停
PATIENCE = 2
MIN_DELTA = 1e-3
OVERFIT_STEPS = 80
OVERFIT_BATCH = 4
SEED = 0
THREADS = 8
MIN_FREE_GPU_MB = 8000     # 启动门禁：空闲显存不足就不跑，不抢外部进程
SELECT_METRIC = "action_macro_f1"  # action_macro_f1 | stop_auc | combined
# ----------------------------------------------------------------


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
        os.fsync(handle.fileno())


def prepare_out_dir(path: str, *, allow_existing: bool, protected=()) -> str:
    path = os.path.abspath(path)
    if os.path.exists(path) and not os.path.isdir(path):
        raise SystemExit(f"输出路径不是目录：{path}")
    if os.path.isdir(path):
        entries = sorted(os.listdir(path))
        if entries and not allow_existing:
            raise SystemExit(f"输出目录已存在且非空，换新的时间戳目录：{path}")
        for name in protected:
            if os.path.exists(os.path.join(path, name)):
                raise SystemExit(f"输出目录已有 {name}，拒绝覆盖：{path}")
    os.makedirs(path, exist_ok=True)
    return path


def nvidia_used_mb():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL)
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


def gpu_snapshot(require_free_mb: int) -> dict:
    if not torch.cuda.is_available():
        raise SystemExit("要求 CUDA，但 torch.cuda.is_available()=False；按任务要求不静默回退 CPU")
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    snapshot = {
        "device": torch.cuda.get_device_name(0),
        "total_mb": round(total_bytes / 2 ** 20),
        "free_mb_at_start": round(free_bytes / 2 ** 20),
        "used_mb_at_start": nvidia_used_mb(),
        "min_free_gate_mb": require_free_mb,
    }
    if snapshot["free_mb_at_start"] < require_free_mb:
        raise SystemExit(f"空闲显存 {snapshot['free_mb_at_start']} MB < 门禁 {require_free_mb} MB，不启动训练")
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
        head = subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git", "-C", ROOT, "status", "--porcelain"],
                                             text=True, stderr=subprocess.DEVNULL).strip())
        return {"head": head, "dirty_worktree": dirty}
    except Exception as exc:
        return {"head": None, "dirty_worktree": None, "error": str(exc)}


@dataclass
class Episode:
    path: str
    key: str
    split: str
    text: str
    frame_files: list
    actions: np.ndarray
    stops: np.ndarray
    token_ids: list = None

    def __len__(self) -> int:
        return int(len(self.actions))


def scan_episodes(root: str, expected_split: str) -> list:
    """扫描 <root>/<scene>/<episode>：核对 manifest / camera / actions.jsonl / 帧文件。"""
    root = os.path.abspath(root)
    if not os.path.isdir(root):
        raise SystemExit(f"数据根目录不存在：{root}")
    episode_dirs = sorted({os.path.dirname(p) for p in
                           glob.glob(os.path.join(root, "*", "*", "episode_manifest.json"))})
    if not episode_dirs:
        raise SystemExit(f"{root} 下没有 episode_manifest.json")
    episodes = []
    for ep_dir in episode_dirs:
        manifest = json.load(open(os.path.join(ep_dir, "episode_manifest.json"), encoding="utf-8"))
        split = manifest.get("split")
        if split != expected_split:
            raise SystemExit(f"split 不符合预期：{ep_dir} manifest.split={split} != {expected_split}")
        camera = manifest.get("camera") or {}
        if camera.get("width") != IMAGE_SIZE or camera.get("height") != IMAGE_SIZE:
            raise SystemExit(f"camera 不是 {IMAGE_SIZE}：{ep_dir} camera={camera}")
        vln = manifest.get("vln") or {}
        text = vln.get("text")
        if not isinstance(text, str) or not text.strip():
            raise SystemExit(f"缺 vln.text：{ep_dir}")
        action_rows = []
        with open(os.path.join(ep_dir, "actions.jsonl"), encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    action_rows.append(json.loads(line))
        num_steps = manifest.get("num_steps")
        if num_steps is not None and int(num_steps) != len(action_rows):
            raise SystemExit(f"num_steps={num_steps} != actions 行数 {len(action_rows)}：{ep_dir}")
        frames, actions, stops = [], [], []
        for row in action_rows:
            action = row.get("action_expert")
            if action is None or int(action) not in range(len(dv.ACTION_NAMES)):
                raise SystemExit(f"action_expert 非法：{ep_dir} step={row.get('step')} value={action}")
            frame_name = row.get("frame")
            frame_path = os.path.join(ep_dir, frame_name) if frame_name else None
            if frame_path is None or not os.path.isfile(frame_path):
                raise SystemExit(f"缺帧文件：{ep_dir} frame={frame_name}")
            frames.append(frame_path)
            actions.append(int(action))
            stops.append(1.0 if row.get("stop_requested") else 0.0)
        episodes.append(Episode(
            path=ep_dir, key=os.path.relpath(ep_dir, root), split=split, text=text,
            frame_files=frames, actions=np.asarray(actions, dtype=np.int64),
            stops=np.asarray(stops, dtype=np.float32)))
    return episodes


def build_vocabulary(episodes: list) -> list:
    vocab = dv.build_vocabulary([ep.text for ep in episodes])
    if len(vocab) < 2:
        raise SystemExit("训练集指令词表为空")
    return vocab


def attach_tokens(episodes: list, vocab, max_len: int) -> None:
    for episode in episodes:
        episode.token_ids = dv.encode_instruction(episode.text, vocab, max_len)


def label_stats(episodes: list) -> dict:
    actions = np.concatenate([ep.actions for ep in episodes]) if episodes else np.zeros(0, dtype=np.int64)
    stops = np.concatenate([ep.stops for ep in episodes]) if episodes else np.zeros(0, dtype=np.float32)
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
        "episode_length_min": int(min(len(ep) for ep in episodes)) if episodes else 0,
        "episode_length_max": int(max(len(ep) for ep in episodes)) if episodes else 0,
    }


def class_weights_from_counts(counts: dict, num_actions: int = 4, *, mode: str = "inverse") -> list:
    values = np.asarray([counts[dv.ACTION_NAMES[i]] for i in range(num_actions)], dtype=np.float64)
    total = values.sum()
    if total <= 0:
        raise SystemExit("训练集没有动作标签")
    if (values == 0).any():
        raise SystemExit(f"训练集有动作类别为 0：{counts}")
    weights = total / (num_actions * values)   # 逆频率
    if mode == "sqrt_inverse":
        weights = np.sqrt(weights)
    elif mode != "inverse":
        raise ValueError(f"Unknown action weighting: {mode}")
    weights = weights / weights.mean()         # 归一化到均值 1，便于和其它 loss 相加
    return [float(w) for w in weights]


def pos_weight_from_stops(stats: dict) -> float:
    positives = stats["stop_positive"]
    negatives = stats["stop_negative"]
    if positives <= 0:
        raise SystemExit("训练集没有 STOP 正例，无法定义 pos_weight")
    return float(negatives / positives)


def selection_score(metrics: dict, metric: str) -> float | None:
    """Best-checkpoint score. Defaults preserve the old action-only selection."""
    macro_f1 = (metrics.get("action") or {}).get("macro_f1")
    stop_auc = (metrics.get("stop") or {}).get("auc")
    if metric == "action_macro_f1":
        return None if macro_f1 is None else float(macro_f1)
    if metric == "stop_auc":
        return None if stop_auc is None else float(stop_auc)
    if metric == "combined":
        if macro_f1 is None or stop_auc is None:
            return None
        return 0.5 * float(macro_f1) + 0.5 * float(stop_auc)
    raise ValueError(f"Unknown select metric: {metric}")


def load_frames(episodes: list, threads: int, tag: str) -> list:
    """把 episode 的所有 640x640 PNG 解码成 uint8 [n,3,640,640] 常驻内存（共约 10.9 GB）。"""
    def load_one(path: str) -> torch.Tensor:
        with Image.open(path) as image:
            image = image.convert("RGB")
            if image.size != (IMAGE_SIZE, IMAGE_SIZE):
                raise SystemExit(f"帧尺寸不是 {IMAGE_SIZE}：{path} size={image.size}")
            array = np.array(image, dtype=np.uint8, copy=True)
        tensor = torch.from_numpy(array).permute(2, 0, 1)
        return tensor.contiguous()

    store = []
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=threads) as pool:
        for index, episode in enumerate(episodes):
            images = list(pool.map(load_one, episode.frame_files))
            store.append(torch.stack(images))
            if (index + 1) % 15 == 0 or index + 1 == len(episodes):
                print(f"[data] {tag} 解码 {index + 1}/{len(episodes)} 集，"
                      f"{time.monotonic() - started:.1f}s", flush=True)
    bytes_total = sum(int(t.numel()) for t in store)
    print(f"[data] {tag} 常驻 {len(store)} 集 / {bytes_total / 2**30:.2f} GiB，"
          f"{time.monotonic() - started:.1f}s", flush=True)
    return store


def build_clip_index(episodes: list, clip_len: int, stride: int) -> list:
    clips = []
    for index, episode in enumerate(episodes):
        length = len(episode)
        if length <= clip_len:
            starts = [0]
        else:
            starts = list(range(0, length - clip_len + 1, stride))
            if starts[-1] != length - clip_len:
                # 必须补最后一个窗口：否则 episode 尾部的帧（STOP 正例基本都在最后一步）永远采不到。
                starts.append(length - clip_len)
        clips.extend((index, start) for start in starts)
    return clips


def collate_clips(store: list, episodes: list, samples: list, clip_len: int) -> dict:
    frames, tokens, actions, stops, valid = [], [], [], [], []
    for episode_index, start in samples:
        episode = episodes[episode_index]
        length = len(episode)
        indices = [min(start + offset, length - 1) for offset in range(clip_len)]
        frames.append(store[episode_index][indices])
        tokens.append(torch.tensor(episode.token_ids, dtype=torch.long))
        actions.append(torch.from_numpy(episode.actions[indices]))
        stops.append(torch.from_numpy(episode.stops[indices]))
        valid.append(torch.tensor([start + offset < length for offset in range(clip_len)],
                                  dtype=torch.bool))
    return {
        "frames": torch.stack(frames),
        "tokens": torch.stack(tokens),
        "actions": torch.stack(actions),
        "stops": torch.stack(stops).float(),
        "valid": torch.stack(valid),
    }


def loss_parts(out: dict, batch: dict, class_weights: torch.Tensor, pos_weight: torch.Tensor,
               stop_loss_weight: float) -> dict:
    device = out["action_logits"].device
    valid = batch["valid"].reshape(-1).to(device)
    action_logits = out["action_logits"].float().reshape(-1, len(dv.ACTION_NAMES))[valid]
    stop_logit = out["stop_logit"].float().reshape(-1)[valid]
    actions = batch["actions"].reshape(-1).to(device)[valid]
    stops = batch["stops"].reshape(-1).to(device)[valid]
    action_loss = F.cross_entropy(action_logits, actions, weight=class_weights)
    stop_loss = F.binary_cross_entropy_with_logits(stop_logit, stops, pos_weight=pos_weight)
    total = action_loss + stop_loss_weight * stop_loss
    return {
        "total": total,
        "action_loss": action_loss.detach(),
        "stop_loss": stop_loss.detach(),
        "frames": int(valid.sum()),
        "correct": int((action_logits.detach().argmax(-1) == actions).sum()),
        "action_logits": action_logits.detach(),
        "stop_logit": stop_logit.detach(),
        "actions": actions,
        "stops": stops,
    }


def binary_auc(scores, labels) -> float | None:
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    positives = scores[labels == 1]
    negatives = scores[labels == 0]
    if positives.size == 0 or negatives.size == 0:
        return None
    negatives_sorted = np.sort(negatives)
    less = np.searchsorted(negatives_sorted, positives, side="left")
    equal = np.searchsorted(negatives_sorted, positives, side="right") - less
    return float((less.sum() + 0.5 * equal.sum()) / (positives.size * negatives.size))


def compute_metrics(action_logits: torch.Tensor, stop_logit: torch.Tensor, actions: torch.Tensor,
                    stops: torch.Tensor, class_weights: torch.Tensor, pos_weight: torch.Tensor,
                    stop_loss_weight: float) -> dict:
    action_logits = action_logits.float().cpu()
    stop_logit = stop_logit.float().cpu()
    actions = actions.long().cpu()
    stops = stops.float().cpu()
    class_weights = class_weights.detach().float().cpu()
    pos_weight = pos_weight.detach().float().cpu()
    num_frames = int(actions.numel())
    preds = action_logits.argmax(-1)

    action_loss = F.cross_entropy(action_logits, actions)
    action_loss_weighted = F.cross_entropy(action_logits, actions, weight=class_weights)
    stop_loss = F.binary_cross_entropy_with_logits(stop_logit, stops)
    stop_loss_weighted = F.binary_cross_entropy_with_logits(stop_logit, stops, pos_weight=pos_weight)

    supports = np.bincount(actions.numpy(), minlength=len(dv.ACTION_NAMES))
    predicted = np.bincount(preds.numpy(), minlength=len(dv.ACTION_NAMES))
    confusion = np.bincount(actions.numpy() * len(dv.ACTION_NAMES) + preds.numpy(),
                            minlength=len(dv.ACTION_NAMES) ** 2).reshape(
                                len(dv.ACTION_NAMES), len(dv.ACTION_NAMES))
    per_class = {}
    f1_values = []
    for index, name in enumerate(dv.ACTION_NAMES):
        true_positive = int(confusion[index, index])
        support = int(supports[index])
        predicted_count = int(predicted[index])
        precision = (true_positive / predicted_count) if predicted_count > 0 else None
        recall = (true_positive / support) if support > 0 else None
        if support > 0:
            f1 = (2.0 * precision * recall / (precision + recall)) if precision and recall else 0.0
            f1_values.append(f1)
        else:
            f1 = None
        per_class[name] = {
            "support": support, "predicted": predicted_count, "true_positive": true_positive,
            "precision": precision, "recall": recall, "f1": f1,
        }

    stop_pred = (torch.sigmoid(stop_logit) >= 0.5).long()
    stop_true = stops.long()
    tp = int(((stop_pred == 1) & (stop_true == 1)).sum())
    fp = int(((stop_pred == 1) & (stop_true == 0)).sum())
    fn = int(((stop_pred == 0) & (stop_true == 1)).sum())
    tn = int(((stop_pred == 0) & (stop_true == 0)).sum())
    stop_precision = tp / (tp + fp) if (tp + fp) > 0 else None
    stop_recall = tp / (tp + fn) if (tp + fn) > 0 else None
    stop_f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else None
    auc = binary_auc(stop_logit.numpy(), stop_true.numpy())

    return {
        "frames": num_frames,
        "action": {
            "accuracy": float((preds == actions).float().mean()),
            "macro_f1": float(np.mean(f1_values)) if f1_values else None,
            "macro_f1_classes": len(f1_values),
            "confusion": confusion.tolist(),
            "per_class": per_class,
        },
        "stop": {
            "threshold": 0.5,
            "positive": int(stop_true.sum()),
            "negative": int((1 - stop_true).sum()),
            "true_positive": tp, "false_positive": fp, "false_negative": fn, "true_negative": tn,
            "precision": stop_precision, "recall": stop_recall, "f1": stop_f1, "auc": auc,
            "confusion": [[tn, fp], [fn, tp]],
        },
        "loss": {
            "action_ce": float(action_loss),
            "action_ce_weighted": float(action_loss_weighted),
            "stop_bce": float(stop_loss),
            "stop_bce_weighted": float(stop_loss_weighted),
            "total_weighted": float(action_loss_weighted + stop_loss_weight * stop_loss_weighted),
        },
    }


@torch.no_grad()
def evaluate(model, episodes: list, store: list, class_weights: torch.Tensor,
             pos_weight: torch.Tensor, stop_loss_weight: float, device,
             clip_len: int = CLIP_LEN, batch_clips: int = BATCH_CLIPS) -> dict:
    """验证：按 episode 分组、切成不重叠的 clip（长度=训练 clip_len），每个 clip 的 GRU 清零。

    这样验证分布与训练一致（训练也是 clip 内从零状态开始），每帧只算一次，指标分母=全部帧。
    这是离线单步诊断口径；没有闭环、没有 final、没有跨 episode 长程状态的结论。
    """
    model.eval()
    chunks = []
    for episode_index, episode in enumerate(episodes):
        for start in range(0, len(episode), clip_len):
            chunks.append((episode_index, start, min(clip_len, len(episode) - start)))
    action_logits, stop_logits, actions, stops = [], [], [], []
    for offset in range(0, len(chunks), batch_clips):
        batch = chunks[offset:offset + batch_clips]
        frames = torch.zeros(len(batch), clip_len, 3, IMAGE_SIZE, IMAGE_SIZE, dtype=torch.uint8)
        valid = torch.zeros(len(batch), clip_len, dtype=torch.bool)
        tokens = []
        for position, (episode_index, start, valid_len) in enumerate(batch):
            episode = episodes[episode_index]
            length = len(episode)
            indices = [min(start + step, length - 1) for step in range(clip_len)]
            frames[position] = store[episode_index][indices]
            valid[position, :valid_len] = True
            tokens.append(torch.tensor(episode.token_ids, dtype=torch.long))
        out = model(frames, torch.stack(tokens))
        mask = valid.reshape(-1)
        action_logits.append(out["action_logits"].float().reshape(-1, len(dv.ACTION_NAMES))[mask].cpu())
        stop_logits.append(out["stop_logit"].float().reshape(-1)[mask].cpu())
        for episode_index, start, valid_len in batch:
            episode = episodes[episode_index]
            actions.append(torch.from_numpy(episode.actions[start:start + valid_len]))
            stops.append(torch.from_numpy(episode.stops[start:start + valid_len]))
    metrics = compute_metrics(
        torch.cat(action_logits), torch.cat(stop_logits),
        torch.cat(actions), torch.cat(stops),
        class_weights, pos_weight, stop_loss_weight)
    metrics["episodes"] = len(episodes)
    metrics["episode_lengths"] = [len(episode) for episode in episodes]
    metrics["evaluation"] = {
        "protocol": "non_overlapping_clip_chunks",
        "clip_len": clip_len,
        "chunks": len(chunks),
        "hidden_reset_per_chunk": True,
        "frames_counted_once": True,
    }
    return metrics


def train_epoch(model, episodes, store, clip_index, class_weights, pos_weight,
                optimizer, rng: random.Random, stop_loss_weight: float,
                batch_clips: int, clip_len: int, grad_clip: float) -> dict:
    model.train()
    order = list(range(len(clip_index)))
    rng.shuffle(order)
    totals = {"loss": 0.0, "action_loss": 0.0, "stop_loss": 0.0, "frames": 0, "correct": 0}
    steps = 0
    started = time.monotonic()
    for offset in range(0, len(order), batch_clips):
        samples = [clip_index[index] for index in order[offset:offset + batch_clips]]
        batch = collate_clips(store, episodes, samples, clip_len)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = model(batch["frames"], batch["tokens"])
        parts = loss_parts(out, batch, class_weights, pos_weight, stop_loss_weight)
        parts["total"].backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(list(model.trainable_parameters()), grad_clip)
        optimizer.step()
        for key in ("loss", "action_loss", "stop_loss"):
            source = parts["total"] if key == "loss" else parts[key]
            totals[key] += float(source) * parts["frames"]
        totals["frames"] += parts["frames"]
        totals["correct"] += parts["correct"]
        steps += 1
    seconds = time.monotonic() - started
    frames = max(totals["frames"], 1)
    return {
        "steps": steps,
        "frames": totals["frames"],
        "seconds": seconds,
        "loss": totals["loss"] / frames,
        "action_loss": totals["action_loss"] / frames,
        "stop_loss": totals["stop_loss"] / frames,
        "action_accuracy": totals["correct"] / frames,
        "frames_per_second": totals["frames"] / max(seconds, 1e-9),
    }


def dino_meta(model, sha: str) -> dict:
    encoder = model.encoder
    return {
        "weights_path": str(getattr(encoder, "weights_path", "stub")),
        "sha256": sha,
        "num_parameters": int(model.num_frozen_parameters()),
        "frozen": True,
        "excluded_from_model_state": True,
        "dtype": str(getattr(encoder, "dtype", "float32")).replace("torch.", ""),
    }


def save_checkpoint(path: str, model, meta: dict, dino: dict) -> str:
    payload = {
        "format": "t05.direct-vln.checkpoint.v1",
        "saved_at": utc_now(),
        "torch_version": torch.__version__,
        "config": model.config.to_dict(),
        "vocab": list(model.vocab),
        "model_state": model.checkpoint_state_dict(),
        "dino": dino,
        "meta": meta,
    }
    torch.save(payload, path)
    return sha256_file(path)


def write_train_config(path: str, args, model, train_stats, val_stats, class_weights,
                       pos_weight, dino_sha: str, gpu: dict, extra: dict) -> dict:
    config = {
        "task": "T05 直接视觉语言策略训练 v1",
        "created_at": utc_now(),
        "command": " ".join(sys.argv),
        "argv": sys.argv,
        "args": {key: value for key, value in vars(args).items()},
        "mode": args.mode,
        "model": model.describe(),
        "dino": {"weights_path": args.dino_weights, "sha256": dino_sha,
                 "num_parameters": int(model.num_frozen_parameters()), "frozen": True},
        "data": {
            "train_root": os.path.abspath(args.train_root),
            "val_root": os.path.abspath(args.val_root),
            "train": train_stats,
            "val": val_stats,
        },
        "loss": {
            "action_ce": f"weighted cross entropy ({args.action_weighting}, mean normalized)",
            "action_weighting": args.action_weighting,
            "action_class_weights": dict(zip(dv.ACTION_NAMES, class_weights)),
            "stop_bce_pos_weight": pos_weight,
            "stop_bce_pos_weight_formula": "(N - P) / P，P=训练集 stop_requested 正例数",
            "stop_loss_weight": args.stop_loss_weight,
            "full_dataset_reference": {"stop_positive": 72, "frames": 8941,
                                       "positive_rate": 72 / 8941,
                                       "note": "任务书给的 72/8941 是全量正例率 0.805%；"
                                               "PyTorch pos_weight 取负正比，训练 split 上的实际值见上"},
        },
        "gpu": gpu,
        "env": env_snapshot(),
        "git": git_provenance(),
        "code_sha256": {
            "proto/direct_vln.py": sha256_file(os.path.join(ROOT, "proto", "direct_vln.py")),
            "proto/train_direct_vln.py": sha256_file(os.path.join(ROOT, "proto", "train_direct_vln.py")),
            "proto/dino_encoder.py": sha256_file(os.path.join(ROOT, "proto", "dino_encoder.py")),
        },
        "note": "离线单步诊断指标；不是闭环成功率，也不是对未见过场景的泛化结论",
    }
    config.update(extra)
    write_json(path, config)
    return config


def select_overfit_episodes(train_episodes: list, spec: str) -> list:
    if spec.strip():
        wanted = [item.strip() for item in spec.split(",") if item.strip()]
        selected = [episode for episode in train_episodes
                    if any(item in episode.key or item in episode.path for item in wanted)]
        if len(selected) != len(wanted):
            raise SystemExit(f"--overfit-episodes 匹配到 {len(selected)} 集，期望 {len(wanted)}：{wanted}")
        return selected
    candidates = [episode for episode in train_episodes
                  if episode.stops.sum() > 0 and 35 <= len(episode) <= 65]
    candidates.sort(key=len)
    if len(candidates) < 4:
        candidates = sorted([episode for episode in train_episodes if episode.stops.sum() > 0], key=len)
    if len(candidates) < 4:
        raise SystemExit("找不到 4 个含 STOP 正例的短 episode 做过拟合")
    return candidates[:4]


def run_language_check(model, episodes: list, store: list, output_path: str, *,
                       checkpoint: str | None, frames_to_check: int = 5) -> dict:
    """同一帧换不同指令，比较动作/停止 logits 差异；差异低于阈值视为语言通路失效。"""
    model.eval()
    count = len(episodes)
    frame_indices = [min(count - 1, (position * count) // frames_to_check)
                     for position in range(frames_to_check)]
    texts_all = [episode.text for episode in episodes]
    records = []
    pair_max_abs = []
    pair_l2 = []
    pair_stop_diff = []
    argmax_changes = 0
    pairs = 0
    for frame_position, episode_index in enumerate(frame_indices):
        episode = episodes[episode_index]
        frame = store[episode_index][len(episode) // 2]
        base_text = episode.text
        alternatives = []
        for text in texts_all:
            if text != base_text and text not in alternatives:
                alternatives.append(text)
            if len(alternatives) >= 4:
                break
        texts = [base_text] + alternatives
        logits, stop_logits = [], []
        for text in texts:
            token_ids = torch.tensor([dv.encode_instruction(
                text, model.vocab, model.config.max_instruction_len)], dtype=torch.long)
            result = model.act(frame.unsqueeze(0), token_ids)
            logits.append(result["action_logits"][0].tolist())
            stop_logits.append(float(result["stop_logit"][0]))
        for left in range(len(texts)):
            for right in range(left + 1, len(texts)):
                difference = np.asarray(logits[left]) - np.asarray(logits[right])
                pair_max_abs.append(float(np.abs(difference).max()))
                pair_l2.append(float(np.linalg.norm(difference)))
                pair_stop_diff.append(abs(stop_logits[left] - stop_logits[right]))
                argmax_changes += int(np.argmax(logits[left]) != np.argmax(logits[right]))
                pairs += 1
        records.append({
            "episode": episode.path,
            "frame_index": len(episode) // 2,
            "texts": texts,
            "action_logits": logits,
            "stop_logit": stop_logits,
            "action_names": [dv.ACTION_NAMES[int(np.argmax(row))] for row in logits],
        })
    summary = {
        "pairs": pairs,
        "mean_pairwise_max_abs_action_logit_diff": float(np.mean(pair_max_abs)),
        "max_pairwise_max_abs_action_logit_diff": float(np.max(pair_max_abs)),
        "mean_pairwise_action_logit_l2": float(np.mean(pair_l2)),
        "max_pairwise_action_logit_l2": float(np.max(pair_l2)),
        "mean_pairwise_stop_logit_absdiff": float(np.mean(pair_stop_diff)),
        "max_pairwise_stop_logit_absdiff": float(np.max(pair_stop_diff)),
        "argmax_change_fraction": argmax_changes / pairs if pairs else None,
    }
    passed = summary["max_pairwise_max_abs_action_logit_diff"] > 1e-3
    report = {
        "checked_at": utc_now(),
        "checkpoint": checkpoint,
        "frames_checked": frames_to_check,
        "criterion": "max pairwise |Δ action_logit| > 1e-3 且 |Δ stop_logit| > 1e-3",
        "verdict": {
            "passed": bool(passed and summary["max_pairwise_stop_logit_absdiff"] > 1e-3),
            "action_logits_change": bool(summary["max_pairwise_max_abs_action_logit_diff"] > 1e-3),
            "stop_logits_change": bool(summary["max_pairwise_stop_logit_absdiff"] > 1e-3),
        },
        "summary": summary,
        "frames": records,
    }
    write_json(output_path, report)
    print(f"[langcheck] {json.dumps(report['verdict'], ensure_ascii=False)} "
          f"summary={json.dumps(summary, ensure_ascii=False)}", flush=True)
    return report


def run_overfit(args):
    out_dir = prepare_out_dir(args.out, allow_existing=False)
    gpu = gpu_snapshot(args.min_free_gpu_mb)
    print(f"[setup] out={out_dir}", flush=True)
    print(f"[setup] gpu={json.dumps(gpu, ensure_ascii=False)}", flush=True)

    train_episodes = scan_episodes(args.train_root, expected_split="train")
    val_episodes = scan_episodes(args.val_root, expected_split="val")
    vocab = build_vocabulary(train_episodes)
    attach_tokens(train_episodes, vocab, dv.DEFAULT_MAX_INSTRUCTION_LEN)
    attach_tokens(val_episodes, vocab, dv.DEFAULT_MAX_INSTRUCTION_LEN)
    selected = select_overfit_episodes(train_episodes, args.overfit_episodes)
    stats = label_stats(selected)
    print(f"[overfit] 选中 {len(selected)} 集 / {stats['frames']} 帧：" +
          ", ".join(f"{episode.key}({len(episode)})" for episode in selected), flush=True)
    print(f"[overfit] 标签 {json.dumps(stats, ensure_ascii=False)}", flush=True)

    store = load_frames(selected, args.threads, "overfit")
    val_store = load_frames(val_episodes, args.threads, "overfit-val")

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    model = dv.DirectVLN(vocab, device=device, dino_weights=args.dino_weights,
                         dino_dtype=args.dino_dtype)
    print(f"[model] {model!r}", flush=True)
    print(f"[model] {json.dumps(model.describe(), ensure_ascii=False)}", flush=True)

    class_weights_list = class_weights_from_counts(stats["action_counts"], mode=args.action_weighting)
    pos_weight_value = pos_weight_from_stops(stats)
    class_weights = torch.tensor(class_weights_list, dtype=torch.float32, device=device)
    pos_weight = torch.tensor(pos_weight_value, dtype=torch.float32, device=device)
    print(f"[overfit] class_weights={class_weights_list} pos_weight={pos_weight_value:.4f}", flush=True)
    dino_sha = DinoV3Encoder.sha256(args.dino_weights)

    clip_index = build_clip_index(selected, args.clip_len, args.clip_stride)
    print(f"[overfit] clips={len(clip_index)} steps={args.overfit_steps} batch={args.overfit_batch}", flush=True)
    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    rng = random.Random(args.seed)

    initial = evaluate(model, selected, store, class_weights, pos_weight,
                       args.stop_loss_weight, device)
    print(f"[overfit] initial action_acc={initial['action']['accuracy']:.4f} "
          f"stop_f1={initial['stop']['f1']} loss={initial['loss']['total_weighted']:.4f}", flush=True)

    curves_path = os.path.join(out_dir, "curves.jsonl")
    started = time.monotonic()
    window = {"loss": 0.0, "action": 0.0, "stop": 0.0, "frames": 0, "correct": 0}
    for step in range(1, args.overfit_steps + 1):
        samples = [clip_index[rng.randrange(len(clip_index))] for _ in range(args.overfit_batch)]
        batch = collate_clips(store, selected, samples, args.clip_len)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = model(batch["frames"], batch["tokens"])
        parts = loss_parts(out, batch, class_weights, pos_weight, args.stop_loss_weight)
        parts["total"].backward()
        torch.nn.utils.clip_grad_norm_(list(model.trainable_parameters()), args.grad_clip)
        optimizer.step()
        window["loss"] += float(parts["total"]) * parts["frames"]
        window["action"] += float(parts["action_loss"]) * parts["frames"]
        window["stop"] += float(parts["stop_loss"]) * parts["frames"]
        window["frames"] += parts["frames"]
        window["correct"] += parts["correct"]
        if step % 10 == 0 or step == args.overfit_steps:
            frames = max(window["frames"], 1)
            record = {
                "step": step,
                "window_steps": 10,
                "loss": window["loss"] / frames,
                "action_loss": window["action"] / frames,
                "stop_loss": window["stop"] / frames,
                "action_accuracy": window["correct"] / frames,
                "elapsed_seconds": round(time.monotonic() - started, 2),
            }
            append_jsonl(curves_path, record)
            print(f"[overfit] {json.dumps(record, ensure_ascii=False)}", flush=True)
            window = {"loss": 0.0, "action": 0.0, "stop": 0.0, "frames": 0, "correct": 0}

    final = evaluate(model, selected, store, class_weights, pos_weight,
                     args.stop_loss_weight, device)
    elapsed = time.monotonic() - started
    print(f"[overfit] final action_acc={final['action']['accuracy']:.4f} "
          f"macro_f1={final['action']['macro_f1']} stop_f1={final['stop']['f1']} "
          f"loss={final['loss']['total_weighted']:.4f}", flush=True)
    initial_plain = initial["loss"]["action_ce"] + initial["loss"]["stop_bce"]
    final_plain = final["loss"]["action_ce"] + final["loss"]["stop_bce"]
    loss_drop = (initial_plain - final_plain) / max(initial_plain, 1e-9)
    weighted_drop = (initial["loss"]["total_weighted"] - final["loss"]["total_weighted"]) / max(
        initial["loss"]["total_weighted"], 1e-9)
    metrics = {
        "checked_at": utc_now(),
        "mode": "overfit",
        "episodes": [episode.path for episode in selected],
        "episode_keys": [episode.key for episode in selected],
        "data": stats,
        "trainable_parameters": model.num_trainable_parameters(),
        "frozen_dino_parameters": model.num_frozen_parameters(),
        "class_weights": dict(zip(dv.ACTION_NAMES, class_weights_list)),
        "pos_weight": pos_weight_value,
        "steps": args.overfit_steps,
        "batch_clips": args.overfit_batch,
        "clip_len": args.clip_len,
        "elapsed_seconds": round(elapsed, 2),
        "initial": initial,
        "final": final,
        "loss_relative_drop": loss_drop,
        "weighted_loss_relative_drop": weighted_drop,
        "memorization_check": {
            "plain_total_loss_initial": initial_plain,
            "plain_total_loss_final": final_plain,
            "plain_loss_relative_drop": loss_drop,
            "weighted_total_loss_initial": initial["loss"]["total_weighted"],
            "weighted_total_loss_final": final["loss"]["total_weighted"],
            "weighted_loss_relative_drop": weighted_drop,
            "action_accuracy_initial": initial["action"]["accuracy"],
            "action_accuracy_final": final["action"]["accuracy"],
            "action_macro_f1_final": final["action"]["macro_f1"],
            "stop_auc_final": final["stop"]["auc"],
            "stop_recall_final": final["stop"]["recall"],
            "loss_dropped_more_than_half": bool(loss_drop > 0.5),
            "action_accuracy_at_least_0_9": bool(final["action"]["accuracy"] >= 0.9),
            "stop_auc_at_least_0_8": bool((final["stop"]["auc"] or 0.0) >= 0.8),
            "passed": bool(loss_drop > 0.5 and final["action"]["accuracy"] >= 0.9
                           and (final["stop"]["auc"] or 0.0) >= 0.8),
        },
    }
    meta = {
        "mode": "overfit",
        "episodes": [episode.key for episode in selected],
        "steps": args.overfit_steps,
        "class_weights": dict(zip(dv.ACTION_NAMES, class_weights_list)),
        "pos_weight": pos_weight_value,
        "initial_plain_loss": initial_plain,
        "final_plain_loss": final_plain,
        "final_action_accuracy": final["action"]["accuracy"],
        "final_action_macro_f1": final["action"]["macro_f1"],
        "final_stop_f1": final["stop"]["f1"],
    }
    checkpoint_path = os.path.join(out_dir, "checkpoint.pt")
    sha = save_checkpoint(checkpoint_path, model, meta, dino_meta(model, dino_sha))
    metrics["checkpoint"] = {"path": checkpoint_path, "sha256": sha}
    write_json(os.path.join(out_dir, "metrics.json"), metrics)

    language_report = run_language_check(
        model, val_episodes, val_store, os.path.join(out_dir, "language_check.json"),
        checkpoint=checkpoint_path, frames_to_check=args.langcheck_frames)
    write_json(os.path.join(out_dir, "run_summary.json"), {
        "mode": "overfit", "out": out_dir, "checkpoint": checkpoint_path,
        "checkpoint_sha256": sha, "gpu": gpu, "language_check": language_report["verdict"],
        "loss_relative_drop": loss_drop, "elapsed_seconds": round(elapsed, 2),
        "dino_sha256": dino_sha,
    })
    print(f"[overfit] checkpoint={checkpoint_path} sha256={sha}", flush=True)
    if not language_report["verdict"]["passed"]:
        print("[overfit] 语言干预无效：架构问题，停止后续正式训练", flush=True)
        return 3
    if not metrics["memorization_check"]["passed"]:
        print(f"[overfit] 过拟合未通过：plain_loss_drop={loss_drop:.3f} "
              f"action_acc={final['action']['accuracy']:.4f} stop_auc={final['stop']['auc']}", flush=True)
        return 4
    return 0


def run_train(args):
    out_dir = prepare_out_dir(args.out, allow_existing=args.allow_existing,
                              protected=("checkpoint.pt", "best.pt", "last.pt", "curves.jsonl",
                                         "val_metrics.json", "train_config.json", "run_summary.json"))
    gpu = gpu_snapshot(args.min_free_gpu_mb)
    print(f"[setup] out={out_dir}", flush=True)
    print(f"[setup] gpu={json.dumps(gpu, ensure_ascii=False)}", flush=True)

    train_episodes = scan_episodes(args.train_root, expected_split="train")
    val_episodes = scan_episodes(args.val_root, expected_split="val")
    vocab = build_vocabulary(train_episodes)
    attach_tokens(train_episodes, vocab, dv.DEFAULT_MAX_INSTRUCTION_LEN)
    attach_tokens(val_episodes, vocab, dv.DEFAULT_MAX_INSTRUCTION_LEN)
    train_stats = label_stats(train_episodes)
    val_stats = label_stats(val_episodes)
    print(f"[data] train {json.dumps(train_stats, ensure_ascii=False)}", flush=True)
    print(f"[data] val {json.dumps(val_stats, ensure_ascii=False)}", flush=True)
    print(f"[data] vocab={len(vocab)} tokens，max_instruction_len={dv.DEFAULT_MAX_INSTRUCTION_LEN}", flush=True)

    train_store = load_frames(train_episodes, args.threads, "train")
    val_store = load_frames(val_episodes, args.threads, "val")

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    model = dv.DirectVLN(vocab, device=device, dino_weights=args.dino_weights,
                         dino_dtype=args.dino_dtype)
    print(f"[model] {model!r}", flush=True)
    print(f"[model] {json.dumps(model.describe(), ensure_ascii=False)}", flush=True)

    class_weights_list = class_weights_from_counts(train_stats["action_counts"], mode=args.action_weighting)
    pos_weight_value = pos_weight_from_stops(train_stats)
    class_weights = torch.tensor(class_weights_list, dtype=torch.float32, device=device)
    pos_weight = torch.tensor(pos_weight_value, dtype=torch.float32, device=device)
    print(f"[loss] class_weights={class_weights_list} pos_weight={pos_weight_value:.4f} "
          f"(train stop: {train_stats['stop_positive']}/{train_stats['frames']})", flush=True)
    dino_sha = DinoV3Encoder.sha256(args.dino_weights)

    train_config = write_train_config(
        os.path.join(out_dir, "train_config.json"), args, model, train_stats, val_stats,
        class_weights_list, pos_weight_value, dino_sha, gpu,
        extra={"planned": {"epochs": args.epochs, "batch_clips": args.batch_size,
                           "clip_len": args.clip_len, "clip_stride": args.clip_stride,
                           "lr": args.lr, "weight_decay": args.weight_decay,
                           "grad_clip": args.grad_clip, "patience": args.patience,
                           "min_delta": args.min_delta, "max_train_minutes": args.max_minutes,
                           "select_metric": args.select_metric,
                           "seed": args.seed}})

    clip_index = build_clip_index(train_episodes, args.clip_len, args.clip_stride)
    steps_per_epoch = math.ceil(len(clip_index) / args.batch_size)
    print(f"[train] clips={len(clip_index)} steps/epoch={steps_per_epoch} epochs={args.epochs} "
          f"batch={args.batch_size} clip_len={args.clip_len}", flush=True)

    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    curves_path = os.path.join(out_dir, "curves.jsonl")
    best_path = os.path.join(out_dir, "best.pt")
    last_path = os.path.join(out_dir, "last.pt")
    best_score = None
    best_macro_f1 = -1.0
    best_stop_auc = None
    best_epoch = -1
    best_metrics = None
    epochs_without_improvement = 0
    stop_reason = "epochs"
    epoch_records = []
    total_started = time.monotonic()

    for epoch in range(1, args.epochs + 1):
        epoch_started = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        rng = random.Random(args.seed + epoch * 100003)
        train_stats_epoch = train_epoch(
            model, train_episodes, train_store, clip_index, class_weights, pos_weight,
            optimizer, rng, args.stop_loss_weight, args.batch_size, args.clip_len, args.grad_clip)
        torch.cuda.synchronize()
        train_peak_alloc = torch.cuda.max_memory_allocated() / 2 ** 20
        train_peak_reserved = torch.cuda.max_memory_reserved() / 2 ** 20
        torch.cuda.reset_peak_memory_stats()
        val_started = time.monotonic()
        val_metrics = evaluate(model, val_episodes, val_store, class_weights, pos_weight,
                               args.stop_loss_weight, device)
        torch.cuda.synchronize()
        val_seconds = time.monotonic() - val_started
        val_peak_alloc = torch.cuda.max_memory_allocated() / 2 ** 20
        macro_f1 = val_metrics["action"]["macro_f1"]
        stop_auc = val_metrics["stop"]["auc"]
        score = selection_score(val_metrics, args.select_metric)
        improved = score is not None and (best_score is None or score > best_score + args.min_delta)
        if improved:
            best_score = score
            best_macro_f1 = macro_f1
            best_stop_auc = stop_auc
            best_epoch = epoch
            best_metrics = val_metrics
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        epoch_seconds = time.monotonic() - epoch_started
        record = {
            "epoch": epoch,
            "train": train_stats_epoch,
            "val": val_metrics,
            "val_seconds": round(val_seconds, 2),
            "epoch_seconds": round(epoch_seconds, 2),
            "lr": optimizer.param_groups[0]["lr"],
            "gpu_peak_train_alloc_mb": round(train_peak_alloc, 1),
            "gpu_peak_train_reserved_mb": round(train_peak_reserved, 1),
            "gpu_peak_val_alloc_mb": round(val_peak_alloc, 1),
            "gpu_total_used_mb": nvidia_used_mb(),
            "select_metric": args.select_metric,
            "selection_score": score,
            "best_selection_score": best_score,
            "best_macro_f1": best_macro_f1,
            "best_stop_auc": best_stop_auc,
            "best_epoch": best_epoch,
            "improved": improved,
            "elapsed_minutes": round((time.monotonic() - total_started) / 60.0, 2),
        }
        epoch_records.append(record)
        append_jsonl(curves_path, record)
        meta = {"mode": "train", "epoch": epoch, "best_epoch": best_epoch,
                "select_metric": args.select_metric, "selection_score": score,
                "val_metrics": val_metrics, "class_weights": dict(zip(dv.ACTION_NAMES, class_weights_list)),
                "pos_weight": pos_weight_value, "train_stats": train_stats,
                "val_stats": val_stats, "args": vars(args)}
        last_sha = save_checkpoint(last_path, model, meta, dino_meta(model, dino_sha))
        if improved:
            best_sha = save_checkpoint(best_path, model, meta, dino_meta(model, dino_sha))
            print(f"[train] epoch {epoch} best improved: {args.select_metric}={score:.4f} "
                  f"macro_f1={macro_f1:.4f} stop_auc={stop_auc} stop_f1={val_metrics['stop']['f1']} "
                  f"checkpoint={best_path}", flush=True)
        print(f"[train] {json.dumps({k: record[k] for k in ('epoch', 'train', 'val_seconds', 'epoch_seconds', 'gpu_peak_train_alloc_mb', 'gpu_total_used_mb', 'best_selection_score', 'best_macro_f1', 'improved')}, ensure_ascii=False)}",
              flush=True)
        print(f"[train] val action_acc={val_metrics['action']['accuracy']:.4f} "
              f"macro_f1={macro_f1:.4f} stop_f1={val_metrics['stop']['f1']} stop_auc={stop_auc} "
              f"select={args.select_metric}:{score} "
              f"epoch={epoch_seconds:.1f}s elapsed={(time.monotonic() - total_started) / 60:.1f}min", flush=True)
        if epoch_seconds > 0:
            remaining = args.epochs - epoch
            print(f"[train] eta_remaining_min={remaining * epoch_seconds / 60:.1f}", flush=True)

        elapsed_minutes = (time.monotonic() - total_started) / 60.0
        if elapsed_minutes > args.max_minutes:
            stop_reason = "time_budget"
            print(f"[train] 时间预算 {args.max_minutes} 分钟已用 {elapsed_minutes:.1f} 分钟：保存后停止", flush=True)
            break
        if args.patience > 0 and epochs_without_improvement >= args.patience:
            stop_reason = "early_stop"
            print(f"[train] 早停：{args.patience} 个 epoch 没有超过 {args.min_delta} 的 "
                  f"{args.select_metric} 提升", flush=True)
            break

    total_seconds = time.monotonic() - total_started
    if best_epoch < 0:
        raise SystemExit("训练结束但没有有效验证指标（macro-F1 全为 None）")
    best_ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(best_ckpt["model_state"], strict=True)
    best_val = evaluate(model, val_episodes, val_store, class_weights, pos_weight,
                        args.stop_loss_weight, device)
    best_sha = sha256_file(best_path)
    last_sha = sha256_file(last_path)
    val_metrics = {
        "checked_at": utc_now(),
        "mode": "offline_single_step_diagnostic",
        "checkpoint": {"path": best_path, "sha256": best_sha, "epoch": best_epoch},
        "note": "离线单步验证指标（不重叠 16 帧 chunk、每 chunk GRU 清零），不是闭环成功率，也不是泛化结论",
        "denominators": {
            "val_episodes": val_stats["episodes"],
            "val_frames": val_stats["frames"],
            "action_support": val_stats["action_counts"],
            "stop_positive": val_stats["stop_positive"],
            "stop_negative": val_stats["stop_negative"],
        },
        "metrics": best_val,
        "model": model.describe(),
        "dino": dino_meta(model, dino_sha),
        "class_weights": dict(zip(dv.ACTION_NAMES, class_weights_list)),
        "pos_weight": pos_weight_value,
        "train": {"epochs_run": len(epoch_records), "best_epoch": best_epoch,
                  "stop_reason": stop_reason, "total_seconds": round(total_seconds, 2),
                  "max_minutes": args.max_minutes},
    }
    write_json(os.path.join(out_dir, "val_metrics.json"), val_metrics)

    language_report = run_language_check(
        model, val_episodes, val_store, os.path.join(out_dir, "language_check.json"),
        checkpoint=best_path, frames_to_check=args.langcheck_frames)

    train_config["run"] = {
        "finished_at": utc_now(),
        "epochs_run": len(epoch_records),
        "best_epoch": best_epoch,
        "select_metric": args.select_metric,
        "best_selection_score": best_score,
        "best_macro_f1": best_macro_f1,
        "best_stop_auc": best_stop_auc,
        "stop_reason": stop_reason,
        "total_seconds": round(total_seconds, 2),
        "gpu_peak_train_alloc_mb": max(record["gpu_peak_train_alloc_mb"] for record in epoch_records),
        "gpu_peak_train_reserved_mb": max(record["gpu_peak_train_reserved_mb"] for record in epoch_records),
        "best_checkpoint": {"path": best_path, "sha256": best_sha},
        "last_checkpoint": {"path": last_path, "sha256": last_sha},
        "language_check": language_report["verdict"],
    }
    write_json(os.path.join(out_dir, "train_config.json"), train_config)
    summary = {
        "mode": "train",
        "out": out_dir,
        "best_checkpoint": {"path": best_path, "sha256": best_sha, "epoch": best_epoch},
        "last_checkpoint": {"path": last_path, "sha256": last_sha},
        "select_metric": args.select_metric,
        "best_selection_score": best_score,
        "best_val": {
            "action_accuracy": best_val["action"]["accuracy"],
            "action_macro_f1": best_val["action"]["macro_f1"],
            "stop_precision": best_val["stop"]["precision"],
            "stop_recall": best_val["stop"]["recall"],
            "stop_f1": best_val["stop"]["f1"],
            "stop_auc": best_val["stop"]["auc"],
        },
        "denominators": val_metrics["denominators"],
        "epochs_run": len(epoch_records),
        "stop_reason": stop_reason,
        "total_seconds": round(total_seconds, 2),
        "gpu": gpu,
        "language_check": language_report["verdict"],
        "dino_sha256": dino_sha,
        "trainable_parameters": model.num_trainable_parameters(),
        "frozen_dino_parameters": model.num_frozen_parameters(),
        "finish_time": utc_now(),
    }
    write_json(os.path.join(out_dir, "run_summary.json"), summary)
    print(f"[train] best={best_path} sha256={best_sha}", flush=True)
    print(f"[train] last={last_path} sha256={last_sha}", flush=True)
    print(f"[train] total={total_seconds / 60:.1f}min stop_reason={stop_reason}", flush=True)
    print(f"TRAIN_DONE {json.dumps(summary, ensure_ascii=False)}", flush=True)
    if not language_report["verdict"]["passed"]:
        print("[train] 语言干预无效：架构问题，需停止并报告", flush=True)
        return 3
    return 0


def run_langcheck(args):
    out_dir = prepare_out_dir(args.out, allow_existing=False)
    gpu = gpu_snapshot(args.min_free_gpu_mb)
    print(f"[setup] out={out_dir}", flush=True)
    print(f"[setup] gpu={json.dumps(gpu, ensure_ascii=False)}", flush=True)
    model, checkpoint = dv.load_policy_from_checkpoint(args.ckpt, device=args.device,
                                                      map_location="cpu")
    model.eval()
    print(f"[langcheck] model={model!r} checkpoint={args.ckpt}", flush=True)
    val_episodes = scan_episodes(args.val_root, expected_split="val")
    attach_tokens(val_episodes, model.vocab, model.config.max_instruction_len)
    val_store = load_frames(val_episodes, args.threads, "langcheck-val")
    report = run_language_check(model, val_episodes, val_store,
                                os.path.join(out_dir, "language_check.json"),
                                checkpoint=args.ckpt, frames_to_check=args.langcheck_frames)
    write_json(os.path.join(out_dir, "run_summary.json"), {
        "mode": "langcheck", "out": out_dir, "checkpoint": args.ckpt,
        "checkpoint_meta": checkpoint.get("meta", {}).get("mode"),
        "gpu": gpu, "verdict": report["verdict"], "summary": report["summary"],
    })
    return 0 if report["verdict"]["passed"] else 3


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="T05 直接视觉语言策略训练 v1")
    parser.add_argument("--mode", choices=("train", "overfit", "langcheck"), required=True)
    parser.add_argument("--out", required=True, help="本轮输出目录（新目录；train 模式可复用只含 overfit/ 的实验根）")
    parser.add_argument("--train-root", default=DEFAULT_TRAIN_ROOT)
    parser.add_argument("--val-root", default=DEFAULT_VAL_ROOT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dino-weights", default=DEFAULT_WEIGHTS)
    parser.add_argument("--dino-dtype", default="bfloat16")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--threads", type=int, default=THREADS)
    parser.add_argument("--clip-len", type=int, default=CLIP_LEN)
    parser.add_argument("--clip-stride", type=int, default=CLIP_STRIDE)
    parser.add_argument("--batch-size", type=int, default=BATCH_CLIPS)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--grad-clip", type=float, default=GRAD_CLIP)
    parser.add_argument("--action-weighting", choices=("inverse", "sqrt_inverse"), default="inverse")
    parser.add_argument("--stop-loss-weight", type=float, default=STOP_LOSS_WEIGHT)
    parser.add_argument("--max-minutes", type=float, default=MAX_TRAIN_MINUTES)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--min-delta", type=float, default=MIN_DELTA)
    parser.add_argument("--select-metric", choices=("action_macro_f1", "stop_auc", "combined"),
                        default=SELECT_METRIC,
                        help="best checkpoint 选择指标；默认保持 action macro-F1")
    parser.add_argument("--min-free-gpu-mb", type=int, default=MIN_FREE_GPU_MB)
    parser.add_argument("--allow-existing", action="store_true",
                        help="train 模式允许输出目录已存在（只允许 overfit/ 之类非产物文件）")
    parser.add_argument("--overfit-steps", type=int, default=OVERFIT_STEPS)
    parser.add_argument("--overfit-batch", type=int, default=OVERFIT_BATCH)
    parser.add_argument("--overfit-episodes", default="", help="逗号分隔的 episode 路径子串；空=自动选 4 集")
    parser.add_argument("--ckpt", default=None, help="langcheck 模式的 checkpoint")
    parser.add_argument("--langcheck-frames", type=int, default=5)
    args = parser.parse_args(argv)
    if args.mode == "langcheck" and not args.ckpt:
        parser.error("--mode langcheck 需要 --ckpt")
    if args.device != "cuda":
        parser.error("本脚本只支持 device=cuda（不静默回退 CPU）")
    if args.clip_len < 1 or args.clip_stride < 1:
        parser.error("clip_len / clip_stride 必须 >= 1")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if args.mode == "overfit":
        return run_overfit(args)
    if args.mode == "train":
        return run_train(args)
    return run_langcheck(args)


if __name__ == "__main__":
    sys.exit(main())
