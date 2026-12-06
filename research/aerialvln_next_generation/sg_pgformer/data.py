"""AerialVLN-S 数据集索引构建、轨迹级防泄漏划分、延迟内存映射加载与同起点分叉反事实采样。

核心修复：
  1. 严格传入配对伙伴自身的 txt_mask_partner（修复旧 offline_baseline.py:741 错传原样本掩码的 Bug）；
  2. prev_actions 严格按因果右移 1 步构造（t=0 为 START=8，t>0 为 a_{t-1}），无未来标签泄漏；
  3. 同时产出同起点异目标反事实配对与分叉点步集合，支撑轨迹加权损失与分叉边际对比损失。
"""
from __future__ import annotations

import collections
import glob
import hashlib
import json
import math
import os

import numpy as np
import torch

from .geometry import imu_roll_pitch_from_poses, supervision_targets
from .model import START_ACTION_TOKEN


def discover_npz_map(geo_roots: str) -> dict[str, str]:
    out = {}
    for root in geo_roots.split(os.pathsep):
        if not root:
            continue
        for path in glob.glob(os.path.join(root, "env_*", "*.npz")):
            out.setdefault(os.path.basename(path)[:-4], path)
    return out


def _hash_u32(text: str) -> float:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]
    return int(digest, 16) / float(0xFFFFFFFF)


def _collect_split_rows(
    episodes: list[dict],
    sp: str,
    pool_ok: set[str],
    geo: dict[str, str],
    exclude: set[str],
    dev_traj: set[str],
) -> list[dict]:
    kept = []
    for ep in episodes:
        tid, eid = ep["trajectory_id"], ep["episode_id"]
        if tid not in pool_ok or tid not in geo or eid in exclude:
            continue
        kept.append({
            "episode_id": eid,
            "trajectory_id": tid,
            "scene_id": int(ep["scene_id"]),
            "split": "internal_dev" if (sp == "train" and tid in dev_traj) else sp,
            "instruction": ep["instruction"]["instruction_text"],
            "npz": geo[tid],
            "n_actions": len(ep["actions"]),
            "goal": ep["goals"][0]["position"],
            "start_position": ep["start_position"],
        })
    return kept


def build_dataset_index(
    s_dir: str,
    geo_roots: str,
    out_dir: str,
    protocol: str = "internal",
    dev_frac: float = 0.15,
    train_frac: float = 1.0,
    exclude_ids_path: str = "",
    dev_seed: int = 20261207,
) -> dict:
    """生成 samples.jsonl 与 summary.json；绝不读取任何 test.json。"""
    os.makedirs(os.path.join(out_dir, "index"), exist_ok=True)
    geo = discover_npz_map(geo_roots)
    exclude = set(json.load(open(exclude_ids_path))) if exclude_ids_path and os.path.isfile(exclude_ids_path) else set()

    splits_raw = {}
    for sp in ("train", "val_seen", "val_unseen"):
        with open(os.path.join(s_dir, f"AerialVLN-S_{sp}.json"), encoding="utf-8") as handle:
            splits_raw[sp] = json.load(handle)["episodes"]

    seen_t = {e["trajectory_id"] for e in splits_raw["val_seen"]}
    unseen_t = {e["trajectory_id"] for e in splits_raw["val_unseen"]}
    train_ok = set(geo) if protocol == "official" else (set(geo) - seen_t - unseen_t)

    train_tids = sorted({e["trajectory_id"] for e in splits_raw["train"] if e["trajectory_id"] in train_ok})
    dev_traj = {tid for tid in train_tids if dev_frac > 0.0 and _hash_u32(f"{dev_seed}:{tid}") < dev_frac}
    rem_tids = [tid for tid in train_tids if tid not in dev_traj]
    if train_frac < 1.0 and rem_tids:
        ordered = sorted(rem_tids, key=lambda t: _hash_u32(f"subset:{dev_seed}:{t}"))
        rem_tids = ordered[: max(1, int(round(train_frac * len(ordered))))]
    allowed_train = set(rem_tids) | dev_traj

    rows = []
    for sp in ("train", "val_seen", "val_unseen"):
        pool_ok = allowed_train if sp == "train" else set(geo)
        rows.extend(_collect_split_rows(splits_raw[sp], sp, pool_ok, geo, exclude, dev_traj))

    with open(os.path.join(out_dir, "index", "samples.jsonl"), "w", encoding="utf-8") as handle:
        for r in rows:
            handle.write(json.dumps(r) + "\n")

    per_split = collections.Counter(r["split"] for r in rows)
    traj_counts = {
        sp: len({r["trajectory_id"] for r in rows if r["split"] == sp})
        for sp in sorted(per_split)
    }
    summary = {
        "schema": "alvln.sg_pgformer.index.v1",
        "protocol": protocol,
        "dev_frac": dev_frac,
        "train_frac": train_frac,
        "excluded_count": len(exclude),
        "episodes": dict(per_split),
        "trajectories": traj_counts,
        "total_rows": len(rows),
    }
    with open(os.path.join(out_dir, "index", "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    return summary


def load_index_rows(out_dir: str) -> list[dict]:
    with open(os.path.join(out_dir, "index", "samples.jsonl"), encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_long_text_bank(feat_root: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    ids = json.load(open(os.path.join(feat_root, "feats", "text_ids.json"), encoding="utf-8"))
    tokens = np.load(os.path.join(feat_root, "feats", "long_text_tokens.npy"), mmap_mode="r")
    masks = np.load(os.path.join(feat_root, "feats", "long_text_mask.npy"), mmap_mode="r")
    return {eid: (tokens[i], masks[i]) for i, eid in enumerate(ids)}


def _best_partner_for(row: dict, group: list[dict], max_start_m: float, min_goal_m: float) -> dict | None:
    best_gap = -1.0
    best_row = None
    for cand in group:
        if cand["episode_id"] == row["episode_id"]:
            continue
        if math.dist(row["start_position"], cand["start_position"]) > max_start_m:
            continue
        gap = math.dist(row["goal"], cand["goal"])
        if gap >= min_goal_m and gap > best_gap:
            best_gap = gap
            best_row = cand
    if best_row is None:
        return None
    return {"episode_id": best_row["episode_id"], "goal": best_row["goal"]}


def build_same_start_partners(rows: list[dict], max_start_m: float = 1.5, min_goal_m: float = 12.0) -> dict[str, dict]:
    """为训练样本匹配同场景、同起点但终点相距 >= 12m 的反事实伙伴指令。"""
    cells = collections.defaultdict(list)
    for r in rows:
        sp = r["start_position"]
        cells[(r["scene_id"], round(sp[0] / 2.0), round(sp[1] / 2.0), round(sp[2] / 2.0))].append(r)
    partners = {}
    all_InGroup = [(row, group) for group in cells.values() for row in group]
    for row, group in all_InGroup:
        match = _best_partner_for(row, group, max_start_m, min_goal_m)
        if match is not None:
            partners[row["episode_id"]] = match
    return partners


def load_fork_steps(fork_json_path: str) -> dict[str, dict[int, int]]:
    """返回 episode_id -> {fork_step: partner_fork_action}，用于分叉步加权与方向对比。"""
    if not fork_json_path or not os.path.isfile(fork_json_path):
        return {}
    pairs = json.load(open(fork_json_path, encoding="utf-8")).get("pairs", [])
    out: dict[str, dict[int, int]] = collections.defaultdict(dict)
    for p in pairs:
        step = int(p["fork"])
        out[p["a"]["episode_id"]][step] = int(p["b"]["fork_action"])
        out[p["b"]["episode_id"]][step] = int(p["a"]["fork_action"])
    return out


class TrajectoryPatchDataset:
    """按轨迹 LRU 缓存元数据的补丁特征数据集，避免将 24 GB 补丁一次性塞进常驻内存。"""

    def __init__(
        self,
        rows: list[dict],
        feat_root: str,
        text_bank: dict[str, tuple[np.ndarray, np.ndarray]],
        max_frames: int = 520,
        limit_trajectories: int = 0,
    ):
        patch_dir = os.path.join(feat_root, "feats", "patches")
        allowed_tids = None
        if limit_trajectories > 0:
            tids = sorted({r["trajectory_id"] for r in rows})[:limit_trajectories]
            allowed_tids = set(tids)
        self.items = []
        for r in rows:
            tid = r["trajectory_id"]
            if allowed_tids is not None and tid not in allowed_tids:
                continue
            p_path = os.path.join(patch_dir, f"{tid}.npy")
            if os.path.isfile(p_path) and r["episode_id"] in text_bank:
                self.items.append((r, p_path))
        self.text_bank = text_bank
        self.max_frames = max_frames
        self._meta_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def __len__(self) -> int:
        return len(self.items)

    def _traj_meta(self, row: dict) -> tuple[np.ndarray, np.ndarray]:
        tid = row["trajectory_id"]
        if tid not in self._meta_cache:
            with np.load(row["npz"], allow_pickle=True) as z:
                acts = z["actions"][: self.max_frames].astype(np.int64)
                poses = z["poses"][: self.max_frames].astype(np.float32)
            self._meta_cache[tid] = (acts, poses)
        return self._meta_cache[tid]

    def get(self, idx: int) -> dict:
        row, p_path = self.items[idx]
        patches_mm = np.load(p_path, mmap_mode="r")
        actions, poses = self._traj_meta(row)
        t_len = min(len(patches_mm), len(actions), len(poses), self.max_frames)
        patches = np.asarray(patches_mm[:t_len], dtype=np.float32)
        acts_t = actions[:t_len]
        poses_t = poses[:t_len]

        prev_acts = np.full((t_len,), START_ACTION_TOKEN, dtype=np.int64)
        if t_len > 1:
            valid_prev = np.where((acts_t[:-1] >= 0) & (acts_t[:-1] <= 7), acts_t[:-1], START_ACTION_TOKEN)
            prev_acts[1:] = valid_prev

        txt_arr, mask_arr = self.text_bank[row["episode_id"]]
        sup = supervision_targets(poses_t, acts_t, row["goal"])
        return {
            "row": row,
            "patches": np.array(patches, dtype=np.float32, copy=True),
            "imu_rp": imu_roll_pitch_from_poses(poses_t),
            "prev_actions": prev_acts,
            "raw_actions": acts_t,
            "poses": poses_t,
            "txt_tokens": np.array(txt_arr, dtype=np.float32, copy=True),
            "txt_mask": np.array(mask_arr, dtype=bool, copy=True),
            **sup,
        }


def _apply_fork_step_weights(step_row: torch.Tensor, n: int, eid: str, fork_map: dict | None, weight: float) -> None:
    if not fork_map or eid not in fork_map:
        return
    valid_steps = [st for st in fork_map[eid] if 0 <= st < n]
    if valid_steps:
        step_row[valid_steps] = weight


def collate_trajectories(
    samples: list[dict],
    partners: dict[str, dict] | None = None,
    text_bank: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    fork_map: dict[str, dict[int, int]] | None = None,
    fork_weight: float = 2.5,
) -> dict[str, torch.Tensor | list]:
    b = len(samples)
    t_max = max(len(s["raw_actions"]) for s in samples)
    n_p, d_in = samples[0]["patches"].shape[1], samples[0]["patches"].shape[2]
    l_txt = samples[0]["txt_tokens"].shape[0]

    patches = torch.zeros((b, t_max, n_p, d_in), dtype=torch.float32)
    imu_rp = torch.zeros((b, t_max, 2), dtype=torch.float32)
    prev_actions = torch.full((b, t_max), START_ACTION_TOKEN, dtype=torch.long)
    frame_pad = torch.ones((b, t_max), dtype=torch.bool)
    raw_actions = torch.full((b, t_max), -100, dtype=torch.long)
    motion_labels = torch.full((b, t_max), -100, dtype=torch.long)
    stop_targets = torch.zeros((b, t_max), dtype=torch.float32)
    bearing_sc = torch.zeros((b, t_max, 2), dtype=torch.float32)
    log_dist = torch.zeros((b, t_max), dtype=torch.float32)
    progress = torch.zeros((b, t_max), dtype=torch.float32)
    step_weights = torch.ones((b, t_max), dtype=torch.float32)

    txt_tokens = torch.stack([torch.from_numpy(s["txt_tokens"]) for s in samples])
    txt_mask = torch.stack([torch.from_numpy(s["txt_mask"]) for s in samples])

    has_partner = torch.zeros((b,), dtype=torch.bool)
    partner_txt = torch.zeros((b, l_txt, d_in), dtype=torch.float32)
    partner_txt_mask = torch.zeros((b, l_txt), dtype=torch.bool)
    partner_txt_mask[:, 0] = True
    partner_bearing = torch.zeros((b, t_max, 2), dtype=torch.float32)

    for i, s in enumerate(samples):
        n = len(s["raw_actions"])
        patches[i, :n] = torch.from_numpy(s["patches"])
        imu_rp[i, :n] = torch.from_numpy(s["imu_rp"])
        prev_actions[i, :n] = torch.from_numpy(s["prev_actions"])
        frame_pad[i, :n] = False
        raw_actions[i, :n] = torch.from_numpy(s["raw_actions"])
        motion_labels[i, :n] = torch.from_numpy(s["motion_labels"])
        stop_targets[i, :n] = torch.from_numpy(s["stop_targets"])
        bearing_sc[i, :n] = torch.from_numpy(s["bearing_sc"])
        log_dist[i, :n] = torch.from_numpy(s["log_dist"])
        progress[i, :n] = torch.from_numpy(s["progress"])

        eid = s["row"]["episode_id"]
        _apply_fork_step_weights(step_weights[i], n, eid, fork_map, fork_weight)

        p_info = partners.get(eid) if partners else None
        if p_info and text_bank and p_info["episode_id"] in text_bank:
            p_tok, p_msk = text_bank[p_info["episode_id"]]
            partner_txt[i] = torch.from_numpy(np.array(p_tok, dtype=np.float32, copy=True))
            partner_txt_mask[i] = torch.from_numpy(np.array(p_msk, dtype=bool, copy=True))
            p_sup = supervision_targets(s["poses"], s["raw_actions"], p_info["goal"])
            partner_bearing[i, :n] = torch.from_numpy(p_sup["bearing_sc"])
            has_partner[i] = True

    return {
        "rows": [s["row"] for s in samples],
        "patches": patches,
        "imu_rp": imu_rp,
        "prev_actions": prev_actions,
        "frame_pad_mask": frame_pad,
        "txt_tokens": txt_tokens,
        "txt_mask": txt_mask,
        "raw_actions": raw_actions,
        "motion_labels": motion_labels,
        "stop_targets": stop_targets,
        "bearing_sc": bearing_sc,
        "log_dist": log_dist,
        "progress": progress,
        "step_weights": step_weights,
        "has_partner": has_partner,
        "partner_txt": partner_txt,
        "partner_txt_mask": partner_txt_mask,
        "partner_bearing": partner_bearing,
    }
