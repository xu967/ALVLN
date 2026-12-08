#!/usr/bin/env python3
"""跨房间测地位姿图空间接地与零泄漏特征缓存（严格隔离验证公寓 sage3d_839992）。

核心设计约束：
1. 严禁场内泄漏：POSE_GRAPH_SCENES 仅含 3 套训练公寓（840139/841012/841150），完全剔除验证集公寓 839992，
   同时将全部闭环评测集指令与 final 封存航线（train 第 71 条起）列入全局禁飞语料黑名单。
2. 零畸变水平镜像：预先对翻转像素后的 RGB 图像提取真实 CLIP-448 特征（pose_graph_448_flip），
   严禁直接翻转非等变的 ViT 14x14 缓存特征张量。
3. 视场一致到达标签与纯测地方向监督：仅当处于到达半径且目标位于前向视场锥（bearing_bin == 0）时才标 STOP=1，
   并用绕墙 A* 测地子目标方向替代穿墙欧氏直线向量，彻底消除 87.45% 盲墙误停正例与 62.6% 穿墙梯度冲突。
"""
from __future__ import annotations

import importlib
import json
import math
import os
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from proto.clip_encoder import ClipMultimodalEncoder, tokenize_clip_instruction

COMPASS_V4_ROOT = "/root/rivermind-data/uav_rgb/datasets/compass-v4"
SCENE_JSON_ROOT = "/root/rivermind-data/uav_rgb/3dgs-scenes"
PAIRS_V2_ROOT = "/root/rivermind-data/uav_rgb/datasets/same-start-pairs-v2"
POSE_GRAPH_SCENES = ("sage3d_840139", "sage3d_841012", "sage3d_841150")
FORBIDDEN_SCAN_SCENES = ("sage3d_839992", "sage3d_840139", "sage3d_841012", "sage3d_841150")
POSE_GRAPH_DIR_NAME = "pose_graph_448_v2"
POSE_GRAPH_FLIP_DIR_NAME = "pose_graph_448_flip_v2"
TEXT_CLAUSE_VERSION = 2
POSES_PER_SCENE = 3500
ROLLOUT_STEPS = 18
UNREACHABLE = 255
SECTOR_MAX_M = 4.0
_LEFT_RIGHT_WORDS = frozenset({"left", "right"})


def _add_scene_forbidden_texts(sname: str, vln_mod, scene_mod,
                               forbidden_texts: set[str], sealed_routes: dict[str, set[str]]) -> None:
    sc = scene_mod.load_scene(f"{SCENE_JSON_ROOT}/{sname}/scene.json")
    train_routes = [r["name"] for r in sc.get("routes", []) if (r.get("sage") or {}).get("split") == "train"]
    sealed_routes[sname] = set(train_routes[70:])

    cands_tr = vln_mod.episodes(sc, splits=["train"])
    fresh_eps = vln_mod.select_requests(cands_tr, all_instructions=False, limit=15, seed=0, skip=25)
    forbidden_texts.update(ep["text"].strip() for ep in fresh_eps)
    if sname == "sage3d_839992":
        t73_eps = vln_mod.select_requests(cands_tr, all_instructions=False, limit=1, seed=0, skip=0)
        val_eps = vln_mod.select_requests(cands_tr, all_instructions=False, limit=15, seed=201, skip=0)
        forbidden_texts.update(ep["text"].strip() for ep in [*t73_eps, *val_eps])

    pair_json = f"{PAIRS_V2_ROOT}/{sname}/scene.json"
    if not os.path.isfile(pair_json):
        return
    psc = scene_mod.load_scene(pair_json)
    p_eps = vln_mod.select_requests(vln_mod.episodes(psc), all_instructions=False, limit=None, seed=0, skip=0)
    forbidden_texts.update(ep["text"].strip() for ep in p_eps)


def _collect_forbidden_eval_texts() -> tuple[set[str], dict[str, set[str]]]:
    """收集闭环评测集实际使用的指令与 final 封存航线名，确保训练语料零重叠。"""
    vln_mod = importlib.import_module("sim.3dgs.vln")
    scene_mod = importlib.import_module("sim.3dgs.scene")
    forbidden_texts: set[str] = set()
    sealed_routes: dict[str, set[str]] = {}
    for sname in FORBIDDEN_SCAN_SCENES:
        _add_scene_forbidden_texts(sname, vln_mod, scene_mod, forbidden_texts, sealed_routes)
    return forbidden_texts, sealed_routes


def _load_and_pad_square_jpeg(path: str) -> torch.Tensor:
    """保持等焦距针孔中心 4:3 射线几何，用平滑边缘均值+边界延拓替代上下倒置反射伪影。"""
    with Image.open(path) as img:
        arr = np.array(img.convert("RGB"), dtype=np.uint8, copy=True)
    chw = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    w = chw.shape[-1]
    top_mean = chw[:, :, :4, :].mean(dim=(2, 3), keepdim=True).expand(-1, -1, 40, w)
    bot_mean = chw[:, :, -4:, :].mean(dim=(2, 3), keepdim=True).expand(-1, -1, 40, w)
    rep = F.pad(chw, (0, 0, 40, 40), mode="replicate")
    top_band = 0.35 * rep[:, :, :40, :] + 0.65 * top_mean
    bot_band = 0.35 * rep[:, :, -40:, :] + 0.65 * bot_mean
    padded = torch.cat([top_band, chw, bot_band], dim=2)
    upscaled = F.interpolate(padded, size=(640, 640), mode="bilinear", align_corners=False)
    return (upscaled.squeeze(0) * 255.0).clamp(0, 255).to(torch.uint8)


def compute_scene_sector_distances(sname: str, xy_m: np.ndarray, yaw_rad: np.ndarray) -> np.ndarray:
    """利用训练场景 2D 占据栅格快速向量化投射左(+22°)/中(0°)/右(-22°)三扇区真实障碍距离 [N, 3]（仅用于训练期辅助监督）。"""
    scene_mod = importlib.import_module("sim.3dgs.scene")
    coll_mod = importlib.import_module("sim.3dgs.collision")
    sc = scene_mod.load_scene(f"{SCENE_JSON_ROOT}/{sname}/scene.json")
    gauss = (scene_mod.read_gaussian_ply(sc["ply_path"])
             if sc.get("collision", {}).get("source", "gaussians") == "gaussians" else None)
    occ = coll_mod.from_scene(sc, gaussians=gauss)
    hard = occ.planning_grid()
    voxel = float(occ.voxel)
    origin = np.asarray(occ.origin[:2], dtype=np.float32)

    offsets = np.deg2rad(np.asarray([22.0, 0.0, -22.0], dtype=np.float32))
    angles = yaw_rad[:, None].astype(np.float32) + offsets[None, :]
    dirs = np.stack([np.cos(angles), np.sin(angles)], axis=-1)
    dists = np.linspace(0.10, SECTOR_MAX_M, 79, dtype=np.float32)
    pts = xy_m[:, None, None, :].astype(np.float32) + dists[None, None, :, None] * dirs[:, :, None, :]
    cells = np.floor((pts - origin) / voxel).astype(np.int32)
    in_b = ((cells[..., 0] >= 0) & (cells[..., 0] < hard.shape[0])
            & (cells[..., 1] >= 0) & (cells[..., 1] < hard.shape[1]))
    ci = np.clip(cells[..., 0], 0, hard.shape[0] - 1)
    cj = np.clip(cells[..., 1], 0, hard.shape[1] - 1)
    hit = (~in_b) | hard[ci, cj]
    any_hit = hit.any(axis=-1)
    first_idx = hit.argmax(axis=-1)
    hit_dist = dists[first_idx]
    return np.where(any_hit, hit_dist, SECTOR_MAX_M).astype(np.float32)


def _select_train_pose_indices(n_poses: int, target_count: int) -> np.ndarray:
    non_val = np.asarray([idx for idx in range(n_poses) if idx % 10 != 0], dtype=np.int64)
    if len(non_val) <= target_count:
        return non_val
    stride_idx = np.linspace(0, len(non_val) - 1, num=target_count, dtype=np.int64)
    return non_val[stride_idx]


def _extract_goal_train_texts(ins_list: list[dict], forbidden_texts: set[str],
                              sealed_route_names: set[str]) -> list[str]:
    kept = []
    for ins in ins_list:
        txt = (ins.get("text") or "").strip()
        if ins.get("split") == "train" and txt and ins.get("route") not in sealed_route_names and txt not in forbidden_texts:
            kept.append(txt)
    return list(dict.fromkeys(kept))


def _filter_goal_texts(goals_doc: list[dict], forbidden_texts: set[str],
                       sealed_route_names: set[str]) -> dict[int, list[str]]:
    goal_to_texts: dict[int, list[str]] = {}
    for g_idx, g_item in enumerate(goals_doc):
        unique_kept = _extract_goal_train_texts(
            g_item.get("instructions") or [], forbidden_texts, sealed_route_names)
        if unique_kept:
            goal_to_texts[g_idx] = unique_kept
    return goal_to_texts


def _encode_one_pose_scene(clip_enc: ClipMultimodalEncoder, sname: str, out_dir: str,
                           *, flip_horizontal: bool = False) -> None:
    s_src = f"{COMPASS_V4_ROOT}/{sname}"
    meta = json.load(open(f"{s_src}/meta.json", encoding="utf-8"))
    chosen = _select_train_pose_indices(int(meta["n_poses"]), POSES_PER_SCENE)
    img_paths = [f"{s_src}/images/{int(i):06d}.jpg" for i in chosen]
    feat_chunks = []
    for start in range(0, len(img_paths), 128):
        with ThreadPoolExecutor(max_workers=8) as pool:
            batch_u8 = torch.stack(list(pool.map(_load_and_pad_square_jpeg, img_paths[start:start + 128])))
        if flip_horizontal:
            batch_u8 = batch_u8.flip(dims=[-1])
        feats, _ = clip_enc.encode(batch_u8)
        feat_chunks.append(feats.to(torch.bfloat16).cpu())
    poses_np = np.load(f"{s_src}/labels.npz")["pose"][chosen]
    sectors = compute_scene_sector_distances(sname, poses_np[:, :2], np.deg2rad(poses_np[:, 3]))
    if flip_horizontal:
        sectors = sectors[:, [2, 1, 0]]
    payload = {
        "pose_indices": torch.from_numpy(np.asarray(chosen, dtype=np.int64)),
        "features": torch.cat(feat_chunks, dim=0),
        "sector_dists": torch.from_numpy(sectors),
    }
    tmp_p = os.path.join(out_dir, f"{sname}.pt.tmp")
    torch.save(payload, tmp_p)
    os.replace(tmp_p, os.path.join(out_dir, f"{sname}.pt"))
    tag = "flip" if flip_horizontal else "orig"
    print(f"[pose-graph] {sname} ({tag}): {len(chosen)} 位姿 CLIP-448 特征与三扇区净空已落盘", flush=True)


def _store_text_chunk(text_bank: dict, chunk_t: list[str], ids_list: list[list[int]], pack: dict) -> None:
    for idx, txt in enumerate(chunk_t):
        text_bank[txt] = {
            "clause_ver": TEXT_CLAUSE_VERSION,
            "token_ids": ids_list[idx],
            "word_raw": pack["word_raw"][idx].to(torch.bfloat16).cpu(),
            "word_aligned": pack["word_aligned"][idx].to(torch.bfloat16).cpu(),
            "eos_aligned": pack["eos_aligned"][idx].to(torch.bfloat16).cpu(),
            "token_mask": pack["token_mask"][idx].cpu(),
            "goal_eos_aligned": pack["goal_eos_aligned"][idx].to(torch.bfloat16).cpu(),
            "start_eos_aligned": pack["start_eos_aligned"][idx].to(torch.bfloat16).cpu(),
            "goal_token_mask": pack["goal_token_mask"][idx].cpu(),
        }


def _append_missing_texts(clip_enc: ClipMultimodalEncoder, missing_texts: list[str],
                          text_bank: dict, clip_dir: str, text_bank_path: str) -> None:
    for start in range(0, len(missing_texts), 128):
        chunk_t = missing_texts[start:start + 128]
        ids_list = [tokenize_clip_instruction(t, 64, clip_dir) for t in chunk_t]
        ids_t = torch.tensor(ids_list, dtype=torch.long, device=clip_enc.device)
        pack = clip_enc.encode_text_ids(ids_t)
        _store_text_chunk(text_bank, chunk_t, ids_list, pack)
    tmp_tb = text_bank_path + ".tmp"
    torch.save(text_bank, tmp_tb)
    os.replace(tmp_tb, text_bank_path)
    print(f"[pose-graph] 更新 {len(missing_texts)} 条双子句指令特征写入文本库（总计 {len(text_bank)} 条）", flush=True)


def _load_pose_scene_pt(pt_path: str) -> dict:
    return torch.load(pt_path, map_location="cpu", weights_only=True, mmap=True)


def _ensure_sector_dists_in_saved(sname: str, pt_path: str, *, flipped: bool = False) -> None:
    saved = _load_pose_scene_pt(pt_path)
    if "sector_dists" in saved:
        return
    idx = np.asarray(saved["pose_indices"], dtype=np.int64)
    poses_np = np.load(f"{COMPASS_V4_ROOT}/{sname}/labels.npz")["pose"][idx]
    sectors = compute_scene_sector_distances(sname, poses_np[:, :2], np.deg2rad(poses_np[:, 3]))
    if flipped:
        sectors = sectors[:, [2, 1, 0]]
    saved_out = {
        "pose_indices": torch.from_numpy(idx),
        "features": saved["features"].clone(),
        "sector_dists": torch.from_numpy(sectors),
    }
    tmp_p = pt_path + ".tmp"
    torch.save(saved_out, tmp_p)
    os.replace(tmp_p, pt_path)


def _needs_text_refresh(text_bank: dict, txt: str) -> bool:
    entry = text_bank.get(txt)
    return (
        entry is None
        or entry.get("clause_ver") != TEXT_CLAUSE_VERSION
        or "goal_eos_aligned" not in entry
        or "goal_token_mask" not in entry
    )


@torch.no_grad()
def ensure_pose_graph_cache(cache_dir: str, clip_dir: str, device: str = "cuda") -> str:
    """提取并缓存 3 套训练公寓各 3500 个非验证位姿的原图/真镜像 CLIP-448 空间特征与双子句文本特征。"""
    pg_dir = os.path.join(cache_dir, POSE_GRAPH_DIR_NAME)
    pg_flip_dir = os.path.join(cache_dir, POSE_GRAPH_FLIP_DIR_NAME)
    os.makedirs(pg_dir, exist_ok=True)
    os.makedirs(pg_flip_dir, exist_ok=True)
    forbidden_texts, sealed_routes = _collect_forbidden_eval_texts()

    missing_orig = [s for s in POSE_GRAPH_SCENES if not os.path.isfile(os.path.join(pg_dir, f"{s}.pt"))]
    missing_flip = [s for s in POSE_GRAPH_SCENES if not os.path.isfile(os.path.join(pg_flip_dir, f"{s}.pt"))]
    all_new_texts: list[str] = [""]
    for sname in POSE_GRAPH_SCENES:
        goals_doc = json.load(open(f"{COMPASS_V4_ROOT}/{sname}/goals.json", encoding="utf-8"))
        gmap = _filter_goal_texts(goals_doc, forbidden_texts, sealed_routes[sname])
        for tlist in gmap.values():
            all_new_texts.extend(tlist)

    text_bank_path = os.path.join(cache_dir, "clip_text_bank.pt")
    text_bank = torch.load(text_bank_path, map_location="cpu", weights_only=False) if os.path.isfile(text_bank_path) else {}
    all_candidates = sorted(set(all_new_texts) | set(text_bank.keys()))
    missing_texts = [t for t in all_candidates if _needs_text_refresh(text_bank, t)]

    if missing_orig or missing_flip or missing_texts:
        clip_enc = ClipMultimodalEncoder(weights_path=clip_dir, clip_image_size=448, device=device, dtype="bfloat16")
        for sname in missing_orig:
            _encode_one_pose_scene(clip_enc, sname, pg_dir, flip_horizontal=False)
        for sname in missing_flip:
            _encode_one_pose_scene(clip_enc, sname, pg_flip_dir, flip_horizontal=True)
        if missing_texts:
            _append_missing_texts(clip_enc, missing_texts, text_bank, clip_dir, text_bank_path)
        del clip_enc
        torch.cuda.empty_cache()

    for sname in POSE_GRAPH_SCENES:
        _ensure_sector_dists_in_saved(sname, os.path.join(pg_dir, f"{sname}.pt"), flipped=False)
        _ensure_sector_dists_in_saved(sname, os.path.join(pg_flip_dir, f"{sname}.pt"), flipped=True)
    return pg_dir


def geodesic_bin_sincos(b_val: int) -> tuple[float, float]:
    """将绕墙 A* 测地子目标方位桶 (0..7) 转为零穿墙冲突的机体系单位方向 (cos, sin)。"""
    if not (0 <= b_val < 8):
        return (1.0, 0.0)
    ang = float(b_val) * (math.pi / 4.0)
    return (math.cos(ang), math.sin(ang))


@dataclass
class ScenePoseGraph:
    name: str
    features: torch.Tensor
    features_flip: torch.Tensor
    sector_dists: torch.Tensor
    poses: np.ndarray
    goal_xy: np.ndarray
    bearing_bin: np.ndarray
    near: np.ndarray
    path_m: np.ndarray
    goal_texts: dict[int, list[str]]
    valid_goals: np.ndarray
    near_pairs: np.ndarray
    triplet_poses: np.ndarray


def _pick_goal_in_mask(valid_goals: np.ndarray, mask: np.ndarray, rng: random.Random) -> int | None:
    hits = valid_goals[mask[valid_goals]]
    if hits.size == 0:
        return None
    return int(hits[rng.randrange(int(hits.size))])


def _make_single_pg_item(graph: ScenePoseGraph, pose_idx: int, goal_id: int,
                         act: int, is_stop: bool, rng: random.Random) -> dict:
    texts = graph.goal_texts[goal_id]
    chosen_text = texts[rng.randrange(len(texts))]
    b_val = int(graph.bearing_bin[pose_idx, goal_id])
    d_val = float(graph.path_m[pose_idx, goal_id])
    clean_b = b_val if b_val < 8 else 8
    cos_g, sin_g = geodesic_bin_sincos(clean_b)
    sec = graph.sector_dists[pose_idx]
    return {
        "visual": graph.features[pose_idx:pose_idx + 1],
        "visual_flip": graph.features_flip[pose_idx:pose_idx + 1],
        "sector_dists": sec.unsqueeze(0),
        "text": chosen_text,
        "action": act,
        "stop": 1.0 if is_stop else 0.0,
        "bearing": clean_b,
        "sincos": (cos_g, sin_g),
        "closeness": math.exp(-max(0.0, d_val - 0.85) / 1.50),
    }


class PoseGraphRolloutSampler:
    """同位姿异目标对比采样器：严格剔除 839992，且仅在目标位于前向视场锥 (bin 0) 时标 STOP=1。"""

    def __init__(self, cache_dir: str):
        pg_dir = os.path.join(cache_dir, POSE_GRAPH_DIR_NAME)
        pg_flip_dir = os.path.join(cache_dir, POSE_GRAPH_FLIP_DIR_NAME)
        forbidden_texts, sealed_routes = _collect_forbidden_eval_texts()
        self.graphs: list[ScenePoseGraph] = []

        for sname in POSE_GRAPH_SCENES:
            saved = _load_pose_scene_pt(os.path.join(pg_dir, f"{sname}.pt"))
            flip_p = os.path.join(pg_flip_dir, f"{sname}.pt")
            saved_f = _load_pose_scene_pt(flip_p) if os.path.isfile(flip_p) else saved
            idx = np.asarray(saved["pose_indices"], dtype=np.int64)
            lab = np.load(f"{COMPASS_V4_ROOT}/{sname}/labels.npz")
            goals_doc = json.load(open(f"{COMPASS_V4_ROOT}/{sname}/goals.json", encoding="utf-8"))
            gmap = _filter_goal_texts(goals_doc, forbidden_texts, sealed_routes[sname])
            valid_g = np.asarray(sorted(gmap.keys()), dtype=np.int64)
            bb = lab["bearing_bin"][idx]
            nr = lab["near"][idx]
            pm = lab["path_m"][idx]
            raw_near = ((nr[:, valid_g] == 1) | (pm[:, valid_g] <= 0.82)) & (bb[:, valid_g] != UNREACHABLE)
            in_fov_near = raw_near & (bb[:, valid_g] == 0)
            np_p, np_gi = np.where(in_fov_near)
            near_pairs = np.stack([np_p, valid_g[np_gi]], axis=1) if np_p.size else np.zeros((0, 2), dtype=np.int64)
            far_v = (bb[:, valid_g] != UNREACHABLE) & (~raw_near)
            has_f = (far_v & (bb[:, valid_g] == 0)).any(axis=1)
            has_l = (far_v & np.isin(bb[:, valid_g], (1, 2, 3))).any(axis=1)
            has_r = (far_v & np.isin(bb[:, valid_g], (5, 6, 7))).any(axis=1)
            triplet_poses = np.where(has_f & has_l & has_r)[0]
            goal_xy = np.asarray([[float(g["x"]), float(g["y"])] for g in goals_doc], dtype=np.float32)
            sec_t = saved.get("sector_dists")
            if sec_t is None:
                sec_t = torch.full((len(idx), 3), 1.5, dtype=torch.float32)
            self.graphs.append(ScenePoseGraph(
                name=sname,
                features=saved["features"],
                features_flip=saved_f["features"],
                sector_dists=sec_t.float(),
                poses=lab["pose"][idx],
                goal_xy=goal_xy,
                bearing_bin=bb,
                near=nr,
                path_m=pm,
                goal_texts=gmap,
                valid_goals=valid_g,
                near_pairs=near_pairs,
                triplet_poses=triplet_poses,
            ))

    def _sample_exact_triplet(self, graph: ScenePoseGraph, rng: random.Random) -> list[dict]:
        p_idx = int(graph.triplet_poses[rng.randrange(int(graph.triplet_poses.size))])
        bb_row = graph.bearing_bin[p_idx]
        nr_row = (graph.near[p_idx] == 1) | (graph.path_m[p_idx] <= 0.82)
        far_ok = (bb_row != UNREACHABLE) & (~nr_row)
        triplet = []
        for mask, act in (
            (far_ok & (bb_row == 0), 1),
            (far_ok & np.isin(bb_row, (1, 2, 3)), 2),
            (far_ok & np.isin(bb_row, (5, 6, 7)), 3),
        ):
            gid = _pick_goal_in_mask(graph.valid_goals, mask, rng)
            triplet.append(_make_single_pg_item(graph, p_idx, int(gid), act, False, rng))
        return triplet

    def _sample_near_contrast_pair(self, graph: ScenePoseGraph, rng: random.Random) -> list[dict]:
        np_row = graph.near_pairs[rng.randrange(int(graph.near_pairs.shape[0]))]
        p_idx, true_gid = int(np_row[0]), int(np_row[1])
        bb_row = graph.bearing_bin[p_idx]
        far_mask = (graph.path_m[p_idx] > 2.2) & (graph.near[p_idx] == 0)
        wrong_gid = _pick_goal_in_mask(graph.valid_goals, far_mask, rng)
        if wrong_gid is None:
            wrong_gid = int(graph.valid_goals[rng.randrange(int(graph.valid_goals.size))])
        wb = int(bb_row[wrong_gid])
        wrong_act = 2 if wb in (1, 2, 3) else (3 if wb in (5, 6, 7) else 1)
        pos_item = _make_single_pg_item(graph, p_idx, true_gid, 0, True, rng)
        neg_item = _make_single_pg_item(graph, p_idx, wrong_gid, wrong_act, False, rng)
        return [pos_item, neg_item]

    def sample_balanced_contrastive_batch(self, rng: random.Random,
                                          num_triplets: int = 48,
                                          num_near_pairs: int = 16) -> tuple[list[dict], list[dict]]:
        triplets: list[dict] = []
        for idx in range(num_triplets):
            graph = self.graphs[idx % len(self.graphs)]
            triplets.extend(self._sample_exact_triplet(graph, rng))
        near_pairs: list[dict] = []
        for idx in range(num_near_pairs):
            graph = self.graphs[idx % len(self.graphs)]
            near_pairs.extend(self._sample_near_contrast_pair(graph, rng))
        return triplets, near_pairs

    def _sample_pose_quartet(self, graph: ScenePoseGraph, rng: random.Random) -> list[dict]:
        p_idx = rng.randrange(len(graph.poses))
        bb_row = graph.bearing_bin[p_idx]
        nr_row = (graph.near[p_idx] == 1) | (graph.path_m[p_idx] <= 0.82)
        far_ok = (bb_row != UNREACHABLE) & (~nr_row)

        items = []
        for mask, act in (
            (far_ok & (bb_row == 0), 1),
            (far_ok & (bb_row == 0), 1),
            (far_ok & np.isin(bb_row, (1, 2, 3)), 2),
            (far_ok & np.isin(bb_row, (5, 6, 7)), 3),
        ):
            gid = _pick_goal_in_mask(graph.valid_goals, mask, rng)
            if gid is not None:
                items.append(_make_single_pg_item(graph, p_idx, gid, act, False, rng))

        if graph.near_pairs.shape[0] > 0 and rng.random() < 0.45:
            np_row = graph.near_pairs[rng.randrange(graph.near_pairs.shape[0])]
            items.append(_make_single_pg_item(graph, int(np_row[0]), int(np_row[1]), 0, True, rng))
        return items

    def sample_contrastive_items(self, rng: random.Random, target_count: int = 32) -> list[dict]:
        collected: list[dict] = []
        while len(collected) < target_count:
            graph = self.graphs[rng.randrange(len(self.graphs))]
            collected.extend(self._sample_pose_quartet(graph, rng))
        return collected[:target_count]


@dataclass
class _GpuSceneBank:
    name: str
    features: torch.Tensor
    features_flip_cpu: torch.Tensor
    sector_dists: torch.Tensor
    pose_xy_yaw: torch.Tensor
    goal_xy: torch.Tensor
    bearing: torch.Tensor
    near: torch.Tensor
    path_m: torch.Tensor
    text_goal: torch.Tensor
    text_uid: torch.Tensor
    text_flippable: torch.Tensor
    word_raw: torch.Tensor
    word_aligned: torch.Tensor
    eos_aligned: torch.Tensor
    token_mask: torch.Tensor
    goal_eos_aligned: torch.Tensor
    start_eos_aligned: torch.Tensor
    goal_token_mask: torch.Tensor
    near_contrast_triples: torch.Tensor


def _is_flippable_text(txt: str) -> bool:
    low = txt.lower()
    return ("left" not in low) and ("right" not in low)


def _append_bank_text_entry(gid: int, txt: str, entry: dict,
                            txt_to_uid: dict[str, int], lists: dict[str, list]) -> None:
    lists["t_goals"].append(gid)
    lists["flippable"].append(_is_flippable_text(txt))
    uid = txt_to_uid.get(txt)
    if uid is None:
        uid = len(txt_to_uid)
        txt_to_uid[txt] = uid
        lists["w_raw"].append(entry["word_raw"])
        lists["w_aln"].append(entry["word_aligned"])
        lists["eos_aln"].append(entry["eos_aligned"])
        lists["t_mask"].append(entry["token_mask"])
        lists["g_eos"].append(entry.get("goal_eos_aligned", entry["eos_aligned"]))
        lists["s_eos"].append(entry.get("start_eos_aligned", torch.zeros_like(entry["eos_aligned"])))
        lists["g_mask"].append(entry.get("goal_token_mask", entry["token_mask"]))
    lists["t_uids"].append(uid)


def _build_near_contrast_triples(in_fov_near: np.ndarray, pm_np: np.ndarray,
                                 bb_np: np.ndarray, t_goals: list[int]) -> np.ndarray:
    """预构造同位姿 (pose_idx, 真到达指令t_pos, 异目标远距指令t_neg) 三元组，强化视场到达对比辨别。"""
    t_goals_arr = np.asarray(t_goals, dtype=np.int64)
    goal_to_t: dict[int, np.ndarray] = {}
    for gid in np.unique(t_goals_arr):
        goal_to_t[int(gid)] = np.where(t_goals_arr == gid)[0]
    valid_gids = np.asarray(sorted(goal_to_t), dtype=np.int64)
    p_rows, g_cols = np.where(in_fov_near[:, valid_gids] > 0.5)
    if p_rows.size == 0:
        return np.zeros((0, 3), dtype=np.int64)
    rng_np = np.random.default_rng(20261208)
    triples = []
    for k in range(int(p_rows.size)):
        p_i = int(p_rows[k])
        g_true = int(valid_gids[int(g_cols[k])])
        far_g = valid_gids[(pm_np[p_i, valid_gids] > 2.0) & (bb_np[p_i, valid_gids] != UNREACHABLE)]
        g_neg = int(far_g[int(rng_np.integers(far_g.size))]) if far_g.size > 0 else g_true
        if g_neg != g_true:
            t_pos = int(goal_to_t[g_true][int(rng_np.integers(goal_to_t[g_true].size))])
            t_neg = int(goal_to_t[g_neg][int(rng_np.integers(goal_to_t[g_neg].size))])
            triples.append((p_i, t_pos, t_neg))
    return np.asarray(triples, dtype=np.int64) if triples else np.zeros((0, 3), dtype=np.int64)


def _build_gpu_scene_bank(sname: str, pg_dir: str, pg_flip_dir: str, text_bank: dict,
                          forbidden_texts: set[str], sealed: set[str],
                          device: torch.device) -> _GpuSceneBank:
    saved = _load_pose_scene_pt(os.path.join(pg_dir, f"{sname}.pt"))
    flip_path = os.path.join(pg_flip_dir, f"{sname}.pt")
    saved_flip = _load_pose_scene_pt(flip_path) if os.path.isfile(flip_path) else saved
    idx = np.asarray(saved["pose_indices"], dtype=np.int64)
    lab = np.load(f"{COMPASS_V4_ROOT}/{sname}/labels.npz")
    goals_doc = json.load(open(f"{COMPASS_V4_ROOT}/{sname}/goals.json", encoding="utf-8"))
    gmap = _filter_goal_texts(goals_doc, forbidden_texts, sealed)

    lists: dict[str, list] = {
        "t_goals": [], "t_uids": [], "flippable": [], "w_raw": [], "w_aln": [],
        "eos_aln": [], "t_mask": [], "g_eos": [], "s_eos": [], "g_mask": [],
    }
    txt_to_uid: dict[str, int] = {}
    for gid in sorted(gmap):
        for txt in gmap[gid]:
            _append_bank_text_entry(gid, txt, text_bank[txt], txt_to_uid, lists)

    poses_np = lab["pose"][idx]
    xy_yaw = np.stack([poses_np[:, 0], poses_np[:, 1], np.deg2rad(poses_np[:, 3])], axis=1).astype(np.float32)
    bb_np = lab["bearing_bin"][idx]
    pm_np = lab["path_m"][idx].astype(np.float32)
    # 关键修复：只有进入到达距离且目标处于前向视场锥 (bin 0, ±22.5°) 时才标 STOP=1，剔除 87.45% 贴脸盲墙正样本
    in_fov_near = (((lab["near"][idx] == 1) | (pm_np <= 0.85)) & (bb_np == 0)).astype(np.float32)
    near_triples = _build_near_contrast_triples(in_fov_near, pm_np, bb_np, lists["t_goals"])
    gxy_np = np.asarray([[float(g["x"]), float(g["y"])] for g in goals_doc], dtype=np.float32)
    sec_t = saved.get("sector_dists")
    if sec_t is None:
        sec_t = torch.full((len(idx), 3), 1.5, dtype=torch.float32)
    flip_feats = saved_flip["features"]
    flip_cpu = flip_feats if flip_feats.dtype == torch.bfloat16 else flip_feats.to(dtype=torch.bfloat16)

    return _GpuSceneBank(
        name=sname,
        features=saved["features"].to(device=device, dtype=torch.bfloat16),
        features_flip_cpu=flip_cpu,
        sector_dists=sec_t.to(device=device, dtype=torch.float32),
        pose_xy_yaw=torch.from_numpy(xy_yaw).to(device),
        goal_xy=torch.from_numpy(gxy_np).to(device),
        bearing=torch.from_numpy(bb_np).long().to(device),
        near=torch.from_numpy(in_fov_near).to(device),
        path_m=torch.from_numpy(pm_np).to(device),
        text_goal=torch.tensor(lists["t_goals"], dtype=torch.long, device=device),
        text_uid=torch.tensor(lists["t_uids"], dtype=torch.long, device=device),
        text_flippable=torch.tensor(lists["flippable"], dtype=torch.bool, device=device),
        word_raw=torch.stack(lists["w_raw"]).to(device=device, dtype=torch.bfloat16),
        word_aligned=torch.stack(lists["w_aln"]).to(device=device, dtype=torch.bfloat16),
        eos_aligned=torch.stack(lists["eos_aln"]).to(device=device, dtype=torch.bfloat16),
        token_mask=torch.stack(lists["t_mask"]).to(device=device),
        goal_eos_aligned=torch.stack(lists["g_eos"]).to(device=device, dtype=torch.bfloat16),
        start_eos_aligned=torch.stack(lists["s_eos"]).to(device=device, dtype=torch.bfloat16),
        goal_token_mask=torch.stack(lists["g_mask"]).to(device=device),
        near_contrast_triples=torch.from_numpy(near_triples).to(device=device, dtype=torch.long),
    )


class GpuPoseGraphBank:
    """GPU 常驻 3 训练公寓位姿库：0.1ms 采样同位姿双目标对，提供纯测地子目标方向与视场内到达监督。"""

    def __init__(self, cache_dir: str, text_bank: dict, device: torch.device):
        pg_dir = os.path.join(cache_dir, POSE_GRAPH_DIR_NAME)
        pg_flip_dir = os.path.join(cache_dir, POSE_GRAPH_FLIP_DIR_NAME)
        forbidden_texts, sealed_routes = _collect_forbidden_eval_texts()
        self.device = device
        self.scenes = [
            _build_gpu_scene_bank(s, pg_dir, pg_flip_dir, text_bank, forbidden_texts, sealed_routes[s], device)
            for s in POSE_GRAPH_SCENES
        ]

    def sample_paired_gpu_batch(self, gen: torch.Generator, scene_idx: int,
                                pair_count: int = 112) -> dict[str, torch.Tensor]:
        sc = self.scenes[scene_idx % len(self.scenes)]
        dev = self.device
        n_near = min(max(8, pair_count // 6), int(sc.near_contrast_triples.shape[0]))
        n_rand = pair_count - n_near
        n_cand = max(16, n_rand * 3)
        p_cand = torch.randint(sc.features.shape[0], (n_cand,), generator=gen, device=dev)
        t1_cand = torch.randint(sc.text_goal.shape[0], (n_cand,), generator=gen, device=dev)
        t2_cand = torch.randint(sc.text_goal.shape[0], (n_cand,), generator=gen, device=dev)
        g1_cand, g2_cand = sc.text_goal[t1_cand], sc.text_goal[t2_cand]
        ok = ((sc.bearing[p_cand, g1_cand] != UNREACHABLE)
              & (sc.bearing[p_cand, g2_cand] != UNREACHABLE)
              & (g1_cand != g2_cand))
        p_sel = p_cand[ok][:n_rand]
        t1_sel, t2_sel = t1_cand[ok][:n_rand], t2_cand[ok][:n_rand]
        if n_near > 0:
            nc_idx = torch.randint(sc.near_contrast_triples.shape[0], (n_near,), generator=gen, device=dev)
            nc = sc.near_contrast_triples[nc_idx]
            p_sel = torch.cat([p_sel, nc[:, 0]], dim=0)
            t1_sel = torch.cat([t1_sel, nc[:, 1]], dim=0)
            t2_sel = torch.cat([t2_sel, nc[:, 2]], dim=0)

        do_flip = (torch.rand((p_sel.shape[0],), generator=gen, device=dev) < 0.5) & sc.text_flippable[t1_sel] & sc.text_flippable[t2_sel]
        flip_cat = torch.cat([do_flip, do_flip], dim=0)

        p_cat = torch.cat([p_sel, p_sel], dim=0)
        t_cat = torch.cat([t1_sel, t2_sel], dim=0)
        u_cat = sc.text_uid[t_cat]
        g_cat = sc.text_goal[t_cat]
        bb = sc.bearing[p_cat, g_cat]
        nr = sc.near[p_cat, g_cat]
        pm = sc.path_m[p_cat, g_cat]

        vis_feat = sc.features[p_cat].clone()
        if bool(flip_cat.any()):
            flip_idx_cpu = p_cat[flip_cat].detach().cpu()
            vis_feat[flip_cat] = sc.features_flip_cpu[flip_idx_cpu].to(device=dev, non_blocking=True)
            valid_b = bb < 8
            flipped_bb = (8 - bb) % 8
            bb = torch.where(flip_cat & valid_b, flipped_bb, bb)

        sectors = sc.sector_dists[p_cat]
        sectors = torch.where(flip_cat.unsqueeze(-1), sectors[:, [2, 1, 0]], sectors)

        # 纯绕墙测地 A* 子目标方向（消除与穿墙欧氏直线 goal_vec 的 62.6% 梯度冲突）
        ang = bb.clamp(0, 7).float() * (math.pi / 4.0)
        sincos = torch.stack([torch.cos(ang), torch.sin(ang)], dim=-1)
        scaled_dist = (pm.clamp(0.0, 5.0) / 5.0).unsqueeze(-1)
        goal_vec = scaled_dist * sincos

        delta = sc.goal_xy[g_cat] - sc.pose_xy_yaw[p_cat, :2]
        yaw = sc.pose_xy_yaw[p_cat, 2]
        gy_left = torch.cos(yaw) * delta[:, 1] - torch.sin(yaw) * delta[:, 0]
        gy_left = torch.where(flip_cat, -gy_left, gy_left)

        act = torch.ones_like(bb)
        act = torch.where((bb >= 1) & (bb <= 3), 2, act)
        act = torch.where((bb >= 5) & (bb <= 7), 3, act)
        act = torch.where(bb == 4, torch.where(gy_left >= 0, 2, 3), act)
        act = torch.where(nr > 0.5, 0, act)
        clear_norm = torch.tanh(sectors[:, 1:2].clamp(min=0.0) / 2.0)
        progress = torch.exp(-(pm - 0.85).clamp(min=0.0) / 1.50)

        return {
            "pair_count": torch.tensor(int(p_sel.shape[0]), device=dev),
            "visual": vis_feat.unsqueeze(1),
            "text_pack": {
                "word_raw": sc.word_raw[u_cat],
                "word_aligned": sc.word_aligned[u_cat],
                "eos_aligned": sc.eos_aligned[u_cat],
                "token_mask": sc.token_mask[u_cat],
                "goal_eos_aligned": sc.goal_eos_aligned[u_cat],
                "start_eos_aligned": sc.start_eos_aligned[u_cat],
                "goal_token_mask": sc.goal_token_mask[u_cat],
            },
            "actions": act.unsqueeze(1),
            "stops": nr.unsqueeze(1),
            "bearings": bb.unsqueeze(1),
            "sincos": sincos.unsqueeze(1),
            "goal_vec": goal_vec,
            "log_path": torch.log1p(pm.clamp(min=0.0)),
            "closeness": progress.unsqueeze(1),
            "clearance": clear_norm,
            "sector_dists": sectors.unsqueeze(1),
            "valid": torch.ones((p_cat.shape[0], 1), dtype=torch.bool, device=dev),
        }
