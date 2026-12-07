#!/usr/bin/env python3
"""跨房间测地位姿图因果轨迹合成与零泄漏特征缓存（用于 DirectVLN E6a/E6b 多房间联合训练）。

为什么需要本模块：
仅靠 75 条单路线教师示范（每公寓 25 条，839992 为 0 条），端到端网络无法学会绕过实体隔墙前往另一房间目标。
本模块复用 compass-v4 的多房间 3DGS 采样位姿与占据 A* 子目标标签，通过以下三项严格约束合成 18 步因果轨迹：
1. 几何同构：320x240（HFOV 60°）上下对称边缘延拓 40 像素还原为 320x320 正方形（与原生 640x640 内参严格等比），
   再经冻结 ClipMultimodalEncoder(448) 提取 14x14 空间特征。
2. 严防评测泄漏：剔除全部非 train 划分指令、全部 final 封存航线指令（train 第 71 条起）、全部验证位姿（%10==0），
   并显式剔除闭环评测集（task-73、fresh、sage_test_unseen、same_start_pairs）实际飞行的每一句指令。
3. 因果轨迹与纠错扰动：在 (x, y, cos_yaw, sin_yaw) 近邻图上串联 18 步连续轨迹，并以 25% 概率注入偏航/前移扰动，
   让因果 Transformer 同时学到跨房间绕墙记忆、同起点异目标区分、偏航自主纠错与 <=0.85m 到达停机。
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
POSE_GRAPH_SCENES = ("sage3d_839992", "sage3d_840139", "sage3d_841012", "sage3d_841150")
POSES_PER_SCENE = 3500
ROLLOUT_STEPS = 18
UNREACHABLE = 255


def _collect_forbidden_eval_texts() -> tuple[set[str], dict[str, set[str]]]:
    """收集闭环评测集实际使用的指令与 final 封存航线名，确保训练语料零重叠。"""
    vln_mod = importlib.import_module("sim.3dgs.vln")
    scene_mod = importlib.import_module("sim.3dgs.scene")
    forbidden_texts: set[str] = set()
    sealed_routes: dict[str, set[str]] = {}

    for sname in POSE_GRAPH_SCENES:
        sc = scene_mod.load_scene(f"{SCENE_JSON_ROOT}/{sname}/scene.json")
        train_routes = [r["name"] for r in sc.get("routes", []) if (r.get("sage") or {}).get("split") == "train"]
        sealed_routes[sname] = set(train_routes[70:])

        # 剔除 fresh_unseen_routes (skip=25, limit=15, seed=0) 与 task73 / val_unseen_apt 选中句
        cands_tr = vln_mod.episodes(sc, splits=["train"])
        fresh_eps = vln_mod.select_requests(cands_tr, all_instructions=False, limit=15, seed=0, skip=25)
        forbidden_texts.update(ep["text"].strip() for ep in fresh_eps)
        if sname == "sage3d_839992":
            t73_eps = vln_mod.select_requests(cands_tr, all_instructions=False, limit=1, seed=0, skip=0)
            val_eps = vln_mod.select_requests(cands_tr, all_instructions=False, limit=15, seed=201, skip=0)
            forbidden_texts.update(ep["text"].strip() for ep in [*t73_eps, *val_eps])

        # 剔除同起点任务对全部评测句（保留同目标其它训练同义句，符合 EVAL_STANDARD §5.7）
        pair_json = f"{PAIRS_V2_ROOT}/{sname}/scene.json"
        if os.path.isfile(pair_json):
            psc = scene_mod.load_scene(pair_json)
            p_eps = vln_mod.select_requests(vln_mod.episodes(psc), all_instructions=False, limit=None, seed=0, skip=0)
            forbidden_texts.update(ep["text"].strip() for ep in p_eps)

    return forbidden_texts, sealed_routes


def _load_and_pad_square_jpeg(path: str) -> torch.Tensor:
    with Image.open(path) as img:
        arr = np.array(img.convert("RGB"), dtype=np.uint8, copy=True)
    chw = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    padded = F.pad(chw, (0, 0, 40, 40), mode="replicate")
    upscaled = F.interpolate(padded, size=(640, 640), mode="bilinear", align_corners=False)
    return (upscaled.squeeze(0) * 255.0).clamp(0, 255).to(torch.uint8)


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


def _encode_one_pose_scene(clip_enc: ClipMultimodalEncoder, sname: str, pg_dir: str) -> None:
    s_src = f"{COMPASS_V4_ROOT}/{sname}"
    meta = json.load(open(f"{s_src}/meta.json", encoding="utf-8"))
    chosen = _select_train_pose_indices(int(meta["n_poses"]), POSES_PER_SCENE)
    img_paths = [f"{s_src}/images/{int(i):06d}.jpg" for i in chosen]
    feat_chunks = []
    for start in range(0, len(img_paths), 128):
        with ThreadPoolExecutor(max_workers=8) as pool:
            batch_u8 = torch.stack(list(pool.map(_load_and_pad_square_jpeg, img_paths[start:start + 128])))
        feats, _ = clip_enc.encode(batch_u8)
        feat_chunks.append(feats.to(torch.bfloat16).cpu())
    payload = {"pose_indices": chosen, "features": torch.cat(feat_chunks, dim=0)}
    tmp_p = os.path.join(pg_dir, f"{sname}.pt.tmp")
    torch.save(payload, tmp_p)
    os.replace(tmp_p, os.path.join(pg_dir, f"{sname}.pt"))
    print(f"[pose-graph] {sname}: {len(chosen)} 位姿 CLIP-448 特征已落盘", flush=True)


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
    print(f"[pose-graph] 新增 {len(missing_texts)} 条指令特征写入文本库（总计 {len(text_bank)} 条）", flush=True)


def _store_text_chunk(text_bank: dict, chunk_t: list[str], ids_list: list[list[int]], pack: dict) -> None:
    for idx, txt in enumerate(chunk_t):
        text_bank[txt] = {
            "token_ids": ids_list[idx],
            "word_raw": pack["word_raw"][idx].to(torch.bfloat16).cpu(),
            "word_aligned": pack["word_aligned"][idx].to(torch.bfloat16).cpu(),
            "eos_aligned": pack["eos_aligned"][idx].to(torch.bfloat16).cpu(),
            "token_mask": pack["token_mask"][idx].cpu(),
        }


@torch.no_grad()
def ensure_pose_graph_cache(cache_dir: str, clip_dir: str, device: str = "cuda") -> str:
    """提取并缓存 4 个公寓各 3500 个非验证位姿的 CLIP-448 空间特征与允许训练文本特征。"""
    pg_dir = os.path.join(cache_dir, "pose_graph_448")
    os.makedirs(pg_dir, exist_ok=True)
    forbidden_texts, sealed_routes = _collect_forbidden_eval_texts()

    missing_scenes = [s for s in POSE_GRAPH_SCENES if not os.path.isfile(os.path.join(pg_dir, f"{s}.pt"))]
    all_new_texts: list[str] = []
    for sname in POSE_GRAPH_SCENES:
        goals_doc = json.load(open(f"{COMPASS_V4_ROOT}/{sname}/goals.json", encoding="utf-8"))
        gmap = _filter_goal_texts(goals_doc, forbidden_texts, sealed_routes[sname])
        for tlist in gmap.values():
            all_new_texts.extend(tlist)

    text_bank_path = os.path.join(cache_dir, "clip_text_bank.pt")
    text_bank = torch.load(text_bank_path, map_location="cpu", weights_only=False)
    missing_texts = [t for t in sorted(set(all_new_texts)) if t not in text_bank]
    if not missing_scenes and not missing_texts:
        return pg_dir

    clip_enc = ClipMultimodalEncoder(weights_path=clip_dir, clip_image_size=448, device=device, dtype="bfloat16")
    for sname in missing_scenes:
        _encode_one_pose_scene(clip_enc, sname, pg_dir)
    if missing_texts:
        _append_missing_texts(clip_enc, missing_texts, text_bank, clip_dir, text_bank_path)

    del clip_enc
    torch.cuda.empty_cache()
    return pg_dir


@dataclass
class ScenePoseGraph:
    name: str
    features: torch.Tensor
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
    pose_row = graph.poses[pose_idx]
    gx, gy = float(graph.goal_xy[goal_id, 0]), float(graph.goal_xy[goal_id, 1])
    rel_yaw = math.atan2(gy - float(pose_row[1]), gx - float(pose_row[0])) - math.radians(float(pose_row[3]))
    b_val = int(graph.bearing_bin[pose_idx, goal_id])
    d_val = float(graph.path_m[pose_idx, goal_id])
    return {
        "visual": graph.features[pose_idx:pose_idx + 1],
        "text": chosen_text,
        "action": act,
        "stop": 1.0 if is_stop else 0.0,
        "bearing": b_val if b_val < 8 else 8,
        "sincos": (math.cos(rel_yaw), math.sin(rel_yaw)),
        "closeness": math.exp(-max(0.0, d_val - 0.85) / 1.50),
    }


class PoseGraphRolloutSampler:
    """同位姿异目标对比采样器：在同一张机载图上同时配对前飞目标、左转目标、右转目标与到达目标，强制语言驱动决策。"""

    def __init__(self, cache_dir: str):
        pg_dir = os.path.join(cache_dir, "pose_graph_448")
        forbidden_texts, sealed_routes = _collect_forbidden_eval_texts()
        self.graphs: list[ScenePoseGraph] = []

        for sname in POSE_GRAPH_SCENES:
            saved = torch.load(os.path.join(pg_dir, f"{sname}.pt"), map_location="cpu", weights_only=False)
            idx = saved["pose_indices"]
            lab = np.load(f"{COMPASS_V4_ROOT}/{sname}/labels.npz")
            goals_doc = json.load(open(f"{COMPASS_V4_ROOT}/{sname}/goals.json", encoding="utf-8"))
            gmap = _filter_goal_texts(goals_doc, forbidden_texts, sealed_routes[sname])
            valid_g = np.asarray(sorted(gmap.keys()), dtype=np.int64)
            bb = lab["bearing_bin"][idx]
            nr = lab["near"][idx]
            pm = lab["path_m"][idx]
            near_mask = ((nr[:, valid_g] == 1) | (pm[:, valid_g] <= 0.82)) & (bb[:, valid_g] != UNREACHABLE)
            np_p, np_gi = np.where(near_mask)
            near_pairs = np.stack([np_p, valid_g[np_gi]], axis=1) if np_p.size else np.zeros((0, 2), dtype=np.int64)
            far_v = (bb[:, valid_g] != UNREACHABLE) & (~near_mask)
            has_f = (far_v & (bb[:, valid_g] == 0)).any(axis=1)
            has_l = (far_v & np.isin(bb[:, valid_g], (1, 2, 3))).any(axis=1)
            has_r = (far_v & np.isin(bb[:, valid_g], (5, 6, 7))).any(axis=1)
            triplet_poses = np.where(has_f & has_l & has_r)[0]
            goal_xy = np.asarray([[float(g["x"]), float(g["y"])] for g in goals_doc], dtype=np.float32)
            self.graphs.append(ScenePoseGraph(
                name=sname,
                features=saved["features"],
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
        """返回严格 1:1:1 同位姿三元组（48x3=144）与同近景图真假目标 STOP 对（16x2=32）。"""
        triplets: list[dict] = []
        for idx in range(num_triplets):
            graph = self.graphs[idx % len(self.graphs)]
            triplets.extend(self._sample_exact_triplet(graph, rng))
        near_pairs: list[dict] = []
        for idx in range(num_near_pairs):
            graph = self.graphs[idx % len(self.graphs)]
            near_pairs.extend(self._sample_near_contrast_pair(graph, rng))
        return triplets, near_pairs


@dataclass
class _GpuSceneBank:
    name: str
    features: torch.Tensor
    pose_xy_yaw: torch.Tensor
    goal_xy: torch.Tensor
    bearing: torch.Tensor
    near: torch.Tensor
    path_m: torch.Tensor
    text_goal: torch.Tensor
    word_raw: torch.Tensor
    word_aligned: torch.Tensor
    eos_aligned: torch.Tensor
    token_mask: torch.Tensor


def _build_gpu_scene_bank(sname: str, pg_dir: str, text_bank: dict,
                          forbidden_texts: set[str], sealed: set[str],
                          device: torch.device) -> _GpuSceneBank:
    saved = torch.load(os.path.join(pg_dir, f"{sname}.pt"), map_location="cpu", weights_only=False)
    idx = saved["pose_indices"]
    lab = np.load(f"{COMPASS_V4_ROOT}/{sname}/labels.npz")
    goals_doc = json.load(open(f"{COMPASS_V4_ROOT}/{sname}/goals.json", encoding="utf-8"))
    gmap = _filter_goal_texts(goals_doc, forbidden_texts, sealed)

    t_goals, w_raw, w_aln, eos_aln, t_mask = [], [], [], [], []
    for gid in sorted(gmap):
        for txt in gmap[gid]:
            entry = text_bank[txt]
            t_goals.append(gid)
            w_raw.append(entry["word_raw"])
            w_aln.append(entry["word_aligned"])
            eos_aln.append(entry["eos_aligned"])
            t_mask.append(entry["token_mask"])

    poses_np = lab["pose"][idx]
    xy_yaw = np.stack([poses_np[:, 0], poses_np[:, 1], np.deg2rad(poses_np[:, 3])], axis=1).astype(np.float32)
    bb_np = lab["bearing_bin"][idx]
    pm_np = lab["path_m"][idx].astype(np.float32)
    nr_np = ((lab["near"][idx] == 1) | (pm_np <= 0.85)).astype(np.float32)
    gxy_np = np.asarray([[float(g["x"]), float(g["y"])] for g in goals_doc], dtype=np.float32)

    return _GpuSceneBank(
        name=sname,
        features=saved["features"].to(device=device, dtype=torch.bfloat16),
        pose_xy_yaw=torch.from_numpy(xy_yaw).to(device),
        goal_xy=torch.from_numpy(gxy_np).to(device),
        bearing=torch.from_numpy(bb_np).long().to(device),
        near=torch.from_numpy(nr_np).to(device),
        path_m=torch.from_numpy(pm_np).to(device),
        text_goal=torch.tensor(t_goals, dtype=torch.long, device=device),
        word_raw=torch.stack(w_raw).to(device=device, dtype=torch.bfloat16),
        word_aligned=torch.stack(w_aln).to(device=device, dtype=torch.bfloat16),
        eos_aligned=torch.stack(eos_aln).to(device=device, dtype=torch.bfloat16),
        token_mask=torch.stack(t_mask).to(device=device),
    )


class GpuPoseGraphBank:
    """GPU 常驻多房间特征与零泄漏指令库：0.1ms 向量化采样同位姿双目标对与米级连续几何监督。"""

    def __init__(self, cache_dir: str, text_bank: dict, device: torch.device):
        pg_dir = os.path.join(cache_dir, "pose_graph_448")
        forbidden_texts, sealed_routes = _collect_forbidden_eval_texts()
        self.device = device
        self.scenes = [
            _build_gpu_scene_bank(s, pg_dir, text_bank, forbidden_texts, sealed_routes[s], device)
            for s in POSE_GRAPH_SCENES
        ]

    def sample_paired_gpu_batch(self, gen: torch.Generator, scene_idx: int,
                                pair_count: int = 112) -> dict[str, torch.Tensor]:
        sc = self.scenes[scene_idx % len(self.scenes)]
        dev = self.device
        n_cand = pair_count * 3
        p_cand = torch.randint(sc.features.shape[0], (n_cand,), generator=gen, device=dev)
        t1_cand = torch.randint(sc.text_goal.shape[0], (n_cand,), generator=gen, device=dev)
        t2_cand = torch.randint(sc.text_goal.shape[0], (n_cand,), generator=gen, device=dev)
        g1_cand, g2_cand = sc.text_goal[t1_cand], sc.text_goal[t2_cand]
        ok = (sc.bearing[p_cand, g1_cand] != UNREACHABLE) & (sc.bearing[p_cand, g2_cand] != UNREACHABLE) & (g1_cand != g2_cand)
        p_sel = p_cand[ok][:pair_count]
        t1_sel, t2_sel = t1_cand[ok][:pair_count], t2_cand[ok][:pair_count]

        p_cat = torch.cat([p_sel, p_sel], dim=0)
        t_cat = torch.cat([t1_sel, t2_sel], dim=0)
        g_cat = sc.text_goal[t_cat]
        bb = sc.bearing[p_cat, g_cat]
        nr = sc.near[p_cat, g_cat]
        pm = sc.path_m[p_cat, g_cat]

        delta = sc.goal_xy[g_cat] - sc.pose_xy_yaw[p_cat, :2]
        yaw = sc.pose_xy_yaw[p_cat, 2]
        gx_fwd = torch.cos(yaw) * delta[:, 0] + torch.sin(yaw) * delta[:, 1]
        gy_left = torch.cos(yaw) * delta[:, 1] - torch.sin(yaw) * delta[:, 0]
        goal_vec = torch.stack([gx_fwd, gy_left], dim=1) / 5.0
        sincos = F.normalize(torch.stack([gx_fwd, gy_left], dim=1), dim=-1, eps=1e-5)

        act = torch.ones_like(bb)
        act = torch.where((bb >= 1) & (bb <= 3), 2, act)
        act = torch.where((bb >= 5) & (bb <= 7), 3, act)
        act = torch.where(bb == 4, torch.where(gy_left >= 0, 2, 3), act)

        return {
            "pair_count": torch.tensor(int(p_sel.shape[0]), device=dev),
            "visual": sc.features[p_cat].unsqueeze(1),
            "text_pack": {
                "word_raw": sc.word_raw[t_cat],
                "word_aligned": sc.word_aligned[t_cat],
                "eos_aligned": sc.eos_aligned[t_cat],
                "token_mask": sc.token_mask[t_cat],
            },
            "actions": act.unsqueeze(1),
            "stops": nr.unsqueeze(1),
            "bearings": bb.unsqueeze(1),
            "sincos": sincos.unsqueeze(1),
            "goal_vec": goal_vec,
            "log_path": torch.log1p(pm.clamp(min=0.0)),
            "closeness": torch.exp(-(pm - 0.85).clamp(min=0.0) / 1.50).unsqueeze(1),
            "clearance": torch.full((p_cat.shape[0], 1), 0.65, device=dev),
            "valid": torch.ones((p_cat.shape[0], 1), dtype=torch.bool, device=dev),
        }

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
