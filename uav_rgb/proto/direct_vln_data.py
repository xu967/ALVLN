#!/usr/bin/env python3
"""DirectVLN 数据扫描、路由同义指令池、纯测地辅助标签、三扇区净空与零畸变镜像特征缓存。

只服务于训练与离线归因诊断；闭环推理不调用本模块中的任何真值字段。
"""
from __future__ import annotations

import glob
import hashlib
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import torch
from PIL import Image

from proto import direct_vln as dv
from proto.clip_encoder import (
    CLIP_VISUAL_DIM,
    ClipMultimodalEncoder,
    clip_dir_sha256,
    tokenize_clip_instruction,
)
from proto.dino_encoder import DEFAULT_WEIGHTS, DinoV3Encoder

SCENE_ROOT = "/root/rivermind-data/uav_rgb/3dgs-scenes"
IMAGE_SIZE = 640
UNKNOWN_BEARING = 8
TEXT_CLAUSE_VERSION = 2
_RESCUE_INTERVENTIONS = frozenset(("dagger_corner_rescue", "dagger_veto_premature_stop", "dagger_unstall"))


@dataclass
class Episode:
    path: str
    key: str
    scene_name: str
    split: str
    terminal_reason: str
    text: str
    paraphrases: list[str]
    frame_files: list[str]
    actions: np.ndarray
    prev_actions: np.ndarray
    stops: np.ndarray
    Goal_stops: np.ndarray
    bearing_bins: np.ndarray
    goal_sincos: np.ndarray
    closeness: np.ndarray
    clearance: np.ndarray
    dist_to_goal: np.ndarray
    pose_xy: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype=np.float32))
    yaw_rad: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    sector_dists: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float32))
    raw_clearance_m: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    disagreed: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    stop_disagreed: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    token_ids: list[int] = field(default_factory=list)
    cache_id: str = ""

    def __len__(self) -> int:
        return int(len(self.actions))


def _load_route_paraphrases(scene_cache: dict, scene_name: str, route_index, fallback: str) -> list[str]:
    scene_path = os.path.join(SCENE_ROOT, scene_name, "scene.json")
    if scene_name not in scene_cache and os.path.isfile(scene_path):
        with open(scene_path, encoding="utf-8") as handle:
            scene_cache[scene_name] = json.load(handle)
    scene_doc = scene_cache.get(scene_name) or {}
    routes = scene_doc.get("routes") or []
    if not isinstance(route_index, int) or not (0 <= route_index < len(routes)):
        return [fallback]
    sage_ins = (routes[route_index].get("sage") or {}).get("instructions") or []
    texts = [item.get("text", "").strip() for item in sage_ins if isinstance(item.get("text"), str)]
    unique = [t for t in dict.fromkeys([fallback, *texts]) if t]
    return unique or [fallback]


def _geodesic_or_euclid_sincos(bb: int, fallback_yaw: float) -> tuple[float, float]:
    if 0 <= bb < 8:
        ang = float(bb) * (math.pi / 4.0)
        return math.cos(ang), math.sin(ang)
    return math.cos(fallback_yaw), math.sin(fallback_yaw)


def _step_geometry(row: dict, waypoint: dict | None, bb: int) -> tuple[float, float, float, float, float, float, float, float]:
    pose = row.get("pose_before") or {}
    px = float(pose.get("x", 0.0))
    py = float(pose.get("y", 0.0))
    yaw_rad = math.radians(float(row.get("yaw_before", 0.0)))
    clear_val = math.tanh(max(0.0, float(row.get("clearance_m") or 1.5)) / 2.0)
    if not isinstance(waypoint, dict) or "x" not in waypoint or "y" not in waypoint:
        cos_g, sin_g = _geodesic_or_euclid_sincos(bb, 0.0)
        return 5.0, cos_g, sin_g, 0.0, clear_val, px, py, yaw_rad
    dx = float(waypoint["x"]) - px
    dy = float(waypoint["y"]) - py
    dist = math.hypot(dx, dy)
    rel_yaw = math.atan2(dy, dx) - yaw_rad
    cos_g, sin_g = _geodesic_or_euclid_sincos(bb, rel_yaw)
    close = math.exp(-max(0.0, dist - 0.90) / 1.50)
    return dist, cos_g, sin_g, close, clear_val, px, py, yaw_rad


def _relabel_dagger_braking_action(action: int, raw_stop: bool, bearing_bin: int,
                                   relabel_braking: bool) -> int:
    """DAgger 中教师为刹停插入的单步 SAFE_NEUTRAL 若直接模仿会导致无人机在墙前悬停不转弯；按真值子目标方位还原转向。"""
    if not relabel_braking or action != 0 or raw_stop:
        return action
    if bearing_bin in (1, 2, 3):
        return 2
    if bearing_bin in (5, 6, 7):
        return 3
    return action


def _row_disagreement_flags(row: dict, clean_act: int, raw_stop: bool) -> tuple[float, float]:
    prop = row.get("action_proposed")
    act_diff = prop is not None and int(prop) != clean_act
    rescued = row.get("action_intervention") in _RESCUE_INTERVENTIONS
    m_stop = row.get("model_stop_requested")
    stop_diff = m_stop is not None and bool(m_stop) != raw_stop
    return (1.0 if (act_diff or rescued) else 0.0), (1.0 if stop_diff else 0.0)


def _is_spin_window(window_rows: list[dict]) -> bool:
    p0 = window_rows[0].get("pose_before") or {}
    p1 = window_rows[-1].get("pose_before") or {}
    disp = math.hypot(float(p1.get("x", 0.0)) - float(p0.get("x", 0.0)),
                      float(p1.get("y", 0.0)) - float(p0.get("y", 0.0)))
    if disp >= 0.30:
        return False
    has_stop = any(bool(r.get("stop_expert") or r.get("stop_requested")) for r in window_rows)
    if has_stop:
        return False
    turns = sum(int(r.get("action_executed", 0)) in (2, 3) for r in window_rows)
    return turns >= 11


def _trim_spin_stall_tail(action_rows: list[dict], drop_spin_stalls: bool) -> list[dict]:
    """截断在线 DAgger 中陷入原地摆头死循环的尾部冗余帧（保留进入死锁前 4 步专家脱困标签，确保前缀与缓存特征严格对齐）。"""
    if not drop_spin_stalls or len(action_rows) <= 16:
        return action_rows
    win = 14
    for start in range(0, len(action_rows) - win + 1):
        if _is_spin_window(action_rows[start:start + win]):
            return action_rows[:max(8, start + 4)]
    return action_rows


def _parse_action_rows(ep_dir: str, action_rows: list[dict], waypoint: dict | None,
                       terminal_reason: str, drop_collision_frames: bool,
                       relabel_braking: bool = False,
                       drop_spin_stalls: bool = False) -> dict | None:
    trimmed_rows = _trim_spin_stall_tail(action_rows, drop_spin_stalls)
    frames, actions, prev_actions, stops, goal_stops = [], [], [], [], []
    bearings, sincos, closeness, clearance, dists = [], [], [], [], []
    pose_xys, yaws, raw_clears, act_disagreed, stop_disagreed = [], [], [], [], []
    last_exec = 0

    for row in trimmed_rows:
        if drop_collision_frames and bool(row.get("collision")):
            continue
        action = row.get("action_expert")
        if action is None or int(action) not in range(len(dv.ACTION_NAMES)):
            raise SystemExit(f"action_expert 非法：{ep_dir} step={row.get('step')} value={action}")
        frame_name = row.get("frame")
        frame_path = os.path.join(ep_dir, frame_name) if frame_name else ""
        if not os.path.isfile(frame_path):
            raise SystemExit(f"缺帧文件：{ep_dir} frame={frame_name}")
        raw_stop = bool(row["stop_expert"]) if row.get("stop_expert") is not None else bool(row.get("stop_requested"))
        raw_clear_m = max(0.0, float(row.get("clearance_m") or 1.5))
        raw_bin = int(row.get("bearing_bin", UNKNOWN_BEARING))
        bb = raw_bin if 0 <= raw_bin < 8 else UNKNOWN_BEARING
        dist, cos_a, sin_a, close_v, clear_v, px, py, yaw_r = _step_geometry(row, waypoint, bb)
        clean_act = _relabel_dagger_braking_action(int(action), raw_stop, bb, relabel_braking)
        near_arrival = (terminal_reason == "agent_stop" and dist <= 0.96 and bb == 0)
        act_dis, stp_dis = _row_disagreement_flags(row, clean_act, raw_stop)

        frames.append(frame_path)
        actions.append(clean_act)
        prev_actions.append(last_exec)
        exec_code = int(row.get("action_executed", clean_act))
        last_exec = exec_code if 0 <= exec_code < 4 else 0
        stops.append(1.0 if raw_stop else 0.0)
        goal_stops.append(1.0 if (raw_stop or near_arrival) else 0.0)
        bearings.append(bb)
        sincos.append((cos_a, sin_a))
        closeness.append(close_v)
        clearance.append(clear_v)
        dists.append(dist)
        pose_xys.append((px, py))
        yaws.append(yaw_r)
        raw_clears.append(raw_clear_m)
        act_disagreed.append(act_dis)
        stop_disagreed.append(stp_dis)

    if not frames:
        return None
    return {
        "frames": frames,
        "actions": np.asarray(actions, dtype=np.int64),
        "prev_actions": np.asarray(prev_actions, dtype=np.int64),
        "stops": np.asarray(stops, dtype=np.float32),
        "goal_stops": np.asarray(goal_stops, dtype=np.float32),
        "bearings": np.asarray(bearings, dtype=np.int64),
        "sincos": np.asarray(sincos, dtype=np.float32),
        "closeness": np.asarray(closeness, dtype=np.float32),
        "clearance": np.asarray(clearance, dtype=np.float32),
        "dists": np.asarray(dists, dtype=np.float32),
        "pose_xy": np.asarray(pose_xys, dtype=np.float32),
        "yaw_rad": np.asarray(yaws, dtype=np.float32),
        "raw_clearance_m": np.asarray(raw_clears, dtype=np.float32),
        "disagreed": np.asarray(act_disagreed, dtype=np.float32),
        "stop_disagreed": np.asarray(stop_disagreed, dtype=np.float32),
    }


def _read_action_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _episode_cache_id(tag: str, key: str) -> str:
    safe = key.replace("/", "__").replace(" ", "_")
    short_hash = hashlib.sha1(f"{tag}:{key}".encode("utf-8")).hexdigest()[:8]
    return f"{tag}__{safe}__{short_hash}"


def _attach_episode_sector_distances(episodes: list[Episode]) -> None:
    """按场景批量投射轨迹每步左/中/右三扇区真实障碍距离，供无语言深度安全支路训练监督。"""
    if not episodes:
        return
    from proto.pose_graph_data import compute_scene_sector_distances

    by_scene: dict[str, list[Episode]] = {}
    for ep in episodes:
        by_scene.setdefault(ep.scene_name, []).append(ep)

    for sname, ep_group in by_scene.items():
        scene_json = os.path.join(SCENE_ROOT, sname, "scene.json")
        if not os.path.isfile(scene_json):
            _fill_fallback_sectors(ep_group)
            continue
        xy_cat = np.concatenate([ep.pose_xy for ep in ep_group], axis=0)
        yaw_cat = np.concatenate([ep.yaw_rad for ep in ep_group], axis=0)
        sec_all = compute_scene_sector_distances(sname, xy_cat, yaw_cat)
        _scatter_scene_sectors(ep_group, sec_all)


def _fill_fallback_sectors(ep_group: list[Episode]) -> None:
    for ep in ep_group:
        c = ep.raw_clearance_m[:, None] if ep.raw_clearance_m.size else np.full((len(ep), 1), 1.5, dtype=np.float32)
        ep.sector_dists = np.repeat(c.astype(np.float32), 3, axis=1)


def _scatter_scene_sectors(ep_group: list[Episode], sec_all: np.ndarray) -> None:
    cursor = 0
    for ep in ep_group:
        nxt = cursor + len(ep)
        ep.sector_dists = sec_all[cursor:nxt]
        cursor = nxt


def scan_episodes(root: str, expected_split: str, *, tag: str = "main",
                  drop_collision_frames: bool = False,
                  relabel_braking: bool = False,
                  drop_spin_stalls: bool = False,
                  with_sector_dists: bool = True) -> list[Episode]:
    """扫描 <root>/<scene>/<episode>：核对 manifest / camera / actions.jsonl 并提取训练辅助目标。"""
    root = os.path.abspath(root)
    if not os.path.isdir(root):
        raise SystemExit(f"数据根目录不存在：{root}")
    manifests = sorted(glob.glob(os.path.join(root, "*", "*", "episode_manifest.json")))
    if not manifests:
        manifests = sorted(glob.glob(os.path.join(root, "*", "*", "*", "episode_manifest.json")))
    if not manifests:
        raise SystemExit(f"{root} 下没有 episode_manifest.json")

    scene_cache: dict = {}
    episodes: list[Episode] = []
    for man_path in manifests:
        ep_dir = os.path.dirname(man_path)
        with open(man_path, encoding="utf-8") as handle:
            manifest = json.load(handle)
        # 评测沿用场景的 train/val 划分，教师评测甚至带有完整动作标签。
        policy = manifest.get("split_policy")
        if isinstance(policy, str) and policy.startswith("diag-"):
            raise SystemExit(f"诊断回合不能作训练或验证示范：{ep_dir} split_policy={policy}")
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

        rows = _read_action_jsonl(os.path.join(ep_dir, "actions.jsonl"))
        num_steps = manifest.get("num_steps")
        if num_steps is not None and int(num_steps) != len(rows):
            raise SystemExit(f"num_steps={num_steps} != actions 行数 {len(rows)}：{ep_dir}")
        terminal_reason = str(manifest.get("terminal_reason") or "unknown")
        parsed = _parse_action_rows(
            ep_dir, rows, manifest.get("waypoint"), terminal_reason,
            drop_collision_frames, relabel_braking, drop_spin_stalls)
        if parsed is None:
            continue

        scene_name = str((manifest.get("scene") or {}).get("name") or os.path.basename(os.path.dirname(ep_dir)))
        paraphrases = _load_route_paraphrases(scene_cache, scene_name, vln.get("route_index"), text.strip())
        rel_key = os.path.relpath(ep_dir, root)
        episodes.append(Episode(
            path=ep_dir,
            key=f"{tag}/{rel_key}" if tag != "main" else rel_key,
            scene_name=scene_name,
            split=split,
            terminal_reason=terminal_reason,
            text=text.strip(),
            paraphrases=paraphrases,
            frame_files=parsed["frames"],
            actions=parsed["actions"],
            prev_actions=parsed["prev_actions"],
            stops=parsed["stops"],
            Goal_stops=parsed["goal_stops"],
            bearing_bins=parsed["bearings"],
            goal_sincos=parsed["sincos"],
            closeness=parsed["closeness"],
            clearance=parsed["clearance"],
            dist_to_goal=parsed["dists"],
            pose_xy=parsed["pose_xy"],
            yaw_rad=parsed["yaw_rad"],
            raw_clearance_m=parsed["raw_clearance_m"],
            disagreed=parsed["disagreed"],
            stop_disagreed=parsed["stop_disagreed"],
            cache_id=_episode_cache_id(tag, rel_key),
        ))
    if with_sector_dists:
        _attach_episode_sector_distances(episodes)
    else:
        _fill_fallback_sectors(episodes)
    return episodes


def _read_rgb_numpy(path: str) -> np.ndarray:
    with Image.open(path) as img:
        return np.array(img.convert("RGB"), dtype=np.uint8, copy=True)


def _decode_png_batch(paths: list[str], *, flip_horizontal: bool = False) -> torch.Tensor:
    with ThreadPoolExecutor(max_workers=8) as pool:
        arrays = list(pool.map(_read_rgb_numpy, paths))
    stacked = np.stack(arrays, axis=0)
    tensor = torch.from_numpy(stacked).permute(0, 3, 1, 2).contiguous()
    return tensor.flip(dims=[-1]) if flip_horizontal else tensor


def _encode_episode_frames(encoder, frame_files: list[str], batch_frames: int,
                           flip_horizontal: bool) -> torch.Tensor:
    chunks = []
    for start in range(0, len(frame_files), batch_frames):
        batch_imgs = _decode_png_batch(frame_files[start:start + batch_frames], flip_horizontal=flip_horizontal)
        feats, _grid = encoder.encode(batch_imgs)
        chunks.append(feats.to(torch.bfloat16).cpu())
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def _extract_visual_set(encoder, episodes: list[Episode], out_subdir: str,
                        batch_frames: int = 64, *, flip_horizontal: bool = False) -> None:
    os.makedirs(out_subdir, exist_ok=True)
    pending = [ep for ep in episodes if not os.path.isfile(os.path.join(out_subdir, f"{ep.cache_id}.pt"))]
    if not pending:
        return
    for index, ep in enumerate(pending):
        full_tensor = _encode_episode_frames(encoder, ep.frame_files, batch_frames, flip_horizontal)
        tmp_path = os.path.join(out_subdir, f"{ep.cache_id}.pt.tmp")
        final_path = os.path.join(out_subdir, f"{ep.cache_id}.pt")
        torch.save(full_tensor, tmp_path)
        os.replace(tmp_path, final_path)
        if (index + 1) % 25 == 0 or index + 1 == len(pending):
            print(f"[cache] {os.path.basename(out_subdir)} {index + 1}/{len(pending)} 集已落盘", flush=True)


def _store_text_entry(existing: dict, pos: int, text: str, ids_list: list[list[int]], pack: dict) -> None:
    existing[text] = {
        "clause_ver": TEXT_CLAUSE_VERSION,
        "token_ids": ids_list[pos],
        "word_raw": pack["word_raw"][pos].to(torch.bfloat16).cpu(),
        "word_aligned": pack["word_aligned"][pos].to(torch.bfloat16).cpu(),
        "eos_aligned": pack["eos_aligned"][pos].to(torch.bfloat16).cpu(),
        "token_mask": pack["token_mask"][pos].cpu(),
        "goal_eos_aligned": pack["goal_eos_aligned"][pos].to(torch.bfloat16).cpu(),
        "start_eos_aligned": pack["start_eos_aligned"][pos].to(torch.bfloat16).cpu(),
        "goal_token_mask": pack["goal_token_mask"][pos].cpu(),
    }


def _text_needs_update(existing: dict, text: str) -> bool:
    entry = existing.get(text)
    return (
        entry is None
        or entry.get("clause_ver") != TEXT_CLAUSE_VERSION
        or "goal_eos_aligned" not in entry
        or "goal_token_mask" not in entry
    )


@torch.no_grad()
def _extract_clip_text_bank(clip_enc: ClipMultimodalEncoder, texts: list[str],
                            out_path: str, max_len: int = 64) -> None:
    existing = torch.load(out_path, map_location="cpu", weights_only=False) if os.path.isfile(out_path) else {}
    candidates = sorted(set(texts) | set(existing.keys()))
    missing = [t for t in candidates if _text_needs_update(existing, t)]
    if not missing:
        return
    for start in range(0, len(missing), 128):
        batch_texts = missing[start:start + 128]
        ids_list = [tokenize_clip_instruction(t, max_len, clip_enc.weights_path) for t in batch_texts]
        ids_tensor = torch.tensor(ids_list, dtype=torch.long, device=clip_enc.device)
        pack = clip_enc.encode_text_ids(ids_tensor)
        for pos, text in enumerate(batch_texts):
            _store_text_entry(existing, pos, text, ids_list, pack)
    tmp = out_path + ".tmp"
    torch.save(existing, tmp)
    os.replace(tmp, out_path)
    print(f"[cache] clip_text_bank 共 {len(existing)} 条双子句指令特征已落盘", flush=True)


def _missing_cache_count(out_subdir: str, episodes: list[Episode]) -> int:
    return sum(1 for ep in episodes if not os.path.isfile(os.path.join(out_subdir, f"{ep.cache_id}.pt")))


def _text_bank_complete(text_bank_path: str, texts: list[str]) -> bool:
    if not os.path.isfile(text_bank_path):
        return False
    existing = torch.load(text_bank_path, map_location="cpu", weights_only=False)
    return not any(_text_needs_update(existing, t) for t in set(texts))


def build_all_feature_caches(cache_dir: str, base_episodes: list[Episode],
                             dagger_episodes: list[Episode], *,
                             dino_weights: str = DEFAULT_WEIGHTS,
                             clip_dir: str, device: str = "cuda",
                             need_dino: bool = False,
                             need_clip224: bool = False) -> dict:
    """一次性在大显存 GPU 上批量提取 CLIP448 / 真像素翻转 CLIP448_FLIP / 双子句文本库，供多实验并行训练共享。"""
    os.makedirs(cache_dir, exist_ok=True)
    meta_path = os.path.join(cache_dir, "cache_meta.json")
    text_bank_path = os.path.join(cache_dir, "clip_text_bank.pt")
    all_eps = [*base_episodes, *dagger_episodes]
    train_only_eps = [ep for ep in all_eps if ep.split == "train"]
    all_texts = [""]
    for ep in all_eps:
        all_texts.extend(ep.paraphrases)

    dino_ok = (not need_dino) or (_missing_cache_count(os.path.join(cache_dir, "dino640"), base_episodes) == 0)
    c224_ok = (not need_clip224) or (_missing_cache_count(os.path.join(cache_dir, "clip224"), base_episodes) == 0)
    c448_ok = _missing_cache_count(os.path.join(cache_dir, "clip448"), all_eps) == 0
    c448_flip_ok = _missing_cache_count(os.path.join(cache_dir, "clip448_flip"), train_only_eps) == 0
    if os.path.isfile(meta_path) and dino_ok and c224_ok and c448_ok and c448_flip_ok and _text_bank_complete(text_bank_path, all_texts):
        return json.load(open(meta_path, encoding="utf-8"))

    existing_meta = json.load(open(meta_path, encoding="utf-8")) if os.path.isfile(meta_path) else {}
    dino_sub = os.path.join(cache_dir, "dino640")
    if need_dino and (_missing_cache_count(dino_sub, base_episodes) > 0 or "dino_sha256" not in existing_meta):
        dino = DinoV3Encoder(weights_path=dino_weights, device=device, dtype="bfloat16")
        dino_params = int(dino.num_parameters)
        dino_sha = DinoV3Encoder.sha256(dino_weights)
        _extract_visual_set(dino, base_episodes, dino_sub, batch_frames=64)
        del dino
        torch.cuda.empty_cache()
    else:
        dino_params = int(existing_meta.get("dino_num_parameters", 0))
        dino_sha = str(existing_meta.get("dino_sha256", "cached"))

    clip224_sub = os.path.join(cache_dir, "clip224")
    if need_clip224 and (_missing_cache_count(clip224_sub, base_episodes) > 0 or "clip_sha256" not in existing_meta):
        clip224 = ClipMultimodalEncoder(weights_path=clip_dir, clip_image_size=224, device=device, dtype="bfloat16")
        clip_params = sum(p.numel() for p in clip224.model.parameters())
        clip_sha = clip_dir_sha256(clip_dir)
        _extract_visual_set(clip224, base_episodes, clip224_sub, batch_frames=128)
        del clip224
        torch.cuda.empty_cache()
    else:
        clip_params = int(existing_meta.get("clip_num_parameters", 0))
        clip_sha = str(existing_meta.get("clip_sha256") or clip_dir_sha256(clip_dir))

    clip448 = ClipMultimodalEncoder(weights_path=clip_dir, clip_image_size=448, device=device, dtype="bfloat16")
    if clip_params == 0:
        clip_params = sum(p.numel() for p in clip448.model.parameters())
    _extract_clip_text_bank(clip448, all_texts, text_bank_path)
    _extract_visual_set(clip448, all_eps, os.path.join(cache_dir, "clip448"), batch_frames=64, flip_horizontal=False)
    _extract_visual_set(
        clip448, train_only_eps, os.path.join(cache_dir, "clip448_flip"), batch_frames=64, flip_horizontal=True)
    del clip448
    torch.cuda.empty_cache()

    meta = {
        "dino_weights": dino_weights,
        "dino_sha256": dino_sha,
        "dino_num_parameters": dino_params,
        "clip_dir": clip_dir,
        "clip_sha256": clip_sha,
        "clip_num_parameters": int(clip_params),
        "clip_visual_dim": CLIP_VISUAL_DIM,
    }
    with open(meta_path, "w", encoding="utf-8") as handle:
        json.dump(meta, handle, ensure_ascii=False, indent=2)
    return meta


class CachedBackboneStub:
    """并行训练时的零显存主干桩：保留真实冻结参数计数与 grid 元信息，不重复加载大模型权重。"""

    def __init__(self, weights_path: str, num_params: int, dtype=torch.bfloat16, grid=None):
        self.weights_path = weights_path
        self.num_parameters = int(num_params)
        self.dtype = dtype
        self.grid = grid
        self.model = None


def _load_one_cached_ep(sub: str, ep: Episode) -> torch.Tensor:
    tensor = torch.load(
        os.path.join(sub, f"{ep.cache_id}.pt"),
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    return tensor[:len(ep)]


def load_cached_visual_store(cache_dir: str, variant: str, episodes: list[Episode]) -> list[torch.Tensor]:
    """将指定变体（dino640 / clip224 / clip448 / clip448_flip）的预提视觉特征读入内存，自动按截断长度对齐前缀。"""
    sub = os.path.join(cache_dir, variant)
    return [_load_one_cached_ep(sub, ep) for ep in episodes]
