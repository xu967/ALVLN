#!/usr/bin/env python3
"""DirectVLN 数据扫描、路由同义指令池、稠密辅助标签与冻结主干特征缓存。

只服务于训练与离线归因诊断；闭环推理不调用本模块中的任何真值字段。
"""
from __future__ import annotations

import glob
import hashlib
import json
import math
import os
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
    stops: np.ndarray
    Goal_stops: np.ndarray
    bearing_bins: np.ndarray
    goal_sincos: np.ndarray
    closeness: np.ndarray
    clearance: np.ndarray
    dist_to_goal: np.ndarray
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


def _step_geometry(row: dict, waypoint: dict | None) -> tuple[float, float, float, float, float]:
    pose = row.get("pose_before") or {}
    px = float(pose.get("x", 0.0))
    py = float(pose.get("y", 0.0))
    yaw_rad = math.radians(float(row.get("yaw_before", 0.0)))
    clear_val = math.tanh(max(0.0, float(row.get("clearance_m") or 1.5)) / 2.0)
    if not isinstance(waypoint, dict) or "x" not in waypoint or "y" not in waypoint:
        return 5.0, 1.0, 0.0, 0.0, clear_val
    dx = float(waypoint["x"]) - px
    dy = float(waypoint["y"]) - py
    dist = math.hypot(dx, dy)
    rel_yaw = math.atan2(dy, dx) - yaw_rad
    close = math.exp(-max(0.0, dist - 0.90) / 1.50)
    return dist, math.cos(rel_yaw), math.sin(rel_yaw), close, clear_val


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


def _parse_action_rows(ep_dir: str, action_rows: list[dict], waypoint: dict | None,
                       terminal_reason: str, drop_collision_frames: bool,
                       relabel_braking: bool = False) -> dict | None:
    frames, actions, stops, goal_stops = [], [], [], []
    bearings, sincos, closeness, clearance, dists = [], [], [], [], []
    raw_clears, act_disagreed, stop_disagreed = [], [], []
    for row in action_rows:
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
        dist, cos_a, sin_a, close_v, clear_v = _step_geometry(row, waypoint)
        raw_bin = int(row.get("bearing_bin", UNKNOWN_BEARING))
        bb = raw_bin if 0 <= raw_bin < 8 else UNKNOWN_BEARING
        clean_act = _relabel_dagger_braking_action(int(action), raw_stop, bb, relabel_braking)
        near_arrival = (terminal_reason == "agent_stop" and dist <= 0.96 and bb == 0)
        act_dis, stp_dis = _row_disagreement_flags(row, clean_act, raw_stop)

        frames.append(frame_path)
        actions.append(clean_act)
        stops.append(1.0 if raw_stop else 0.0)
        goal_stops.append(1.0 if (raw_stop or near_arrival) else 0.0)
        bearings.append(bb)
        sincos.append((cos_a, sin_a))
        closeness.append(close_v)
        clearance.append(clear_v)
        dists.append(dist)
        raw_clears.append(raw_clear_m)
        act_disagreed.append(act_dis)
        stop_disagreed.append(stp_dis)

    if not frames:
        return None
    return {
        "frames": frames,
        "actions": np.asarray(actions, dtype=np.int64),
        "stops": np.asarray(stops, dtype=np.float32),
        "goal_stops": np.asarray(goal_stops, dtype=np.float32),
        "bearings": np.asarray(bearings, dtype=np.int64),
        "sincos": np.asarray(sincos, dtype=np.float32),
        "closeness": np.asarray(closeness, dtype=np.float32),
        "clearance": np.asarray(clearance, dtype=np.float32),
        "dists": np.asarray(dists, dtype=np.float32),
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


def scan_episodes(root: str, expected_split: str, *, tag: str = "main",
                  drop_collision_frames: bool = False,
                  relabel_braking: bool = False) -> list[Episode]:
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
        manifest = json.load(open(man_path, encoding="utf-8"))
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
            ep_dir, rows, manifest.get("waypoint"), terminal_reason, drop_collision_frames, relabel_braking)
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
            stops=parsed["stops"],
            Goal_stops=parsed["goal_stops"],
            bearing_bins=parsed["bearings"],
            goal_sincos=parsed["sincos"],
            closeness=parsed["closeness"],
            clearance=parsed["clearance"],
            dist_to_goal=parsed["dists"],
            raw_clearance_m=parsed["raw_clearance_m"],
            disagreed=parsed["disagreed"],
            stop_disagreed=parsed["stop_disagreed"],
            cache_id=_episode_cache_id(tag, rel_key),
        ))
    return episodes


def _read_rgb_numpy(path: str) -> np.ndarray:
    with Image.open(path) as img:
        return np.array(img.convert("RGB"), dtype=np.uint8, copy=True)


def _decode_png_batch(paths: list[str]) -> torch.Tensor:
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=8) as pool:
        arrays = list(pool.map(_read_rgb_numpy, paths))
    stacked = np.stack(arrays, axis=0)
    return torch.from_numpy(stacked).permute(0, 3, 1, 2).contiguous()


@torch.no_grad()
def _extract_visual_set(encoder, episodes: list[Episode], out_subdir: str, batch_frames: int = 64) -> None:
    os.makedirs(out_subdir, exist_ok=True)
    pending = [ep for ep in episodes if not os.path.isfile(os.path.join(out_subdir, f"{ep.cache_id}.pt"))]
    if not pending:
        return
    for index, ep in enumerate(pending):
        chunks = []
        for start in range(0, len(ep.frame_files), batch_frames):
            batch_imgs = _decode_png_batch(ep.frame_files[start:start + batch_frames])
            feats, _grid = encoder.encode(batch_imgs)
            chunks.append(feats.to(torch.bfloat16).cpu())
        full_tensor = torch.cat(chunks, dim=0)
        tmp_path = os.path.join(out_subdir, f"{ep.cache_id}.pt.tmp")
        final_path = os.path.join(out_subdir, f"{ep.cache_id}.pt")
        torch.save(full_tensor, tmp_path)
        os.replace(tmp_path, final_path)
        if (index + 1) % 25 == 0 or index + 1 == len(pending):
            print(f"[cache] {os.path.basename(out_subdir)} {index + 1}/{len(pending)} 集已落盘", flush=True)


@torch.no_grad()
def _extract_clip_text_bank(clip_enc: ClipMultimodalEncoder, texts: list[str],
                            out_path: str, max_len: int = 64) -> None:
    existing = torch.load(out_path, map_location="cpu", weights_only=False) if os.path.isfile(out_path) else {}
    missing = [t for t in sorted(set(texts)) if t not in existing]
    if not missing:
        return
    for start in range(0, len(missing), 128):
        batch_texts = missing[start:start + 128]
        ids_list = [tokenize_clip_instruction(t, max_len, clip_enc.weights_path) for t in batch_texts]
        ids_tensor = torch.tensor(ids_list, dtype=torch.long, device=clip_enc.device)
        pack = clip_enc.encode_text_ids(ids_tensor)
        for pos, text in enumerate(batch_texts):
            existing[text] = {
                "token_ids": ids_list[pos],
                "word_raw": pack["word_raw"][pos].to(torch.bfloat16).cpu(),
                "word_aligned": pack["word_aligned"][pos].to(torch.bfloat16).cpu(),
                "eos_aligned": pack["eos_aligned"][pos].to(torch.bfloat16).cpu(),
                "token_mask": pack["token_mask"][pos].cpu(),
            }
    tmp = out_path + ".tmp"
    torch.save(existing, tmp)
    os.replace(tmp, out_path)
    print(f"[cache] clip_text_bank 共 {len(existing)} 条指令特征已落盘", flush=True)


def _missing_cache_count(out_subdir: str, episodes: list[Episode]) -> int:
    return sum(1 for ep in episodes if not os.path.isfile(os.path.join(out_subdir, f"{ep.cache_id}.pt")))


def build_all_feature_caches(cache_dir: str, base_episodes: list[Episode],
                             dagger_episodes: list[Episode], *,
                             dino_weights: str = DEFAULT_WEIGHTS,
                             clip_dir: str, device: str = "cuda") -> dict:
    """一次性在大显存 GPU 上批量提取 DINO640 / CLIP224 / CLIP448 / 文本库，供多实验并行训练共享。"""
    os.makedirs(cache_dir, exist_ok=True)
    meta_path = os.path.join(cache_dir, "cache_meta.json")
    text_bank_path = os.path.join(cache_dir, "clip_text_bank.pt")
    if (os.path.isfile(meta_path) and os.path.isfile(text_bank_path)
            and _missing_cache_count(os.path.join(cache_dir, "dino640"), base_episodes) == 0
            and _missing_cache_count(os.path.join(cache_dir, "clip224"), base_episodes) == 0
            and _missing_cache_count(os.path.join(cache_dir, "clip448"), [*base_episodes, *dagger_episodes]) == 0):
        return json.load(open(meta_path, encoding="utf-8"))

    existing_meta = json.load(open(meta_path, encoding="utf-8")) if os.path.isfile(meta_path) else {}
    dino_sub = os.path.join(cache_dir, "dino640")
    if _missing_cache_count(dino_sub, base_episodes) > 0 or "dino_sha256" not in existing_meta:
        dino = DinoV3Encoder(weights_path=dino_weights, device=device, dtype="bfloat16")
        dino_params = int(dino.num_parameters)
        dino_sha = DinoV3Encoder.sha256(dino_weights)
        _extract_visual_set(dino, base_episodes, dino_sub, batch_frames=64)
        del dino
        torch.cuda.empty_cache()
    else:
        dino_params = int(existing_meta["dino_num_parameters"])
        dino_sha = str(existing_meta["dino_sha256"])

    clip224_sub = os.path.join(cache_dir, "clip224")
    if _missing_cache_count(clip224_sub, base_episodes) > 0 or "clip_sha256" not in existing_meta:
        clip224 = ClipMultimodalEncoder(weights_path=clip_dir, clip_image_size=224, device=device, dtype="bfloat16")
        clip_params = sum(p.numel() for p in clip224.model.parameters())
        clip_sha = clip_dir_sha256(clip_dir)
        _extract_visual_set(clip224, base_episodes, clip224_sub, batch_frames=128)
        del clip224
        torch.cuda.empty_cache()
    else:
        clip_params = int(existing_meta["clip_num_parameters"])
        clip_sha = str(existing_meta["clip_sha256"])

    all_texts = [""]
    for ep in [*base_episodes, *dagger_episodes]:
        all_texts.extend(ep.paraphrases)
    clip448 = ClipMultimodalEncoder(weights_path=clip_dir, clip_image_size=448, device=device, dtype="bfloat16")
    _extract_clip_text_bank(clip448, all_texts, text_bank_path)
    _extract_visual_set(
        clip448, [*base_episodes, *dagger_episodes], os.path.join(cache_dir, "clip448"), batch_frames=64)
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


def load_cached_visual_store(cache_dir: str, variant: str, episodes: list[Episode]) -> list[torch.Tensor]:
    """将指定变体（dino640 / clip224 / clip448）的预提视觉特征读入内存。"""
    sub = os.path.join(cache_dir, variant)
    return [torch.load(os.path.join(sub, f"{ep.cache_id}.pt"), map_location="cpu", weights_only=True)
            for ep in episodes]
