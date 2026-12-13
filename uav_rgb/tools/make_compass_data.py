#!/usr/bin/env python3
"""场地图像库：在一个 3DGS 场景里随机撒位姿、渲染机载图像，给每个（位姿，目标）打测地方位标签。

  $DATA_ROOT/uav_rgb/3dgs-venv/bin/python tools/make_compass_data.py \
      --scene $DATA_ROOT/uav_rgb/3dgs-scenes/sage3d_839992/scene.json \
      --out $DATA_ROOT/uav_rgb/datasets/compass-v4/sage3d_839992

定位罗盘拿它当检索库，隐式罗盘和位姿网络拿它当训练集。撒多少位姿看场地大小，规则在配置区（POSES、POSES_PER_CELL）。
一张图配允许建库的全部目标，排除封存航线：同一张图、换一句指令，正确方向就不同，模型不读指令就学不对。
产物（--out 下）：
  images/<编号>.jpg   机载相机画面，分辨率取 scene.json 的 camera 段
  labels.npz          pose[N,5] = x, y, z, yaw_deg, pitch_deg；bearing_bin[N,G]（0..7，255 = 到不了）；
                      near[N,G]（已在到达半径内）；path_m[N,G]（剩余路程，米，到不了为 NaN）
  goals.json          G 个目标：坐标、终点物体名、指向它的全部指令（句式、SAGE split、航线名）
  poses.png           顶视图：占据、撒点位置、目标，用来看覆盖是否合理
  meta.json           参数与输入哈希；最后写，存在就表示这个场景做完了
"""
import argparse
import hashlib
import heapq
import importlib
import json
import math
import multiprocessing
import os
import sys
import time

import numpy as np
from PIL import Image

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
from proto.route_split import compass_route_roles

collision = importlib.import_module("sim.3dgs.collision")
geodesic = importlib.import_module("sim.3dgs.geodesic")
planner_mod = importlib.import_module("sim.3dgs.planner")
scene_mod = importlib.import_module("sim.3dgs.scene")
vln = importlib.import_module("sim.3dgs.vln")
reach_radius_of = importlib.import_module("sim.3dgs.eval_3dgs").reach_radius_of

# ---------------------------------------------------------------- 配置区
POSES = 24000                 # 每个场景至少撒这么多位姿。8,000 个时留出位姿的检索定位误差中位 0.52 m，24,000 个时 0.31 m
POSES_PER_CELL = 3.0          # 场地大就按每个可撒点的格子（0.1 m 见方）这么多个加。840139 有 2.6 万格，24,000 个位姿每格只有 0.92 个，
                              # 定位给方位的闭环 SR 0.333；加到每格 3.0 个（78,000 个）后 0.533（第 41–55 条航线，三个种子 45 集）
SEED = 0
ROUTE_BAND_M = 1.0            # 只在离航线参考路径这么近的地方撒点；更远的是墙外和没有任务的角落
MIN_CLEARANCE_M = 0.20        # 到最近占据体素中心的水平距离下限；现有航线的最小净空就是 0.2
Z_JITTER_M = (-0.03, 0.07)    # 相对出生高度；定高飞行实测 −0.034 … +0.070
PITCH_STD_DEG = 2.0           # 前飞时机体低头，仿真里倾角 RMS 约 2°
SPEED_MPS = 0.2               # 瞄准点前瞻用的地速；教师平均 0.23
JPEG_QUALITY = 95
WORKERS = 8                   # 打标签的进程数。cgroup 给 24 核，和别的项目共用：开 16 个时整机负载到过 30（2026-11-30），
                              # 两边都被拖慢。机器只有我们在用时可以调回 16
UNREACHABLE = 255
# ----------------------------------------------------------------

_SHARED = {}                  # 打标签的子进程靠 fork 继承：planner、poses、radius


def development_scene(scene):
    """先裁掉封存航线，后续目标、参考路径、采样高度都从同一个子集读取。"""
    roles = compass_route_roles(scene)
    routes = [route for route in scene["routes"] if roles[route["name"]] != "sealed"]
    if not routes:
        raise ValueError(f"{scene['name']}: 没有可用于建库的航线")
    return dict(scene, routes=routes, multi_stage_routes=[], spawn=routes[0]["spawn"], waypoint=routes[0]["waypoint"])


def load_goals(scene):
    """航线终点去重后就是目标；指向同一个终点的指令都挂在它下面。多阶段任务有几个终点，不算单目标。"""
    scene = development_scene(scene)
    routes = scene["routes"]
    goals = {}
    for ep in vln.episodes(scene):
        route = routes[ep["route_index"]]
        waypoint = route["waypoint"]
        key = (round(float(waypoint["x"]), 2), round(float(waypoint["y"]), 2))
        goal = goals.setdefault(key, {"x": float(waypoint["x"]), "y": float(waypoint["y"]),
                                      "objects": [], "instructions": []})
        if ep["goal_object"] not in goal["objects"]:
            goal["objects"].append(ep["goal_object"])
        goal["instructions"].append({"text": ep["text"], "type": ep["type"], "split": ep["split"],
                                     "route": ep["route_name"]})
    return [goals[key] for key in sorted(goals)]


def route_band(planner, scene):
    """沿非占据格走不超过 ROUTE_BAND_M 就能到某条航线的参考路径、起点或终点的格子。

    按路程量而不是按直线距离量：墙外的空地离室内航线直线很近，但要绕到门洞才进得来，不该撒点
    （按直线距离撒，839992 的抽查里 12 张有 3 张是墙外的灰雾）。
    """
    # 只读已准入航线内嵌的路径。sage_ref_paths 缺路径时会回查整个原始标注包。
    points = []
    for route in development_scene(scene)["routes"]:
        path = vln._matching_reference_path(route, route.get("ref_path"))
        if not path:
            raise ValueError(f"{scene['name']}/{route['name']}: 缺少对齐的内嵌参考路径")
        points.extend(path)
        points += [(route[end]["x"], route[end]["y"]) for end in ("spawn", "waypoint")]
    hard = planner.hard
    walk_m = np.full(hard.shape, np.inf)
    for i, j in {planner.cell(x, y) for x, y in points}:
        if 0 <= i < hard.shape[0] and 0 <= j < hard.shape[1] and not hard[i, j]:
            walk_m[i, j] = 0.0
    heap = [(0.0, (int(i), int(j))) for i, j in np.argwhere(walk_m == 0.0)]
    while heap:
        here_m, (i, j) = heapq.heappop(heap)
        if here_m > walk_m[i, j]:
            continue
        for di, dj, step in planner_mod._MOVES:
            ni, nj, there_m = i + di, j + dj, here_m + step * planner.voxel
            inside = 0 <= ni < hard.shape[0] and 0 <= nj < hard.shape[1]
            if inside and not hard[ni, nj] and there_m <= ROUTE_BAND_M and there_m < walk_m[ni, nj]:
                walk_m[ni, nj] = there_m
                heapq.heappush(heap, (there_m, (ni, nj)))
    return np.isfinite(walk_m)


def pose_count(band_cells, at_least=POSES, per_cell=POSES_PER_CELL):
    """一个场景撒多少位姿：每个可撒点的格子 per_cell 个，取整到千，不少于 at_least。"""
    return max(at_least, round(per_cell * band_cells / 1000) * 1000)


def sample_poses(planner, occ, band, count, spawn_z, rng):
    """在 band 里均匀抽格子，格内抖动，朝向均匀；净空不够的重抽。返回 [count, 5]。"""
    cells = np.argwhere(band)
    poses = []
    while len(poses) < count:
        i, j = cells[rng.integers(len(cells))]
        x, y = planner.xy(int(i), int(j)) + rng.uniform(-0.5, 0.5, size=2) * planner.voxel
        z = spawn_z + rng.uniform(*Z_JITTER_M)
        if occ.clearance(x, y, z) < MIN_CLEARANCE_M:
            continue
        pitch = float(np.clip(rng.normal(0.0, PITCH_STD_DEG), -3 * PITCH_STD_DEG, 3 * PITCH_STD_DEG))
        poses.append((x, y, z, rng.uniform(-180.0, 180.0), pitch))
    return np.array(poses)


def label_goal(goal):
    """一个目标对全部位姿的标签。在子进程里跑。"""
    planner, poses, radius = _SHARED["planner"], _SHARED["poses"], _SHARED["radius"]
    goal_xy = (goal["x"], goal["y"])
    field = geodesic.goal_field(planner, goal_xy)
    bearing = np.full(len(poses), UNREACHABLE, dtype=np.uint8)
    near = np.zeros(len(poses), dtype=np.uint8)
    path_m = np.full(len(poses), np.nan, dtype=np.float32)
    for n, (x, y, _z, yaw_deg, _pitch) in enumerate(poses):
        label = geodesic.bearing_label(planner, field, (x, y), math.radians(yaw_deg), goal_xy, SPEED_MPS, radius)
        if label is not None:
            bearing[n], near[n], path_m[n] = label
    return bearing, near, path_m


def label_all(planner, poses, goals, radius):
    """[N, G] 的三张标签表。进程池必须在 CUDA 初始化之前 fork，所以先打标签再渲染。"""
    _SHARED.update(planner=planner, poses=poses, radius=radius)
    with multiprocessing.get_context("fork").Pool(WORKERS) as pool:
        columns = pool.map(label_goal, goals, chunksize=1)
    return tuple(np.stack(table, axis=1) for table in zip(*columns))


def render_images(scene, poses, image_dir):
    renderer = importlib.import_module("sim.3dgs.renderer").make_renderer(scene)
    os.makedirs(image_dir, exist_ok=True)
    for n, (x, y, z, yaw_deg, pitch_deg) in enumerate(poses):
        rgb, _depth, _ms = renderer.render_pose(x, y, z, yaw_deg, pitch_deg)
        Image.fromarray(rgb).save(os.path.join(image_dir, f"{n:06d}.jpg"), quality=JPEG_QUALITY)
    return renderer.stats()


def draw_overview(planner, poses, goals, path):
    """顶视图：占据灰色，位姿蓝点，目标红点。每格 6 像素，x 向右、y 向上。"""
    scale = 6
    canvas = np.full((*planner.hard.shape, 3), 255, dtype=np.uint8)
    canvas[planner.hard] = (150, 150, 150)
    canvas = canvas.repeat(scale, axis=0).repeat(scale, axis=1)

    def dot(x, y, color, half):
        i, j = (np.array([x, y]) - planner.origin) / planner.voxel * scale
        canvas[max(0, int(i) - half):int(i) + half + 1, max(0, int(j) - half):int(j) + half + 1] = color

    for x, y, *_ in poses:
        dot(x, y, (60, 110, 220), 0)
    for goal in goals:
        dot(goal["x"], goal["y"], (220, 40, 40), 3)
    Image.fromarray(canvas.transpose(1, 0, 2)[::-1]).save(path)


def sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scene", required=True, help="SAGE-3D 导入的 scene.json")
    p.add_argument("--out", required=True, help="输出目录，必须不存在或为空")
    p.add_argument("--poses", type=int, default=POSES, help="至少撒多少位姿")
    p.add_argument("--per-cell", type=float, default=POSES_PER_CELL, help="每个可撒点的格子撒几个；场地大时位姿数按它加")
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args()
    if os.path.isdir(args.out) and os.listdir(args.out):
        p.error(f"--out {args.out} 不是空目录")
    started = time.time()
    scene = development_scene(scene_mod.load_scene(args.scene))
    os.makedirs(args.out, exist_ok=True)
    occ = collision.from_scene(scene)            # 与 run_vln 相同的碰撞口径和规划栅格，标签才和闭环真值同定义
    planner = planner_mod.OccPlanner(occ)
    radius = reach_radius_of(scene)
    goals = load_goals(scene)
    if not goals:
        p.error(f"{args.scene}: 没有带指令的单目标航线")

    rng = np.random.default_rng(args.seed)
    band = route_band(planner, scene)
    count = pose_count(int(band.sum()), args.poses, args.per_cell)
    # 多抽一成：一个目标都到不了的位姿（封闭的小块空地）要丢掉。
    candidates = sample_poses(planner, occ, band, int(count * 1.1) + 1, float(scene["spawn"]["z"]), rng)
    bearing, near, path_m = label_all(planner, candidates, goals, radius)
    keep = np.flatnonzero((bearing != UNREACHABLE).any(axis=1))[:count]
    if len(keep) < count:
        p.error(f"只有 {len(keep)} 个位姿能到达至少一个目标，不足 {count}")
    poses, bearing, near, path_m = candidates[keep], bearing[keep], near[keep], path_m[keep]
    labeled_s = time.time() - started

    np.savez_compressed(os.path.join(args.out, "labels.npz"), pose=poses.astype(np.float32),
                        bearing_bin=bearing, near=near, path_m=path_m)
    with open(os.path.join(args.out, "goals.json"), "w", encoding="utf-8") as f:
        json.dump(goals, f, ensure_ascii=False, indent=1)
    draw_overview(planner, poses, goals, os.path.join(args.out, "poses.png"))
    render_stats = render_images(scene, poses, os.path.join(args.out, "images"))

    reachable = bearing != UNREACHABLE
    meta = {
        "schema": "uavrgb.compass_data.v1", "map_prior": "development_routes.v1",
        "scene": scene["name"], "scene_json": os.path.abspath(args.scene), "scene_json_sha256": sha256_file(args.scene),
        "n_poses": int(len(poses)), "n_goals": len(goals),
        "n_instructions": sum(len(goal["instructions"]) for goal in goals),
        "reachable_pairs": int(reachable.sum()), "near_pairs": int(near.sum()),
        "bearing_histogram": np.bincount(bearing[reachable], minlength=8).tolist(),
        "band_cells": int(band.sum()), "reach_radius_m": radius, "seed": args.seed,
        "config": {"min_poses": args.poses, "poses_per_cell": args.per_cell,
                   "route_band_m": ROUTE_BAND_M, "min_clearance_m": MIN_CLEARANCE_M, "z_jitter_m": Z_JITTER_M,
                   "pitch_std_deg": PITCH_STD_DEG, "speed_mps": SPEED_MPS, "jpeg_quality": JPEG_QUALITY},
        "bearing_contract": vln.SUBGOAL_BEARING_CONTRACT, "unreachable_bin": UNREACHABLE,
        "render": {key: render_stats[key] for key in ("width", "height", "fov_deg", "mean_ms")},
        "label_s": round(labeled_s, 1), "total_s": round(time.time() - started, 1),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    with open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
