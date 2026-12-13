"""独立扫描与离线标注核验。python -m proto.locator landmarks --root <数据盘> --out <新目录>。

views.json 只含格点相机。catalog.json 的三维框、深度支持和 stops 是离线核对资料。
航线只在扫描完成后参与 links.json，绝不按目标 ID 的数字后缀认领扫描物体。
"""
from collections import Counter
import hashlib
import importlib
from itertools import islice
import json
from pathlib import Path

import cv2
import numpy as np

from proto import goal_llm, instance_eval
from proto.route_split import DEV_END, TRAIN_SCENES

GRID_M = 1.5       # 水平相机均匀布点，避免重复沿参考航线采样
YAW_STEP = 45      # 60 度水平视场相邻两帧重叠 15 度
STOP_M = 0.6       # 候选停靠格离物体水平轮廓的期望距离，仅检查几何
SUPPORT_M = 0.10   # 沿用已有 5×5 深度抽查余量
scene_io = importlib.import_module("sim.3dgs.scene")


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=1), encoding="utf-8")


def nav_points(points, transform):
    world = np.array([[p[k] for k in "xyz"] for p in points], dtype=float)
    if world.ndim != 2 or not np.isfinite(world).all():
        raise ValueError("非有限扫描坐标")
    return (world - transform[:3, 3]) @ transform[:3, :3]


def rooms_at_height(labels, transform, z, name):
    # 841150 的 1 号环是建筑外侧。删去 1 mm 高的顶点后强行闭合会反过来覆盖室内。
    records = [r["room_box"] for r in labels if r.get("room_box")]
    if len(records) != 1:
        raise ValueError("场地缺少唯一房间表")
    rooms = {}
    for key, points in records[0].items():
        pairs = nav_points(points, transform).reshape(-1, 2, 3)
        if not np.allclose(pairs[:, 0, :2], pairs[:, 1, :2]):
            raise ValueError(f"房间 {key} 上下顶点未对齐")
        valid = (pairs[:, :, 2].min(1) <= z) & (pairs[:, :, 2].max(1) >= z)
        if (name, key) == ("sage3d_841150", "1") or valid.sum() < 3:
            continue
        rooms[key] = pairs[:, 0, :2].astype(np.float32)
    return rooms


def room_at(xy, rooms):
    matches = [key for key, polygon in rooms.items() if cv2.pointPolygonTest(polygon, tuple(xy), False) > 0]
    return matches[0] if len(matches) == 1 else None


def floor_grid(scene, rooms, z):
    collision = importlib.import_module("sim.3dgs.collision")
    planner = importlib.import_module("sim.3dgs.planner")
    occ = collision.from_scene(scene, collision_model="v2")
    grid = planner.OccPlanner(occ, z=z)
    # 分量编号只比较同场的连通性，不保证任意起点都能飞到该处。
    _, components = cv2.connectedComponents((~grid.hard).astype(np.uint8), connectivity=4)
    step = round(GRID_M / grid.voxel)
    cameras, stops = [], []
    for i, j in np.argwhere(~grid.hard):
        x, y = grid.xy(i, j)
        room = room_at((x, y), rooms)
        if room is None:
            continue
        cell = dict(xy=[x, y], room=room, component=int(components[i, j]))
        stops.append(cell)
        if i % step == j % step == 0:
            cameras.append(cell)
    if not cameras:
        raise ValueError("场地没有可用相机格")
    return cameras, stops


def footprint(corners):
    return cv2.convexHull(np.ascontiguousarray(corners[:, :2], dtype=np.float32))


def stop_candidates(hull, center, room, cells, xy):
    if room is None:
        return []
    lo, hi = hull.min((0, 1)) - 1, hull.max((0, 1)) + 1
    nearby = np.flatnonzero(((xy >= lo) & (xy <= hi)).all(1))
    best = {}
    for i in nearby:
        distance = -cv2.pointPolygonTest(hull, tuple(xy[i]), True)
        if cells[i]["room"] != room or not 0 <= distance <= instance_eval.RADIUS_M:
            continue
        dx, dy = xy[i] - center[:2]
        sector = int(np.floor((np.arctan2(dy, dx) + np.pi / 4) / (np.pi / 2))) % 4
        error = abs(distance - STOP_M)
        if sector not in best or error < best[sector][0]:
            best[sector] = error, dict(cells[i], edge_m=distance)
    return [cell for _, cell in best.values()]


def objects(labels, transform, rooms, cells):
    xy = np.array([cell["xy"] for cell in cells])
    items, boxes = {}, []
    for row in labels:
        if not row.get("bounding_box"):
            continue
        key = str(row["ins_id"]).strip() if row.get("ins_id") is not None else ""
        box = nav_points(row["bounding_box"], transform)
        if not key or key in items or not row["label"].strip() or box.shape != (8, 3):
            raise ValueError(f"扫描实例编号或框有误 {key}")
        axes = box[[1, 3, 4]] - box[0]
        if abs(np.linalg.det(axes)) < 1e-10 or not np.allclose(box[0] + axes.sum(0), box[6]):
            raise ValueError(f"扫描框退化或角点顺序不符 {key}")
        boxes.append(box)
        center = box.mean(0)
        room = room_at(center[:2], rooms)
        hull = footprint(box)
        items[key] = dict(kind=row["label"].lower().replace("_", " "), center=center.tolist(),
                          room=room, outline=hull[:, 0].tolist(), observations=[],
                          stops=stop_candidates(hull, center, room, cells, xy))
    return items, np.array(boxes)


def depth_support(box, rect, depth, k):
    """把采样像素按相机 z 深度反投影到定向框局部坐标，按射线与框的交段检查遮挡。"""
    low, high = rect
    samples = np.linspace(low + .15 * (high - low), low + .85 * (high - low), 5)
    u, v = np.meshgrid(*samples.T)
    u, v = u.round().astype(int).ravel(), v.round().astype(int).ravel()
    rays = np.stack(((u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], np.ones_like(u)), axis=1)
    inverse = np.linalg.inv((box[[1, 3, 4]] - box[0]).T)
    origin, direction = -inverse @ box[0], rays @ inverse.T
    parallel = np.abs(direction) < 1e-12
    denominator = np.where(parallel, 1, direction)
    a, b = -origin / denominator, (1 - origin) / denominator
    near = np.where(parallel, -np.inf, np.minimum(a, b)).max(1)
    far = np.where(parallel, np.inf, np.maximum(a, b)).min(1)
    hit = ~(parallel & ((origin < 0) | (origin > 1))).any(1) & (far >= np.maximum(0, near))
    z = depth[v, u]
    valid = hit & (z > 0) & np.isfinite(z) & (z >= near - SUPPORT_M) & (z <= far + SUPPORT_M)
    if not valid[12] or valid.sum() < max(12, .75 * hit.sum()):
        return None
    return dict(agree=int(valid.sum()), rays=int(hit.sum()))


def observe(boxes, items, pose, depth, k, frame):
    # boxes 已经转到导航系，投影时不能再乘一次 nav_to_world。
    view = scene_io.viewmat_from_pose(*pose)
    cam = boxes @ view[:3, :3].T + view[:3, 3]
    uv = (cam @ k.T)[:, :, :2] / np.maximum(cam[:, :, 2:], 1e-6)
    low, high = uv.min(1), uv.max(1)
    size = high - low
    full = (cam[:, :, 2].min(1) > .2) & (low >= 4).all(1) & (high <= np.array(depth.shape[::-1]) - 5).all(1)
    usable = full & (size.min(1) >= 16) & (size.prod(1) >= 400)
    for i in np.flatnonzero(usable):
        result = depth_support(cam[i], (low[i], high[i]), depth, k)
        rect = np.r_[low[i], high[i]].round(2).tolist()
        items[i]["observations"].append(dict(frame=frame, rect=rect, support=result))


def scan(scene, labels, out):
    z = scene["ground_z"] + scene["fly_height_m"]
    transform = scene["_nav_to_world"]
    rooms = rooms_at_height(labels, transform, z, scene["name"])
    cameras, cells = floor_grid(scene, rooms, z)
    catalog, boxes = objects(labels, transform, rooms, cells)
    renderer = importlib.import_module("sim.3dgs.renderer").make_renderer(scene)
    k = scene_io.intrinsics(renderer.width, renderer.height, renderer.fov_deg)
    frames, items = [], list(catalog.values())
    for camera in cameras:
        for yaw in range(0, 360, YAW_STEP):
            pose = [*camera["xy"], z, yaw]
            rgb, depth, _ = renderer.render_pose(*pose)
            path = out / f"{len(frames):05}.jpg"
            write_rgb(path, rgb)
            observe(boxes, items, pose, depth, k, len(frames))
            frames.append(dict(camera, yaw=yaw, file=path.name, sha256=digest(path)))
    save(out / "views.json", dict(scene=scene["name"], z=z, k=k.tolist(), frames=frames))
    return catalog


def write_rgb(path, rgb):
    if not cv2.imwrite(str(path), rgb[:, :, ::-1]):
        raise OSError(f"扫描图写入失败 {path}")


def links(scene, items):
    routes = islice((r for r in scene["routes"] if r["sage"]["split"] == "train"), DEV_END)
    tasks = [instance_eval.route_task(r, i) for i, r in enumerate(routes)]
    if len({t["route"] for t in tasks}) != DEV_END or scene.get("pair_protocol"):
        raise ValueError("需要原始场景的完整开发航线")
    result = []
    for task in tasks:
        kind = goal_llm.kind(task["target"]).lower()
        same = {key: obj for key, obj in items.items() if obj["kind"] == kind}
        distances = {key: max(0., -cv2.pointPolygonTest(np.array(o["outline"], np.float32), tuple(task["xy"]), True))
                     for key, o in same.items()}
        possible = {key: d for key, d in distances.items() if d <= instance_eval.RADIUS_M}
        result.append(dict(task, category_count=len(same), possible=possible))
    return result


def evaluate(args):
    root, out = args.root, args.out
    sources = root / "pubdata/sage3d/interiorgs_labels"
    manifest = json.loads((sources / "sources.json").read_text())
    out.mkdir(parents=True, exist_ok=False)
    for name in TRAIN_SCENES:
        scene = scene_io.load_scene(root / "3dgs-scenes" / name / "scene.json")
        matches = [r for r in manifest if r["scene"].endswith("_" + name.split("_")[-1])]
        if scene["name"] != name or len(matches) != 1:
            raise ValueError(f"{name} 场地来源不唯一")
        source = matches[0]
        path = sources / source["scene"] / "labels.json"
        if digest(path) != source["sha256"]:
            raise ValueError(f"{name} 原始标注摘要不符")
        folder = out / name
        folder.mkdir()
        geometry = {k: v for k, v in scene.items() if k not in ("routes", "multi_stage_routes", "spawn", "waypoint")}
        catalog = scan(geometry, json.loads(path.read_text()), folder)
        record = dict(source=source, objects=catalog, nav_to_world=scene["nav_to_world"],
                      ply_sha256=digest(scene["ply_path"]), views_sha256=digest(folder / "views.json"),
                      mesh_sha256=digest(Path(scene["dir"]) / scene["collision"]["geometry"]))
        save(folder / "catalog.json", record)
        rows = links(scene, catalog)
        save(folder / "links.json", rows)
        counts = Counter(min(2, len(t["possible"])) for t in rows)
        print(name, len(catalog), "个扫描框，匹配数 0/1/多", [counts[i] for i in range(3)], flush=True)
