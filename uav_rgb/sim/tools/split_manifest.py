#!/usr/bin/env python3
"""几何组 ID 与确定性数据集划分契约（无 Gazebo 依赖）。"""
import hashlib
import json

SPLITS = ("train", "val", "test")
SPLIT_POLICIES = ("scene_id", "geometry_gid", "campus_map_v1", "campus_assets_map_v1", "course_block0")
FROZEN_CAMPUS_VERSIONS = ("campus.v1",)
CAMPUS_VERSION = "campus.v2"
ASSET_CAMPUS_VERSION = "campus.assets.v1"
FOREST_VERSION = "uavrgb.forest_e1.v1"
CAMPUS_FAMILIES = ("building_lane", "courtyard", "crosswalk")
CAMPUS_FAMILY_SPLITS = {"building_lane": "train", "courtyard": "val", "crosswalk": "test"}
COURSE_BASE_SALT = {"uavrgb.course_base.v1": "uavrgb.geom.v5"}
ASSET_SPLIT_SALT = "asset-campus-split-v1"
SPLIT_SALT = "uavrgb.geom.v5"
GEOMETRY_PRECISION = 3
PROVENANCE_KEYS = (
    "appearance_version", "map_id", "family", "split_policy",
    "world_sha256", "template_sha256", "resource_sha256",
    "camera_profile", "dynamics_profile", "success_criterion", "goal_radius",
)


def _fmt(v):
    return ("%." + str(GEOMETRY_PRECISION) + "f") % (v + 0.0)


def canonical_geometry(pillars):
    boxes = [[_fmt(p["x"]), _fmt(p["y"]), _fmt(p["z"]), _fmt(p["size"][0]), _fmt(p["size"][1]), _fmt(p["size"][2])] for p in pillars]
    boxes.sort()
    return boxes


def geometry_gid(pillars):
    payload = json.dumps(canonical_geometry(pillars), separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def split_for_gid(gid, salt=None):
    h = hashlib.sha256(((salt or SPLIT_SALT) + ":" + gid).encode("utf-8")).hexdigest()
    bucket = int(h[:8], 16) % 100
    if bucket < 80:
        return "train"
    return "val" if bucket < 90 else "test"


def asset_map_key(seed):
    return f"{ASSET_CAMPUS_VERSION}/map_{int(seed) // 4:03d}"


def asset_split_key(map_key):
    h = hashlib.sha256((ASSET_SPLIT_SALT + ":" + map_key).encode("utf-8")).hexdigest()
    bucket = int(h[:8], 16) % 100
    if bucket < 70:
        return "train"
    return "val" if bucket < 85 else "test"


def is_diagnostic_scheme(name):
    return bool(name) and (name.startswith("map-hash:") or name.startswith("diag"))


def split_salt_for(meta):
    if meta.get("split_salt"):
        return meta["split_salt"]
    policy = meta.get("split_policy")
    if policy == "campus_assets_map_v1":
        return ASSET_SPLIT_SALT
    if policy == "campus_map_v1":
        return None
    gver = meta.get("geometry_version")
    if not gver:
        return SPLIT_SALT
    if gver in COURSE_BASE_SALT:
        return COURSE_BASE_SALT[gver]
    if gver.startswith(("uavrgb.geom.", "uavrgb.forest_e1.", "3dgs.")):
        return gver
    raise ValueError("无法复算 split_salt：未知 geometry_version %r" % (gver,))


def split_for_scene(meta):
    policy = meta.get("split_policy")
    gver = meta.get("geometry_version") or ""
    map_id = meta.get("map_id") or ""
    if map_id.startswith(ASSET_CAMPUS_VERSION + "/") and gver != ASSET_CAMPUS_VERSION:
        raise ValueError("asset campus map_id with mismatched geometry_version")
    if policy == "campus_assets_map_v1" or gver.startswith("campus.assets."):
        if gver != ASSET_CAMPUS_VERSION:
            raise ValueError("asset campus map_id with mismatched geometry_version")
        expected = asset_map_key(meta["seed"])
        if map_id != expected:
            raise ValueError("asset campus map_id 与 seed 不符")
        return asset_split_key(expected)
    if policy == "campus_map_v1" or gver.startswith("campus."):
        if gver not in (CAMPUS_VERSION,) + FROZEN_CAMPUS_VERSIONS:
            raise ValueError("未知 campus geometry_version %r" % (gver,))
        prefix = gver + "/"
        if not map_id.startswith(prefix):
            raise ValueError("campus map_id 与 geometry_version 不符")
        family = map_id[len(prefix):]
        if family not in CAMPUS_FAMILIES:
            raise ValueError("未知 campus 地图族 %r" % (family,))
        if meta.get("seed") is not None and family != CAMPUS_FAMILIES[(int(meta["seed"]) // 8) % len(CAMPUS_FAMILIES)]:
            raise ValueError("campus map_id 与 seed 不符")
        return CAMPUS_FAMILY_SPLITS[family]
    if gver in COURSE_BASE_SALT and policy != "course_block0":
        raise ValueError("课程几何版本 %r 必须配 split_policy=course_block0" % (gver,))
    if policy == "course_block0":
        course = meta.get("course") or {}
        gids, base_ver = course.get("block_gids"), course.get("base_geometry_version")
        if not gids or COURSE_BASE_SALT.get(gver) != base_ver:
            raise ValueError("course_block0 缺少合法 course 字段")
        return split_for_gid(gids[0], base_ver)
    gid = meta.get("geometry_gid") or geometry_gid(meta["pillars"])
    return split_for_gid(gid, split_salt_for(meta))
