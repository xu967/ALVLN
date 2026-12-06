#!/usr/bin/env python3
"""几何组 ID 与冻结 split 复算回归测试（纯 CPU）。"""
import json
import os
import unittest
from pathlib import Path

import split_manifest as sm

DATA_ROOT = Path(os.environ.get("DATA_ROOT", "/root/rivermind-data")) / "uav_rgb"


class SplitManifestTests(unittest.TestCase):
    def test_negative_zero_and_order_invariance(self):
        p1 = [{"x": 1.0, "y": -0.0, "z": 1.0, "size": [0.2, 0.2, 2.0], "name": "a"},
              {"x": 2.0, "y": 0.5, "z": 1.0, "size": [0.2, 0.2, 2.0], "name": "b"}]
        p2 = [{"x": 2.0, "y": 0.5, "z": 1.0, "size": [0.2, 0.2, 2.0], "name": "x"},
              {"x": 1.0, "y": 0.0, "z": 1.0, "size": [0.2, 0.2, 2.0], "name": "y"}]
        self.assertEqual(sm._fmt(-0.0), sm._fmt(0.0))
        self.assertEqual(sm.geometry_gid(p1), sm.geometry_gid(p2))

    def test_frozen_v3_uses_recorded_version(self):
        meta = {"geometry_version": "uavrgb.geom.v3", "geometry_gid": "0226c6cbd9d1a7e5"}
        self.assertEqual(sm.split_for_scene(meta), "test")
        self.assertEqual(sm.split_for_gid(meta["geometry_gid"]), "train")

    def test_campus_and_asset_dispatch(self):
        meta = {"seed": 822, "geometry_version": "campus.v1", "map_id": "campus.v1/building_lane", "split_policy": "campus_map_v1"}
        self.assertEqual(sm.split_for_scene(meta), "train")
        with self.assertRaises(ValueError):
            sm.split_for_scene(dict(meta, geometry_version=sm.CAMPUS_VERSION))
        key = sm.asset_map_key(9)
        ameta = {"seed": 9, "geometry_version": sm.ASSET_CAMPUS_VERSION, "map_id": key, "split_policy": "campus_assets_map_v1"}
        self.assertEqual(sm.split_for_scene(ameta), sm.asset_split_key(key))

    def test_t5_frozen_manifests(self):
        root = DATA_ROOT / "t5-full-1155"
        paths = sorted(root.glob("*/*/episode_manifest.json"))
        if not paths:
            self.skipTest(f"缺少冻结数据 {root}")
        for path in paths:
            man = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(sm.split_for_scene(man), man["split"])


if __name__ == "__main__":
    unittest.main()
