#!/usr/bin/env python3
"""T01a 相机参数与内参贯通：纯 CPU 单测，不需要 GPU / 渲染 / 仿真。

  CUDA_VISIBLE_DEVICES='' /root/rivermind-data/uav_rgb/3dgs-venv/bin/python sim/3dgs/test_camera_native.py

覆盖：水平 FOV 内参公式、垂直 FOV 由 H 反推、640x640 原生与 40x40 patch 网格换算、
显式分辨率传播到 renderer 与 episode 行（不缩放）、缺省 320x240 兼容、非法参数（0/负/非正方形）拒绝。
"""
import contextlib
import copy
import importlib
import io
import json
import math
import os
import sys
import tempfile
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
runner = importlib.import_module("sim.3dgs.run_vln")
scene_mod = importlib.import_module("sim.3dgs.scene")
collect = importlib.import_module("sim.3dgs.collect_3dgs")
vln = importlib.import_module("sim.3dgs.vln")

HFOV = 60.0
NATIVE_PX = 640
PATCH_PX = 16          # 原生 640 / 16 = 40，新主线按 patch 网格消费时的换算口径

SCENE = {"name": "s", "routes": [
    {"name": "r0", "spawn": {"x": 0.0, "y": 0.0, "z": 2.0},
     "waypoint": {"x": 4.0, "y": 0.0, "z": 2.0},
     "sage": {"split": "train", "instructions": [
         {"instruction_type": "Attribute-based", "start": "start", "end": "lamp_1",
          "text": "Go to the tall lamp."}]}}]}


def _steps(xy):
    """xy[0] 是出发点，之后每步一个终点（与 run_episode 的记录格式一致）。"""
    actions = [{"pose_before": {"x": x, "y": y}, "collision": False} for x, y in xy[:-1]]
    oracle = [{"pose_gt": {"x": x, "y": y}} for x, y in xy[1:]]
    return actions, oracle


class TestIntrinsics(unittest.TestCase):
    def test_horizontal_fov_formula_for_native_square(self):
        cam = runner.camera_intrinsics(NATIVE_PX, NATIVE_PX, HFOV)
        self.assertEqual((cam["width"], cam["height"]), (NATIVE_PX, NATIVE_PX))
        self.assertAlmostEqual(cam["fx"], 320.0 / math.tan(math.radians(HFOV / 2.0)), places=9)
        self.assertEqual(cam["fy"], cam["fx"])                # 方形像素
        self.assertEqual((cam["cx"], cam["cy"]), (320.0, 320.0))
        self.assertEqual(cam["fov_deg"], HFOV)

    def test_vertical_fov_is_derived_from_height_not_fov(self):
        cam = runner.camera_intrinsics(320, 240, HFOV)
        self.assertAlmostEqual(cam["fx"], 160.0 / math.tan(math.radians(HFOV / 2.0)), places=9)
        self.assertEqual(cam["fy"], cam["fx"])
        # 4:3 时 cy != cx；垂直 FOV 由 H 反推，约 46.8°，而不是 60°
        self.assertEqual((cam["cx"], cam["cy"]), (160.0, 120.0))
        vfov = math.degrees(2.0 * math.atan((240 / 2.0) / cam["fx"]))
        self.assertAlmostEqual(vfov, 46.826, places=3)
        self.assertLess(vfov, HFOV)

    def test_fx_scales_linearly_with_width_at_same_hfov(self):
        small = runner.camera_intrinsics(320, 240, HFOV)
        big = runner.camera_intrinsics(640, 480, HFOV)
        self.assertAlmostEqual(big["fx"], 2.0 * small["fx"], places=9)
        self.assertAlmostEqual(big["fy"], big["fx"], places=12)
        self.assertEqual((big["cx"], big["cy"]), (320.0, 240.0))

    def test_native_640_patch_grid_conversion(self):
        """640x640 / patch=16 = 40x40 网格；内参按 patch 线性换算，主点在网格中心。"""
        cam = runner.camera_intrinsics(NATIVE_PX, NATIVE_PX, HFOV)
        grid = NATIVE_PX // PATCH_PX
        self.assertEqual((grid, grid), (40, 40))
        self.assertAlmostEqual(cam["fx"] / PATCH_PX, (grid / 2.0) / math.tan(math.radians(HFOV / 2.0)),
                               places=9)
        self.assertAlmostEqual(cam["fy"] / PATCH_PX, cam["fx"] / PATCH_PX, places=12)
        self.assertAlmostEqual(cam["cx"] / PATCH_PX, grid / 2.0, places=12)
        self.assertAlmostEqual(cam["cy"] / PATCH_PX, grid / 2.0, places=12)

    def test_invalid_size_rejected(self):
        for width, height in ((0, 640), (640, 0), (-1, 640), (640, -1), (640.0, 640), (True, 640)):
            with self.subTest(width=width, height=height), self.assertRaises(ValueError):
                runner.camera_intrinsics(width, height, HFOV)

    def test_invalid_fov_rejected(self):
        for fov in (0.0, 180.0, -1.0, float("nan"), float("inf"), True, "60"):
            with self.subTest(fov=fov), self.assertRaises(ValueError):
                runner.camera_intrinsics(640, 640, fov)

    def test_square_requirement_for_new_mainline(self):
        cam = runner.camera_intrinsics(NATIVE_PX, NATIVE_PX, HFOV, require_square=True)
        self.assertEqual((cam["width"], cam["height"]), (NATIVE_PX, NATIVE_PX))
        with self.assertRaisesRegex(ValueError, "正方形"):
            runner.camera_intrinsics(640, 480, HFOV, require_square=True)
        # 旧 4:3 基线仍可算内参，只是不满足“新主线正方形”约束
        legacy = runner.camera_intrinsics(640, 480, HFOV)
        self.assertNotEqual(legacy["cx"], legacy["cy"])


class TestEpisodeCamera(unittest.TestCase):
    def test_scene_default_is_320x240_hfov60(self):
        scene = {"camera": {"width": 320, "height": 240, "fov_deg": 60.0}}
        self.assertEqual(runner.episode_camera(scene), runner.camera_intrinsics(320, 240, 60.0))

    def test_missing_camera_section_uses_legacy_defaults(self):
        self.assertEqual(runner.episode_camera({}), runner.camera_intrinsics(320, 240, 60.0))

    def test_scene_override_keeps_old_non_square_behaviour(self):
        # 旧 scene.json 可以自己覆盖成 4:3/16:9；不传开关时不强制正方形
        cam = runner.episode_camera({"camera": {"width": 640, "height": 480, "fov_deg": 60.0}})
        self.assertEqual((cam["width"], cam["height"]), (640, 480))
        self.assertEqual((cam["cx"], cam["cy"]), (320.0, 240.0))

    def test_explicit_override_beats_scene_and_uses_scene_fov(self):
        scene = {"camera": {"width": 320, "height": 240, "fov_deg": 90.0}}
        cam = runner.episode_camera(scene, NATIVE_PX, NATIVE_PX)
        self.assertEqual((cam["width"], cam["height"]), (NATIVE_PX, NATIVE_PX))
        self.assertAlmostEqual(cam["fx"], 320.0 / math.tan(math.radians(45.0)), places=9)

    def test_explicit_non_square_rejected_for_new_mainline(self):
        with self.assertRaisesRegex(ValueError, "正方形"):
            runner.episode_camera({"camera": {"width": 320, "height": 240, "fov_deg": 60.0}}, 640, 480)


class TestExplicitResolutionPropagation(unittest.TestCase):
    """run_scene -> make_renderer / episode 行：显式 640 原样生效、不允许悄悄回落。"""

    def _run_scene(self, width=None, height=None, renderer_size=None):
        scene = copy.deepcopy(SCENE)
        scene.update(ply_path="unused.ply", reach_radius_m=1.0, max_steps=8)
        renderer_w, renderer_h = renderer_size or (width or 320, height or 240)
        renderer = SimpleNamespace(width=renderer_w, height=renderer_h, fov_deg=HFOV)
        args = SimpleNamespace(split=None, all_instructions=False, seed=0, limit=0,
                               out="unused", hold=0.5, policy="teacher", videos=0,
                               stop_mode="explicit", width=width, height=height)
        manifest = {"stopped_by_agent": True,
                    "validity": {"physics_verified": True, "camera_verified": True}}
        actions, oracle = _steps([(0, 0), (1, 0), (4, 0)])
        with ExitStack() as stack:
            for module, attr, value in ((scene_mod, "load_scene", scene),
                                        (scene_mod, "read_gaussian_ply", None),
                                        (runner.collision_mod, "from_scene", None),
                                        (runner.planner_mod, "OccPlanner", None),
                                        (runner, "make_policy", SimpleNamespace(name="teacher"))):
                stack.enter_context(mock.patch.object(module, attr, return_value=value))
            make_renderer = stack.enter_context(
                mock.patch.object(runner.renderer_mod, "make_renderer", return_value=renderer))
            stack.enter_context(mock.patch.object(collect, "_sha256", return_value="fixture-ply"))
            run_episode = stack.enter_context(
                mock.patch.object(collect, "run_episode", return_value=(manifest, None)))
            stack.enter_context(mock.patch.object(runner, "_read_jsonl", side_effect=[actions, oracle]))
            stack.enter_context(mock.patch.object(runner, "route_shortest_path_m", return_value=3.0))
            rows, failures = runner.run_scene("fixture.json", args, SimpleNamespace(camera_mount={}))
        return rows, failures, make_renderer, run_episode, renderer

    def test_default_remains_320x240_and_is_logged(self):
        rows, failures, make_renderer, _, _ = self._run_scene()
        self.assertEqual(failures, [])
        self.assertEqual(make_renderer.call_args.kwargs, {"width": None, "height": None})
        camera = rows[0]["camera"]
        self.assertEqual((camera["width"], camera["height"]), (320, 240))
        self.assertEqual(set(camera), {"width", "height", "fx", "fy", "cx", "cy", "fov_deg"})
        self.assertAlmostEqual(camera["fx"], 160.0 / math.tan(math.radians(30.0)), places=9)
        self.assertEqual((camera["cx"], camera["cy"]), (160.0, 120.0))

    def test_explicit_640_reaches_renderer_and_episode_row(self):
        rows, failures, make_renderer, run_episode, renderer = self._run_scene(NATIVE_PX, NATIVE_PX)
        self.assertEqual(failures, [])
        self.assertEqual(make_renderer.call_args.kwargs, {"width": NATIVE_PX, "height": NATIVE_PX})
        self.assertIs(run_episode.call_args.args[2], renderer)
        camera = rows[0]["camera"]
        self.assertEqual((camera["width"], camera["height"]), (NATIVE_PX, NATIVE_PX))
        self.assertAlmostEqual(camera["fx"], 320.0 / math.tan(math.radians(30.0)), places=9)
        self.assertEqual((camera["cx"], camera["cy"]), (320.0, 320.0))

    def test_renderer_silently_falling_back_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "相机分辨率未按请求生效"):
            self._run_scene(NATIVE_PX, NATIVE_PX, renderer_size=(320, 240))


class TestCliCamera(unittest.TestCase):
    def test_invalid_resolution_is_rejected_before_any_scene_load(self):
        cases = (["--width", "640"], ["--height", "640"],
                 ["--width", "0", "--height", "640"], ["--width", "640", "--height", "0"],
                 ["--width", "-1", "--height", "640"], ["--width", "640", "--height", "480"])
        for extra in cases:
            with self.subTest(argv=extra), tempfile.TemporaryDirectory() as tmp, \
                    contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as raised:
                    runner.main(["--scene", "fixture", "--policy", "teacher", "--out", tmp] + extra)
                self.assertEqual(raised.exception.code, 2)

    def test_explicit_640_reaches_run_scene_and_is_saved_in_report(self):
        camera = runner.camera_intrinsics(NATIVE_PX, NATIVE_PX, HFOV)
        actions, oracle = _steps([(0, 0), (4, 0)])
        row = vln.episode_metrics(actions, oracle, {"x": 4.0, "y": 0.0}, 1.0, True, 4.0)
        row.update(scene="s", type="Attribute-based", split="train", camera=camera)
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(runner, "run_scene", return_value=([row], [])) as run_scene, \
                mock.patch.object(runner.CfSitlParams, "from_json",
                                  return_value=SimpleNamespace(profile=lambda: "test")):
            rc = runner.main(["--scene", "fixture", "--policy", "teacher", "--out", tmp,
                              "--width", str(NATIVE_PX), "--height", str(NATIVE_PX)])
            with open(os.path.join(tmp, "vln_eval.json"), encoding="utf-8") as f:
                report = json.load(f)
            with open(os.path.join(tmp, "episodes.jsonl"), encoding="utf-8") as f:
                saved = [json.loads(line) for line in f]
        self.assertEqual(rc, 0)
        self.assertEqual((run_scene.call_args.args[1].width, run_scene.call_args.args[1].height),
                         (NATIVE_PX, NATIVE_PX))
        self.assertEqual(report["camera"], camera)
        self.assertEqual(saved, [row])

    def test_report_lists_cameras_when_scenes_differ(self):
        rows = []
        for scene_name, width in (("a", 640), ("b", 320)):
            camera = runner.camera_intrinsics(width, width, HFOV)
            actions, oracle = _steps([(0, 0), (4, 0)])
            row = vln.episode_metrics(actions, oracle, {"x": 4.0, "y": 0.0}, 1.0, True, 4.0)
            row.update(scene=scene_name, type="Attribute-based", split="train", camera=camera)
            rows.append(row)
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(runner, "run_scene", return_value=(rows, [])), \
                mock.patch.object(runner.CfSitlParams, "from_json",
                                  return_value=SimpleNamespace(profile=lambda: "test")):
            runner.main(["--scene", "fixture", "--policy", "teacher", "--out", tmp])
            with open(os.path.join(tmp, "vln_eval.json"), encoding="utf-8") as f:
                report = json.load(f)
        self.assertEqual(report["camera"], [rows[0]["camera"], rows[1]["camera"]])


if __name__ == "__main__":
    unittest.main(verbosity=2)
