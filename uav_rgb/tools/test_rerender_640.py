#!/usr/bin/env python3
"""tools/rerender_640.py 的纯 CPU 单测：不需要 GPU、不渲染、不碰真实数据。

  .venv-tools/bin/python tools/test_rerender_640.py

覆盖：
  解析：manifest / actions / oracle / trace 的读取与一致性校验；
  拒绝：缺 manifest、缺 actions、缺 RGB、RGB 尺寸不符、步号断档、非法动作、cf_blackbox、
        manual_demo、多阶段集、源已是 640、缺 pose_before、缺 scene.json；
  路径：输出按相对路径命名、绝不与输入同路径/嵌套、已存在非空目录拒绝；
  产物：新 actions 与输入动作/stop 对齐且帧名连续、新 manifest 保留 vln.text/split 并写 640 内参、
        camera 内参与 T01a 的 run_vln.camera_intrinsics 逐位一致、原输入对象不被就地修改。
"""
import importlib
import json
import os
import struct
import sys
import tempfile
import unittest
import zlib
from unittest.mock import patch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
rerender = importlib.import_module("tools.rerender_640")


# ---- 造最小可用的 episode 夹具 ----

def write_png(path, width, height, rgb=(120, 130, 140)):
    """最小 RGB PNG（纯 stdlib），只用于形状/头校验。"""
    rows = b"".join(b"\x00" + bytes(rgb) * width for _ in range(height))
    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))
    blob = (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows, 1))
            + chunk(b"IEND", b""))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(blob)


def make_manifest(n_steps=4, width=320, height=240, **over):
    man = {
        "schema": "navlab.episode.v1",
        "episode_id": 1, "scene_id": 42, "seed": 7, "version": "3dgs-pilot-2",
        "split": "train",
        "route": {"index": 3, "name": "tr_0", "note": "test route"},
        "vln": {"text": "Go to the tall lamp.", "split": "train", "route_index": 3,
                "step_budget": 10},
        "waypoint": {"x": 2.0, "y": 0.0, "z": 1.2},
        "scene": {"name": "scene_a", "spawn": {"x": 0.0, "y": 0.0, "z": 1.2, "yaw_deg": 0.0}},
        "dynamics_backend": "cf_sitl",
        "dynamics_profile": "cf_sitl_v1:deadbeef:lib31",
        "dynamics_params": {"params_file": "/nonexistent/e1_mini.json",
                            "params_sha256": "0" * 64, "lib_version": 31},
        "hold_s": 0.5,
        "depth_ref": "depth/depth_%05d.npy",
        "depth_format": "npy_float32_m",
        "num_steps": n_steps,
        "requested_steps": 10,
        "terminal_reason": "agent_stop",
        "stop_on_request": True,
        "camera": {"width": width, "height": height,
                   "fx": 277.1281292110204, "fy": 277.1281292110204,
                   "cx": width / 2.0, "cy": height / 2.0, "fov_deg": 60.0,
                   "mount": {"xyz": [0.045, 0.0, 0.015], "pitch_deg": 0.0}},
        "actions_ref": "actions.jsonl",
        "oracle_ref": "oracle.jsonl",
        "trace_ref": "trace.jsonl",
    }
    man.update(over)
    return man


def make_actions(n_steps=4, width=320, height=240):
    rows = []
    for i in range(n_steps):
        rows.append({
            "step": i,
            "timestamp_ns": i * 500000000,
            "action_expert": 1,
            "action_executed": 0 if i == n_steps - 1 else 1,
            "stop_requested": i == n_steps - 1,
            "stop_expert": i == n_steps - 1,
            "collision": False,
            "src": None,
            "frame": "rgb_%05d.png" % i,
            "rgb_ok": True,
            "pose_before": {"x": 0.1 * i, "y": 0.0, "z": 1.2},
            "yaw_before": 0.0,
            "pose_gt": {"x": 0.1 * (i + 1), "y": 0.0, "z": 1.2, "yaw_deg": 0.0},
            "depth_file": "depth/depth_%05d.npy" % i,
        })
    return rows


def make_episode(root, name="ep0", n_steps=4, manifest_over=None,
                 actions=None, make_frames=True, frame_size=None):
    ep_dir = os.path.join(root, name)
    man = make_manifest(n_steps=n_steps, **(manifest_over or {}))
    os.makedirs(ep_dir, exist_ok=True)
    with open(os.path.join(ep_dir, "episode_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(man, f)
    acts = make_actions(n_steps) if actions is None else actions
    with open(os.path.join(ep_dir, "actions.jsonl"), "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in acts)
    with open(os.path.join(ep_dir, "oracle.jsonl"), "w", encoding="utf-8") as f:
        for i in range(n_steps):
            f.write(json.dumps({"step": i, "timestamp_ns": (i + 1) * 500000000,
                                "pose_gt": {"x": 0.1 * (i + 1), "y": 0.0, "z": 1.2,
                                            "yaw_deg": 0.0}}) + "\n")
    with open(os.path.join(ep_dir, "trace.jsonl"), "w", encoding="utf-8") as f:
        for i in range(n_steps):
            for k in range(5):
                f.write(json.dumps({"step": i, "t": 0.1 * (i + 1) - 0.1 + 0.02 * (k + 1),
                                    "pos": [0.1 * i, 0.0, 1.2],
                                    "quat": [1.0, 0.0, 0.0, 0.0]}) + "\n")
    with open(os.path.join(ep_dir, "scene.json"), "w", encoding="utf-8") as f:
        json.dump({"schema": "uavrgb.3dgs_scene.v1", "ply": "scene.ply",
                   "camera": {"width": 320, "height": 240, "fov_deg": 60.0}}, f)
    if make_frames:
        fw, fh = frame_size or (320, 240)
        for i in range(n_steps):
            write_png(os.path.join(ep_dir, "rgb_%05d.png" % i), fw, fh)
    return ep_dir


def fake_replay(n_steps=4):
    rows = []
    for i in range(n_steps):
        rows.append({
            "step": i,
            "action_executed": 0 if i == n_steps - 1 else 1,
            "render_pose": {"x": 0.1 * i, "y": 0.0, "z": 1.2},
            "render_yaw_deg": 0.0,
            "render_quat_wxyz": [1.0, 0.0, 0.0, 0.0],
            "pose_after": {"x": 0.1 * (i + 1), "y": 0.0, "z": 1.2, "yaw_deg": 0.0},
            "render_ms": 12.5,
            "step_ms": 3.5,
            "depth_file": None,
        })
    return rows


CAMERA_640 = {"width": 640, "height": 640, "fx": 554.2562584220408,
              "fy": 554.2562584220408, "cx": 320.0, "cy": 320.0, "fov_deg": 60.0}


class TestPngSize(unittest.TestCase):
    def test_reads_dimensions_without_decoding(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "a.png")
            write_png(path, 320, 240)
            self.assertEqual(rerender.png_size(path), (320, 240))

    def test_rejects_non_png(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "a.png")
            with open(path, "wb") as f:
                f.write(b"not a png at all, definitely not")
            with self.assertRaises(ValueError):
                rerender.png_size(path)


class TestLoadEpisode(unittest.TestCase):
    def test_reads_manifest_actions_oracle_trace(self):
        with tempfile.TemporaryDirectory() as root:
            ep_dir = make_episode(root, n_steps=4)
            ep = rerender.load_episode(ep_dir)
            self.assertEqual(ep["n_steps"], 4)
            self.assertEqual(len(ep["actions"]), 4)
            self.assertEqual(len(ep["oracle"]), 4)
            self.assertEqual(len(ep["trace"]), 20)
            self.assertEqual(ep["hold_s"], 0.5)
            self.assertEqual(ep["src_camera"]["width"], 320)
            self.assertEqual(ep["src_camera"]["height"], 240)

    def test_missing_manifest(self):
        with tempfile.TemporaryDirectory() as root:
            ep_dir = os.path.join(root, "ep")
            os.makedirs(ep_dir)
            with self.assertRaises(rerender.EpisodeError) as ctx:
                rerender.load_episode(ep_dir)
            self.assertIn("缺 manifest", str(ctx.exception))

    def test_missing_actions(self):
        with tempfile.TemporaryDirectory() as root:
            ep_dir = make_episode(root)
            os.remove(os.path.join(ep_dir, "actions.jsonl"))
            with self.assertRaises(rerender.EpisodeError) as ctx:
                rerender.load_episode(ep_dir)
            self.assertIn("缺动作文件", str(ctx.exception))

    def test_actions_length_must_match_num_steps(self):
        with tempfile.TemporaryDirectory() as root:
            ep_dir = make_episode(root, n_steps=4, actions=make_actions(3))
            with self.assertRaises(rerender.EpisodeError) as ctx:
                rerender.load_episode(ep_dir)
            self.assertIn("num_steps", str(ctx.exception))

    def test_step_indices_must_be_contiguous(self):
        actions = make_actions(4)
        actions[1]["step"] = 7
        with tempfile.TemporaryDirectory() as root:
            ep_dir = make_episode(root, n_steps=4, actions=actions)
            with self.assertRaises(rerender.EpisodeError) as ctx:
                rerender.load_episode(ep_dir)
            self.assertIn("连续", str(ctx.exception))

    def test_invalid_action_id(self):
        actions = make_actions(4)
        actions[2]["action_executed"] = 9
        with tempfile.TemporaryDirectory() as root:
            ep_dir = make_episode(root, n_steps=4, actions=actions)
            with self.assertRaises(rerender.EpisodeError) as ctx:
                rerender.load_episode(ep_dir)
            self.assertIn("action_executed", str(ctx.exception))

    def test_missing_pose_before(self):
        actions = make_actions(4)
        del actions[0]["pose_before"]
        with tempfile.TemporaryDirectory() as root:
            ep_dir = make_episode(root, n_steps=4, actions=actions)
            with self.assertRaises(rerender.EpisodeError) as ctx:
                rerender.load_episode(ep_dir)
            self.assertIn("pose_before", str(ctx.exception))

    def test_missing_rgb_frame(self):
        with tempfile.TemporaryDirectory() as root:
            ep_dir = make_episode(root, n_steps=4)
            os.remove(os.path.join(ep_dir, "rgb_00002.png"))
            with self.assertRaises(rerender.EpisodeError) as ctx:
                rerender.load_episode(ep_dir)
            self.assertIn("缺 RGB 帧", str(ctx.exception))

    def test_rgb_size_must_match_manifest_camera(self):
        with tempfile.TemporaryDirectory() as root:
            ep_dir = make_episode(root, n_steps=4, frame_size=(160, 120))
            with self.assertRaises(rerender.EpisodeError) as ctx:
                rerender.load_episode(ep_dir)
            self.assertIn("源 RGB 与 manifest camera 不一致", str(ctx.exception))

    def test_missing_scene_json(self):
        with tempfile.TemporaryDirectory() as root:
            ep_dir = make_episode(root)
            os.remove(os.path.join(ep_dir, "scene.json"))
            with self.assertRaises(rerender.EpisodeError) as ctx:
                rerender.load_episode(ep_dir)
            self.assertIn("缺 scene.json", str(ctx.exception))

    def test_rejects_already_640_source(self):
        with tempfile.TemporaryDirectory() as root:
            ep_dir = make_episode(root, n_steps=4,
                                  manifest_over={"camera": dict(CAMERA_640)},
                                  frame_size=(640, 640))
            with self.assertRaises(rerender.EpisodeError) as ctx:
                rerender.load_episode(ep_dir)
            self.assertIn("没有意义", str(ctx.exception))

    def test_rejects_non_sitl_backend(self):
        with tempfile.TemporaryDirectory() as root:
            ep_dir = make_episode(root, manifest_over={"dynamics_backend": "cf_blackbox"})
            with self.assertRaises(rerender.EpisodeError) as ctx:
                rerender.load_episode(ep_dir)
            self.assertIn("cf_sitl", str(ctx.exception))

    def test_rejects_manual_demo(self):
        with tempfile.TemporaryDirectory() as root:
            ep_dir = make_episode(root, manifest_over={"vln": {"manual_demo": True, "text": "x"}})
            with self.assertRaises(rerender.EpisodeError) as ctx:
                rerender.load_episode(ep_dir)
            self.assertIn("manual_demo", str(ctx.exception))

    def test_rejects_multi_stage(self):
        with tempfile.TemporaryDirectory() as root:
            ep_dir = make_episode(root, manifest_over={
                "vln": {"route_contract": "sage.multi_stage.v2", "text": "x"}})
            with self.assertRaises(rerender.EpisodeError) as ctx:
                rerender.load_episode(ep_dir)
            self.assertIn("多阶段", str(ctx.exception))


class TestDiscover(unittest.TestCase):
    def test_single_episode_dir(self):
        with tempfile.TemporaryDirectory() as root:
            ep_dir = make_episode(root)
            self.assertEqual(rerender.discover_episodes(ep_dir), [os.path.abspath(ep_dir)])

    def test_parent_dir_finds_nested_episodes(self):
        with tempfile.TemporaryDirectory() as root:
            a = make_episode(root, name="scene_a/tr_0_1", n_steps=2)
            b = make_episode(root, name="scene_b/tr_7_3", n_steps=2)
            found = rerender.discover_episodes(root)
            self.assertEqual(found, sorted([os.path.abspath(a), os.path.abspath(b)]))

    def test_root_without_episodes(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(rerender.EpisodeError):
                rerender.discover_episodes(root)


class TestBatchFailures(unittest.TestCase):
    def test_rejection_and_runtime_failure_keep_distinct_reports(self):
        with tempfile.TemporaryDirectory() as root:
            out = os.path.join(root, "out")
            for name in ("a", "b"):
                make_episode(root, name=name)
                os.makedirs(os.path.join(out, name))
            errors = [rerender.EpisodeError("输入不符"), RuntimeError("渲染中断")]
            with patch.object(rerender, "rerender_episode", side_effect=errors), patch.object(rerender, "_log"):
                self.assertEqual(rerender.main(["--input", root, "--out-root", out]), 1)
            for name, message in (("a", "输入不符"), ("b", "RuntimeError: 渲染中断")):
                with open(os.path.join(out, name, "rerender_error.json"), encoding="utf-8") as f:
                    self.assertEqual(json.load(f)["error"], message)


class TestPlanOutDir(unittest.TestCase):
    def test_single_episode_named_by_basename(self):
        with tempfile.TemporaryDirectory() as root:
            ep = make_episode(root, name="tr_10_13")
            out = os.path.join(root, "out")
            out_dir, rel = rerender.plan_out_dir(ep, ep, out)
            self.assertEqual(rel, "tr_10_13")
            self.assertEqual(out_dir, os.path.join(out, "tr_10_13"))

    def test_batch_keeps_relative_path(self):
        with tempfile.TemporaryDirectory() as root:
            ep = make_episode(root, name="sage3d_840139/tr_10_13")
            out_dir, rel = rerender.plan_out_dir(ep, root, os.path.join(root, "out"))
            self.assertEqual(rel, os.path.join("sage3d_840139", "tr_10_13"))
            self.assertEqual(out_dir, os.path.join(root, "out", "sage3d_840139", "tr_10_13"))

    def test_rejects_output_equal_to_input(self):
        with tempfile.TemporaryDirectory() as root:
            ep = make_episode(root, name="ep0")
            with self.assertRaises(rerender.EpisodeError) as ctx:
                rerender.plan_out_dir(ep, ep, ep)
            self.assertIn("不覆盖原始采集", str(ctx.exception))

    def test_rejects_output_inside_input(self):
        with tempfile.TemporaryDirectory() as root:
            ep = make_episode(root, name="ep0")
            with self.assertRaises(rerender.EpisodeError) as ctx:
                rerender.plan_out_dir(ep, ep, ep)
            self.assertIn("不覆盖", str(ctx.exception))

    def test_rejects_existing_nonempty_output(self):
        with tempfile.TemporaryDirectory() as root:
            ep = make_episode(root, name="ep0")
            out = os.path.join(root, "out")
            os.makedirs(os.path.join(out, "ep0"))
            with open(os.path.join(out, "ep0", "keep.txt"), "w", encoding="utf-8") as f:
                f.write("x")
            with self.assertRaises(rerender.EpisodeError) as ctx:
                rerender.plan_out_dir(ep, ep, out)
            self.assertIn("已存在且非空", str(ctx.exception))

    def test_allows_existing_empty_output(self):
        with tempfile.TemporaryDirectory() as root:
            ep = make_episode(root, name="ep0")
            out = os.path.join(root, "out")
            os.makedirs(os.path.join(out, "ep0"))
            out_dir, _ = rerender.plan_out_dir(ep, ep, out)
            self.assertEqual(out_dir, os.path.join(out, "ep0"))


class TestBuildOutputs(unittest.TestCase):
    def test_camera_block_matches_t01a_intrinsics(self):
        cam = rerender.camera_block(640, 640, 60.0)
        self.assertEqual((cam["width"], cam["height"]), (640, 640))
        self.assertAlmostEqual(cam["fx"], 320.0 / __import__("math").tan(__import__("math").radians(30.0)), places=9)
        self.assertEqual(cam["fy"], cam["fx"])
        self.assertEqual((cam["cx"], cam["cy"]), (320.0, 320.0))
        self.assertEqual(cam["fov_deg"], 60.0)
        runner = importlib.import_module("sim.3dgs.run_vln")
        self.assertEqual(cam, runner.camera_intrinsics(640, 640, 60.0))

    def test_actions_keep_labels_and_use_sequential_frames(self):
        actions = make_actions(4)
        replay = fake_replay(4)
        rows = rerender.build_actions(actions, replay)
        self.assertEqual(len(rows), 4)
        for i, (src, out) in enumerate(zip(actions, rows)):
            self.assertEqual(out["step"], i)
            self.assertEqual(out["frame"], "rgb_%05d.png" % i)
            self.assertEqual(out["action_expert"], src["action_expert"])
            self.assertEqual(out["action_executed"], src["action_executed"])
            self.assertEqual(out["stop_requested"], src["stop_requested"])
            self.assertEqual(out["stop_expert"], src["stop_expert"])
            self.assertEqual(out["pose_gt"], replay[i]["pose_after"])
            self.assertEqual(out["pose_before"], replay[i]["render_pose"])
            self.assertIsNone(out["depth_file"])

    def test_actions_length_mismatch_is_an_error(self):
        with self.assertRaises(ValueError):
            rerender.build_actions(make_actions(4), fake_replay(3))

    def test_manifest_keeps_vln_and_split_and_sets_camera(self):
        man = make_manifest(4)
        new = rerender.build_manifest(man, CAMERA_640, {"width": 640, "height": 640},
                                      {"tool": "x"}, {"steps": 4}, save_depth=False)
        self.assertEqual(new["vln"]["text"], man["vln"]["text"])
        self.assertEqual(new["split"], "train")
        self.assertEqual(new["num_steps"], 4)
        self.assertEqual(new["stop_on_request"], True)
        self.assertEqual(new["camera"]["width"], 640)
        self.assertEqual(new["camera"]["height"], 640)
        self.assertEqual(new["camera"]["cx"], 320.0)
        self.assertEqual(new["camera"]["cy"], 320.0)
        self.assertEqual(new["camera"]["fov_deg"], 60.0)
        self.assertEqual(new["camera"]["mount"], man["camera"]["mount"])
        self.assertIsNone(new["depth_ref"])
        self.assertIsNone(new["depth_format"])
        self.assertEqual(new["rerender"], {"tool": "x"})
        self.assertEqual(man["camera"]["width"], 320, "输入 manifest 不能被就地修改")
        self.assertIsNot(new["vln"], man["vln"])

    def test_manifest_keeps_depth_ref_when_saving_depth(self):
        man = make_manifest(4)
        new = rerender.build_manifest(man, CAMERA_640, {}, {}, {}, save_depth=True)
        self.assertEqual(new["depth_ref"], man["depth_ref"])

    def test_oracle_poses_replaced_and_steps_kept(self):
        oracle = [{"step": i, "timestamp_ns": i, "pose_gt": {"x": 0.0}} for i in range(4)]
        rows = rerender.build_oracle(oracle, fake_replay(4))
        self.assertEqual([r["step"] for r in rows], [0, 1, 2, 3])
        self.assertEqual([r["timestamp_ns"] for r in rows], [0, 1, 2, 3])
        self.assertEqual(rows[2]["pose_gt"], fake_replay(4)[2]["pose_after"])

    def test_report_has_required_fields(self):
        with tempfile.TemporaryDirectory() as root:
            ep_dir = make_episode(root, n_steps=2)
            ep = rerender.load_episode(ep_dir)
        replay = {"per_step": [], "oracle_dev": {"max_pos_m": 0.0, "faithful": True}}
        report = rerender.build_report(ep, CAMERA_640, replay,
                                       {"wall_s": 1.0}, {"device": "cuda"}, None)
        self.assertEqual(report["schema"], "navlab.rerender640.v1")
        self.assertEqual(report["output_camera"]["width"], 640)
        self.assertEqual(report["episode"]["vln_text"], "Go to the tall lamp.")
        self.assertEqual(report["episode"]["terminal_reason"], "agent_stop")
        self.assertEqual(report["replay"], replay)
        self.assertIn("timing", report)
        self.assertIn("gpu", report)


if __name__ == "__main__":
    unittest.main()
