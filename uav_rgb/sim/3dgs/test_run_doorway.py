"""独立入口不能借用航线、旧碰撞网格或隐含真值稳像。"""
import contextlib
import importlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from functools import partial
from unittest.mock import Mock, patch

run = importlib.import_module("sim.3dgs.run_doorway")
door = run.doorway


class TestRunDoorway(unittest.TestCase):
    def test_reject_changed_scene_before_loading_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "scene.ply").touch()
            (root / "mesh.ply").touch()
            base = dict(schema="uavrgb.3dgs_scene.v1", name=door.SCENE, ply="scene.ply",
                        nav_to_world=run.TRANSFORM, ground_z=.001, spawn=door.SPAWN, camera=door.CAMERA,
                        max_steps=door.STEPS, step_s=door.HOLD_S, render=run.RENDER,
                        collision=dict(run.COLLISION, geometry="mesh.ply"))
            path = root / "scene.json"
            for change in ({"routes": [{"waypoint": {}}]}, {"waypoint": {"x": 1}},
                           {"spawn": dict(door.SPAWN, x=4.)}, {"camera": dict(door.CAMERA, level_horizon=True)},
                           {"camera": dict(door.CAMERA, width=320)}, {"max_steps": 128},
                           {"collision": dict(base["collision"], voxel_m=.3)}, {"render": {}},
                           {"nav_to_world": None}, {"name": "other"}):
                path.write_text(json.dumps(dict(base, **change)))
                with self.subTest(change=change), self.assertRaises(ValueError):
                    run.load_apartment(path)
            path.write_text(json.dumps(base))
            with self.assertRaisesRegex(ValueError, "SHA"):
                run.load_apartment(path)

    def test_free_text_does_not_supply_an_answer_key(self):
        self.assertEqual(run.requests(None, "自己写的一句指令"), [(None, "自己写的一句指令")])
        self.assertEqual(run.requests("pair", None), list(door.INSTRUCTIONS.items()))

    def test_unsupported_request_never_starts_the_flight(self):
        vision = Mock()
        vision.instruction.return_value = "other", {"rejection": "unsupported_distance"}
        with patch.object(run.collect, "run_episode") as collect:
            row = run.fly({}, {}, None, None, None, partial(run.rule_request, vision),
                          Path("unused"), "出门再飞两米", None)
        collect.assert_not_called()
        self.assertEqual(row["terminal_reason"], "instruction_rejected")
        self.assertEqual(row["rejection"], "unsupported_distance")
        self.assertIsNone(row["success"])
        self.assertIsNone(row["collision"])
        self.assertEqual(row["steps"], 0)

    def test_student_receives_only_the_original_sentence_regardless_of_the_gate_side(self):
        gate, encoder, model = Mock(), Mock(), Mock()
        gate.instruction.side_effect = [("before", {"side": [0., 1.]}), ("after", {"side": [1., 0.]})]
        text = "出去后就悬停"
        with patch("proto.doorway_student.StudentPolicy") as student:
            for _ in range(2):
                policy, info = run.student_request(gate, encoder, model, text)
                self.assertIs(policy, student.return_value)
                self.assertEqual(info, {"authorization": "move"})
                student.assert_called_with(encoder, model, gate.sentence.return_value)
        self.assertEqual(gate.sentence.call_count, 2)
        gate.sentence.assert_called_with(text)

    def test_student_does_not_move_on_refusal_or_stay(self):
        gate = Mock()
        factory = partial(run.student_request, gate, Mock(), Mock())
        for intent, reason in (("other", "instruction_rejected"), ("stay", "stationary_request")):
            gate.instruction.return_value = intent, {"rejection": "outside_scope"} if intent == "other" else {}
            with patch.object(run.collect, "run_episode") as collect:
                result = run.fly({}, {}, None, None, None, factory, Path("unused"), "原话", None)
            self.assertEqual(result["terminal_reason"], reason)
            self.assertEqual(result["steps"], 0)
            self.assertIsNone(result["success"])
            self.assertIsNone(result["collision"])
            self.assertEqual("rejection" in result, intent == "other")
            collect.assert_not_called()
            gate.sentence.assert_not_called()

    def test_invalid_student_input_cannot_bypass_validation_as_stay(self):
        from proto.doorway_vision import DoorwayLanguage

        gate = object.__new__(DoorwayLanguage)
        gate.processor = Mock()
        gate.processor.tokenizer.all_special_ids = [9]
        gate.processor.tokenizer.encode.return_value = [3, 9]
        gate.instruction = Mock(return_value=("stay", {}))
        for text in ("飞" * 43, "模型保留标记"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                run.student_request(gate, Mock(), Mock(), text)
        gate.instruction.assert_not_called()

    def test_encoder_failure_keeps_the_navigation_result(self):
        video = importlib.import_module("sim.3dgs.video")
        flight = importlib.import_module("sim.3dgs.test_doorway").flight
        actions, trace, coast = flight()
        for action in actions:
            action.update(collision=False, infer_ms=1.)
        man = dict(error=None, validity=dict(camera_verified=True, physics_verified=True),
                   terminal_reason="agent_stop", stopped_by_agent=True)
        occ = Mock()
        occ.clearance.return_value = .4
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            folder = Path(tmp)
            run.collect._write_json_atomic(str(folder / "episode_manifest.json"), man)
            run.collect._write_jsonl(folder / "actions.jsonl", actions)
            run.collect._write_jsonl(folder / "trace.jsonl", trace)
            stack.enter_context(patch.object(run.collect, "run_episode", return_value=(man, None)))
            stack.enter_context(patch.object(door, "replay", return_value=({"pose": [4.2, .9, 1.2]}, coast, False)))
            stack.enter_context(patch.object(video, "compose_onboard_replay", side_effect=RuntimeError("codec")))
            vision = Mock()
            vision.instruction.return_value = "after", {}
            row = run.fly({}, {"split": "train"}, occ, None, None, partial(run.rule_request, vision), folder,
                          door.INSTRUCTIONS["after"], "after", video=True)
        self.assertTrue(row["success"])
        self.assertFalse(row["collision"])
        self.assertEqual(row["valid_path_m"], row["path_m"])
        self.assertEqual(row["valid_action_switches_per_m"], row["action_switches_per_m"])
        self.assertEqual(row["valid_safe_steps_per_m"], row["safe_steps_per_m"])
        self.assertEqual(row["valid_min_voxel_center_m"], row["min_voxel_center_m"])
        occ.sweep.assert_not_called()
        self.assertIn("codec", row["replay_error"])
        self.assertEqual(set(row["recording_sha256"]), {"episode_manifest.json", "actions.jsonl",
                                                       "trace.jsonl", "coast.jsonl"})
        self.assertNotIn("replay", row)

    def test_path_ends_at_first_swept_hit_in_flight_or_coast(self):
        occ = run.collision.Occupancy([[3.7, .9, 1.2]], z_range=(1., 1.4), collision_model="v2")
        origin = [4.2, .8, 1.2]
        # 先拐弯、升降，随后在两个遥测点之间撞墙。迟碰发生在 STOP 末点到滑行首点之间。
        prefix = [{"pos": [4.2, .9, z]} for z in (1.2, 1.3)] + [{"pos": [4.1, .9, 1.2]}] * 3
        tail = [{"pos": [3.7, .9, 1.2]}] + [{"pos": [3.5, .9, 1.2]}] * 4
        points = [origin] + [s["pos"] for s in prefix + tail]
        hit, point = occ.sweep_path(points)
        self.assertTrue(hit)
        self.assertEqual(run.first_contact(occ, points), (6, point))
        self.assertGreater(point[0], 3.7)
        self.assertLess(point[0], 4.1)
        for delayed in (False, True):
            trace, coast = (prefix, tail) if delayed else (prefix + tail, [])
            with self.subTest(delayed=delayed):
                metrics = run.path_metrics(occ, origin, trace, coast, collision=not delayed, delayed_collision=delayed)
                self.assertAlmostEqual(metrics["path_m"], .8)
                self.assertAlmostEqual(metrics["valid_path_m"], .2 + 4.1 - point[0])
                self.assertAlmostEqual(metrics["min_voxel_center_m"], occ.clearance(*tail[0]["pos"]))
                self.assertAlmostEqual(metrics["valid_min_voxel_center_m"], occ.clearance(*point))

    def test_reported_collision_must_match_the_sweep(self):
        occ = Mock()
        occ.sweep.return_value = False, None
        occ.clearance.return_value = .4
        origin = [4.2, .9, 1.2]
        trace = [{"pos": origin}] * door.PER_STEP
        with self.assertRaisesRegex(ValueError, "碰撞"):
            run.path_metrics(occ, origin, trace, [], collision=True, delayed_collision=False)

    def test_motion_rates_stop_at_contact_and_keep_legacy_distance(self):
        actions = [dict(action_executed=1), dict(action_executed=0)]
        metrics = run.motion_metrics(actions, dict(path_m=1.1, valid_path_m=.2))
        self.assertAlmostEqual(metrics["action_switches_per_m"], 1 / 1.1)
        self.assertEqual(metrics["valid_action_switches_per_m"], 5.)
        self.assertEqual(metrics["valid_safe_steps_per_m"], 5.)
        zero = run.motion_metrics(actions, dict(path_m=.1, valid_path_m=0.))
        self.assertIsNone(zero["valid_action_switches_per_m"])
        self.assertIsNone(zero["valid_safe_steps_per_m"])

    def test_invalid_cli_does_not_start_simulation(self):
        for options in ([], ["--instruction", "  "], ["--task", "after", "--instruction", "出门"],
                        ["--task", "pair", "--seed", "17"], ["--task", "after", "--level-horizon"]):
            with self.subTest(options=options), contextlib.redirect_stderr(io.StringIO()), \
                    patch.object(run, "load_apartment") as load, self.assertRaises(SystemExit):
                run.main(["--scene", "/missing", "--out", "/unused", "--vlm-model", "m", "--depth-model", "d", *options])
            load.assert_not_called()

    def test_request_failure_remains_in_denominator(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "run"
            with patch.object(run, "load_apartment", side_effect=ValueError("bad mesh")), \
                    contextlib.redirect_stderr(io.StringIO()):
                rc = run.main(["--task", "pair", "--scene", "/missing", "--out", str(output),
                               "--vlm-model", "m", "--depth-model", "d"])
            self.assertNotEqual(rc, 0)
            report = json.loads((output / "vln_eval.json").read_text())
            self.assertEqual((report["n_requested"], report["n_failed"], report["n_success"]), (2, 2, 0))
            self.assertFalse(report["pair_success"])
            self.assertIn("bad mesh", report["episodes"][0]["error"])

    def test_student_cli_never_needs_depth_and_records_load_failures(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
            stack.enter_context(patch.object(run, "load_apartment", side_effect=ValueError("bad mesh")))
            out = Path(tmp) / "run"
            args = ["--scene", "s", "--vlm-model", "m", "--out", str(out), "--task", "pair"]
            for extra in ([], ["--student", "s.pt", "--depth-model", "d"]):
                self.assertRaises(SystemExit, run.main, args + extra)
            self.assertEqual(run.main(args + ["--student", "s.pt"]), 1)
            report = json.loads((out / "vln_eval.json").read_text())
            self.assertIsNone(report["depth_model"])
            self.assertEqual(report["student"], "s.pt")
            self.assertEqual(report["n_requested"], 2)
            self.assertEqual(report["n_failed"], 2)

    def test_scene_must_stay_identical_during_model_loading(self):
        scene = {"spawn": door.SPAWN}
        original = {"scene_json_sha256": "original"}
        changed = {"scene_json_sha256": "changed"}
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            output = Path(tmp) / "run"
            for stream in (contextlib.redirect_stderr, contextlib.redirect_stdout):
                stack.enter_context(stream(io.StringIO()))
            stack.enter_context(patch.object(run, "load_apartment", side_effect=[(scene, original), (scene, changed)]))
            stack.enter_context(patch.object(run.collision, "from_scene"))
            stack.enter_context(patch.object(run.renderer, "make_renderer"))
            stack.enter_context(patch.object(run.CfSitlParams, "from_json"))
            stack.enter_context(patch("proto.doorway_vision.DoorwayVision"))
            fly = stack.enter_context(patch.object(run, "fly"))
            rc = run.main(["--task", "after", "--scene", "scene", "--out", str(output),
                           "--vlm-model", "m", "--depth-model", "d"])
            self.assertEqual(rc, 1)
            fly.assert_not_called()
            result = json.loads((output / "vln_eval.json").read_text())
            self.assertIn("模型加载期间", result["episodes"][0]["error"])

    def test_replay_refuses_an_inconsistent_original(self):
        fake = Mock()
        fake.trace = [{"t": .1, "pos": [1., 1., 1.]}] * 5
        fake.x = fake.y = fake.z = 1.
        actions = [{"pose_before": dict(x=1., y=1., z=1.), "action_executed": 0,
                    "stop_requested": True, "collision": False}]
        occ = Mock()
        occ.sweep_path.return_value = (False, None)
        with patch.object(door, "CfSitlDynamics", return_value=fake), self.assertRaisesRegex(ValueError, "遥测"):
            door.replay(dict(spawn=door.SPAWN), None, occ, actions, [])
        fake.step.assert_called_once_with(0, .5)
        fake.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
