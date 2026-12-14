"""独立入口不能借用航线、旧碰撞网格或隐含真值稳像。"""
import contextlib
import importlib
import io
import json
from pathlib import Path
import tempfile
import unittest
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
            row = run.fly({}, {}, None, None, None, vision, Path("unused"), "出门再飞两米", None)
        collect.assert_not_called()
        self.assertEqual(row["terminal_reason"], "instruction_rejected")
        self.assertEqual(row["rejection"], "unsupported_distance")
        self.assertIsNone(row["success"])
        self.assertIsNone(row["collision"])
        self.assertEqual(row["steps"], 0)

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
            run.collect._write_jsonl(folder / "actions.jsonl", actions)
            run.collect._write_jsonl(folder / "trace.jsonl", trace)
            stack.enter_context(patch.object(run.collect, "run_episode", return_value=(man, None)))
            stack.enter_context(patch.object(door, "replay", return_value=({"pose": [4.2, .9, 1.2]}, coast, False)))
            stack.enter_context(patch.object(video, "compose_onboard_replay", side_effect=RuntimeError("codec")))
            vision = Mock()
            vision.instruction.return_value = "after", {}
            row = run.fly({}, {"split": "train"}, occ, None, None, vision, folder,
                          door.INSTRUCTIONS["after"], "after", video=True)
        self.assertTrue(row["success"])
        self.assertFalse(row["collision"])
        self.assertIn("codec", row["replay_error"])
        self.assertNotIn("replay", row)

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
