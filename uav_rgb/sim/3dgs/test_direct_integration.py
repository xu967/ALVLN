#!/usr/bin/env python3
"""CPU 集成测试：DirectDinoEpisodePolicy 与 run_vln 端到端参数契约。"""
import contextlib
import importlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
run = importlib.import_module("sim.3dgs.run_vln")
fixtures = importlib.import_module("sim.3dgs.test_teacher_clearance")


class _StubAdapter:
    def __init__(self, steps):
        self._steps = list(steps)
        self._idx = 0
        self.trace = []
        self.reset_calls = 0

    def reset(self):
        self._idx = 0
        self.trace = []
        self.reset_calls += 1

    def step(self, _rgb, instruction):
        item = self._steps[self._idx]
        self._idx += 1
        self.trace.append({"step": len(self.trace), "instruction_len": len(instruction)})
        return SimpleNamespace(**item)


class TestDirectIntegration(unittest.TestCase):
    def test_direct_dino_cli_validates_checkpoint_and_flags_before_gpu_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "best.pt"
            ckpt.write_bytes(b"ckpt")
            cases = [
                (["--policy", "direct_dino", "--scene", "/no", "--out", "/no"], "--ckpt"),
                (["--policy", "direct_dino", "--scene", "/no", "--ckpt", str(ckpt), "--grounder", "vlm", "--out", "/no"],
                 "grounder=none"),
                (["--policy", "direct_dino", "--scene", "/no", "--ckpt", str(ckpt), "--stop-mode", "legacy-safe", "--out", "/no"],
                 "explicit"),
                (["--policy", "direct_dino", "--scene", "/no", "--ckpt", str(ckpt), "--collect", "--counterfactual", "zero", "--out", "/no"],
                 "--collect requires --counterfactual correct"),
                (["--policy", "teacher", "--direct-dino-trace", "--scene", "/no", "--out", "/no"],
                 "only applies to --policy direct_dino"),
            ]
            for argv, expected in cases:
                err = io.StringIO()
                with self.subTest(expected=expected), contextlib.redirect_stderr(err), \
                        patch.object(run.scene_mod, "load_scene") as load_scene, \
                        self.assertRaises(SystemExit) as cm:
                    run.main(argv)
                self.assertEqual(cm.exception.code, 2)
                self.assertIn(expected, err.getvalue())
                load_scene.assert_not_called()

    def test_direct_dino_episode_policy_executes_actions_stop_and_invalid(self):
        for terminal in ("task_stop", "invalid"):
            with self.subTest(terminal=terminal), tempfile.TemporaryDirectory() as tmp:
                scene, renderer, occ, params, identity = fixtures._mock_env(tmp)
                seq = [
                    {"kind": "action", "action_code": 1, "stop_requested": False, "stop_prob": 0.1, "latency_ms": 1.0, "reason": None},
                    {"kind": "action", "action_code": 2, "stop_requested": False, "stop_prob": 0.2, "latency_ms": 1.0, "reason": None},
                    {"kind": terminal, "action_code": 0 if terminal == "task_stop" else None,
                     "stop_requested": terminal == "task_stop", "stop_prob": 0.85, "latency_ms": 1.0, "reason": "bad_frame"},
                ]
                adapter = _StubAdapter(seq)
                policy = run.DirectDinoEpisodePolicy(adapter, "fly forward and stop")
                self.assertEqual(adapter.reset_calls, 1)
                out_dir = Path(tmp) / "episode"
                if terminal == "task_stop":
                    man, error = run.collect_3dgs.run_episode(
                        scene, str(out_dir), renderer, occ, params, policy, 10, 0.5,
                        split=identity["split"], identity=identity, stop_on_request=True)
                    self.assertTrue(man["stopped_by_agent"])
                    self.assertIsNone(error)
                    acts = [json.loads(x)["action_executed"] for x in (out_dir / "actions.jsonl").read_text().splitlines()]
                    self.assertEqual(acts, [1, 2, 0])
                    self.assertAlmostEqual(policy.last_decision["stop_prob"], 0.85)
                else:
                    with self.assertRaisesRegex(RuntimeError, "bad_frame"):
                        run.collect_3dgs.run_episode(
                            scene, str(out_dir), renderer, occ, params, policy, 10, 0.5,
                            split=identity["split"], identity=identity, stop_on_request=True)

    def test_direct_dino_dagger_policy_rescues_corner_vetoes_false_stop_and_labels_goal(self):
        import random

        class _StubExpert:
            planner_name = "astar_occ"
            version = "uavrgb.teacher_occ.v5"
            tol = 12.0
            clearance = "braking"
            stop_radius = 0.85

            def __init__(self):
                self.n_plan_fail = 0
                self.step_i = 0
                self.stop_requested = False
                self.last_bearing_bin = 0
                self.last_near_goal = 0
                self.last_branch = "forward"

            def reset(self):
                self.step_i = 0
                self.stop_requested = False

            def __call__(self, _rgb, _depth, _state):
                plan = [
                    (1, False, "forward", 0, 0),
                    (2, False, "turn_blocked", 2, 0),
                    (2, False, "turn_err", 1, 0),
                    (0, True, "stop", 0, 1),
                ]
                act, stop_req, branch, bb, ng = plan[self.step_i]
                self.step_i += 1
                self.stop_requested = stop_req
                self.last_branch = branch
                self.last_bearing_bin = bb
                self.last_near_goal = ng
                return act, 0.1

        with tempfile.TemporaryDirectory() as tmp:
            scene, renderer, occ, params, identity = fixtures._mock_env(tmp)
            seq = [
                {"kind": "action", "action_code": 1, "stop_requested": False, "stop_prob": 0.05, "latency_ms": 1.0, "reason": None},
                {"kind": "action", "action_code": 1, "stop_requested": False, "stop_prob": 0.08, "latency_ms": 1.0, "reason": None},
                {"kind": "task_stop", "action_code": 0, "stop_requested": True, "stop_prob": 0.61, "latency_ms": 1.0, "reason": None},
                {"kind": "action", "action_code": 1, "stop_requested": False, "stop_prob": 0.35, "latency_ms": 1.0, "reason": None},
            ]
            adapter = _StubAdapter(seq)
            adapter._stop_streak = 1
            direct_ep = run.DirectDinoEpisodePolicy(adapter, "turn left around corner and stop")
            dagger = run.DirectDinoDaggerPolicy(direct_ep, _StubExpert(), beta=0.0, rng=random.Random(0), occ=None)
            out_dir = Path(tmp) / "dagger_ep"
            man, error = run.collect_3dgs.run_episode(
                scene, str(out_dir), renderer, occ, params, dagger, 10, 0.5,
                split=identity["split"], identity=identity, stop_on_request=True,
                truncate_on_collision=True,
                dagger={"executed_by": "direct_dino", "dagger_round": 2, "beta": 0.0})
            self.assertIsNone(error)
            self.assertTrue(man["stopped_by_agent"])
            self.assertEqual(man["executed_by"], "direct_dino")
            rows = [json.loads(x) for x in (out_dir / "actions.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 4)
            self.assertEqual([r["action_executed"] for r in rows], [1, 2, 2, 0])
            self.assertEqual([r["action_expert"] for r in rows], [1, 2, 2, 0])
            self.assertEqual([r["stop_expert"] for r in rows], [False, False, False, True])
            self.assertEqual(rows[1]["action_intervention"], "dagger_corner_rescue")
            self.assertEqual(rows[2]["action_intervention"], "dagger_veto_premature_stop")
            self.assertEqual(rows[3]["action_intervention"], "dagger_goal_stop")
            for act_c in (2, 2, 3, 3, 2, 2):
                dagger.note_executed(act_c)
            self.assertGreaterEqual(dagger._osc_streak, 2)

    def test_onboard_student_policy_crops_4_3_and_passes_zero_privilege(self):
        import numpy as np

        class _FakeStudentProc:
            prev_dim = 15
            last_stop_requested = False
            last_depth_sectors = (1.8, 1.4, 0.9)
            last_near_obs_prob = 0.12

            def __init__(self):
                self.seen_sizes = []
                self.seen_kw = []

            def validate_inputs(self, _cond):
                return {"status": "ok"}

            def reset(self):
                pass

            def act(self, msg, **kw):
                self.seen_sizes.append((msg["width"], msg["height"]))
                self.seen_kw.append(kw)
                return 1, 0.4, [0.05, 0.80, 0.10, 0.05]

        adapter = _StubAdapter([
            {"kind": "action", "action_code": 2, "stop_requested": False, "stop_prob": 0.12, "latency_ms": 1.5, "reason": None},
            {"kind": "task_stop", "action_code": 0, "stop_requested": True, "stop_prob": 0.88, "latency_ms": 1.5, "reason": None},
        ])
        adapter.last_subgoal_bin = 1
        adapter.last_near_goal = 0
        fake_stu = _FakeStudentProc()
        policy = run.DirectDinoOnboardStudentPolicy(adapter, fake_stu, "place towel on sofa")
        rgb_sq = np.full((640, 640, 3), 120, dtype=np.uint8)
        act0, _ms0 = policy(rgb_sq, "FORBIDDEN_DEPTH", "FORBIDDEN_STATE")
        self.assertEqual(act0, 1)
        self.assertFalse(policy.stop_requested)
        self.assertEqual(fake_stu.seen_sizes[0], (640, 480))
        self.assertEqual(fake_stu.seen_kw[0], {"prev_action": 0, "bearing_bin": 1, "near_goal": 0})
        act1, _ms1 = policy(rgb_sq, "FORBIDDEN_DEPTH", "FORBIDDEN_STATE")
        self.assertEqual(act1, 0)
        self.assertTrue(policy.stop_requested)

    def test_onboard_student_vetoes_blind_stop_and_supports_blind_rgb_and_arc_turn(self):
        import numpy as np

        class _PrematureStopStudentProc:
            prev_dim = 15
            last_stop_requested = True
            last_depth_sectors = (1.6, 1.8, 1.5)
            last_near_obs_prob = 0.05

            def __init__(self):
                self.seen_max = []
                self.seen_prev = []

            def validate_inputs(self, _cond):
                return {"status": "ok"}

            def reset(self):
                pass

            def act(self, msg, **kw):
                import base64
                raw = base64.b64decode(msg["data"]) if isinstance(msg["data"], str) else bytes(msg["data"])
                self.seen_max.append(int(max(raw)))
                self.seen_prev.append(kw["prev_action"])
                return 2, 0.3, [0.05, 0.15, 0.75, 0.05]

        adapter = _StubAdapter([
            {"kind": "action", "action_code": 2, "stop_requested": False, "stop_prob": 0.08, "latency_ms": 1.0, "reason": None},
            {"kind": "action", "action_code": 2, "stop_requested": False, "stop_prob": 0.10, "latency_ms": 1.0, "reason": None},
        ])
        adapter.last_subgoal_bin = 1
        adapter.last_near_goal = 0
        stu = _PrematureStopStudentProc()
        policy = run.DirectDinoOnboardStudentPolicy(
            adapter, stu, "fly to armchair",
            rgb_transform=lambda img: np.zeros_like(img), arc_turn=True)
        rgb_sq = np.full((640, 640, 3), 200, dtype=np.uint8)
        act0, _ = policy(rgb_sq, None, None)
        self.assertFalse(policy.stop_requested)
        self.assertEqual(act0, 4)
        self.assertEqual(stu.seen_max[0], 0)
        policy.note_executed(act0)
        act1, _ = policy(rgb_sq, None, None)
        self.assertEqual(stu.seen_prev[1], 2)
        self.assertEqual(act1, 4)


if __name__ == "__main__":
    unittest.main()
