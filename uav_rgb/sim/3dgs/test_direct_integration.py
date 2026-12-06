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


if __name__ == "__main__":
    unittest.main()
