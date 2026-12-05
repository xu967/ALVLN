#!/usr/bin/env python3
"""Synthetic tests for airvln_adapter.py. Does not import AirSim."""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import airvln_adapter as aa  # noqa: E402
import eval_metrics as em  # noqa: E402


def episode():
    return {
        "episode_id": "e1",
        "trajectory_id": "t1",
        "scene_id": 1,
        "start_position": [0.0, 0.0, 0.0],
        "start_rotation": [1.0, 0.0, 0.0, 0.0],
        "instruction": {"instruction_text": "go forward and stop"},
        "goals": [{"position": [10.0, 0.0, 0.0]}],
        "reference_path": [[0.0, 0.0, 0.0, 0, 0, 0], [5.0, 0.0, 0.0, 0, 0, 0],
                           [10.0, 0.0, 0.0, 0, 0, 0]],
        "actions": [1, 1, 0],
    }


def main():
    # Yaw extraction and the four lateral/vertical signs.
    assert abs(aa.yaw_from_quaternion(1.0, 0.0, 0.0, 0.0)) < 1e-9
    p = [0.0, 0.0, 0.0, 0.0]
    assert aa.apply_action(p, 1) == [5.0, 0.0, 0.0, 0.0]
    assert aa.apply_action(p, 6) == [0.0, -5.0, 0.0, 0.0]
    assert aa.apply_action(p, 7) == [0.0, 5.0, 0.0, 0.0]
    assert aa.apply_action(p, 4) == [0.0, 0.0, -2.0, 0.0]
    assert aa.apply_action(p, 5) == [0.0, 0.0, 2.0, 0.0]
    assert abs(aa.apply_action(p, 2)[3] + aa.TURN_RAD) < 1e-12
    assert abs(aa.apply_action(p, 3)[3] - aa.TURN_RAD) < 1e-12

    # Replay must reproduce the annotation exactly.
    backend = aa.DryRunBackend()
    pred = aa.run_episode(episode(), backend, aa.ReplayPolicy(episode()["actions"]), max_steps=10)
    assert pred["stopped"] and pred["ended"] and pred["positions"][-1] == [10.0, 0.0, 0.0]
    metrics = em.episode_metrics(episode(), pred)
    assert metrics["sr"] == 1 and metrics["ne"] == 0

    # Diagnostic oracle also stops at the goal.
    backend = aa.DryRunBackend()
    pred = aa.run_episode(episode(), backend, aa.GoalOraclePolicy([10.0, 0.0, 0.0]), max_steps=20)
    assert pred["stopped"] and pred["ended"]
    assert em.episode_metrics(episode(), pred)["sr"] == 1

    # Random policy ends by budget without crashing.
    backend = aa.DryRunBackend()
    pred = aa.run_episode(episode(), backend, aa.RandomPolicy(seed=0), max_steps=5)
    assert pred["ended"] and not pred["stopped"]
    assert len(pred["positions"]) == len(pred["actions"]) + 1
    print("test_airvln_adapter: OK")


if __name__ == "__main__":
    main()
