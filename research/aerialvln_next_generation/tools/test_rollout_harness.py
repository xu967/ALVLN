#!/usr/bin/env python3
"""Synthetic contract tests for the mock rollout harness."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eval_metrics as em  # noqa: E402
import rollout_harness as rh  # noqa: E402


def main():
    for goal in ([10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [-10.0, 0.0, 0.0]):
        pred = rh.run_episode(rh.OraclePolicy(), goal, max_steps=30)
        assert pred["stopped"] and pred["ended"] and not pred["collision"]
        gt = {"episode_id": pred["episode_id"], "goals": [{"position": goal}],
              "reference_path": [[0.0, 0.0, 0.0], goal]}
        metrics = em.episode_metrics(gt, pred)
        assert metrics["sr"] == 1 and metrics["osr"] == 1, metrics

    pred = rh.run_episode(rh.ForwardPolicy(), [10.0, 0.0, 0.0], max_steps=10)
    assert not pred["stopped"] and pred["ended"], pred

    pred = rh.run_episode(rh.RandomPolicy(seed=0), [10.0, 0.0, 0.0], max_steps=10, seed=0)
    assert pred["ended"]
    assert len(pred["positions"]) in (len(pred["actions"]), len(pred["actions"]) + 1)
    print("test_rollout_harness: OK")


if __name__ == "__main__":
    main()
