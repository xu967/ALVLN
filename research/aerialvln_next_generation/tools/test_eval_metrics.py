#!/usr/bin/env python3
"""Synthetic tests for eval_metrics.py. No simulator or real data needed."""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
METRICS = os.path.join(HERE, "eval_metrics.py")
sys.path.insert(0, HERE)
import eval_metrics as em  # noqa: E402


def gt(eid="e1"):
    return {
        "episode_id": eid,
        "goals": [{"position": [10.0, 0.0, 0.0]}],
        "reference_path": [[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
    }


def perfect():
    return {
        "episode_id": "e1",
        "positions": [[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
        "actions": [1, 1, 0],
        "stopped": True,
        "ended": True,
        "collision": False,
    }


def main():
    r = em.episode_metrics(gt(), perfect())
    assert r["sr"] == 1 and r["osr"] == 1 and r["ne"] == 0
    assert abs(r["ndtw"] - 1.0) < 1e-9 and abs(r["sdtw"] - 1.0) < 1e-9
    assert abs(r["spl_gt_path"] - 1.0) < 1e-9 and abs(r["cls"] - 1.0) < 1e-9
    assert r["success_strict"] == 1

    # Short trajectory entering 20m circle early must have SPL <= 1.0 (fixes SPL > 1 bug).
    short_hit = perfect()
    short_hit["positions"] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    r_short = em.episode_metrics(gt(), short_hit)
    assert r_short["success_official"] == 1 and 0.0 < r_short["spl_gt_path"] <= 1.0

    far = perfect()
    far["positions"] = [[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [40.0, 0.0, 0.0]]
    r = em.episode_metrics(gt(), far)
    assert r["sr"] == 0 and r["osr"] == 1 and r["ne"] == 30

    collision = perfect()
    collision.update({"stopped": False, "collision": True, "ended": True})
    r = em.episode_metrics(gt(), collision)
    assert r["success_official"] == 1 and r["success_deployment"] == 0

    timeout = perfect()
    timeout.update({"stopped": False, "collision": False, "ended": True})
    r = em.episode_metrics(gt(), timeout)
    assert r["success_official"] == 1 and r["success_paper_stop"] == 0

    empty = {"episode_id": "e1", "positions": [], "actions": [], "stopped": False, "ended": False}
    r = em.episode_metrics(gt(), empty)
    assert r["scored"] is False and r["sr"] == 0

    # Aggregate: one perfect + one missing => SR 0.5, denominator 2.
    with tempfile.TemporaryDirectory() as tmp:
        gt_path = os.path.join(tmp, "gt.json")
        with open(gt_path, "w") as handle:
            json.dump({"episodes": [gt("e1"), gt("e2")]}, handle)
        pred_path = os.path.join(tmp, "pred.jsonl")
        with open(pred_path, "w") as handle:
            handle.write(json.dumps(perfect()) + "\n")
        out_path = os.path.join(tmp, "out.json")
        result = subprocess.run(
            [sys.executable, "-I", METRICS, "--gt", gt_path, "--pred", pred_path, "--out", out_path],
            text=True, capture_output=True,
        )
        assert result.returncode == 1, result.stdout + result.stderr
        summary = json.load(open(out_path))
        assert summary["requested"] == 2 and summary["scored"] == 1 and summary["missing"] == 1
        assert summary["sr"] == 0.5 and summary["sr_scored"] == 1.0

    print("test_eval_metrics: OK")


if __name__ == "__main__":
    main()
