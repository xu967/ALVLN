#!/usr/bin/env python3
"""tools/eval_direct_vln_suite.py 的单测：单子任务失败必须被隔离，不中止并行评测。

  python3 tools/test_eval_direct_vln_suite.py
"""
import contextlib
import importlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ev = importlib.import_module("tools.eval_direct_vln_suite")


class SafeJobTest(unittest.TestCase):
    def setUp(self):
        self._orig = ev._run_single_eval_job
        self.job = ("armA", "benchB", "/ckpt/best.pt", ["--limit", "1"],
                    Path("/tmp/eval-out"), "zero", ["--blind-rgb"])

    def tearDown(self):
        ev._run_single_eval_job = self._orig

    def test_failure_is_captured_not_raised(self):
        def boom(job):
            raise RuntimeError("closed-loop boom")
        ev._run_single_eval_job = boom
        row = ev._run_single_eval_job_safe(self.job)
        self.assertEqual(row["error"], "RuntimeError: closed-loop boom")
        self.assertEqual((row["arm"], row["benchmark"]), ("armA", "benchB"))
        self.assertEqual(row["counterfactual"], "zero")
        self.assertTrue(row["blind_rgb"])
        self.assertEqual(row["out_dir"], "/tmp/eval-out/armA/benchB")

    def test_success_passes_through(self):
        sentinel = {"arm": "armA", "benchmark": "benchB", "ok": True}
        ev._run_single_eval_job = lambda job: sentinel
        self.assertIs(ev._run_single_eval_job_safe(self.job), sentinel)


class SameStartSuiteTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.pairs = self.root / "pairs"
        self.out = self.root / "eval"
        env = patch.dict(os.environ, UAVRGB_PAIRS_DATA=str(self.pairs))
        env.start()
        self.addCleanup(env.stop)
        self.flags = ev.build_eval_benchmarks()["same_start_pairs"]
        self.args = ["--suite-dir", str(self.root), "--out", str(self.out), "--arms", "demo", "--benchmarks"]

    def test_one_complete_pair_group_and_no_legacy_alias(self):
        self.assertNotIn("--limit", self.flags)
        self.assertEqual(ev._pair_scene_paths(self.flags),
                         [str(self.pairs / name / "scene.json") for name in ev.ALL_DEV_APARTMENTS])
        self.assertNotIn("pairs_20", ev.build_extended_benchmarks())
        error = io.StringIO()
        with contextlib.redirect_stderr(error), self.assertRaises(SystemExit):
            ev.main([*self.args, "pairs_20"])
        self.assertIn("pairs_20 已停用", error.getvalue())

    def test_missing_and_legacy_pair_scenes_are_rejected_before_flight(self):
        with self.assertRaisesRegex(SystemExit, "缺失"):
            ev.main([*self.args, "same_start_pairs"])
        path = Path(ev._pair_scene_paths(self.flags)[0])
        path.parent.mkdir(parents=True)
        path.write_text("{}")
        with self.assertRaisesRegex(SystemExit, "same_start.v3"):
            ev.main([*self.args, "same_start_pairs"])

    def _cached_results(self):
        scene_paths = ev._pair_scene_paths(self.flags)
        rows = []
        for name in scene_paths:
            path = Path(name)
            path.parent.mkdir(parents=True)
            routes = [{"name": f"p00_{side}", "waypoint": {"x": x, "y": 0.0}}
                      for side, x in (("own", -4), ("other", 4))]
            scene = {"name": path.parent.name, "pair_protocol": "same_start.v3",
                     "routes": routes, "reach_radius_m": 1.0}
            path.write_text(json.dumps(scene))
            rows.extend({"scene": scene["name"], "route_name": r["name"], "collision": True,
                         "success": False, "stopped": False} for r in routes)
        cache = self.out / "demo" / "same_start_pairs"
        cache.mkdir(parents=True)
        report = {"scenes": scene_paths, "requests": rows, "failures": [], "overall": {"n_requested": len(rows)}}
        (cache / "vln_eval.json").write_text(json.dumps(report))
        (cache / "episodes.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        return cache

    def test_scores_selected_group_and_propagates_a_broken_manifest(self):
        cache = self._cached_results()
        args = [*self.args, "same_start_pairs"]
        summary_path = self.out / "closed_loop_summary.json"
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(ev.main(args), 0)
        summary = json.loads(summary_path.read_text())
        self.assertIn("same_start_pairs_score_table", summary)
        self.assertEqual(summary["failures"], {})
        (cache / "episodes.jsonl").write_text("")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(ev.main(args), 1)
        summary = json.loads(summary_path.read_text())
        self.assertNotIn("same_start_pairs_score_table", summary)
        self.assertIn("pair_scoring", summary["failures"])
        self.assertIn("rc=1", (self.out / "DONE").read_text())

    def test_cached_legacy_report_is_not_reused(self):
        cache = self._cached_results()
        (cache / "vln_eval.json").write_text("{}")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(ev.main([*self.args, "same_start_pairs"]), 1)
        summary = json.loads((self.out / "closed_loop_summary.json").read_text())
        self.assertIn("任务清单缺失", summary["failures"]["demo"]["same_start_pairs"])


if __name__ == "__main__":
    unittest.main()
