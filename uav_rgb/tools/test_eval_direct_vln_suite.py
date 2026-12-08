#!/usr/bin/env python3
"""tools/eval_direct_vln_suite.py 的单测：单子任务失败必须被隔离，不中止并行评测。

  python3 tools/test_eval_direct_vln_suite.py
"""
import importlib
import os
import sys
import unittest
from pathlib import Path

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


if __name__ == "__main__":
    unittest.main()
