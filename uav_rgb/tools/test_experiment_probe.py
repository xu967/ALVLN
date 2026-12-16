#!/usr/bin/env python3
"""tools/experiment_probe.py 的单测。只读写临时目录。

  .venv-tools/bin/python tools/test_experiment_probe.py
"""
import importlib
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
probe = importlib.import_module("tools.experiment_probe")


def write(path, text=""):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


class DoneTests(unittest.TestCase):
    def test_wait_keeps_the_receipt_that_ended_the_wait(self):
        receipt = {"rc": 0, "raw": "rc=0", "finished_at": None}
        with tempfile.TemporaryDirectory() as root:
            with patch.object(probe, "read_done", side_effect=[receipt, None]) as read:
                result = probe.wait(root, timeout_min=1, interval_s=0)
            self.assertEqual(result["done"], receipt)
            read.assert_called_once_with(root)

    def test_find_new_accepts_nested_reports_outside_status_layout(self):
        with tempfile.TemporaryDirectory() as root:
            experiment = os.path.join(root, "run")
            write(os.path.join(experiment, "DONE"), "rc=0")
            write(os.path.join(experiment, "fold", "arm", "group", "vln_eval.json"))
            self.assertEqual(probe.find_new(root, os.path.join(root, ".since")), [probe.status(experiment)])

    def test_done_is_parsed_or_absent(self):
        with tempfile.TemporaryDirectory() as root:
            self.assertIsNone(probe.read_done(root))
            write(os.path.join(root, "DONE"), "rc=0 finished_at=2026-12-02T03:57:11+0800 elapsed_s=2187.07\n")
            self.assertEqual(probe.read_done(root)["rc"], 0)
            self.assertEqual(probe.read_done(root)["finished_at"], "2026-12-02T03:57:11+0800")
            write(os.path.join(root, "DONE"), "rc=1 completed=2026-11-21T18:21:30+08:00 error=stage failed\n")
            self.assertEqual(probe.read_done(root)["rc"], 1)
            self.assertIsNone(probe.read_done(root)["finished_at"])
            write(os.path.join(root, "DONE"), "乱写的\n")
            self.assertIsNone(probe.read_done(root)["rc"])

    def test_reports_lists_arms_and_groups(self):
        with tempfile.TemporaryDirectory() as root:
            write(os.path.join(root, "locator", "fresh", "vln_eval.json"), "{}")
            write(os.path.join(root, "locator", "pairs", "vln_eval.json"), "{}")
            write(os.path.join(root, "teacher", "fresh", "vln_eval.json"), "{}")
            write(os.path.join(root, "locator", "seen_test", "episodes.jsonl"), "")
            self.assertEqual(probe.reports(root), [("locator", "fresh"), ("locator", "pairs"), ("teacher", "fresh")])
            summary = probe.status(root)
            self.assertEqual((summary["reports"], summary["arms"], summary["groups"]), (3, ["locator", "teacher"], ["fresh", "pairs"]))

    def test_new_reports_the_outer_experiment_once_and_respects_markers(self):
        with tempfile.TemporaryDirectory() as root:
            since = os.path.join(root, ".since")
            write(since)
            os.utime(since, (50, 50))
            experiment = os.path.join(root, "exp-x")
            write(os.path.join(experiment, "seed0", "locator", "fresh", "vln_eval.json"), "{}")
            write(os.path.join(experiment, "seed0", "DONE"), "rc=0 finished_at=2026-12-02T03:00:00+0800\n")
            os.utime(os.path.join(experiment, "seed0", "DONE"), (100, 100))
            self.assertEqual([os.path.basename(item["dir"]) for item in probe.find_new(root, since)], ["seed0"])
            write(os.path.join(experiment, "DONE"), "rc=0 finished_at=2026-12-02T04:00:00+0800\n")
            os.utime(os.path.join(experiment, "DONE"), (200, 200))
            self.assertEqual([os.path.basename(item["dir"]) for item in probe.find_new(root, since)], ["exp-x"])
            write(os.path.join(experiment, "AI_HANDLED"), "handled\n")
            self.assertEqual(probe.find_new(root, since), [])
            # 父目录旧、新种子新：父目录是上一轮的（基线在它之后），种子这一次要报出来。
            os.remove(os.path.join(experiment, "AI_HANDLED"))
            os.utime(os.path.join(experiment, "DONE"), (100, 100))
            os.utime(os.path.join(experiment, "seed0", "DONE"), (200, 200))
            os.utime(since, (150, 150))
            self.assertEqual([os.path.basename(item["dir"]) for item in probe.find_new(root, since)], ["seed0"])

    def test_plain_done_without_reports_is_not_an_experiment(self):
        """门禁日志（tmp/check-*）也写 DONE，但没有 vln_eval.json，不能当实验报给探针。"""
        with tempfile.TemporaryDirectory() as root:
            since = os.path.join(root, ".since")
            write(since)
            os.utime(since, (50, 50))
            write(os.path.join(root, "tmp", "check-x", "DONE"), "rc=0 finished_at=2026-12-02T07:00:00+0800\n")
            os.utime(os.path.join(root, "tmp", "check-x", "DONE"), (100, 100))
            self.assertEqual(probe.find_new(root, since), [])


if __name__ == "__main__":
    unittest.main()
