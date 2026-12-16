#!/usr/bin/env python3
"""tools/closed_loop_report.py 的单测。只读写临时目录里的小文件。

  .venv-tools/bin/python tools/test_closed_loop_report.py
"""
import contextlib
import importlib
import io
import json
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
report = importlib.import_module("tools.closed_loop_report")


def write_json(path, doc):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f)


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(row) + "\n" for row in rows)


class TableTests(unittest.TestCase):
    def test_cell_shows_mean_and_range_across_seeds(self):
        self.assertEqual(report.cell([None, None]), "–")
        self.assertEqual(report.cell([0.625, None]), "0.625")
        self.assertEqual(report.cell([0.5, 0.75, 0.25]), "0.500（0.250–0.750）")

    def test_table_reads_once_per_call_and_sees_rewritten_reports(self):
        with tempfile.TemporaryDirectory() as root:
            path = f"{root}/locator/fresh/vln_eval.json"
            for score in (0.25, 0.75):
                write_json(path, {"overall": {"n": 4, "sr": score}})
                output = io.StringIO()
                with patch.object(report, "read_json", wraps=report.read_json) as read, contextlib.redirect_stdout(output):
                    report.table(SimpleNamespace(run=[root]))
                read.assert_called_once_with(path)
                self.assertIn(f"{score:.3f}", output.getvalue())

    def test_table_lists_only_the_arms_and_groups_that_flew(self):
        with tempfile.TemporaryDirectory() as root:
            for seed, sr in ((0, 0.6), (1, 0.7)):
                write_json(f"{root}/seed{seed}/locator/fresh/vln_eval.json", {"overall": {"n": 60, "sr": sr}})
                write_json(f"{root}/seed{seed}/locator/pairs/vln_eval.json", {"overall": {"n": 4, "sr": 0.5}, "failures": []})
                write_jsonl(f"{root}/seed{seed}/locator/pairs/episodes.jsonl",
                            [{"scene": "s", "route_name": "p00_own", "success": True},
                             {"scene": "s", "route_name": "p00_other", "success": True},
                             {"scene": "s", "route_name": "p01_own", "success": True},
                             {"scene": "s", "route_name": "p01_other", "success": seed == 1}])
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                report.print_table([f"{root}/seed0", f"{root}/seed1"], "sr")
        lines = out.getvalue().splitlines()
        row = next(line for line in lines if "定位罗盘" in line)
        self.assertEqual([cell.strip() for cell in row.split("|")[2:-1]],
                         ["0.650（0.600–0.700）", "0.500（0.500–0.500）", "0.750（0.500–1.000）"])
        self.assertFalse(any("教师" in line for line in lines), "没跑过的臂不出行")
        head = next(line for line in lines if line.startswith("| 臂"))
        self.assertIn("第 26–40 条航线 (60)", head)
        self.assertNotIn("后 3 个场地", head, "没跑过的组不出列")

    def test_table_rejects_changed_protocol_or_requests(self):
        with tempfile.TemporaryDirectory() as run:
            doc = {"grounder": "locator", "collision_model": "v2", "locator_protocol": "train25.v1",
                   "requests": [{"key": "s/tr1", "seed": 1}], "overall": {"n_requested": 2, "n": 1, "sr": 0.5}}
            write_json(f"{run}/locator_x3c/fresh/vln_eval.json", doc)
            path = f"{run}/locator_x3d/fresh/vln_eval.json"
            write_json(path, doc)
            report.check_protocols([run])
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                report.print_table([run], "sr")
            self.assertIn("X3-D", out.getvalue())
            self.assertIn("第 26–40 条航线 (2)", out.getvalue())
            for change in ({"collision_model": "v1"}, {"locator_protocol": "legacy"}, {"requests": []},
                           {"locator_maps": {"s": {"prior": "legacy_all_routes"}}}):
                write_json(path, {**doc, **change})
                self.assertRaises(ValueError, report.check_protocols, [run])

    def test_osr_in_new_and_old_reports_and_reject_manual_demos(self):
        with tempfile.TemporaryDirectory() as root:
            path = f"{root}/locator/fresh/vln_eval.json"
            for key in ("osr", "oracle_sr"):
                write_json(path, {"overall": {key: 0.25}})
                self.assertEqual(report.overall(root, "locator", "fresh")["osr"], 0.25)
            write_json(path, {"manual_demo": True, "overall": None})
            self.assertRaisesRegex(ValueError, "没有正式评分", report.overall, root, "locator", "fresh")

    def test_final_group_gets_its_own_column(self):
        with tempfile.TemporaryDirectory() as root:
            write_json(f"{root}/seed0/locator/final/vln_eval.json", {"overall": {"n": 60, "sr": 0.5}})
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                report.print_table([f"{root}/seed0"], "sr")
        head = next(line for line in out.getvalue().splitlines() if line.startswith("| 臂"))
        self.assertIn("第 71 条之后", head, "正式报数组必须在表里有自己的列")


class WhyTests(unittest.TestCase):
    def test_object_class_drops_the_instance_number(self):
        self.assertEqual(report.object_class("downlights_16"), "downlights")
        self.assertEqual(report.object_class("storage_rack_2/wine_1"), "storage_rack")
        self.assertTrue(report.same_class("lamp_1", "lamp_2"))
        self.assertTrue(report.same_class("door_4", "storage_rack_2/door_1"), "多目标簇里任一个是同类就算同类")
        self.assertFalse(report.same_class("lamp_1", "cabinet_3"))

    def test_chosen_goal_is_the_pose_estimate_plus_the_reported_offset(self):
        # 估计自己在 (1, 2)、朝北；目标在前方 3 m、左方 1 m，就是 (0, 5)。
        x, y = report.chosen_goal_xy({"pose_est": [1.0, 2.0, 90.0], "goal_vec_m": [3.0, 1.0]})
        self.assertAlmostEqual(x, 0.0)
        self.assertAlmostEqual(y, 5.0)

    def test_episode_without_trace_needs_no_manifest(self):
        with tempfile.TemporaryDirectory() as run:
            self.assertIsNone(report.explain(run, {"scene": "room", "dir": "ep"}))

    def test_explain_tells_a_wrong_goal_from_a_bad_flight(self):
        with tempfile.TemporaryDirectory() as run_dir:
            episode = f"{run_dir}/s/tr_1_0"
            write_json(f"{episode}/episode_manifest.json", {"waypoint": {"x": 0.0, "y": 5.0}})
            write_jsonl(f"{episode}/grounding_trace.jsonl",
                        [{"step": 0, "pose_est": [1.0, 2.0, 90.0], "goal_vec_m": [3.0, 4.0], "chosen_goal": "lamp_2"},
                         {"step": 1, "pose_est": [1.0, 2.6, 90.0], "goal_vec_m": [2.4, 4.0], "chosen_goal": "lamp_2"}])
            write_jsonl(f"{episode}/actions.jsonl",
                        [{"step": 0, "pose_before": {"x": 1.0, "y": 2.3}}, {"step": 1, "pose_before": {"x": 1.0, "y": 2.5}}])
            row = {"scene": "s", "dir": "/elsewhere/s/tr_1_0", "route_name": "tr_1", "type": "Area-based",
                   "goal_object": "lamp_1", "success": False, "collision": False, "stopped": True}
            told = report.explain(run_dir, row)
            candidates = [{"objects": ["lamp_2"], "x": 0.5, "y": 5.0}, {"objects": ["desk", "lamp_1"]}]
            result = report.explain(run_dir, dict(row, goal_candidates=candidates, reach_radius_m=0.5))
            self.assertEqual(result["instance_rank"], 2)
            self.assertTrue(result["goal_right"])
        self.assertEqual((told["ending"], told["goal_right"], told["wanted"], told["chosen"]), ("wrong_stop", False, "lamp_1", "lamp_2"))
        self.assertAlmostEqual(told["goal_off_m"], 3.0)
        self.assertAlmostEqual(told["position_off_m"], 0.3)        # 两步的误差是 0.3 和 0.1 m，取靠后的中位数


    def test_explain_tolerates_a_trace_without_pose_estimate(self):
        """个别臂（如 M4-0c 的方位网络）的 trace 没有 pose_est，归因不能因此崩掉。"""
        with tempfile.TemporaryDirectory() as run_dir:
            episode = f"{run_dir}/s/tr_2_0"
            write_json(f"{episode}/episode_manifest.json", {"waypoint": {"x": 0.0, "y": 5.0}})
            write_jsonl(f"{episode}/grounding_trace.jsonl",
                        [{"step": 0, "pose_est": None, "goal_vec_m": [3.0, 4.0], "chosen_goal": "lamp_2"}])
            write_jsonl(f"{episode}/actions.jsonl", [{"step": 0, "pose_before": {"x": 1.0, "y": 2.3}}])
            row = {"scene": "s", "dir": "/elsewhere/s/tr_2_0", "route_name": "tr_2", "type": "Area-based",
                   "goal_object": "lamp_1", "success": False, "collision": False, "stopped": True}
            told = report.explain(run_dir, row)
        self.assertIsNone(told["position_off_m"])
        self.assertTrue(told["same_class"])


if __name__ == "__main__":
    unittest.main()
