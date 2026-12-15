"""合成圈外请求，检查自主双成、采样覆盖和位置门槛互不混用。"""
from itertools import product
import unittest

from proto.doorway_coverage import admitted, summary


def flights():
    rows = {}
    for region, index, facing, goal in product(("far", "side"), range(18), range(2), ("after", "before")):
        group = f"F{region[0]}{index:02d}"
        view = f"{group}{facing}"
        common = dict(view=view, group=group, region=region, goal=goal)
        result = dict(goal=goal, success=False, collision=False, delayed_collision=False, failed=["near"],
                      reversed=False, reentered=False, wrong_doors=[], cross_s=None)
        rows[view, goal, "greedy"] = dict(common, kind="greedy", rep=0, actions=[1, 0], steps=10,
                                          stop=True, result=result)
        for rep in range(4):
            rows[view, goal, rep] = dict(common, kind="sample", rep=rep, actions=[1, 2, 3], steps=20, status="---")
    return rows


class TestDoorwayCoverage(unittest.TestCase):
    def setUp(self):
        self.rows = flights()

    def test_only_the_source_sentence_and_distinct_positions_count(self):
        self.rows["Ff000", "after", 0]["status"] = "-AA"
        self.rows["Ff000", "after", 1]["status"] = "BCA"
        self.rows["Ff001", "after", 0]["status"] = "-AL"
        self.rows["Ff010", "before", 0]["status"] = "A--"
        report = summary(reversed(self.rows.values()))
        self.assertEqual(report["steps"], 144 * 10 + 576 * 20)
        self.assertEqual(report["far"]["after"], dict(positions=1, views=2, paths=3, total_paths=144, steps=2880))
        self.assertEqual(report["far"]["before"]["paths"], 0)
        self.assertEqual(report["greedy"]["both"], 0)
        self.assertEqual(report["greedy"]["pairs"], 72)
        self.assertEqual(report["side"]["greedy"]["requests"], 72)

    def test_greedy_pair_must_be_at_the_same_view(self):
        for view, goal in (("Ff000", "after"), ("Ff000", "before"), ("Fs000", "after"), ("Fs001", "before")):
            row = self.rows[view, goal, "greedy"]
            row["result"].update(success=True, failed=[], cross_s=1. if goal == "after" else None)
        report = summary(self.rows.values())
        self.assertEqual(report["greedy"]["after"], 2)
        self.assertEqual(report["greedy"]["before"], 2)
        self.assertEqual(report["greedy"]["both"], 1)
        self.assertEqual(report["side"]["greedy"]["both"], 0)
        self.assertEqual(report["far"]["after"]["positions"], 0)

    def test_safety_counts_late_collision_once_and_only_complete_turns(self):
        late = self.rows["Ff000", "before", "greedy"]
        late["result"].update(collision=True, delayed_collision=True, cross_s=.2, reversed=True, reentered=True,
                              failed=["collision"], wrong_doors=["110", "125"])
        hit = self.rows["Ff000", "after", "greedy"]
        hit.update(stop=False, actions=[2, 3, 2, 1, 3, 2])
        hit["result"].update(collision=True, failed=["collision"])
        timeout = self.rows["Ff001", "after", "greedy"]
        timeout.update(stop=False, actions=[3] * 64)
        timeout["result"].update(failed=["no_stop"])
        self.rows["Fs001", "before", "greedy"]["result"].update(failed=["settled"])
        report = summary(self.rows.values())["greedy"]
        self.assertEqual((report["stops"], report["settled"], report["timeouts"]), (142, 140, 1))
        self.assertEqual((report["collisions"], report["delayed_collisions"]), (2, 1))
        self.assertEqual((report["wrong_crossings"], report["wrong_doors"]), (1, 1))
        self.assertEqual((report["reversed"], report["reentered"]), (1, 1))
        self.assertEqual((report["turn_reversals"], report["navigation_windows"]), (2, 142 + 5 + 64))

    def test_both_regions_need_two_sites_and_strict_after_improvement(self):
        initial = summary(self.rows.values())
        for region, goal, i in product(("f", "s"), ("after", "before"), range(2)):
            self.rows[f"F{region}{i:02d}0", goal, 0]["status"] = "--A" if goal == "after" else "--B"
        candidate = summary(self.rows.values())
        self.assertTrue(admitted(initial, candidate))
        self.assertEqual(candidate["greedy"]["both"], 0)
        for region, goal in product(("f", "s"), ("after", "before")):
            row = self.rows[f"F{region}010", goal, 0]
            previous, row["status"] = row["status"], "---"
            self.assertFalse(admitted(initial, summary(self.rows.values())))
            row["status"] = previous
        for region in ("far", "side"):
            initial[region]["after"]["positions"] = 2
            self.assertFalse(admitted(initial, candidate))
            initial[region]["after"]["positions"] = 0

    def test_missing_duplicate_or_inconsistent_request_is_rejected(self):
        rows = list(self.rows.values())
        for broken in (rows[:-1], rows[:-1] + [rows[0]], rows[10:]):
            with self.assertRaises(ValueError):
                summary(broken)
        for change in (dict(goal="stay"), dict(rep=4), dict(rep=True), dict(kind="train"),
                       dict(status="A"), dict(status="-Z-"), dict(actions=[0, 4, 1]), dict(group="other"),
                       dict(region="near"), dict(steps=0)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                summary(rows[:-1] + [dict(rows[-1], **change)])

    def test_greedy_results_must_match_the_executed_request(self):
        rows = list(self.rows.values())
        first = rows[0]
        bad_results = [dict(goal="before"), dict(success="false"), dict(delayed_collision=True),
                       dict(success=True, collision=True)]
        for change in bad_results:
            with self.subTest(change=change), self.assertRaises(ValueError):
                summary([dict(first, result=dict(first["result"], **change))] + rows[1:])
        for change in (dict(stop=False), dict(actions=[1, 2])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                summary([dict(first, **change)] + rows[1:])

    def test_registry_must_pair_views_and_match_the_initial_run(self):
        initial = summary(self.rows.values())
        for row in self.rows.values():
            if row["view"] == "Ff000":
                row["group"] = "Fs00"
        with self.assertRaises(ValueError):
            summary(self.rows.values())
        for row in self.rows.values():
            if row["view"] == "Ff000":
                row.update(view="other", group="Ff00")
        with self.assertRaises(ValueError):
            admitted(initial, summary(self.rows.values()))


if __name__ == "__main__":
    unittest.main()
