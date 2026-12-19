#!/usr/bin/env python3
"""不依赖训练数据的离线门前对照小测试：一致性、分母、配对与序列化。"""
import json
import unittest
import torch

from proto import doorway_offline as offline


def small_manifest():
    requests = []
    group_pairs = []
    for g in range(2):
        ids = {}
        for stage, intent, target in (("far", "stay", 1), ("far", "exit", 1),
                                      ("before", "stay", 0), ("before", "exit", 1),
                                      ("passed", "stay", -1), ("passed", "exit", 0)):
            rid = len(requests)
            ids[f"{stage}_{intent}"] = rid
            requests.append({"id": rid, "history_uid": g, "stage": stage, "intent": intent,
                             "pair": 0, "sentence_idx": 0 if intent == "stay" else 1,
                             "sentence": "a" if intent == "stay" else "b",
                             "target": target, "solvable": target >= 0})
        group_pairs.append({"item": g, "g": g, "pair": 0, "far_stay": ids["far_stay"],
                            "far_exit": ids["far_exit"], "before_stay": ids["before_stay"],
                            "before_exit": ids["before_exit"], "passed_stay": ids["passed_stay"],
                            "passed_exit": ids["passed_exit"]})
    return {"requests": requests, "group_pairs": group_pairs}


class TestDoorwayOffline(unittest.TestCase):
    def test_model_initial_digest_matches_1256(self):
        torch.manual_seed(421)
        model = offline.DecisionNet(32)
        self.assertEqual(offline.model_digest(model), offline.EXPECTED_A_INITIAL)

    def test_rewrite_pairs_and_consistency(self):
        metadata = [(0, 0), (0, 2), (0, 4), (0, 1), (0, 3), (0, 5), (1, 0), (1, 2)]
        pairs = offline.synonym_pairs(metadata)
        self.assertEqual(len(pairs), 7)
        self.assertEqual(offline.rewrite_consistency(torch.tensor([[1.0, 0.0], [2.0, 0.0]]), [])[1], 0)
        self.assertEqual(float(offline.rewrite_consistency(torch.tensor([[1.0, 0.0], [2.0, 0.0]]), [])[0]), 0.0)
        logits = torch.tensor([[1.0, 0.0], [1.0, 0.0]], requires_grad=True)
        value, count = offline.rewrite_consistency(logits, [(0, 1)])
        self.assertEqual(count, 1)
        self.assertEqual(float(value.item()), 0.0)
        bad = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        value, count = offline.rewrite_consistency(bad, [(0, 1)])
        self.assertEqual(float(value.item()), 4.0)
        mixed = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        value, count = offline.rewrite_consistency(mixed, [(0, 1), (0, 2), (1, 2)])
        self.assertEqual(count, 3)
        self.assertAlmostEqual(float(value.item()), 8.0 / 3.0, places=6)
        self.assertEqual(offline.synonym_pairs([(0, 0), (0, 0)]), [])
        self.assertEqual(offline.synonym_pairs([(0, 0), (0, 1)]), [])
        self.assertEqual(offline.synonym_pairs([(0, 0), (1, 2)]), [])

    def test_score_denominators_and_json_serialization(self):
        manifest = small_manifest()
        oracle = []
        stop = []
        forward = []
        for r in manifest["requests"]:
            target = r["target"] if r["solvable"] else 0
            oracle.append(target)
            stop.append(0)
            forward.append(1)
        mo = offline.score_actions(manifest, oracle)
        self.assertEqual((mo["main_five"], mo["main_five_total"]), (2, 2))
        self.assertEqual((mo["before_double"], mo["before_double_total"]), (2, 2))
        self.assertEqual((mo["flip_correct"], mo["flip_total"]), (2, 2))
        self.assertEqual((mo["reverse_flip"]), 0)
        self.assertEqual((mo["far_early_stop"], mo["far_total"]), (0, 4))
        self.assertEqual((mo["before_stay_wrong_forward"], mo["before_stay_total"]), (0, 2))
        self.assertEqual((mo["before_exit_early_stop"], mo["before_exit_total"]), (0, 2))
        self.assertEqual((mo["passed_continue_forward"], mo["passed_exit_total"]), (0, 2))
        self.assertEqual((mo["passed_stay_stop"], mo["passed_stay_total"]), (2, 2))
        self.assertEqual((mo["unique_solvable_correct"], mo["unique_solvable_total"]), (10, 10))
        ms = offline.score_actions(manifest, stop)
        self.assertEqual((ms["main_five"], ms["far_early_stop"], ms["before_exit_early_stop"]), (0, 4, 2))
        self.assertEqual((ms["passed_continue_forward"], ms["before_stay_wrong_forward"]), (0, 0))
        mf = offline.score_actions(manifest, forward)
        self.assertEqual((mf["main_five"], mf["far_early_stop"], mf["before_stay_wrong_forward"]), (0, 0, 2))
        self.assertEqual((mf["passed_continue_forward"], mf["passed_stay_forward"]), (2, 2))
        # 实际序列化不留 numpy 标量
        json.dumps({"oracle": mo, "stop": ms, "forward": mf}, allow_nan=False)

    def test_paired_adjacent_support_rule(self):
        manifest = small_manifest()
        stop = [0] * len(manifest["requests"])
        oracle = [r["target"] if r["solvable"] else 0 for r in manifest["requests"]]
        ms, mo = offline.score_actions(manifest, stop), offline.score_actions(manifest, oracle)
        neg = offline.paired_adjacent(ms, ms, offline._pair_flags(stop, manifest["group_pairs"]),
                                      offline._pair_flags(stop, manifest["group_pairs"]))
        self.assertFalse(neg["strict_main_increase"])
        self.assertFalse(neg["supports_improvement"])
        pos = offline.paired_adjacent(ms, mo, offline._pair_flags(stop, manifest["group_pairs"]),
                                      offline._pair_flags(oracle, manifest["group_pairs"]))
        self.assertTrue(pos["strict_main_increase"])
        self.assertTrue(pos["errors_not_increased"])
        self.assertTrue(pos["supports_improvement"])
        reverse = offline.paired_adjacent(mo, ms, offline._pair_flags(oracle, manifest["group_pairs"]),
                                          offline._pair_flags(stop, manifest["group_pairs"]))
        self.assertFalse(reverse["supports_improvement"])


if __name__ == "__main__":
    unittest.main(verbosity=1)
