#!/usr/bin/env python3
"""不依赖训练数据的离线门前对照小测试：一致性、分母、配对与序列化。"""
import json
from pathlib import Path
import tempfile
from unittest import mock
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


    def test_contrastive_reward_loss_direction_and_zero_pairs(self):
        for action in (0, 1):
            logits = torch.zeros((2, 2), requires_grad=True)
            with torch.no_grad():
                logits[0, action] = 2.0
            loss, count = offline.contrastive_reward_loss(
                logits, torch.tensor([action, action]), torch.tensor([1.0, 0.0]), [7, 7])
            self.assertEqual(count, 1)
            expected = float(torch.nn.functional.softplus(torch.tensor(-2.0)).item())
            self.assertAlmostEqual(float(loss.item()), expected, places=6)
            loss.backward()
            self.assertLess(logits.grad[0, action].item(), 0)
            self.assertGreater(logits.grad[1, action].item(), 0)
        reversed_logits = torch.tensor([[0.0, 0.0], [2.0, 0.0]])
        loss, count = offline.contrastive_reward_loss(
            reversed_logits, torch.tensor([0, 0]), torch.tensor([1.0, 0.0]), [7, 7])
        self.assertEqual(count, 1)
        self.assertGreater(float(loss.item()), expected)
        single = torch.zeros((1, 2), requires_grad=True)
        loss0, count0 = offline.contrastive_reward_loss(
            single, torch.tensor([0]), torch.tensor([1.0]), [1])
        self.assertEqual(count0, 0)
        self.assertEqual(float(loss0.item()), 0.0)
        self.assertTrue(loss0.requires_grad)
        loss0.backward()
        self.assertTrue(torch.equal(single.grad, torch.zeros_like(single)))
        for keys, actions, rewards in (([1, 2], [0, 0], [1.0, 0.0]),
                                        ([7, 7], [0, 1], [1.0, 0.0]),
                                        ([7, 7], [0, 0], [1.0, 1.0]),
                                        ([7, 7], [0, 0], [0.0, 0.0])):
            loss, count = offline.contrastive_reward_loss(
                torch.ones((2, 2)), torch.tensor(actions), torch.tensor(rewards), keys)
            self.assertEqual(count, 0)
            self.assertEqual(float(loss.item()), 0.0)

    def test_contrastive_reward_loss_mixed_pairs_gradient(self):
        logits = torch.tensor([
            [0.3, -0.2], [-0.5, 0.4], [0.1, -0.6], [0.2, 0.9],
            [-0.7, 0.1], [0.6, -0.3], [0.0, 0.0], [0.5, 0.5],
        ], dtype=torch.float64, requires_grad=True)
        actions = torch.tensor([0, 0, 0, 1, 1, 0, 0, 1])
        rewards = torch.tensor([1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0])
        history_keys = [0, 0, 0, 0, 0, 1, 1, 0]
        pairs = [(0, 2), (1, 2), (3, 4), (3, 7), (5, 6)]
        action_list = actions.tolist()
        margins = torch.stack([
            logits[k, action_list[k]] - logits[k, 1 - action_list[k]]
            for k in range(len(action_list))
        ])
        expected_loss = torch.stack([
            torch.nn.functional.softplus(margins[j] - margins[i]) for i, j in pairs
        ]).mean()
        expected_margin_grad = torch.zeros(len(actions), dtype=torch.float64)
        for i, j in pairs:
            w = torch.sigmoid(margins[j] - margins[i]) / len(pairs)
            expected_margin_grad[i] -= w
            expected_margin_grad[j] += w
        expected_logits_grad = torch.zeros_like(logits)
        for k, action in enumerate(action_list):
            expected_logits_grad[k, action] = expected_margin_grad[k]
            expected_logits_grad[k, 1 - action] = -expected_margin_grad[k]
        loss, count = offline.contrastive_reward_loss(logits, actions, rewards.float(), history_keys)
        self.assertEqual(count, 5)
        self.assertAlmostEqual(float(loss.item()), float(expected_loss.item()), places=12)
        loss.backward()
        torch.testing.assert_close(logits.grad, expected_logits_grad, rtol=1e-12, atol=1e-12)
        for i, j in pairs:
            self.assertLess(float(expected_margin_grad[i]), 0.0)
            self.assertGreater(float(expected_margin_grad[j]), 0.0)

    def test_frozen_cache_requires_matching_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache_path = root / offline.CACHE_REL
            cache_path.parent.mkdir(parents=True)
            rows = [{"history_uid": i, "sentence_idx": 0} for i in range(108)]
            source = {
                "language_sha": offline.EXPECTED_LANGUAGE_SHA,
                "old_manifest_sha256": "a", "old_features_sha256": "b",
                "ref_batches_sha256": "c", "eval_manifest_sha256": "d",
                "eval_features_sha256": "e", "eval_bc_240_sha256": "f",
            }
            payload = {
                "vectors": torch.zeros((108, 2560), dtype=torch.float32),
                "keys": [[i, 0] for i in range(108)],
                "sentences": list(offline.TRAIN_SENTENCES),
                "language_sha": offline.EXPECTED_LANGUAGE_SHA,
                "model_prompt": offline.MODEL_PROMPT, "calls": 108, "source": source,
            }
            torch.save(payload, cache_path)
            old_meta = {"rows": rows, "train_row_ids": list(range(108))}
            info = {k: source[k] for k in ("old_manifest_sha256", "old_features_sha256",
                                           "ref_batches_sha256", "eval_manifest_sha256",
                                           "eval_features_sha256", "eval_bc_240_sha256")}
            info["language_sha"] = offline.EXPECTED_LANGUAGE_SHA
            cache_sha = offline.sha_file(cache_path)
            index_path = cache_path.with_name("joint_cache_index.json")
            with mock.patch.object(offline, "EXPECTED_CACHE_SHA256", cache_sha):
                with self.assertRaises(FileNotFoundError):
                    offline.load_frozen_cache({"data_root": root}, old_meta, info)
                index_path.write_text("{}", encoding="utf-8")
                bad_index = offline.sha_file(index_path)
                with mock.patch.object(offline, "EXPECTED_CACHE_INDEX_SHA256", "0" * 64):
                    with self.assertRaises(ValueError):
                        offline.load_frozen_cache({"data_root": root}, old_meta, info)
                with mock.patch.object(offline, "EXPECTED_CACHE_INDEX_SHA256", bad_index):
                    loaded = offline.load_frozen_cache({"data_root": root}, old_meta, info)
            self.assertEqual(loaded["source_sha256"], cache_sha)
            self.assertEqual(loaded["index_sha256"], bad_index)
            self.assertEqual(len(loaded["keys"]), 108)
            self.assertEqual(tuple(loaded["vectors"].shape), (108, 2560))

    def test_contrastive_reward_loss_order_and_bad_inputs(self):
        logits = torch.tensor([[0.2, -0.4], [1.1, 0.3], [-0.2, 0.7],
                               [0.5, 0.1], [-0.9, 0.8], [0.0, -1.2]])
        actions = torch.tensor([0, 0, 1, 1, 1, 0])
        rewards = torch.tensor([1.0, 0.0, 1.0, 1.0, 0.0, 0.0])
        keys = [0, 0, 0, 1, 1, 1]
        loss, count = offline.contrastive_reward_loss(logits, actions, rewards, keys)
        self.assertEqual(count, 2)
        perm = torch.tensor([4, 0, 5, 2, 1, 3])
        loss_p, count_p = offline.contrastive_reward_loss(
            logits[perm], actions[perm], rewards[perm], [keys[i] for i in perm.tolist()])
        self.assertEqual(count_p, count)
        self.assertAlmostEqual(float(loss_p.item()), float(loss.item()), places=6)
        good_logits = torch.zeros((2, 2))
        good_actions = torch.tensor([0, 1])
        good_rewards = torch.tensor([1.0, 0.0])
        bad_args = [
            (torch.zeros((2, 3)), good_actions, good_rewards, [0, 0]),
            (good_logits, torch.tensor([0]), good_rewards, [0, 0]),
            (good_logits, torch.tensor([0.0, 1.0]), good_rewards, [0, 0]),
            (good_logits, torch.tensor([0, 2]), good_rewards, [0, 0]),
            (good_logits, good_actions, torch.tensor([1.0, 2.0]), [0, 0]),
            (good_logits, good_actions, good_rewards, [0]),
        ]
        for args in bad_args:
            with self.subTest(args=args), self.assertRaises(ValueError):
                offline.contrastive_reward_loss(*args)


if __name__ == "__main__":
    unittest.main(verbosity=1)
