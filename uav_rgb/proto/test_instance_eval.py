"""同类实例离线对照。用合成场景和固定分数检查协议，不加载模型。"""
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from proto import goal_llm, instance_eval as probe
from proto.route_split import DEV_END, FRESH_END, STUDENT_END, TRAIN_SCENES


def route(i):
    sentence = dict(start="desk", end=f"lamp_{i}", text=f"Find lamp {i}", instruction_type="Relative_Relationship")
    return dict(name=f"r{i}", spawn={"x": -1, "y": 0}, waypoint={"x": i * 3, "y": 0},
                sage=dict(split="train", instructions=[sentence]))


class DevelopmentTests(unittest.TestCase):
    def setUp(self):
        self.routes = [route(i) for i in range(DEV_END + 1)]
        self.scene = dict(name=TRAIN_SCENES[0], routes=self.routes)
        self.pairs = dict(name=self.scene["name"], pair_protocol="same_start.v3", routes=[])
        for index, side in ((STUDENT_END, "own"), (FRESH_END, "other")):
            r = self.routes[index]
            self.pairs["routes"].append(dict(deepcopy(r), name=f"p01_{side}", source_route=r["name"],
                                             source_instruction_index=0))

    def test_id_and_stop_links_are_transitive_and_training_counts_as_exposed(self):
        self.routes[FRESH_END + 1]["waypoint"] = {"x": 0.001, "y": 0}
        self.routes[FRESH_END + 2]["sage"]["instructions"][0]["end"] = f"lamp_{FRESH_END + 1}"
        self.routes[FRESH_END + 3]["waypoint"] = self.routes[FRESH_END]["waypoint"]
        self.routes[DEV_END]["sage"]["instructions"] = []
        tasks = probe.development_tasks(self.scene, self.pairs)
        self.assertEqual([r["source_index"] for r in tasks], list(range(STUDENT_END, DEV_END)))
        offset = FRESH_END - STUDENT_END
        exposed, first, second, shared, clean = tasks[offset:offset + 5]
        self.assertEqual([r["split"] for r in (exposed, first, second, shared, clean)],
                         ["explore", "overlap", "overlap", "overlap", "review"])
        self.assertEqual(first["group"], second["group"])
        self.assertEqual(first["group"], self.scene["name"] + "/0")

    def test_changed_instruction_missing_side_and_foreign_pair_are_rejected(self):
        bad = deepcopy(self.pairs)
        bad["routes"][0]["sage"]["instructions"][0]["text"] = "Different task"
        self.assertRaisesRegex(ValueError, "指令", probe.development_tasks, self.scene, bad)
        self.pairs["routes"].pop()
        self.assertRaisesRegex(ValueError, "缺侧", probe.development_tasks, self.scene, self.pairs)
        self.pairs["name"] = TRAIN_SCENES[1]
        self.assertRaisesRegex(ValueError, "清单", probe.development_tasks, self.scene, self.pairs)

    def test_no_silent_drop_or_borrowing_from_sealed_routes(self):
        self.pairs["routes"][0]["source_route"] = f"r{DEV_END}"
        self.assertRaisesRegex(ValueError, "来源", probe.development_tasks, self.scene, self.pairs)
        self.routes[FRESH_END + 1]["sage"]["instructions"] = []
        self.assertRaisesRegex(ValueError, "有效关系句", probe.route_task, self.routes[FRESH_END + 1], FRESH_END + 1)


class RankingTests(unittest.TestCase):
    def setUp(self):
        self.model = object.__new__(goal_llm.GoalLLM)
        self.model.device, self.model.manual = "cpu", False
        self.goals = [dict(x=0, y=0, objects=["lamp_1", "desk_1"]), dict(x=3, y=0, objects=["lamp_2"]),
                      dict(x=4, y=0, objects=["desk_2"])]

    def test_fixed_prior_reverse_mapping_and_neutral_control(self):
        self.model.kind_log_prob = Mock(return_value=torch.tensor([-5., -1.]))
        self.model.instance_log_ratio = Mock(side_effect=lambda s, g, ids, k: (ids, torch.tensor([1., -1.])))
        self.model.instance_evidence = Mock(side_effect=[torch.tensor([[5., 5.], [2., 0.]]),
                                                         torch.tensor([[2., 0.], [5., 5.]])])
        scores = probe.rankings(self.model, "lamp by desk", self.goals, torch.zeros(3))
        self.model.kind_log_prob.assert_called_once_with("lamp by desk", ["desk", "lamp"], {"desk": 2, "lamp": 2})
        self.assertEqual(scores["uniform"].tolist(), [-1., -1., -5.])
        self.assertEqual([int(scores[k].argmax()) for k in probe.METHODS], [0, 1, 0, 0, 1, 1, 0])
        self.assertTrue(torch.equal(scores["cal"], scores["calrev"]))
        self.assertTrue(all(s[2] == -5 for s in scores.values()))
        self.assertTrue(torch.equal(self.model.scores("lamp by desk", self.goals, torch.zeros(3)), scores["base"]))
        self.assertEqual(self.model.instance_evidence.call_count, 2)

    def test_singleton_skips_inference_and_large_lists_never_compare_different_sets(self):
        self.model.kind_log_prob = Mock(return_value=torch.tensor([0.]))
        self.model.instance_evidence = Mock()
        scores = probe.rankings(self.model, "lamp", self.goals[1:2], torch.zeros(1))
        self.assertTrue(all(s.tolist() == [0.] for s in scores.values()))
        goals = self.goals[1:2] * 27
        self.assertRaisesRegex(ValueError, "字母表", probe.rankings, self.model, "lamp", goals, torch.zeros(27))
        self.model.instance_evidence.assert_not_called()

    def test_yes_no_log_odds_use_last_token_and_left_padding(self):
        tokenizer = self.model.tokenizer = Mock()
        tokenizer.encode.side_effect = [[2], [1]]
        tokenizer.return_value.to.return_value = {}
        self.model.model = Mock(return_value=SimpleNamespace(logits=torch.tensor([[[1., 2., 5.]], [[1., 2., 0.]]])))
        self.assertEqual(self.model._match_log_odds(["a", "longer"]).tolist(), [3., -2.])
        self.assertEqual(tokenizer.call_args.kwargs["padding_side"], "left")
        tokenizer.encode.side_effect = [[2, 3], [1]]
        self.assertRaisesRegex(ValueError, "单个 token", self.model._match_log_odds, ["x"])

    def test_prompt_pairs_and_neighborhoods_survive_a_batch_boundary(self):
        self.model._match_log_odds = Mock(side_effect=[torch.arange(12), torch.arange(12, 14)])
        evidence = self.model.instance_evidence("Find the lamp", self.goals, [1, 0, 1, 0, 1, 0, 1], "lamp")
        self.assertEqual(evidence.tolist(), [[2 * i, 2 * i + 1] for i in range(7)])
        prompts = self.model._match_log_odds.call_args_list[0].args[0]
        self.assertIn("Find the lamp", prompts[0])
        self.assertIn("Fly to the lamp.", prompts[1])
        self.assertIn("desk 1.0 m", prompts[0])
        self.assertNotIn("lamp_2", prompts[0])

    def test_id_distance_and_unique_id_are_distinct(self):
        task = dict(route="r", target="lamp_1", xy=[3, 0])
        hit = probe.measure(torch.tensor([2., 2., 0.]), self.goals, task)
        self.assertEqual(hit["chosen"], 0)
        self.assertEqual([hit[key] for key in probe.METRICS], [False, True, False, True, True])
        self.assertRaisesRegex(ValueError, "分数", probe.measure, torch.tensor([1., 2., float("nan")]), self.goals, task)

    def test_uncertainty_weights_groups_equally(self):
        hit = probe.measure(torch.tensor([2., 1., 0.]), self.goals, dict(target="lamp_1", xy=[0, 0]))
        miss = dict(hit, near=False, chosen=2)
        row = dict.fromkeys(probe.METHODS, hit)
        win = dict(row, group="a", base=miss)
        loss = dict(row, group="b", cal=miss, calrev=miss)
        result = probe.summarize([win, win, loss])
        self.assertEqual((result["routes"], result["groups"], result["group_delta"]), (3, 2, 0.))
        self.assertEqual((result["cal"]["won"], result["cal"]["lost"], result["calrev"]["changed"]), (2, 1, 0))


if __name__ == "__main__":
    unittest.main()
