"""在 CPU 上核对训练的因果边界、权重来源和可复现性。"""
from pathlib import Path
import tempfile
import unittest

import torch
from torch.nn import functional as F

from proto import doorway_training as train
from proto.doorway_student import DoorwayStudent, load_model


def examples():
    actions = torch.tensor([[2, 1, 0, 0], [2, 0, 0, 0], [3, 1, 2, 0]])
    valid = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0], [1, 1, 1, 1]], dtype=torch.bool)
    return dict(features=torch.randn(9, 25, 768), index=torch.tensor([[0, 1, 2, 3], [0, 1, 4, 0], [5, 6, 7, 8]]),
                mate=torch.tensor([1, 0, -1]), fork=torch.tensor([1, 1, -1]), column=torch.tensor([0, 1, 0]),
                previous=torch.tensor([[4, 2, 1, 0], [4, 2, 0, 4], [4, 3, 1, 2]]),
                stops=torch.tensor([[0., 0., 0., 1.], [0., 0., 1., 0.], [0., 0., 0., 1.]]),
                actions=actions, valid=valid, reference=torch.tensor([True, True, True]))


class TestDoorwayTraining(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(421)
        self.data = examples()
        self.vectors = torch.randn(4, 2, 2560)
        self.order = torch.arange(4)[:, None].expand(4, 3)
        self.words = self.vectors[:, self.data["column"]].transpose(0, 1)

    def test_weighting_excludes_replays_and_extra_sources(self):
        weights, positive = train.class_weights(self.data)
        torch.testing.assert_close(weights, torch.tensor([5., 2., 3., 1.]).rsqrt())
        self.assertAlmostEqual(float(positive), (8/3)**.5, places=6)
        self.data["reference"][2] = False
        with self.assertRaisesRegex(ValueError, "四种动作"):
            train.class_weights(self.data)

    def test_padding_does_not_train_the_heads(self):
        net = DoorwayStudent(self.vectors.mean((0, 1)))
        args = net, self.data, self.words, torch.arange(3), train.class_weights(self.data), .25
        loss = train.objective(*args)
        self.data["actions"][1, -1] = 123
        self.data["stops"][1, -1] = 1.
        torch.testing.assert_close(train.objective(*args), loss)
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()))

    def test_each_rewrite_gets_the_same_exposure_and_pairing(self):
        schedule = train.rewrites(self.order)
        self.assertEqual(schedule.shape, (4, 3, 4))
        self.assertTrue(torch.equal(schedule[:, 0], schedule[:, 1]))
        self.assertTrue(torch.equal(schedule.sort(dim=2).values[0, 0], torch.arange(4)))
        self.assertTrue(torch.equal(schedule.sort(dim=0).values[:, 1, 2], torch.arange(4)))
        with self.assertRaisesRegex(ValueError, "改写"):
            train.rewrites(torch.zeros_like(self.order))

    def test_shared_history_matches_independent_sentences_and_their_swaps(self):
        net = DoorwayStudent(self.vectors.mean((0, 1)))
        data = self.data
        weights = train.class_weights(data)
        # 对句在小批次之外。单侧示范仍须训练全程动作和停止，不能被凑成一对。
        rows = torch.tensor([2, 0])
        args = net, data, self.words, rows, weights
        base, paired = train.objective(*args, 0.), train.objective(*args, .25)
        losses, gaps = [], []
        mask = data["valid"][rows]
        for k in range(4):
            images = data["features"][data["index"][rows]]
            move, stop, _ = net(images, net.project(self.words[rows, k]), data["previous"][rows])
            ce = F.cross_entropy(move[mask], data["actions"][rows][mask], weight=weights[0])
            halt = F.binary_cross_entropy_with_logits(stop[mask], data["stops"][rows][mask], pos_weight=weights[1])
            losses.append(ce + halt)
            swapped, _, _ = net(images[1:, :2], net.project(self.words[1:2, k]), data["previous"][0:1, :2])
            own, other = move[1, 1], swapped[0, 1]
            gaps.append(F.softplus(-(own[1] + other[0] - own[0] - other[1])))
        torch.testing.assert_close(base, torch.stack(losses).mean())
        torch.testing.assert_close(paired, base + .25 * torch.stack(gaps).mean())
        self.assertGreater(float(paired), float(base))
        self.data["mate"].fill_(-1)
        torch.testing.assert_close(train.objective(*args, .25), base)

    def test_fit_starts_afresh_repeats_and_restores_the_final_network(self):
        args = self.data, train.rewrites(self.order), self.vectors, .25
        net, history = train.fit(*args)
        self.assertEqual(len(history), 4)
        again, logs = train.fit(*args)
        self.assertEqual(history, logs)
        for p, q in zip(net.parameters(), again.parameters(), strict=True):
            torch.testing.assert_close(p, q, atol=0, rtol=0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "student.pt"
            train.save_model(path, net, "a" * 64, "b" * 64, "d" * 64)
            restored = load_model(path, "b" * 64, "d" * 64)
            self.assertFalse(restored.training)
            torch.testing.assert_close(restored.state_dict(), net.state_dict())
            with self.assertRaisesRegex(ValueError, "语言"):
                load_model(path, "c" * 64, "d" * 64)
            with self.assertRaisesRegex(ValueError, "视觉"):
                load_model(path, "b" * 64, "e" * 64)
            with self.assertRaises(FileExistsError):
                train.save_model(path, net, "a" * 64, "b" * 64, "d" * 64)
            record = torch.load(path, weights_only=True)
            record.pop("fit_sha256")
            torch.save(record, path)
            with self.assertRaisesRegex(ValueError, "拟合"):
                load_model(path, "b" * 64, "d" * 64)


if __name__ == "__main__":
    unittest.main()
