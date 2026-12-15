"""仅用合成树检验双句回报及其对每个运动和 STOP 分数的梯度。"""
import math
import unittest

import torch

from proto.doorway_returns import prefix_returns


def paths(history=()):
    collision = len(history) >= 2 and (sum(history) + 2 * history[-2]) % 7 == 4
    if collision or len(history) == 5:
        yield history
        return
    for action in range(4):
        yield from paths(history + (action,))


def exact_value(nodes, logits, rewards):
    motion = logits[..., :4].softmax(-1)
    halt = logits[..., 4].sigmoid()
    values = {}
    for history, i in reversed(nodes.items()):
        future = sum(motion[i, :, a] * values.get(history + (a,), 0.) for a in range(4))
        values[history] = halt[i] * rewards[i] + (1 - halt[i]) * future
    return values[()]


class TestDoorwayReturns(unittest.TestCase):
    def test_all_paths_match_exact_values_and_gradients(self):
        traces = list(paths())
        histories = {p[:k] for p in traces for k in range(len(p))}
        nodes = {h: i for i, h in enumerate(sorted(histories))}
        self.assertEqual((len(traces), len(nodes)), (694, 231))
        generator = torch.Generator().manual_seed(421)
        logits = torch.randn(len(nodes), 2, 5, generator=generator, dtype=torch.double, requires_grad=True)
        side = [(sum((k + 1) * a for k, a in enumerate(h)) + 2 * len(h)) % 5 for h in nodes]
        rewards = torch.tensor(side)[:, None] == torch.arange(2)
        rewards[0] = False
        exact = exact_value(nodes, logits, rewards)

        lengths = torch.tensor(list(map(len, traces)))
        actions = torch.tensor([p + (0,) * (5 - len(p)) for p in traces])
        ids = torch.tensor([[nodes.get(p[:k], 0) for k in range(5)] for p in traces])
        scores = logits[ids].transpose(1, 2)
        sampled = prefix_returns(scores[..., :4], scores[..., 4], actions, rewards[ids].transpose(1, 2), lengths)

        # 独立计算采到每条完整路径的概率。先乘到吸收，再按来源句均分。
        probs = scores.detach()[..., :4].softmax(-1)
        chosen = probs.gather(-1, actions[:, None, :, None].expand(-1, 2, -1, -1)).squeeze(-1)
        padding = torch.arange(5) >= lengths[:, None]
        mass = chosen.masked_fill(padding[:, None], 1).prod(-1).mean(1)
        self.assertAlmostEqual(mass.sum().item(), 1., places=12)
        estimated = mass @ sampled
        torch.testing.assert_close(estimated, exact, atol=1e-12, rtol=0)
        expected_grad, = torch.autograd.grad(exact.mean(), logits)
        actual_grad, = torch.autograd.grad(estimated.mean(), logits)
        torch.testing.assert_close(actual_grad, expected_grad, atol=1e-12, rtol=0)

    def test_other_sentence_needs_its_own_prefix_probability(self):
        # 动作 0、1 到出门侧，2、3 到留室侧。两句到出门侧的概率分别为 .8、.4。
        probs = torch.tensor([[.4, .4, .1, .1], [.2, .2, .3, .3]], dtype=torch.double)
        move = probs.log()[None, :, None].expand(2, 2, 2, 4)
        stop = torch.tensor([.2, .75], dtype=torch.double).logit().expand(2, 2, 2)
        actions = torch.tensor([[0, 1], [2, 1]])
        rewards = torch.zeros_like(stop)
        rewards[0, 0, 1] = rewards[1, 1, 1] = 1
        values = prefix_returns(move, stop, actions, rewards, torch.tensor([2, 2]))
        mass = torch.tensor([.6, .4], dtype=torch.double)
        self.assertAlmostEqual((mass @ values).mean().item(), .42)
        naive = (1 - stop[..., 0].sigmoid()) * stop[..., 1].sigmoid() * rewards[..., 1]
        self.assertAlmostEqual((mass @ naive).mean().item(), .30)

    def test_first_collision_late_collision_and_timeout_keep_last_legal_stop(self):
        lengths = torch.tensor([1, 11, 64])
        padding = torch.arange(64) >= lengths[:, None]
        actions = torch.zeros(3, 64, dtype=torch.long).masked_fill(padding, 99)
        move = torch.zeros(3, 2, 64, 4, dtype=torch.double)
        stop = torch.full((3, 2, 64), -math.log(64), dtype=torch.double)
        rewards = torch.zeros_like(stop)
        rewards[torch.arange(3), 0, lengths - 1] = 1
        rewards.masked_fill_(padding[:, None], float("nan"))
        move.masked_fill_(padding[:, None, :, None], float("nan")).requires_grad_()
        stop.masked_fill_(padding[:, None], float("inf")).requires_grad_()
        values = prefix_returns(move, stop, actions, rewards, lengths)
        expected = (64 / 65) ** (lengths.double() - 1) / 65
        torch.testing.assert_close(values[:, 0], expected)
        self.assertEqual(values[:, 1].count_nonzero(), 0)
        values.sum().backward()
        self.assertTrue(torch.isfinite(move.grad).all() and torch.isfinite(stop.grad).all())
        self.assertEqual(move.grad[torch.arange(3), 0, lengths - 1].count_nonzero(), 0)
        self.assertEqual(stop.grad[:, 0][padding].count_nonzero(), 0)
        self.assertEqual(move.grad[:, 0][padding].count_nonzero(), 0)
        self.assertEqual(move.grad[:, 1].count_nonzero() + stop.grad[:, 1].count_nonzero(), 0)

    def test_stop_excludes_current_motion_and_future(self):
        actions = torch.tensor([[0, 1, 2, 3]])
        move = torch.zeros(1, 2, 4, 4, requires_grad=True)
        stop = torch.zeros(1, 2, 4, requires_grad=True)
        rewards = torch.zeros_like(stop)
        rewards[0, 0, 1] = 1
        values = prefix_returns(move, stop, actions, rewards, torch.tensor([4]))
        values.sum().backward()
        self.assertAlmostEqual(values.sum().item(), .25)
        self.assertGreater(move.grad[0, 0, 0, 0], 0)
        self.assertLess(stop.grad[0, 0, 0], 0)
        self.assertGreater(stop.grad[0, 0, 1], 0)
        self.assertEqual(move.grad[..., 1:, :].count_nonzero(), 0)
        self.assertEqual(stop.grad[..., 2:].count_nonzero(), 0)

    def test_no_success_does_not_label_any_action(self):
        move = torch.zeros(1, 2, 1, 4, requires_grad=True)
        stop = torch.zeros(1, 2, 1, requires_grad=True)
        values = prefix_returns(move, stop, torch.tensor([[3]]), torch.zeros_like(stop), torch.tensor([1]))
        values.mean().backward()
        self.assertEqual(values.count_nonzero() + move.grad.count_nonzero() + stop.grad.count_nonzero(), 0)

    def test_long_unlikely_prefix_keeps_mixture_weight_in_low_precision(self):
        for dtype in (torch.float16, torch.bfloat16):
            move = torch.zeros(1, 2, 64, 4, dtype=dtype)
            move[:, 0, :, 0], move[:, 1, :, 0] = -10, -20
            stop = torch.full((1, 2, 64), -math.log(64), dtype=dtype)
            stop[..., -1] = 60
            rewards = torch.zeros_like(stop)
            rewards[..., -1] = 1
            actions = torch.zeros(1, 64, dtype=torch.long)
            values = prefix_returns(move, stop, actions, rewards, torch.tensor([64]))
            expected = 2 * (1 - stop[0, 0, 0].double().sigmoid().item()) ** 63
            self.assertAlmostEqual(values[0, 0].item(), expected, places=6)
            self.assertEqual(values[0, 1].item(), 0.)

    def test_invalid_active_windows_are_rejected(self):
        valid = dict(move=torch.zeros(1, 2, 2, 4), stop=torch.zeros(1, 2, 2), actions=torch.tensor([[0, 1]]),
                     rewards=torch.zeros(1, 2, 2), lengths=torch.tensor([2]))
        bad = [dict(lengths=torch.tensor([n])) for n in (0, 3, 1.5)]
        bad += [dict(actions=torch.tensor([[0, a]])) for a in (-1, 4, .5)]
        bad += [dict(rewards=torch.full((1, 2, 2), r)) for r in (-1., .2, float("nan"))]
        bad += [dict(move=valid["move"] * float("inf")), dict(stop=valid["stop"] + float("inf")),
                dict(actions=torch.zeros(1, 65, dtype=torch.long)), dict(move=torch.zeros(1, 2, 2, 5)),
                dict(stop=torch.zeros(1, 2)), dict(rewards=torch.zeros(1, 1, 2))]
        for invalid in bad:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                prefix_returns(**(valid | invalid))


if __name__ == "__main__":
    unittest.main()
