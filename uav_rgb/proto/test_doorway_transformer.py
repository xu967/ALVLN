"""验证无教师门洞策略的输入边界、因果历史和语言消融。"""
import unittest

import torch

from proto.doorway_transformer import DoorwayTransformer


class TestDoorwayTransformer(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(421)
        self.net = DoorwayTransformer()
        self.images = torch.randn(2, 4, 25, 768)
        self.sentences = torch.randn(2, 2560)
        self.previous = torch.tensor([[4, 0, 1, 2], [4, 3, 1, 0]])

    def enable_readout(self):
        # 零初始化时两个读出都会掩盖上游差异。仅在合成测试里打开读出。
        self.net.move.reset_parameters()
        self.net.stop.reset_parameters()

    def test_both_arms_start_uniform_with_the_same_stop_probability(self):
        for arm in (True, False):
            move, stop = self.net(self.images, self.sentences, self.previous, language_motion=arm)
            self.assertEqual(move.shape, (2, 4, 4))
            self.assertEqual(stop.shape, (2, 4))
            torch.testing.assert_close(move.softmax(-1), torch.full_like(move, .25))
            torch.testing.assert_close(stop.sigmoid(), torch.full_like(stop, 1 / 65))

    def test_full_sequence_matches_incremental_scores_through_window_63(self):
        self.enable_readout()
        images = torch.randn(1, 64, 25, 768)
        previous = torch.randint(4, (1, 64))
        previous[:, 0] = 4
        sentence = self.sentences[:1]
        for arm in (True, False):
            move, stop = self.net(images, sentence, previous, language_motion=arm)
            self.check_steps(images, sentence, previous, arm, move, stop)

    def check_steps(self, images, sentence, previous, arm, move, stop):
        state = None
        for i in range(64):
            actual, prob, state = self.net.step(images[:, i], sentence, previous[:, i], state, language_motion=arm)
            torch.testing.assert_close(actual, move[:, i], rtol=0, atol=1e-5)
            torch.testing.assert_close(prob, stop[:, i], rtol=0, atol=1e-5)
        with self.assertRaises(ValueError):
            self.net.step(images[:, -1], sentence, previous[:, -1], state, language_motion=arm)

    def test_only_stop_sees_language_in_the_control_arm(self):
        self.enable_readout()
        images = self.images[:1].expand(2, -1, -1, -1)
        previous = self.previous[:1].expand(2, -1)
        move, stop = self.net(images, self.sentences, previous)
        control, stop_control = self.net(images, self.sentences, previous, language_motion=False)
        self.assertFalse(torch.allclose(move[0], move[1]))
        self.assertFalse(torch.allclose(stop[0], stop[1]))
        torch.testing.assert_close(stop_control, stop, rtol=0, atol=1e-5)
        swapped = self.sentences.flip(0)
        swapped_control, swapped_stop_control = self.net(images, swapped, previous, language_motion=False)
        self.assertTrue(torch.equal(control, swapped_control))
        self.assertFalse(torch.allclose(stop_control, swapped_stop_control))
        state = None
        swapped_state = None
        for i in range(4):
            actual, stop, state = self.net.step(images[:, i], self.sentences, previous[:, i], state, language_motion=False)
            swapped_actual, swapped_stop, swapped_state = self.net.step(
                images[:, i], swapped, previous[:, i], swapped_state, language_motion=False)
            self.assertTrue(torch.equal(actual, swapped_actual))
            self.assertFalse(torch.allclose(stop, swapped_stop))

    def test_future_padding_cannot_change_the_prefix(self):
        self.enable_readout()
        for arm in (True, False):
            move, stop = self.net(self.images, self.sentences, self.previous, language_motion=arm)
            prefix = self.net(self.images[:, :2], self.sentences, self.previous[:, :2], language_motion=arm)
            torch.testing.assert_close(move[:, :2], prefix[0], rtol=0, atol=1e-5)
            torch.testing.assert_close(stop[:, :2], prefix[1], rtol=0, atol=1e-5)

    def test_patch_positions_and_executed_actions_change_scores(self):
        self.enable_readout()
        move, _ = self.net(self.images, self.sentences, self.previous)
        swapped, _ = self.net(self.images.flip(2), self.sentences, self.previous)
        changed = self.previous.clone()
        changed[:, 1] = 2
        replay, _ = self.net(self.images, self.sentences, changed)
        self.assertFalse(torch.allclose(swapped, move))
        torch.testing.assert_close(replay[:, 0], move[:, 0])
        self.assertFalse(torch.allclose(replay[:, 1], move[:, 1]))
        self.assertFalse(torch.allclose(replay[:, -1], move[:, -1]))

    def test_last_window_backpropagates_through_the_whole_episode(self):
        self.enable_readout()
        self.sentences.requires_grad_()
        self.images.requires_grad_()
        move, stop = self.net(self.images, self.sentences, self.previous)
        (move[:, -1, 1] + stop[:, -1]).sum().backward()
        self.assertGreater(self.sentences.grad.norm(), 0)
        self.assertTrue((self.images.grad.norm(dim=(2, 3)) > 0).all())
        for name, parameter in self.net.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)

    def test_only_first_window_accepts_the_sentinel_and_reset_clears_history(self):
        self.enable_readout()
        image = self.images[:, 0]
        first, next_action = self.previous[:, 0], self.previous[:, 1]
        move, stop, state = self.net.step(image, self.sentences, first)
        self.net.step(self.images[:, 1], self.sentences, next_action, state)
        again, again_stop, _ = self.net.step(image, self.sentences, first)
        torch.testing.assert_close(again, move)
        torch.testing.assert_close(again_stop, stop)
        for invalid in (None, next_action.float(), first, first + 1, next_action - 4):
            with self.assertRaises(ValueError):
                self.net.step(image, self.sentences, invalid, state)
        with self.assertRaises(ValueError):
            self.net.step(image, self.sentences, next_action)
        with self.assertRaises(ValueError):
            self.net.step(image, self.sentences, next_action, state, language_motion=False)
        self.sentences[0, 0] += 1
        with self.assertRaises(ValueError):
            self.net.step(image, self.sentences, next_action, state)

    def test_reject_missing_previous_action_bad_shapes_and_nonfinite_features(self):
        for invalid in (None, self.previous.float(), self.previous[:, :3], self.previous.flip(1), self.previous + 1):
            with self.assertRaises(ValueError):
                self.net(self.images, self.sentences, invalid)
        for images in (self.images[:, :, :24], self.images[:, :0], self.images * float("nan")):
            with self.assertRaises(ValueError):
                self.net(images, self.sentences, self.previous)
        for words in (self.sentences[:1], self.sentences * float("inf")):
            with self.assertRaises(ValueError):
                self.net(self.images, words, self.previous)


if __name__ == "__main__":
    unittest.main()
