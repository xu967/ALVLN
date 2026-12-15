"""原句只编码一次。闭环逐窗执行必须与整段训练的因果历史相同。"""
import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import torch

from proto.doorway_student import DoorwayStudent, StudentPolicy, pool_rgb
from proto.doorway_vision import DoorwayLanguage, FOCUS, language_digest


class TestDoorwayStudent(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(421)
        self.net = DoorwayStudent(torch.zeros(2560)).eval()
        self.words = torch.randn(1, 2560)

    def test_sequence_matches_incremental_calls_and_cannot_see_future(self):
        frames = torch.randn(1, 4, 25, 768)
        previous = torch.tensor([[4, 1, 0, 2]])
        emb = self.net.project(self.words)
        logits, stop, _ = self.net(frames, emb, previous)
        state = None
        for i in range(4):
            actual, prob, state = self.net(frames[:, i:i+1], emb, previous[:, i:i+1], state)
            torch.testing.assert_close(actual[:, 0], logits[:, i])
            torch.testing.assert_close(prob[:, 0], stop[:, i])
        frames[:, -1] = 0
        replay, _, _ = self.net(frames, emb, previous)
        torch.testing.assert_close(logits[:, :-1], replay[:, :-1])

    def test_every_branch_and_the_original_sentence_receive_gradients(self):
        self.words.requires_grad_()
        frames = torch.randn(1, 3, 25, 768, requires_grad=True)
        move, stop, _ = self.net(frames, self.net.project(self.words), torch.tensor([[4, 2, 3]]))
        (move[0, -1, 1] + stop[0, -1]).backward()
        self.assertGreater(self.words.grad.norm(), 0)
        self.assertGreater(frames.grad[0, 0].norm(), 0)
        self.assertGreater(frames.grad[0, -1].norm(), 0)
        for name, parameter in self.net.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)

    def test_only_the_current_rgb_and_executed_action_are_visible(self):
        rgb = np.zeros((640, 640, 3), dtype=np.uint8)
        encoder = Mock()
        encoder.encode.return_value = torch.zeros(1, 1600, 768), SimpleNamespace(grid_h=40, grid_w=40)
        with torch.no_grad():
            self.net.move.weight.zero_()
            self.net.move.bias.copy_(torch.tensor([0., 1., 2., 3.]))
            self.net.stop.weight.zero_()
            self.net.stop.bias.zero_()
        pilot = StudentPolicy(encoder, self.net, self.words)
        self.assertEqual(pilot.name, "doorway_student")
        for args in ((rgb, 0, None), (rgb, None, {}), (rgb[::2], None, None), (rgb.astype(float), None, None)):
            with self.assertRaises(ValueError):
                pilot(*args)
        self.assertEqual(pilot(rgb, None, None)[0], 3)
        self.assertTrue(pilot.stop_requested)
        self.assertEqual(pilot.last_decision, dict(previous=4, action_proposed=3, stop_prob=.5,
                         action_logits=[0., 1., 2., 3.], rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest()))
        with self.assertRaises(ValueError):
            pilot(rgb, None, None)
        for bad in (True, 4, -1):
            with self.assertRaises(ValueError):
                pilot.note_executed(bad)
        pilot.note_executed(0)
        with self.assertRaises(ValueError):
            pilot.note_executed(1)
        pilot(rgb, None, None)
        self.assertEqual(pilot.last_decision["previous"], 0)
        encoder.encode.assert_called_with(rgb)

    def test_reject_nonfinite_inputs_or_outputs(self):
        encoder = Mock()
        encoder.encode.return_value = torch.zeros(1, 1600, 768), SimpleNamespace(grid_h=40, grid_w=40)
        for bad in (self.words.expand(2, -1), self.words * float("nan")):
            with self.assertRaises(ValueError):
                StudentPolicy(encoder, self.net, bad)
        with torch.no_grad():
            self.net.stop.bias.fill_(float("inf"))
        pilot = StudentPolicy(encoder, self.net, self.words)
        with self.assertRaises(ValueError):
            pilot(np.zeros((640, 640, 3), dtype=np.uint8), None, None)
        with self.assertRaises(ValueError):
            pilot.note_executed(0)

    def test_pool_preserves_spatial_order(self):
        encoder = Mock()
        patches = torch.arange(1600).reshape(1, 1600, 1).expand(-1, -1, 768)
        encoder.encode.return_value = patches, SimpleNamespace(grid_h=40, grid_w=40)
        result = pool_rgb(encoder, np.zeros((640, 640, 3), dtype=np.uint8))
        self.assertEqual(result.shape, (1, 25, 768))
        self.assertEqual(result[0, :6, 0].tolist(), [143.5, 151.5, 159.5, 167.5, 175.5, 463.5])

    def test_sentence_uses_one_user_message_without_side_choices(self):
        language = DoorwayLanguage.__new__(DoorwayLanguage)
        language.vlm = Mock()
        language.processor = Mock()
        language.processor.tokenizer.encode.return_value = [3, 4]
        language.processor.tokenizer.all_special_ids = [99]
        batch = language.processor.apply_chat_template.return_value
        batch.to.return_value = {"input_ids": torch.tensor([[4, 3]])}
        hidden = torch.randn(1, 2, 2560)
        language.vlm.model.return_value = SimpleNamespace(last_hidden_state=hidden)
        text = "到卧室门边停下，别出去"
        torch.testing.assert_close(language.sentence(text), hidden[:, -1])
        self.assertEqual(language.processor.apply_chat_template.call_args.args[0],
                         [{"role": "user", "content": [{"type": "text", "text": FOCUS + text}]}])
        language.vlm.model.assert_called_once()
        for invalid in ("", " ", "飞" * 43):
            with self.assertRaises(ValueError):
                language.sentence(invalid)
        language.processor.tokenizer.encode.return_value = [3, 99]
        with self.assertRaises(ValueError):
            language.sentence("保留标记")
        language.vlm.model.assert_called_once()

    def test_weights_prompt_and_tokenizer_are_bound_to_the_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                language_digest(root)
            files = ("config.json", "tokenizer.json", "chat_template.jinja", "model.safetensors")
            for name in files:
                (root / name).write_bytes(b"fit")
            original = language_digest(root)
            (root / "log.txt").write_bytes(b"ignore")
            self.assertEqual(original, language_digest(root))
            for name in files:
                path = root / name
                path.write_bytes(b"other")
                self.assertNotEqual(original, language_digest(root))
                path.write_bytes(b"fit")


if __name__ == "__main__":
    unittest.main()
