"""CPU tests for direct-DINO action, STOP, timeout, input, and diagnostic contracts."""
import ast
import importlib
import inspect
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from proto.direct_dino_adapter import ACTION_INDEX_TO_NAME, ACTION_NAMES, ACTION_TO_CODE, DirectDinoAdapter  # noqa: E402
from proto import direct_dino_route as route_builder  # noqa: E402
from proto.test_direct_dino_route import SingleRouteFixtureTests  # noqa: E402


class Scalar:
    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value


class MockModel:
    vocab = ["<pad>", "<unk>", "go", "left"]
    config = SimpleNamespace(max_instruction_len=4, image_size=640)

    def __init__(self, stop=False, action="YAW_LEFT", hidden=None):
        self.stop = stop
        self.action = action
        self.hidden = [3.0, 4.0] if hidden is None else hidden
        self.calls = []

    def act(self, *args):
        self.calls.append(args)
        action_index = ACTION_TO_CODE[self.action]
        logits = [0.0] * len(ACTION_NAMES)
        logits[action_index] = 4.0
        return {
            "action": [Scalar(action_index)],
            "action_name": [self.action],
            "action_logits": [logits],
            "stop_logit": [Scalar(-0.4)],
            "stop_prob": [Scalar(0.401312339887548)],
            "stop": [Scalar(self.stop)],
            "hidden": self.hidden,
        }


class Frame:
    shape = (640, 640, 3)
    dtype = "uint8"


class DiagnosticFrame(Frame):
    def min(self):
        return Scalar(1)

    def max(self):
        return Scalar(254)

    def mean(self):
        return Scalar(127.5)


class AdapterContractTests(unittest.TestCase):
    def test_action_mapping_matches_training_label_order(self):
        self.assertEqual(ACTION_NAMES, ("SAFE_NEUTRAL", "FORWARD_SLOW", "YAW_LEFT", "YAW_RIGHT"))
        self.assertEqual(ACTION_TO_CODE, {"SAFE_NEUTRAL": 0, "FORWARD_SLOW": 1,
                                         "YAW_LEFT": 2, "YAW_RIGHT": 3})
        self.assertEqual(ACTION_INDEX_TO_NAME, dict(enumerate(ACTION_NAMES)))
        training_source = ast.parse((ROOT / "proto" / "direct_vln.py").read_text(encoding="utf-8"))
        training_names = next(
            ast.literal_eval(node.value) for node in training_source.body
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "ACTION_NAMES" for target in node.targets)
        )
        self.assertEqual(ACTION_NAMES, tuple(training_names))
        for name, code in ACTION_TO_CODE.items():
            result = DirectDinoAdapter(MockModel(action=name)).step(Frame(), "go left")
            self.assertEqual(result.action_code, code)

    def test_stop_is_task_stop_and_separate_from_safe_neutral(self):
        result = DirectDinoAdapter(MockModel(stop=True, action="YAW_RIGHT")).step(Frame(), "go left")
        self.assertEqual(result.kind, "task_stop")
        self.assertTrue(result.stop_requested)
        self.assertEqual(result.action_name, "SAFE_NEUTRAL")
        self.assertEqual(result.action_code, ACTION_TO_CODE["SAFE_NEUTRAL"])
        self.assertAlmostEqual(result.stop_prob, 0.401312339887548)

    def test_timeout_fails_closed_without_action_fallback(self):
        ticks = iter((10.0, 10.1))
        result = DirectDinoAdapter(MockModel(action="FORWARD_SLOW"), timeout_s=0.05,
                                   clock=lambda: next(ticks)).step(Frame(), "go left")
        self.assertEqual(result.kind, "invalid")
        self.assertEqual(result.reason, "timeout")
        self.assertIsNone(result.action_code)

    def test_default_does_not_create_trace(self):
        adapter = DirectDinoAdapter(MockModel())
        result = adapter.step(Frame(), "go left")
        self.assertEqual(result.kind, "action")
        self.assertIsNone(adapter.trace)

    def test_opt_in_trace_contains_raw_diagnostics_without_prompt_or_oracle(self):
        model = MockModel(action="YAW_RIGHT")
        adapter = DirectDinoAdapter(model, trace_enabled=True)
        result = adapter.step(DiagnosticFrame(), "Go LEFT")
        self.assertEqual(result.kind, "action")
        self.assertEqual(len(adapter.trace), 1)
        row = adapter.trace[0]
        self.assertEqual(row["step"], 0)
        self.assertEqual(row["raw_action_logits"], [0.0, 0.0, 0.0, 4.0])
        self.assertAlmostEqual(row["raw_stop_logit"], -0.4)
        self.assertAlmostEqual(row["raw_stop_prob"], 0.401312339887548)
        self.assertEqual(row["argmax_index"], 3)
        self.assertEqual(row["argmax_action"], "YAW_RIGHT")
        self.assertEqual(row["action_index_to_name"], {"0": "SAFE_NEUTRAL", "1": "FORWARD_SLOW",
                                                         "2": "YAW_LEFT", "3": "YAW_RIGHT"})
        self.assertEqual(len(row["token_ids_sha256"]), 64)
        self.assertEqual(row["token_mask"], [True, True, False, False])
        self.assertNotIn("token_ids", row)
        self.assertNotIn("instruction", row)
        self.assertNotIn("instruction_text", row)
        self.assertEqual(row["input_rgb_shape"], [640, 640, 3])
        self.assertEqual(row["input_rgb_dtype"], "uint8")
        self.assertEqual((row["input_rgb_min"], row["input_rgb_max"], row["input_rgb_mean"]), (1.0, 254.0, 127.5))
        self.assertEqual(row["processor_size"], {"height": 640, "width": 640})
        self.assertFalse(row["hidden_in_passed"])
        self.assertIsNone(row["hidden_in_norm"])
        self.assertIsNone(row["hidden_in_sha256"])
        self.assertTrue(row["hidden_out_present"])
        self.assertEqual(row["hidden_out_norm"], 5.0)
        self.assertEqual(len(row["hidden_out_sha256"]), 64)
        self.assertFalse(row["timed_out"])
        self.assertFalse(set(row) & {"depth", "pose", "goal", "oracle", "label", "true_position"})

    def test_hidden_is_carried_between_steps_and_reset_between_episodes(self):
        model = MockModel(hidden=[3.0, 4.0])
        adapter = DirectDinoAdapter(model, trace_enabled=True)
        adapter.step(DiagnosticFrame(), "go left")
        adapter.step(DiagnosticFrame(), "go left")
        self.assertIsNone(model.calls[0][2])
        self.assertEqual(model.calls[1][2], [3.0, 4.0])
        self.assertTrue(adapter.trace[1]["hidden_in_passed"])
        self.assertEqual(adapter.trace[1]["hidden_in_norm"], 5.0)

        adapter.reset()
        self.assertIsNone(adapter.hidden)
        self.assertEqual(adapter.trace, [])
        adapter.step(DiagnosticFrame(), "go left")
        self.assertIsNone(model.calls[2][2])
        self.assertFalse(adapter.trace[0]["hidden_in_passed"])

    def test_episode_policy_resets_hidden_before_new_route(self):
        model = MockModel()
        adapter = DirectDinoAdapter(model, trace_enabled=True)
        adapter.step(DiagnosticFrame(), "go left")
        self.assertIsNotNone(adapter.hidden)
        policy_type = importlib.import_module("sim.3dgs.run_vln").DirectDinoEpisodePolicy
        policy = policy_type(adapter, "go left")
        self.assertIsNone(adapter.hidden)
        self.assertEqual(policy(DiagnosticFrame(), None, None)[0], ACTION_TO_CODE["YAW_LEFT"])
        self.assertAlmostEqual(policy.last_decision["stop_prob"], 0.401312339887548)
        self.assertIsNone(model.calls[-1][2])

    def test_model_receives_only_frame_tokens_and_hidden(self):
        model = MockModel()
        adapter = DirectDinoAdapter(model)
        self.assertEqual(list(inspect.signature(adapter.step).parameters), ["rgb", "instruction"])
        result = adapter.step(Frame(), "Go LEFT")
        self.assertEqual(result.kind, "action")
        self.assertEqual(len(model.calls[0]), 3)
        self.assertEqual(model.calls[0][1], [2, 3, 0, 0])
        self.assertIsNone(model.calls[0][2])
        self.assertEqual(adapter.hidden, [3.0, 4.0])

    def test_invalid_frame_fails_closed(self):
        bad = SimpleNamespace(shape=(320, 240, 3), dtype="uint8")
        result = DirectDinoAdapter(MockModel()).step(bad, "go left")
        self.assertEqual((result.kind, result.reason), ("invalid", "invalid_rgb"))

    def test_route_builder_rejects_protected_split(self):
        case = SingleRouteFixtureTests()
        case.setUp()
        try:
            case._write_manifest(split="test")
            with self.assertRaisesRegex(ValueError, "authorized 839992 collect_val"):
                route_builder.build_single_route_fixture(case.scene_path, case.episode_dir, case.output_path)
        finally:
            case.tearDown()


if __name__ == "__main__":
    unittest.main()
