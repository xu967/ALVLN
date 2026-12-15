#!/usr/bin/env python3
"""proto/direct_vln.py 的 CPU 契约测试（不加载 DINO 权重、不需要 GPU）。

跑法（仓库根，vlm-venv）：
  /root/rivermind-data/uav_rgb/envs/vlm-venv/bin/python proto/test_direct_vln.py

覆盖任务书第 6 条要求的契约：
- 输入白名单：forward/act 只接受 frames / instruction_tokens / hidden，没有深度/位姿/目标坐标/真值标签入口；
- 输出形状：action_logits [B,T,4]、stop_logit [B,T]（独立，不是 5 类 softmax）；
- STOP 独立：改 stop 头不影响动作 logits，改动作头不影响 stop logit；
- GRU 重置：hidden=None 等价于零状态，携带状态会改变输出；
- 冻结主干：DINO 参数不 requires_grad、不进 parameters()/state_dict()；
- 词表编码：小写分词、<unk>、补齐/截断；
- 语言输入有效：同一帧换指令，动作/停止 logits 会变（防止语言通路被绕开）。
"""
import importlib.util
import inspect
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from proto.direct_vln import (  # noqa: E402
    ACTION_NAMES, PAD_ID, PAD_TOKEN, UNK_ID, UNK_TOKEN, DirectVLN, DirectVLNConfig,
    build_vocabulary, encode_instruction, tokenize_instruction,
)

VOCAB = [PAD_TOKEN, UNK_TOKEN, "find", "the", "red", "ball", "go", "left", "right", "pillow"]
CFG = DirectVLNConfig(
    model_dim=64, text_embed_dim=16, text_hidden=32, attn_heads=4, temporal_hidden=64,
    visual_dim=32, image_size=64, max_instruction_len=8,
    text_dropout=0.0, attn_dropout=0.0, dropout=0.0,
)


_HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None


@unittest.skipUnless(_HAS_TRANSFORMERS, "训练 helper 测试需要 transformers；用 vlm-venv 跑")
class ActionWeightTests(unittest.TestCase):
    def test_action_weights_and_default(self):
        from proto.train_direct_vln import class_weights_from_counts, parse_args
        counts = dict(zip(ACTION_NAMES, [1, 4, 16, 64]))
        args = ["--mode", "train", "--out", "unused"]
        self.assertEqual(parse_args(args).action_weighting, "inverse")
        for mode, expected in [("inverse", [64, 16, 4, 1]), ("sqrt_inverse", [8, 4, 2, 1])]:
            parsed = parse_args(args + ["--action-weighting", mode])
            actual = class_weights_from_counts(counts, mode=parsed.action_weighting)
            self.assertEqual(len(actual), len(expected))
            for weight, n in zip(actual, expected):
                self.assertAlmostEqual(weight, 4 * n / sum(expected), delta=1e-15)
        self.assertEqual(class_weights_from_counts(counts), class_weights_from_counts(counts, mode="inverse"))
        with self.assertRaises(SystemExit):
            class_weights_from_counts(dict.fromkeys(ACTION_NAMES, 0), mode="sqrt_inverse")

    def test_selection_metric_defaults_and_scores(self):
        from proto.train_direct_vln import parse_args, selection_score
        args = parse_args(["--mode", "train", "--out", "unused"])
        self.assertEqual(args.select_metric, "action_macro_f1")
        metrics = {"action": {"macro_f1": 0.4}, "stop": {"auc": 0.8}}
        self.assertAlmostEqual(selection_score(metrics, "action_macro_f1"), 0.4)
        self.assertAlmostEqual(selection_score(metrics, "stop_auc"), 0.8)
        self.assertAlmostEqual(selection_score(metrics, "combined"), 0.6)
        self.assertIsNone(selection_score({"action": {"macro_f1": None}, "stop": {"auc": 0.8}},
                                          "combined"))
        with self.assertRaises(ValueError):
            selection_score(metrics, "unknown")


@unittest.skipUnless(_HAS_TRANSFORMERS, "位姿图依赖 CLIP 编码器，需 vlm-venv")
class PoseGraphSplitTests(unittest.TestCase):
    def setUp(self):
        from proto import pose_graph_data as pgd

        self.pgd = pgd
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        paths = mock.patch.multiple(pgd, SCENE_JSON_ROOT=str(self.root), COMPASS_V4_ROOT=str(self.root),
                                    FORBIDDEN_SCAN_SCENES=("train", "val"), POSE_GRAPH_SCENES=("train",))
        paths.start()
        self.addCleanup(paths.stop)
        for name in ("train", "val"):
            self.write_scene(name)
        source = self.root / "train"
        rows = [("r0", "train0"), ("r24", "train24"), ("r25", "train25"), ("r54", "train54"),
                ("r55", "train55"), ("r70", "train70"), ("r0", "val0"), ("r0", "train25"),
                ("r0", "not in original"), (None, "unknown")]
        goals = [{"x": i, "y": 0.0, "instructions": [{"route": route, "text": text, "split": "train"}]}
                 for i, (route, text) in enumerate(rows)]
        (source / "goals.json").write_text(json.dumps(goals), encoding="utf-8")
        labels = np.zeros((2, len(goals)), dtype=np.uint8)
        np.savez(source / "labels.npz", pose=np.zeros((2, 5)), bearing_bin=labels, near=labels, path_m=labels + 3)
        for variant in (pgd.POSE_GRAPH_DIR_NAME, pgd.POSE_GRAPH_FLIP_DIR_NAME):
            (self.root / variant).mkdir()
            torch.save({"pose_indices": torch.tensor([1]), "features": torch.ones(1, 2),
                        "sector_dists": torch.ones(1, 3)}, self.root / variant / "train.pt")

    def write_scene(self, name):
        routes = [{"name": f"r{i}", "sage": {"split": "train", "instructions": [{"text": f"{name}{i}"}]}}
                  for i in range(71)]
        routes.insert(2, {"name": "test", "sage": {"split": "test", "instructions": []}})
        routes[0]["sage"]["instructions"].extend([{"text": "val0"}, {"text": "train25"}])
        (self.root / name).mkdir()
        (self.root / name / "scene.json").write_text(json.dumps({"name": name, "routes": routes}), encoding="utf-8")

    def test_cpu_and_tensor_samplers_filter_old_goal_table(self):
        sampler = self.pgd.PoseGraphRolloutSampler(str(self.root))
        self.assertEqual(sampler.graphs[0].goal_texts, {0: ["train0"], 1: ["train24"]})
        entry = {k: torch.ones(2) for k in ("word_raw", "word_aligned", "eos_aligned", "token_mask")}
        bank = {"train0": entry, "train24": entry, "train25": {}, "val0": {}}
        tensors = self.pgd.GpuPoseGraphBank(str(self.root), bank, torch.device("cpu"))
        self.assertEqual(tensors.scenes[0].text_goal.tolist(), [0, 1])

    def test_cache_refresh_never_encodes_stale_evaluation_keys(self):
        bank = {"train25": {}, "val0": {}, "train70": {}}
        with mock.patch.object(self.pgd, "ClipMultimodalEncoder"), mock.patch.object(
                self.pgd, "_append_missing_texts") as store:
            self.pgd.ensure_pose_graph_cache(str(self.root), "unused", device="cpu", text_bank=bank)
        self.assertEqual(store.call_args.args[1], ["", "train0", "train24"])
        self.assertIs(store.call_args.args[2], bank)

    def test_reused_validation_pose_is_rejected(self):
        path = self.root / self.pgd.POSE_GRAPH_DIR_NAME / "train.pt"
        torch.save({"pose_indices": torch.tensor([1, 10])}, path)
        with self.assertRaisesRegex(ValueError, "验证位姿"):
            self.pgd.PoseGraphRolloutSampler(str(self.root))


class _TinyBackbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(3, 3)
        self.big = torch.nn.Linear(8, 8)


class StubEncoder:
    """替代冻结 DINO 的测试桩：固定 token，便于断言确定性。"""

    def __init__(self, num_tokens=9, dim=32, seed=0, frozen_backbone=False):
        self._tokens = torch.randn(32, num_tokens, dim, generator=torch.Generator().manual_seed(seed))
        self.dim = dim
        self.dtype = torch.float32
        self.model = _TinyBackbone() if frozen_backbone else None

    def encode(self, images):
        n = int(torch.as_tensor(images).shape[0])
        if n > self._tokens.shape[0]:
            raise ValueError(f"stub 最多 {self._tokens.shape[0]} 帧，收到 {n}")
        return self._tokens[:n].clone(), None


def make_model(seed=0, frozen_backbone=False, token_seed=None):
    torch.manual_seed(seed)
    return DirectVLN(VOCAB, CFG, encoder=StubEncoder(seed=seed if token_seed is None else token_seed,
                                                   frozen_backbone=frozen_backbone), device="cpu")


def tokens(*ids):
    out = list(ids) + [PAD_ID] * (CFG.max_instruction_len - len(ids))
    return torch.tensor([out], dtype=torch.long)


class EpisodeSourceTests(unittest.TestCase):
    def setUp(self):
        from PIL import Image

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.episode = self.root / "room" / "0"
        self.episode.mkdir(parents=True)
        Image.new("RGB", (640, 640)).save(self.episode / "rgb.png")
        rows = [
            {"frame": "rgb.png", "action_expert": 1, "action_executed": 2, "stop_expert": False},
            {"frame": "rgb.png", "action_expert": 0, "action_executed": 0, "stop_expert": False},
            {"frame": "rgb.png", "action_expert": 0, "action_executed": 0, "stop_expert": True},
        ]
        (self.episode / "actions.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")

    def scan(self, split, policy=None):
        from proto.direct_vln_data import scan_episodes

        manifest = {"split": split, "camera": {"width": 640, "height": 640}, "vln": {"text": "出门后悬停"}}
        if policy is not None:
            manifest["split_policy"] = policy
        (self.episode / "episode_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return scan_episodes(str(self.root), split, with_sector_dists=False)

    def test_diagnostic_runs_are_not_demonstrations_even_with_teacher_labels(self):
        for split, policy in (("train", "diag-vln-eval"), ("val", "diag-vln-eval"),
                              ("train", "diag-train-scene"), ("train", "diag-manual-split")):
            with self.subTest(split=split, policy=policy), self.assertRaisesRegex(SystemExit, policy):
                self.scan(split, policy)

    def test_recorded_actions_and_stop_are_distinct_from_teacher_motion(self):
        for split, policy in (("train", "geometry_gid"), ("val", None)):
            episode, = self.scan(split, policy)
            self.assertEqual(episode.actions.tolist(), [1, 0, 0])
            self.assertEqual(episode.prev_actions.tolist(), [0, 2, 0])
            self.assertEqual(episode.stops.tolist(), [0, 0, 1])


class VocabularyTests(unittest.TestCase):
    def test_lowercase_tokenize(self):
        self.assertEqual(tokenize_instruction("Find the RED Ball, near Tea-Table!"),
                         ["find", "the", "red", "ball", "near", "tea", "table"])
        self.assertEqual(tokenize_instruction("  ...  "), [])
        with self.assertRaises(TypeError):
            tokenize_instruction(None)

    def test_build_vocab_order(self):
        vocab = build_vocabulary(["Find the red ball", "the ball is red"])
        self.assertEqual(vocab[:2], [PAD_TOKEN, UNK_TOKEN])
        self.assertEqual(vocab[2:], sorted(vocab[2:]))
        self.assertIn("find", vocab)

    def test_encode_pad_unk_truncate(self):
        ids = encode_instruction("find zzz ball", VOCAB, max_len=6)
        self.assertEqual(len(ids), 6)
        self.assertEqual(ids[0], VOCAB.index("find"))
        self.assertEqual(ids[1], UNK_ID)
        self.assertEqual(ids[2], VOCAB.index("ball"))
        self.assertEqual(ids[3:], [PAD_ID] * 3)
        long_ids = encode_instruction("find the red ball go left right pillow find", VOCAB, max_len=4)
        self.assertEqual(len(long_ids), 4)
        self.assertEqual(long_ids, [VOCAB.index("find"), VOCAB.index("the"), VOCAB.index("red"),
                                    VOCAB.index("ball")])


class InterfaceTests(unittest.TestCase):
    def test_forward_signature_whitelist(self):
        for method in (DirectVLN.forward, DirectVLN.act):
            params = list(inspect.signature(method).parameters)
            self.assertEqual(params, ["self", "frames", "instruction_tokens", "hidden"], method.__name__)
        model = make_model()
        frames = torch.randint(0, 255, (1, 1, 3, 64, 64), dtype=torch.uint8)
        tok = tokens(VOCAB.index("find"), VOCAB.index("ball"))
        with self.assertRaises(TypeError):
            model(frames, tok, None, depth=torch.zeros(1, 1, 64, 64))
        with self.assertRaises(TypeError):
            model(frames, tok, goal_xy=torch.zeros(1, 1, 2))

    def test_no_ground_truth_entry(self):
        model = make_model()
        self.assertFalse(hasattr(model, "compute_loss"))
        self.assertFalse(hasattr(model, "loss"))
        out = model(torch.randint(0, 255, (2, 1, 3, 64, 64), dtype=torch.uint8),
                    torch.tensor([[2, 3, 4, 0, 0, 0, 0, 0], [5, 6, 7, 8, 0, 0, 0, 0]]))
        self.assertEqual(set(out), {"action_logits", "stop_logit", "hidden", "fused", "temporal", "grid"})

    def test_output_shapes(self):
        model = make_model().eval()
        frames = torch.randint(0, 255, (2, 3, 3, 64, 64), dtype=torch.uint8)
        tok = torch.tensor([[2, 3, 4, 0, 0, 0, 0, 0], [5, 6, 7, 8, 0, 0, 0, 0]])
        out = model(frames, tok)
        self.assertEqual(tuple(out["action_logits"].shape), (2, 3, 4))
        self.assertEqual(tuple(out["stop_logit"].shape), (2, 3))
        self.assertEqual(tuple(out["hidden"].shape), (1, 2, 64))
        self.assertEqual(tuple(out["fused"].shape), (2, 3, 64))
        self.assertEqual(tuple(out["temporal"].shape), (2, 3, 64))
        probs = torch.softmax(out["action_logits"].float(), dim=-1)
        torch.testing.assert_close(probs.sum(-1), torch.ones(2, 3))
        self.assertEqual(model.action_head.out_features, 4)
        self.assertEqual(model.stop_head.out_features, 1)
        self.assertEqual(list(ACTION_NAMES), ["SAFE_NEUTRAL", "FORWARD_SLOW", "YAW_LEFT", "YAW_RIGHT"])

    def test_stop_head_independent_of_action_head(self):
        model = make_model().eval()
        frames = torch.randint(0, 255, (2, 2, 3, 64, 64), dtype=torch.uint8)
        tok = torch.tensor([[2, 3, 4, 0, 0, 0, 0, 0], [5, 6, 7, 8, 0, 0, 0, 0]])
        base = model(frames, tok)
        with torch.no_grad():
            model.stop_head.weight.add_(1.0)
            model.stop_head.bias.add_(0.5)
        after_stop = model(frames, tok)
        torch.testing.assert_close(base["action_logits"], after_stop["action_logits"])
        self.assertGreater((base["stop_logit"] - after_stop["stop_logit"]).abs().max().item(), 0.0)
        with torch.no_grad():
            model.stop_head.weight.sub_(1.0)
            model.stop_head.bias.sub_(0.5)
        with torch.no_grad():
            model.action_head.weight.add_(1.0)
        after_action = model(frames, tok)
        torch.testing.assert_close(base["stop_logit"], after_action["stop_logit"])
        self.assertGreater((after_stop["action_logits"] - after_action["action_logits"]).abs().max().item(), 0.0)

    def test_act_contract(self):
        model = make_model().eval()
        frame = torch.randint(0, 255, (3, 64, 64), dtype=torch.uint8)
        tok = tokens(VOCAB.index("go"), VOCAB.index("left"))
        out = model.act(frame, tok)
        self.assertEqual(int(out["action"].shape[0]), 1)
        self.assertIn(out["action_name"][0], ACTION_NAMES)
        self.assertEqual(tuple(out["action_logits"].shape), (1, 4))
        self.assertEqual(tuple(out["stop_logit"].shape), (1,))
        fwd = model(frame.unsqueeze(0).unsqueeze(0), tok)
        torch.testing.assert_close(out["action_logits"], fwd["action_logits"][:, -1].float())
        with torch.no_grad():
            model.stop_head.bias.fill_(20.0)
        forced = model.act(frame, tok)
        self.assertTrue(bool(forced["stop"][0]))
        torch.testing.assert_close(forced["action_logits"], out["action_logits"])


class TemporalStateTests(unittest.TestCase):
    def test_hidden_none_equals_zeros(self):
        model = make_model().eval()
        frames = torch.randint(0, 255, (2, 3, 3, 64, 64), dtype=torch.uint8)
        tok = torch.tensor([[2, 3, 4, 0, 0, 0, 0, 0], [5, 6, 7, 8, 0, 0, 0, 0]])
        a = model(frames, tok)
        zeros = model.reset_hidden(2)
        self.assertEqual(tuple(zeros.shape), (1, 2, 64))
        b = model(frames, tok, zeros)
        torch.testing.assert_close(a["action_logits"], b["action_logits"])
        torch.testing.assert_close(a["hidden"], b["hidden"])
        c = model(frames, tok)
        torch.testing.assert_close(a["action_logits"], c["action_logits"])

    def test_carry_changes_output_and_validation(self):
        model = make_model().eval()
        tok = tokens(VOCAB.index("find"), VOCAB.index("pillow"))
        f1 = torch.randint(0, 255, (1, 1, 3, 64, 64), dtype=torch.uint8)
        f2 = torch.randint(0, 255, (1, 1, 3, 64, 64), dtype=torch.uint8)
        out1 = model(f1, tok)
        carried = model(f2, tok, out1["hidden"])
        reset = model(f2, tok)
        self.assertGreater((carried["action_logits"] - reset["action_logits"]).abs().max().item(), 0.0)
        with self.assertRaises(ValueError):
            model(f2, tok, torch.zeros(1, 2, 64))
        two = model.reset_hidden(2)
        torch.testing.assert_close(two, torch.zeros(1, 2, 64))


class FrozenBackboneTests(unittest.TestCase):
    def test_backbone_frozen_and_excluded(self):
        model = make_model(frozen_backbone=True)
        enc = model.encoder
        self.assertTrue(all(not p.requires_grad for p in enc.model.parameters()))
        self.assertTrue(all(p.numel() > 0 for p in enc.model.parameters()))
        self.assertNotIn("encoder", dict(model.named_modules()))
        self.assertFalse(any(k.startswith("encoder.") for k in model.state_dict()))
        self.assertFalse(any(k.startswith("encoder.") for k in model.checkpoint_state_dict()))
        total_model = sum(p.numel() for p in model.parameters())
        self.assertEqual(total_model, model.num_trainable_parameters())
        self.assertEqual(model.num_frozen_parameters(), sum(p.numel() for p in enc.model.parameters()))
        opt_ids = {id(p) for p in torch.optim.AdamW(model.trainable_parameters(), lr=1e-3).param_groups[0]["params"]}
        self.assertFalse(opt_ids & {id(p) for p in enc.model.parameters()})

    def test_state_dict_roundtrip(self):
        a = make_model(seed=1, token_seed=7).eval()
        b = make_model(seed=2, token_seed=7).eval()
        b.load_state_dict(a.state_dict(), strict=True)
        frames = torch.randint(0, 255, (2, 2, 3, 64, 64), dtype=torch.uint8)
        tok = torch.tensor([[2, 3, 4, 0, 0, 0, 0, 0], [5, 6, 7, 8, 0, 0, 0, 0]])
        torch.testing.assert_close(a(frames, tok)["action_logits"], b(frames, tok)["action_logits"])


class LanguagePathTests(unittest.TestCase):
    def test_language_changes_outputs(self):
        model = make_model(seed=3).eval()
        frame = torch.randint(0, 255, (1, 1, 3, 64, 64), dtype=torch.uint8)
        a = model.act(frame, tokens(VOCAB.index("find"), VOCAB.index("ball")))
        b = model.act(frame, tokens(VOCAB.index("go"), VOCAB.index("left")))
        self.assertGreater((a["action_logits"] - b["action_logits"]).abs().max().item(), 0.0)
        self.assertGreater((a["stop_logit"] - b["stop_logit"]).abs().max().item(), 0.0)


class _StubClipEncoder:
    def __init__(self, num_patches=196, seed=11):
        gen = torch.Generator().manual_seed(seed)
        self._proj_raw = torch.randn(192, num_patches * 768, generator=gen) * 0.01
        self._proj_aln = torch.randn(192, num_patches * 512, generator=gen) * 0.01
        self._num_patches = num_patches
        self.dtype = torch.float32
        self.model = None
        self.grid = None

    def encode(self, images):
        x = torch.as_tensor(images).float()
        if x.ndim == 3:
            x = x.unsqueeze(0)
        pooled = torch.nn.functional.adaptive_avg_pool2d(x, (8, 8)).reshape(x.shape[0], 192) / 255.0
        raw = (pooled @ self._proj_raw).view(x.shape[0], self._num_patches, 768)
        aligned = torch.nn.functional.normalize(
            (pooled @ self._proj_aln).view(x.shape[0], self._num_patches, 512) + 1e-4, dim=-1)
        return torch.cat([raw, aligned], dim=-1), None

    def encode_text_ids(self, token_ids):
        from proto.clip_encoder import clip_valid_mask
        mask = clip_valid_mask(token_ids)
        bsz, seq_len = token_ids.shape
        base = (token_ids.float().unsqueeze(-1) / 50000.0).expand(bsz, seq_len, 512)
        grid = torch.linspace(-1.0, 1.0, 512, device=token_ids.device).view(1, 1, 512)
        word_raw = torch.sin(base * 13.0 + grid) * mask.float().unsqueeze(-1)
        word_aligned = torch.nn.functional.normalize(word_raw + 1e-4, dim=-1) * mask.float().unsqueeze(-1)
        eos_aligned = torch.nn.functional.normalize(word_raw.sum(dim=1) + 1e-4, dim=-1)
        return {"word_raw": word_raw, "word_aligned": word_aligned,
                "eos_aligned": eos_aligned, "token_mask": mask}


class ClipCausalTransformerTests(unittest.TestCase):
    def _make_clip_tf(self, seed=5):
        torch.manual_seed(seed)
        cfg = DirectVLNConfig(
            model_dim=64, attn_heads=4, temporal_hidden=64, visual_dim=1280,
            image_size=64, max_instruction_len=12, backbone="clip", clip_image_size=448,
            temporal_arch="causal_transformer", temporal_layers=2, stop_threshold=0.35,
            dropout=0.0, attn_dropout=0.0, text_dropout=0.0,
        )
        return DirectVLN([PAD_TOKEN, UNK_TOKEN], cfg, encoder=_StubClipEncoder(), device="cpu").eval()

    def test_full_sequence_matches_step_by_step_closed_loop(self):
        model = self._make_clip_tf()
        frames = torch.randint(0, 255, (1, 4, 3, 64, 64), dtype=torch.uint8)
        tok = torch.tensor([[49406, 1416, 518, 12182, 49407, 49407, 49407, 49407, 49407, 49407, 49407, 49407]])
        full_out = model(frames, tok)

        hidden = None
        for step in range(4):
            step_res = model.act(frames[:, step], tok, hidden)
            hidden = step_res["hidden"]
            torch.testing.assert_close(step_res["action_logits"], full_out["action_logits"][:, step],
                                       atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(step_res["stop_logit"], full_out["stop_logit"][:, step],
                                       atol=1e-5, rtol=1e-5)

    def test_forward_cached_matches_live_forward(self):
        model = self._make_clip_tf()
        frames = torch.randint(0, 255, (1, 3, 3, 64, 64), dtype=torch.uint8)
        tok = torch.tensor([[49406, 2001, 3002, 49407, 49407, 49407, 49407, 49407, 49407, 49407, 49407, 49407]])
        live = model(frames, tok)
        vis_cached, _ = model.encoder.encode(frames.reshape(3, 3, 64, 64))
        tpack = model.encoder.encode_text_ids(tok)
        cached = model.forward_cached(vis_cached.unsqueeze(0), tok, tpack)
        torch.testing.assert_close(live["action_logits"], cached["action_logits"], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(live["stop_logit"], cached["stop_logit"], atol=1e-5, rtol=1e-5)

    def test_goal_film_causal_equivalence_and_min_stop_steps(self):
        from proto.direct_dino_adapter import DirectDinoAdapter
        torch.manual_seed(9)
        cfg = DirectVLNConfig(
            model_dim=64, attn_heads=4, temporal_hidden=64, visual_dim=1280,
            image_size=64, max_instruction_len=12, backbone="clip", clip_image_size=448,
            temporal_arch="causal_transformer", temporal_layers=2, struct_dim=32,
            fusion_layers=2, goal_film=True, stop_threshold=0.01, min_stop_steps=3,
            dropout=0.0, attn_dropout=0.0, text_dropout=0.0,
        )
        model = DirectVLN([PAD_TOKEN, UNK_TOKEN], cfg, encoder=_StubClipEncoder(), device="cpu").eval()
        frames = torch.randint(0, 255, (1, 4, 3, 64, 64), dtype=torch.uint8)
        tok = torch.tensor([[49406, 1416, 518, 12182, 49407, 49407, 49407, 49407, 49407, 49407, 49407, 49407]])
        full_out = model(frames, tok)
        hidden = None
        for step in range(4):
            step_res = model.act(frames[:, step], tok, hidden)
            hidden = step_res["hidden"]
            torch.testing.assert_close(step_res["action_logits"], full_out["action_logits"][:, step],
                                       atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(step_res["stop_logit"], full_out["stop_logit"][:, step],
                                       atol=1e-5, rtol=1e-5)
        adapter = DirectDinoAdapter(model, allow_empty_instruction=True)
        adapter._tokens = lambda _txt: tok[0].tolist()
        rgb_np = frames[0, 0].permute(1, 2, 0).numpy()
        self.assertEqual(adapter.step(rgb_np, "fly to sofa").kind, "action")
        self.assertEqual(adapter.step(rgb_np, "fly to sofa").kind, "action")
        self.assertEqual(adapter.step(rgb_np, "fly to sofa").kind, "action")
        self.assertEqual(adapter.step(rgb_np, "fly to sofa").kind, "task_stop")

    def test_joint_fusion_causal_equivalence_and_language_sensitivity(self):
        torch.manual_seed(17)
        cfg = DirectVLNConfig(
            model_dim=64, attn_heads=4, temporal_hidden=64, visual_dim=1280,
            image_size=64, max_instruction_len=12, backbone="clip", clip_image_size=448,
            temporal_arch="causal_transformer", temporal_layers=2,
            fusion_layers=3, joint_fusion=True, stop_threshold=0.35, min_stop_steps=5,
            dropout=0.0, attn_dropout=0.0, text_dropout=0.0,
        )
        model = DirectVLN([PAD_TOKEN, UNK_TOKEN], cfg, encoder=_StubClipEncoder(), device="cpu").eval()
        frames = torch.randint(0, 255, (1, 3, 3, 64, 64), dtype=torch.uint8)
        tok_a = torch.tensor([[49406, 1416, 518, 12182, 49407, 49407, 49407, 49407, 49407, 49407, 49407, 49407]])
        tok_b = torch.tensor([[49406, 8812, 912, 4321, 49407, 49407, 49407, 49407, 49407, 49407, 49407, 49407]])
        full_a = model(frames, tok_a)
        full_b = model(frames, tok_b)
        self.assertGreater((full_a["action_logits"] - full_b["action_logits"]).abs().max().item(), 1e-4)
        hidden = None
        for step in range(3):
            step_res = model.act(frames[:, step], tok_a, hidden)
            hidden = step_res["hidden"]
            torch.testing.assert_close(step_res["action_logits"], full_a["action_logits"][:, step],
                                       atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(step_res["stop_logit"], full_a["stop_logit"][:, step],
                                       atol=1e-5, rtol=1e-5)

    def test_joint_fusion_chunking_is_exact_across_chunk_boundary(self):
        import proto.direct_vln as dv_mod
        torch.manual_seed(23)
        cfg = DirectVLNConfig(
            model_dim=64, attn_heads=4, temporal_hidden=64, visual_dim=1280,
            image_size=64, max_instruction_len=12, backbone="clip", clip_image_size=448,
            temporal_arch="causal_transformer", temporal_layers=2,
            fusion_layers=3, joint_fusion=True, dropout=0.0, attn_dropout=0.0, text_dropout=0.0,
        )
        model = DirectVLN([PAD_TOKEN, UNK_TOKEN], cfg, encoder=_StubClipEncoder(), device="cpu").eval()
        vis = torch.randn(2, 5, 196, 1280)
        tok = torch.tensor([[49406, 1416, 518, 49407, 49407, 49407, 49407, 49407, 49407, 49407, 49407, 49407],
                            [49406, 8812, 912, 49407, 49407, 49407, 49407, 49407, 49407, 49407, 49407, 49407]])
        tpack = model.encoder.encode_text_ids(tok)
        unchunked = model.forward_cached(vis, tok, tpack)
        old_chunk = dv_mod._FUSION_FRAME_CHUNK
        dv_mod._FUSION_FRAME_CHUNK = 3
        try:
            chunked = model.forward_cached(vis, tok, tpack)
        finally:
            dv_mod._FUSION_FRAME_CHUNK = old_chunk
        torch.testing.assert_close(unchunked["action_logits"], chunked["action_logits"], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(unchunked["stop_logit"], chunked["stop_logit"], atol=1e-5, rtol=1e-5)

    @unittest.skipUnless(_HAS_TRANSFORMERS, "训练损失与数据解析测试需要 transformers；用 vlm-venv 跑")
    def test_corner_focus_loss_and_stop_expert_priority(self):
        from PIL import Image
        from proto import direct_vln_data as dvd
        from proto.train_direct_vln import _committed_turn_oscillation_loss, loss_parts

        logits_bad = torch.tensor([[[0.0, 0.0, 2.0, 0.0], [0.0, 0.0, 0.1, 2.5]]])
        logits_good = torch.tensor([[[0.0, 0.0, 2.0, 0.0], [0.0, 0.0, 2.5, 0.1]]])
        acts = torch.tensor([[2, 2]])
        valid = torch.tensor([[True, True]])
        self.assertGreater(_committed_turn_oscillation_loss(logits_bad, acts, valid).item(),
                           _committed_turn_oscillation_loss(logits_good, acts, valid).item())

        out = {"action_logits": logits_bad, "stop_logit": torch.tensor([[0.2, -0.5]]),
               "temporal": torch.zeros(1, 2, 64), "fused": torch.zeros(1, 2, 64)}
        batch = {
            "actions": acts, "stops": torch.tensor([[0.0, 0.0]]), "valid": valid,
            "raw_clearance": torch.tensor([[0.20, 0.18]]),
            "disagreed": torch.tensor([[1.0, 1.0]]),
            "stop_disagreed": torch.tensor([[1.0, 0.0]]),
        }
        parts = loss_parts(out, batch, torch.ones(4), torch.tensor(8.0), 1.0, corner_focus=True)
        self.assertTrue(torch.isfinite(parts["total"]))

        with tempfile.TemporaryDirectory() as tmp:
            Image.new("RGB", (8, 8)).save(os.path.join(tmp, "rgb_00000.png"))
            rows = [{
                "step": 0, "frame": "rgb_00000.png", "action_expert": 2, "action_proposed": 1,
                "action_intervention": "dagger_veto_premature_stop",
                "stop_requested": True, "stop_expert": False, "model_stop_requested": True,
                "bearing_bin": 2, "clearance_m": 0.24, "pose_before": {"x": 0.0, "y": 0.0},
            }]
            parsed = dvd._parse_action_rows(tmp, rows, {"x": 5.0, "y": 0.0}, "agent_stop", True, True)
            self.assertEqual(float(parsed["stops"][0]), 0.0)
            self.assertEqual(float(parsed["disagreed"][0]), 1.0)
            self.assertEqual(float(parsed["stop_disagreed"][0]), 1.0)
            self.assertAlmostEqual(float(parsed["raw_clearance_m"][0]), 0.24, places=4)

    def test_dual_stream_causal_equivalence_and_language_invariant_sectors(self):
        torch.manual_seed(31)
        cfg = DirectVLNConfig(
            model_dim=128, attn_heads=4, temporal_hidden=128, visual_dim=1280,
            image_size=64, max_instruction_len=12, backbone="clip", clip_image_size=448,
            temporal_arch="causal_transformer", temporal_layers=2,
            fusion_layers=3, joint_fusion=True, dual_stream=True,
            stop_threshold=0.50, min_stop_steps=6, stop_confirm_streak=2,
            dropout=0.0, attn_dropout=0.0, text_dropout=0.0, ctrl_shortcut_dropout=0.0,
        )
        model = DirectVLN([PAD_TOKEN, UNK_TOKEN], cfg, encoder=_StubClipEncoder(), device="cpu").eval()
        frames = torch.randint(0, 255, (1, 4, 3, 64, 64), dtype=torch.uint8)
        tok_a = torch.tensor([[49406, 1416, 518, 12182, 49407, 49407, 49407, 49407, 49407, 49407, 49407, 49407]])
        tok_b = torch.tensor([[49406, 8812, 912, 4321, 49407, 49407, 49407, 49407, 49407, 49407, 49407, 49407]])

        full_a = model(frames, tok_a)
        sec_a = model.predict_sector_dists(full_a["fused"]).clone()
        full_b = model(frames, tok_b)
        sec_b = model.predict_sector_dists(full_b["fused"]).clone()
        self.assertEqual(set(full_a), {"action_logits", "stop_logit", "hidden", "fused", "temporal", "grid"})
        self.assertGreater((full_a["action_logits"] - full_b["action_logits"]).abs().max().item(), 1e-4)
        torch.testing.assert_close(sec_a, sec_b, atol=1e-6, rtol=1e-6)

        hidden = None
        for step in range(4):
            step_res = model.act(frames[:, step], tok_a, hidden)
            hidden = step_res["hidden"]
            torch.testing.assert_close(step_res["action_logits"], full_a["action_logits"][:, step],
                                       atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(step_res["stop_logit"], full_a["stop_logit"][:, step],
                                       atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(step_res["sector_dists"], sec_a[:, step], atol=1e-5, rtol=1e-5)

    @unittest.skipUnless(_HAS_TRANSFORMERS, "BPE 切分与训练根因回归测试需要 transformers；用 vlm-venv 跑")
    def test_p0_leakage_flip_and_clause_split_fixes(self):
        from proto import pose_graph_data as pgd
        from proto.clip_encoder import DEFAULT_CLIP_DIR, load_clip_tokenizer, split_clip_clauses, tokenize_clip_instruction
        from proto.train_direct_vln import _mirror_cached_or_rgb

        self.assertNotIn("sage3d_839992", pgd.POSE_GRAPH_SCENES)
        self.assertIn("sage3d_839992", pgd.FORBIDDEN_SCAN_SCENES)

        vis_3d = torch.randn(3, 196, 1280)
        vis_flip_3d = torch.randn(3, 196, 1280)
        acts = torch.tensor([1, 2, 3])
        prevs = torch.tensor([0, 3, 2])
        bbs = torch.tensor([0, 1, 7])
        scs = torch.tensor([[1.0, 0.0], [0.7, 0.7], [0.7, -0.7]])
        secs = torch.tensor([[1.0, 2.0, 3.0], [0.5, 1.5, 2.5], [2.0, 2.0, 0.4]])

        no_flip = _mirror_cached_or_rgb(vis_3d, acts, bbs, scs, vis_flip_seg=None, prev_act_seg=prevs, sec_seg=secs)
        torch.testing.assert_close(no_flip[0], vis_3d)
        self.assertEqual(no_flip[1].tolist(), [1, 2, 3])

        true_flip = _mirror_cached_or_rgb(
            vis_3d, acts, bbs, scs, vis_flip_seg=vis_flip_3d, prev_act_seg=prevs, sec_seg=secs)
        torch.testing.assert_close(true_flip[0], vis_flip_3d)
        self.assertEqual(true_flip[1].tolist(), [1, 3, 2])
        self.assertEqual(true_flip[2].tolist(), [0, 7, 1])
        self.assertEqual(true_flip[4].tolist(), [0, 2, 3])
        torch.testing.assert_close(true_flip[5][0], torch.tensor([3.0, 2.0, 1.0]))

        if os.path.isdir(DEFAULT_CLIP_DIR):
            tok = load_clip_tokenizer(DEFAULT_CLIP_DIR)
            ids = tokenize_clip_instruction(
                "Take the book from the bedside table and place it near the refrigerator.", 64, DEFAULT_CLIP_DIR)
            single_ids = tokenize_clip_instruction(
                "Fly near the armchair in the living room.", 64, DEFAULT_CLIP_DIR)
            from_to_ids = tokenize_clip_instruction(
                "Fly from the sofa to the kitchen counter.", 64, DEFAULT_CLIP_DIR)
            empty_ids = tokenize_clip_instruction("", 64, DEFAULT_CLIP_DIR)
            split = split_clip_clauses(
                torch.tensor([ids, empty_ids, single_ids, from_to_ids]), DEFAULT_CLIP_DIR)
            goal_words = [tok.decode([ids[i]]).strip().lower() for i in torch.where(split["goal_token_mask"][0])[0].tolist()]
            self.assertIn("refrigerator", goal_words)
            self.assertNotIn("book", goal_words)
            self.assertEqual(float(split["has_goal"][1]), 0.0)
            single_words = [tok.decode([single_ids[i]]).strip().lower()
                            for i in torch.where(split["goal_token_mask"][2])[0].tolist()]
            self.assertEqual(float(split["has_start"][2]), 0.0)
            self.assertIn("armchair", single_words)
            from_to_words = [tok.decode([from_to_ids[i]]).strip().lower()
                             for i in torch.where(split["goal_token_mask"][3])[0].tolist()]
            self.assertEqual(float(split["has_start"][3]), 1.0)
            self.assertIn("kitchen", from_to_words)
            self.assertNotIn("sofa", from_to_words)

    def test_ponytail_ast_max_nesting_gate(self):
        import ast
        control = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.With, ast.AsyncWith, ast.Match)

        def depth_of(node, cur=0):
            nxt = cur + (1 if isinstance(node, control) else 0)
            children = [depth_of(c, nxt) for c in ast.iter_child_nodes(node)
                        if not isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef))]
            return max([nxt, *children])

        for rel in ("proto/clip_encoder.py", "proto/direct_vln.py", "proto/direct_dino_adapter.py",
                    "proto/direct_vln_data.py", "proto/pose_graph_data.py",
                    "proto/train_direct_vln.py", "tools/eval_direct_vln_suite.py",
                    "proto/doorway_transformer.py", "proto/doorway_returns.py", "proto/doorway_sampling.py",
                    "proto/doorway_transfer.py", "proto/doorway_coverage.py", "sim/3dgs/doorway_rollout.py"):
            source = Path(ROOT, rel).read_text(encoding="utf-8")
            tree = ast.parse(source)
            offenders = [(n.name, depth_of(n)) for n in ast.walk(tree)
                         if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and depth_of(n) > 2]
            self.assertEqual(offenders, [], f"{rel} 存在超过 2 层控制流嵌套的函数：{offenders}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
