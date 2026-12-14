#!/usr/bin/env python3
"""proto/dino_encoder.py 的验收：CPU 冒烟 + GPU 真实冒烟 + 40x40 网格/内参换算。

从仓库根用 vlm-venv 跑（GPU 那组需要卡上有 >= 6 GiB 空闲，否则整组跳过并写明原因）：
  /root/rivermind-data/uav_rgb/envs/vlm-venv/bin/python proto/test_dino_encoder.py

GPU 组的峰值显存与吞吐以一行 DINO_GPU_MEASURE {json} 打印，便于收集。
权重 sha256 默认只查文件大小和文件名；设 DINO_VERIFY_SHA256=1 才做 343 MB 全量哈希（约 40 s）。
"""
import json
import math
import os
import sys
import time
import unittest

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# tools/check.sh 用 3dgs-venv 跑 proto/，那个解释器没有 transformers；缺依赖或缺权重时整组 skip
# 并写明原因，不能 import 崩成 error（会染红一键检查却什么也没测）。有依赖（vlm-venv）时下面断言一条不少。
_ENCODER_SKIP = None
try:
    from proto import dino_encoder  # noqa: E402
except ImportError as exc:  # 主要就是 ModuleNotFoundError: transformers
    dino_encoder = None
    _ENCODER_SKIP = f"proto/dino_encoder 依赖 transformers（需 vlm-venv）：{exc}"
else:
    if not os.path.isfile(dino_encoder.DEFAULT_WEIGHTS):
        _ENCODER_SKIP = f"缺 DINOv3 权重 {dino_encoder.DEFAULT_WEIGHTS}（需 vlm-venv 且权重就位）"


def _needs_encoder(cls):
    """缺 transformers/权重时整类跳过并报原因；依赖齐备时原样返回，真实测试照跑。"""
    return cls if _ENCODER_SKIP is None else unittest.skip(_ENCODER_SKIP)(cls)


WEIGHTS = dino_encoder.DEFAULT_WEIGHTS if dino_encoder is not None else None
EXPECTED_KEYS = 188
EXPECTED_ELEMENTS = 85_697_296
EXPECTED_PARAMS = 85_660_416          # HF 模型参数：比 checkpoint 少 12*768 个 k bias、12*2304 个 bias_mask、16 个 periods
EXPECTED_HF_KEYS = 211

_ENCODERS = {}


def encoder(device):
    """测试进程内复用，避免反复读 343 MB 权重。"""
    if device not in _ENCODERS:
        _ENCODERS[device] = dino_encoder.DinoV3Encoder(device=device)
    return _ENCODERS[device]


@_needs_encoder
class MetaCheckpointTests(unittest.TestCase):
    """不起模型，只核对 Meta .pth 本身。"""

    @classmethod
    def setUpClass(cls):
        cls.sd = torch.load(WEIGHTS, map_location="cpu", weights_only=True)

    def test_file_is_the_vitb16_checkpoint(self):
        self.assertIn("vitb16", os.path.basename(WEIGHTS))
        self.assertEqual(os.path.getsize(WEIGHTS), dino_encoder.WEIGHTS_BYTES)

    def test_key_count_and_total_elements(self):
        self.assertEqual(len(self.sd), EXPECTED_KEYS)
        self.assertEqual(sum(value.numel() for value in self.sd.values()), EXPECTED_ELEMENTS)
        for key in ("cls_token", "storage_tokens", "mask_token", "patch_embed.proj.weight",
                    "blocks.0.attn.qkv.weight", "blocks.11.mlp.fc2.weight", "norm.weight",
                    "rope_embed.periods"):
            self.assertIn(key, self.sd)

    def test_core_shapes_match_vitb16(self):
        self.assertEqual(tuple(self.sd["cls_token"].shape), (1, 1, 768))
        self.assertEqual(tuple(self.sd["storage_tokens"].shape), (1, 4, 768))
        self.assertEqual(tuple(self.sd["mask_token"].shape), (1, 768))
        self.assertEqual(tuple(self.sd["patch_embed.proj.weight"].shape), (768, 3, 16, 16))
        self.assertEqual(tuple(self.sd["blocks.0.attn.qkv.weight"].shape), (2304, 768))
        self.assertEqual(tuple(self.sd["blocks.0.mlp.fc1.weight"].shape), (3072, 768))
        self.assertEqual(len([key for key in self.sd if key.startswith("blocks.11.")]), 15)

    def test_attention_bias_and_bias_mask_are_all_zero(self):
        for layer in range(12):
            bias = self.sd[f"blocks.{layer}.attn.qkv.bias"]
            mask = self.sd[f"blocks.{layer}.attn.qkv.bias_mask"]
            self.assertEqual(float(bias.abs().max()), 0.0, f"layer {layer} qkv.bias 不是全 0")
            self.assertEqual(float(mask.abs().max()), 0.0, f"layer {layer} bias_mask 不是全 0")

    def test_rope_periods_match_the_hf_analytic_inv_freq(self):
        periods = self.sd["rope_embed.periods"].float()
        inv_freq = 1.0 / 100.0 ** torch.arange(0, 1, 4 / 64, dtype=torch.float32)
        rel = ((1.0 / periods - inv_freq).abs() / inv_freq).max().item()
        self.assertLess(rel, 5e-3, f"periods 与解析式差 {rel:.2e}，不是同一组频率")

    def test_sha256_when_explicitly_requested(self):
        if os.environ.get("DINO_VERIFY_SHA256") != "1":
            self.skipTest("设 DINO_VERIFY_SHA256=1 才做 343 MB 全量哈希（约 40 s）")
        self.assertEqual(dino_encoder.DinoV3Encoder.sha256(WEIGHTS), dino_encoder.WEIGHTS_SHA256)


@_needs_encoder
class LoadTests(unittest.TestCase):
    """Meta 权重 -> HF 模型的加载报告与冻结状态。"""

    @classmethod
    def setUpClass(cls):
        cls.enc = encoder("cpu")

    def test_strict_load_has_no_missing_or_unexpected_keys(self):
        self.assertEqual(self.enc.missing_keys, [])
        self.assertEqual(self.enc.unexpected_keys, [])
        self.assertEqual(self.enc.load_report["num_source_keys"], EXPECTED_KEYS)
        self.assertEqual(self.enc.load_report["num_hf_keys"], EXPECTED_HF_KEYS)
        dropped = self.enc.load_report["dropped"]
        self.assertEqual(len(dropped), 12 + 12 + 1)          # k bias x12、bias_mask x12、rope periods x1
        self.assertLess(self.enc.load_report["rope_periods_max_rel_err"], 5e-3)

    def test_parameter_counts(self):
        self.assertEqual(self.enc.num_parameters, EXPECTED_PARAMS)
        self.assertEqual(self.enc.num_trainable_parameters, 0)
        self.assertEqual(self.enc.num_prefix_tokens, 5)      # cls + 4 registers

    def test_model_is_frozen_and_in_eval_mode(self):
        self.assertFalse(self.enc.model.training)
        self.assertTrue(all(not parameter.requires_grad for parameter in self.enc.model.parameters()))

    def test_config_matches_vitb16(self):
        config = self.enc.config
        self.assertEqual((config.hidden_size, config.num_hidden_layers, config.num_attention_heads), (768, 12, 12))
        self.assertEqual((config.intermediate_size, config.num_register_tokens), (3072, 4))
        self.assertEqual((config.patch_size, config.rope_theta), (16, 100.0))
        self.assertFalse(config.key_bias)
        self.assertEqual(config.image_size, 640)


@_needs_encoder
class CpuSmokeTests(unittest.TestCase):
    """一张 640x640 合成输入走通前向：形状、有限值、batch 一致性、无梯度。"""

    @classmethod
    def setUpClass(cls):
        cls.enc = encoder("cpu")

    def test_single_image_shape_and_finite(self):
        torch.manual_seed(0)
        image = torch.rand(1, 3, 640, 640)
        tokens, grid = self.enc.encode(image)
        self.assertEqual(tuple(tokens.shape), (1, 1600, 768))
        self.assertEqual(tokens.dtype, torch.float32)
        self.assertTrue(torch.isfinite(tokens).all())
        self.assertEqual(grid.as_dict(), {"grid_h": 40, "grid_w": 40, "stride": 16,
                                          "image_h": 640, "image_w": 640, "num_tokens": 1600})
        self.assertFalse(tokens.requires_grad)
        self.assertGreater(float(tokens.std()), 0.0)

    def test_batch_matches_single_image_encoding(self):
        torch.manual_seed(1)
        images = torch.rand(2, 3, 640, 640)
        batch, _ = self.enc.encode(images)
        first, _ = self.enc.encode(images[0:1])
        second, _ = self.enc.encode(images[1:2])
        self.assertEqual(tuple(batch.shape), (2, 1600, 768))
        self.assertLess((batch[0] - first[0]).abs().max().item(), 1e-3)
        self.assertLess((batch[1] - second[0]).abs().max().item(), 1e-3)

    def test_uint8_hwc_equals_float_chw(self):
        torch.manual_seed(2)
        rgb = torch.randint(0, 256, (1, 640, 640, 3), dtype=torch.uint8)
        float_chw = rgb.permute(0, 3, 1, 2).contiguous().float() / 255.0
        from_u8, _ = self.enc.encode(rgb)
        from_float, _ = self.enc.encode(float_chw)
        self.assertLess((from_u8 - from_float).abs().max().item(), 1e-5)

    def test_camera_and_png_share_bchw_layout(self):
        generator = torch.Generator().manual_seed(421)
        planes = torch.randint(256, (2, 3, 640, 640), dtype=torch.uint8, generator=generator)
        camera = planes.permute(0, 2, 3, 1)
        decoded = camera.contiguous()
        for images in (camera, decoded, decoded.float() / 255.0):
            actual = self.enc._to_bchw(images)
            self.assertTrue(actual.is_contiguous())
            self.assertTrue(torch.equal(actual, planes.float() / 255.0))

    def test_bad_inputs_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "640"):
            self.enc.encode(torch.rand(1, 3, 224, 224))
        with self.assertRaisesRegex(ValueError, "3 通道"):
            self.enc.encode(torch.rand(1, 4, 640, 640))
        with self.assertRaisesRegex(ValueError, r"\[0,1\]"):
            self.enc.encode(torch.full((1, 3, 640, 640), 255.0))
        with self.assertRaisesRegex(ValueError, "输入应为"):
            self.enc.encode(torch.rand(640, 640))


@_needs_encoder
class GridGeometryTests(unittest.TestCase):
    """40x40 patch 网格、token 下标、patch 中心与内参换算。"""

    @classmethod
    def setUpClass(cls):
        cls.grid = dino_encoder.PatchGrid(40, 40, 16, 640, 640)

    def test_grid_metadata(self):
        self.assertEqual(self.grid.num_tokens, 1600)
        self.assertEqual(self.grid.token_index(0, 0), 0)
        self.assertEqual(self.grid.token_index(0, 39), 39)
        self.assertEqual(self.grid.token_index(1, 0), 40)
        self.assertEqual(self.grid.token_index(39, 39), 1599)

    def test_row_col_is_the_inverse_of_token_index(self):
        for index in (0, 1, 39, 40, 41, 799, 1234, 1599):
            row, col = self.grid.row_col(index)
            self.assertEqual(self.grid.token_index(row, col), index)

    def test_patch_centers_are_half_stride_inside_the_cell(self):
        self.assertEqual(self.grid.patch_center(0, 0), (8.0, 8.0))
        self.assertEqual(self.grid.patch_center(0, 1), (24.0, 8.0))
        self.assertEqual(self.grid.patch_center(1, 0), (8.0, 24.0))
        self.assertEqual(self.grid.patch_center(39, 39), (632.0, 632.0))
        centers = self.grid.patch_centers()
        self.assertEqual(tuple(centers.shape), (1600, 2))
        self.assertTrue(torch.equal(centers[0], torch.tensor([8.0, 8.0])))
        self.assertTrue(torch.equal(centers[40], torch.tensor([8.0, 24.0])))
        self.assertTrue(torch.equal(centers[1599], torch.tensor([632.0, 632.0])))

    def test_token_index_follows_the_grid(self):
        enc = encoder("cpu")
        tokens, grid = enc.encode(torch.zeros(1, 3, 640, 640, dtype=torch.uint8))
        self.assertIs(grid, enc.grid)
        self.assertEqual(tuple(tokens.shape), (1, grid.num_tokens, 768))
        row, col = grid.row_col(1234)
        self.assertEqual((row, col), divmod(1234, 40))

    def test_bad_index_rejected(self):
        with self.assertRaises(IndexError):
            self.grid.token_index(40, 0)
        with self.assertRaises(IndexError):
            self.grid.token_index(0, -1)
        with self.assertRaises(IndexError):
            self.grid.row_col(1600)

    def test_intrinsics_640x640_hfov60(self):
        fx = 320.0 / math.tan(math.radians(30.0))
        scaled = self.grid.scale_intrinsics(fx, fx, 320.0, 320.0)
        self.assertAlmostEqual(scaled[0], fx, places=9)          # 640 -> 640，比例为 1
        self.assertAlmostEqual(scaled[2], 320.0, places=12)
        patch_fx, patch_fy, patch_cx, patch_cy = self.grid.intrinsics_to_patch_units(fx, fx, 320.0, 320.0)
        self.assertAlmostEqual(patch_fx, 20.0 / math.tan(math.radians(30.0)), places=9)   # fx/16
        self.assertAlmostEqual(patch_fy, patch_fx, places=12)
        self.assertAlmostEqual(patch_cx, 20.0, places=12)        # cx/16 = grid_w/2，与 sim/3dgs/test_camera_native.py 一致
        self.assertAlmostEqual(patch_cy, 20.0, places=12)

    def test_intrinsics_scale_from_smaller_source(self):
        small_fx = 160.0 / math.tan(math.radians(30.0))
        scaled = self.grid.scale_intrinsics(small_fx, small_fx, 160.0, 160.0, source_hw=(320, 320))
        self.assertAlmostEqual(scaled[0], 2.0 * small_fx, places=9)
        self.assertAlmostEqual(scaled[2], 320.0, places=9)
        with self.assertRaises(ValueError):
            self.grid.scale_intrinsics(1.0, 1.0, 1.0, 1.0, source_hw=(0, 640))


@_needs_encoder
class GpuSmokeTests(unittest.TestCase):
    """真实上卡：1-2 张 640x640，核对形状/有限值、CPU/GPU 一致，并测峰值显存与吞吐。"""

    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA 不可用，跳过 GPU 冒烟")
        cls.free_before, cls.total = torch.cuda.mem_get_info()
        cls.device_name = torch.cuda.get_device_name(0)
        free_gib = cls.free_before / 2 ** 30
        if free_gib < 6.0:
            raise unittest.SkipTest(f"{cls.device_name} 空闲显存只有 {free_gib:.1f} GiB（<6 GiB），"
                                    "外部任务在跑，不挤占")
        cls.enc = encoder("cuda")

    def test_gpu_shape_finite_and_deterministic(self):
        torch.manual_seed(3)
        image = torch.rand(2, 3, 640, 640)
        tokens, grid = self.enc.encode(image)
        self.assertEqual(tuple(tokens.shape), (2, 1600, 768))
        self.assertEqual(tokens.device.type, "cuda")
        self.assertTrue(torch.isfinite(tokens).all())
        again, _ = self.enc.encode(image)
        self.assertTrue(torch.equal(tokens, again), "eval 模式下同一输入两次前向应完全一致")

    def test_bfloat16_replay_matches_camera_view(self):
        if not torch.cuda.is_bf16_supported():
            self.skipTest("当前 GPU 不支持 bfloat16")
        enc = dino_encoder.DinoV3Encoder(device="cuda", dtype="bfloat16")
        generator = torch.Generator().manual_seed(421)
        planes = torch.randint(256, (3, 640, 640), dtype=torch.uint8, generator=generator)
        camera = planes.permute(1, 2, 0)
        live, _ = enc.encode(camera)
        replay, _ = enc.encode(camera.contiguous())
        self.assertTrue(torch.equal(live, replay), "相同像素的相机视图和 PNG 回放特征不同")

    def test_gpu_matches_cpu(self):
        torch.manual_seed(4)
        image = torch.rand(1, 3, 640, 640)
        cpu_tokens, _ = encoder("cpu").encode(image)
        gpu_tokens, _ = self.enc.encode(image)
        diff = (cpu_tokens - gpu_tokens.cpu()).abs().max().item()
        cosine = torch.nn.functional.cosine_similarity(
            cpu_tokens.flatten(0, 1), gpu_tokens.cpu().flatten(0, 1), dim=1).min().item()
        print(f"\n[CPU/GPU] max|diff|={diff:.3e}  min cosine={cosine:.6f}")
        self.assertLess(diff, 5e-3)
        self.assertGreater(cosine, 0.9995)

    def test_gpu_memory_and_throughput(self):
        torch.manual_seed(5)
        one = torch.rand(1, 3, 640, 640)
        two = torch.rand(2, 3, 640, 640)
        for _ in range(3):                                 # warmup，不计时
            self.enc.encode(one)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()

        start = time.perf_counter()
        for _ in range(10):
            tokens_one, _ = self.enc.encode(one)
        torch.cuda.synchronize()
        batch1_s = time.perf_counter() - start

        start = time.perf_counter()
        for _ in range(5):
            tokens_two, _ = self.enc.encode(two)
        torch.cuda.synchronize()
        batch2_s = time.perf_counter() - start

        peak_allocated = torch.cuda.max_memory_allocated()
        peak_reserved = torch.cuda.max_memory_reserved()
        free_after, _ = torch.cuda.mem_get_info()
        model_gib = sum(p.numel() * p.element_size() for p in self.enc.model.parameters()) / 2 ** 30
        result = {
            "device": self.device_name,
            "gpu_total_gib": round(self.total / 2 ** 30, 3),
            "gpu_free_before_gib": round(self.free_before / 2 ** 30, 3),
            "gpu_free_after_gib": round(free_after / 2 ** 30, 3),
            "model_gib": round(model_gib, 3),
            "baseline_allocated_gib": round(baseline / 2 ** 30, 3),
            "peak_allocated_gib": round(peak_allocated / 2 ** 30, 3),
            "peak_reserved_gib": round(peak_reserved / 2 ** 30, 3),
            "batch1_ms_per_image": round(batch1_s / 10 * 1000, 2),
            "batch1_images_per_s": round(10 / batch1_s, 2),
            "batch2_ms_per_image": round(batch2_s / (5 * 2) * 1000, 2),
            "batch2_images_per_s": round(5 * 2 / batch2_s, 2),
        }
        print("\nDINO_GPU_MEASURE " + json.dumps(result, ensure_ascii=False))
        self.assertEqual(tuple(tokens_one.shape), (1, 1600, 768))
        self.assertEqual(tuple(tokens_two.shape), (2, 1600, 768))
        self.assertTrue(torch.isfinite(tokens_two).all())
        self.assertLess(peak_allocated, 8 * 2 ** 30, "我们自己的峰值分配超过 8 GiB，先查是否有显存泄漏")


if __name__ == "__main__":
    unittest.main(verbosity=2)
