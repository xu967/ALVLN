#!/usr/bin/env python3
"""DINOv3 ViT-B/16 空间 patch token 编码器（只推理，主干冻结）。

给 proto/ 里的下游原型提供 640x640 输入下的 40x40 空间特征。不训练、不保存 checkpoint、
不参与仿真主循环。权重是 Meta 原始 .pth（不是 HuggingFace 转换版）：

  /root/rivermind-data/DINOv3_weights/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth
  size 342,860,279 B
  sha256 73cec8be7427c8655ceced13ce62f6e20a1fa90d1b4d4a550df17a1144081a7c
  state_dict 188 keys / 85,697,296 个元素

Meta 键名 -> transformers 5.23 DINOv3ViTModel 键名的映射在 convert_meta_state_dict() 里，
映射完 strict=True 加载：missing=[]，unexpected=[]。三处需要单独处理，均在加载报告里记录：
  1. blocks.N.attn.qkv.{weight,bias} 一个 [2304, 768] 拆成 q/k/v 三个 [768, 768]（按 q;k;v 顺序）；
  2. blocks.N.attn.qkv.bias_mask 丢弃（权重里全 0，且 qkv.bias 全 0、HF 的 key_bias=False）；
  3. rope_embed.periods 不直接加载（HF 用 rope_theta=100.0 解析重算 inv_freq，Meta 存的是 bf16 倒数，
     最大相对误差约 1.9e-3，仅来自 bf16 量化）。

归一化用官方 mean/std（ImageNet 默认值）。来源：transformers DINOv3ViTImageProcessor 的默认
image_mean/image_std（IMAGENET_DEFAULT_MEAN/STD），transformers 5.23 的 DINOv3 预处理顺序是
rescale -> resize -> normalize。没装官方 dinov3 repo，无法在本机对同一张图逐像素核对，按该默认值执行。

跑测试（vlm-venv，从仓库根）：
  /root/rivermind-data/uav_rgb/envs/vlm-venv/bin/python proto/test_dino_encoder.py
"""
from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass

import torch
from transformers import DINOv3ViTConfig, DINOv3ViTModel

# ---------------------------------------------------------------- 配置区
DEFAULT_WEIGHTS = os.environ.get(
    "UAVRGB_DINO_WEIGHTS",
    "/root/rivermind-data/DINOv3_weights/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth",
)
WEIGHTS_SHA256 = "73cec8be7427c8655ceced13ce62f6e20a1fa90d1b4d4a550df17a1144081a7c"
WEIGHTS_BYTES = 342_860_279
IMAGE_SIZE = 640          # 新主线原生正方形分辨率；输入必须正好这么大，缩放由调用方做
PATCH_SIZE = 16           # 640 / 16 = 40，40x40 = 1600 个 patch token
IMAGE_MEAN = (0.485, 0.456, 0.406)   # DINOv3ViTImageProcessor 默认 IMAGENET_DEFAULT_MEAN
IMAGE_STD = (0.229, 0.224, 0.225)    # 同上
# Meta dinov3_vitb16 的架构超参：embed_dim=768, depth=12, heads=12, ffn_ratio=4, n_storage_tokens=4,
# rope base 100, mask_k_bias=True。hidden_size/depth/ffn/register 数量还能从权重形状反查（见
# convert_meta_state_dict 开头的校验）；num_attention_heads、rope_theta、layer_norm_eps、hidden_act
# 无法从 state_dict 形状反推，按 ViT-B/16 官方配置写死。
CONFIG_KWARGS = dict(
    patch_size=PATCH_SIZE,
    hidden_size=768,
    intermediate_size=3072,
    num_hidden_layers=12,
    num_attention_heads=12,
    hidden_act="gelu",
    image_size=IMAGE_SIZE,
    num_channels=3,
    query_bias=True,
    key_bias=False,
    value_bias=True,
    proj_bias=True,
    mlp_bias=True,
    layerscale_value=1.0,
    drop_path_rate=0.0,
    use_gated_mlp=False,
    num_register_tokens=4,
    rope_theta=100.0,
    layer_norm_eps=1e-5,
)
# ----------------------------------------------------------------

_GLOBAL_RENAMES = {
    "cls_token": "embeddings.cls_token",
    "storage_tokens": "embeddings.register_tokens",
    "mask_token": "embeddings.mask_token",
    "patch_embed.proj.weight": "embeddings.patch_embeddings.weight",
    "patch_embed.proj.bias": "embeddings.patch_embeddings.bias",
    "norm.weight": "norm.weight",
    "norm.bias": "norm.bias",
}
# blocks.N.<src> -> model.layer.N.<dst>；qkv 与 bias_mask 在下面单独处理
_BLOCK_RENAMES = {
    "norm1.weight": "norm1.weight",
    "norm1.bias": "norm1.bias",
    "norm2.weight": "norm2.weight",
    "norm2.bias": "norm2.bias",
    "attn.proj.weight": "attention.o_proj.weight",
    "attn.proj.bias": "attention.o_proj.bias",
    "mlp.fc1.weight": "mlp.up_proj.weight",
    "mlp.fc1.bias": "mlp.up_proj.bias",
    "mlp.fc2.weight": "mlp.down_proj.weight",
    "mlp.fc2.bias": "mlp.down_proj.bias",
    "ls1.gamma": "layer_scale1.lambda1",
    "ls2.gamma": "layer_scale2.lambda1",
}
_BLOCK = re.compile(r"^blocks\.(\d+)\.(.+)$")

_DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


@dataclass(frozen=True)
class PatchGrid:
    """patch token 网格与像素坐标的对应关系。行优先：token index = row * grid_w + col。

    640x640 / stride 16 时 grid=40x40、1600 个 token。patch (row, col) 覆盖像素框
    [col*16, (col+1)*16) x [row*16, (row+1)*16)，中心是 ((col+0.5)*16, (row+0.5)*16)。
    """

    grid_h: int
    grid_w: int
    stride: int
    image_h: int
    image_w: int

    @property
    def num_tokens(self):
        return self.grid_h * self.grid_w

    def _check_token(self, row, col):
        if not (0 <= row < self.grid_h and 0 <= col < self.grid_w):
            raise IndexError(f"patch ({row}, {col}) 超出 {self.grid_h}x{self.grid_w} 网格")

    def token_index(self, row, col):
        self._check_token(row, col)
        return row * self.grid_w + col

    def row_col(self, index):
        if not 0 <= index < self.num_tokens:
            raise IndexError(f"token index {index} 超出 [0, {self.num_tokens})")
        return divmod(index, self.grid_w)

    def patch_center(self, row, col):
        """patch 中心的像素坐标 (x, y)，原点在图像左上角、像素中心在整数坐标上。"""
        self._check_token(row, col)
        return (col + 0.5) * self.stride, (row + 0.5) * self.stride

    def patch_centers(self, *, device=None, dtype=torch.float32):
        """[num_tokens, 2] 的 (x, y) patch 中心，顺序与 encode() 输出的 token 轴一致。"""
        rows = torch.arange(self.grid_h, device=device, dtype=dtype)
        cols = torch.arange(self.grid_w, device=device, dtype=dtype)
        grid_row, grid_col = torch.meshgrid(rows, cols, indexing="ij")
        x = (grid_col + 0.5) * self.stride
        y = (grid_row + 0.5) * self.stride
        return torch.stack([x.flatten(), y.flatten()], dim=1)

    def scale_intrinsics(self, fx, fy, cx, cy, source_hw=None):
        """把原始分辨率的像素内参换算到本编码器的输入分辨率。

        source_hw=(H, W) 是 fx/fy/cx/cy 所在图像的分辨率；按 image_w/src_w、image_h/src_h
        线性缩放（只对整幅等比缩放的图成立，仿真实例是 640x640 -> 640x640，比例为 1）。
        缺省 source_hw=None 表示内参已经是 640x640 的尺度，原样返回。
        """
        if source_hw is None:
            return float(fx), float(fy), float(cx), float(cy)
        src_h, src_w = int(source_hw[0]), int(source_hw[1])
        if src_h <= 0 or src_w <= 0:
            raise ValueError(f"source_hw 必须是正数，收到 {source_hw}")
        scale_x = self.image_w / src_w
        scale_y = self.image_h / src_h
        return float(fx) * scale_x, float(fy) * scale_y, float(cx) * scale_x, float(cy) * scale_y

    def intrinsics_to_patch_units(self, fx, fy, cx, cy, source_hw=None):
        """像素内参 -> patch 单位（除以 stride）。640x640 / HFOV 60 时 cx/16 = 20 = grid_w/2。"""
        fx, fy, cx, cy = self.scale_intrinsics(fx, fy, cx, cy, source_hw)
        return fx / self.stride, fy / self.stride, cx / self.stride, cy / self.stride

    def as_dict(self):
        return {
            "grid_h": self.grid_h,
            "grid_w": self.grid_w,
            "stride": self.stride,
            "image_h": self.image_h,
            "image_w": self.image_w,
            "num_tokens": self.num_tokens,
        }


def _checkpoint_geometry(meta_sd, config):
    """从 checkpoint 形状反查架构，并与 config 对照。形状对不上就停，不做猜测。"""
    expected = {
        "patch_embed.proj.weight": (config.hidden_size, config.num_channels, config.patch_size, config.patch_size),
        "cls_token": (1, 1, config.hidden_size),
        "storage_tokens": (1, config.num_register_tokens, config.hidden_size),
        "mask_token": None,
    }
    for key, want in expected.items():
        if key not in meta_sd:
            raise ValueError(f"checkpoint 缺少 {key}")
        if want is not None and tuple(meta_sd[key].shape) != want:
            raise ValueError(f"{key} 形状 {tuple(meta_sd[key].shape)} != config 期望 {want}")
    if meta_sd["mask_token"].numel() != config.hidden_size:
        raise ValueError(f"mask_token 元素数 {meta_sd['mask_token'].numel()} != hidden_size")
    layers = sorted({int(m.group(1)) for key in meta_sd if (m := _BLOCK.match(key))})
    if layers != list(range(config.num_hidden_layers)):
        raise ValueError(f"checkpoint 有 {len(layers)} 层（{layers[:3]}...），config 是 {config.num_hidden_layers}")
    if meta_sd["blocks.0.mlp.fc1.weight"].shape[0] != config.intermediate_size:
        raise ValueError("ffn 中间维与 config.intermediate_size 不一致")
    if meta_sd["blocks.0.attn.qkv.weight"].shape[0] != 3 * config.hidden_size:
        raise ValueError("qkv 输出维不是 3*hidden_size，不能按 q;k;v 拆")


def convert_meta_state_dict(meta_sd, config):
    """Meta dinov3_vit*.pth 的 state_dict -> DINOv3ViTModel 的 state_dict。

    返回 (hf_sd, report)。report["dropped"] 逐条记下没进模型的 checkpoint 键及原因；
    report["rope_periods_max_rel_err"] 记录 HF 解析重算 inv_freq 与 checkpoint 的 bf16 periods 的相对差。
    """
    _checkpoint_geometry(meta_sd, config)
    hidden = config.hidden_size
    hf_sd = {}
    consumed = set()
    dropped = []

    for src, dst in _GLOBAL_RENAMES.items():
        value = meta_sd[src]
        if src == "mask_token":
            value = value.reshape(1, 1, hidden)
        hf_sd[dst] = value
        consumed.add(src)

    for layer in range(config.num_hidden_layers):
        src_prefix = f"blocks.{layer}."
        dst_prefix = f"model.layer.{layer}."
        for src_suffix, dst_suffix in _BLOCK_RENAMES.items():
            src = src_prefix + src_suffix
            hf_sd[dst_prefix + dst_suffix] = meta_sd[src]
            consumed.add(src)

        qkv = meta_sd[src_prefix + "attn.qkv.weight"]
        q, k, v = qkv.chunk(3, dim=0)
        hf_sd[dst_prefix + "attention.q_proj.weight"] = q
        hf_sd[dst_prefix + "attention.k_proj.weight"] = k
        hf_sd[dst_prefix + "attention.v_proj.weight"] = v
        consumed.add(src_prefix + "attn.qkv.weight")

        qkv_bias = meta_sd[src_prefix + "attn.qkv.bias"]
        q_bias, k_bias, v_bias = qkv_bias.chunk(3, dim=0)
        # HF 的 key_bias=False 没有 k bias；权重里 k 段必须正好是 0，否则说明拆法或 checkpoint 变了。
        if float(k_bias.abs().max()) != 0.0:
            raise ValueError(f"blocks.{layer} 的 k bias 不是全 0（max={float(k_bias.abs().max()):.3e}），"
                             "与 key_bias=False 的映射不一致，先停下核对")
        hf_sd[dst_prefix + "attention.q_proj.bias"] = q_bias
        hf_sd[dst_prefix + "attention.v_proj.bias"] = v_bias
        consumed.add(src_prefix + "attn.qkv.bias")
        dropped.append((src_prefix + "attn.qkv.bias[hidden:2*hidden]", "HF key_bias=False，k 段权重里恰好全 0"))

        mask_key = src_prefix + "attn.qkv.bias_mask"
        if mask_key in meta_sd:
            if float(meta_sd[mask_key].abs().max()) != 0.0:
                raise ValueError(f"{mask_key} 非全 0，语义未核实，不能静默丢弃")
            consumed.add(mask_key)
            dropped.append((mask_key, "全 0 的占位 buffer，qkv.bias 本身也已全 0；HF 无对应参数"))

    periods = meta_sd.get("rope_embed.periods")
    if periods is not None:
        head_dim = hidden // config.num_attention_heads
        inv_freq = 1.0 / config.rope_theta ** torch.arange(0, 1, 4 / head_dim, dtype=torch.float32)
        rel_err = float(((1.0 / periods.float() - inv_freq).abs() / inv_freq).max())
        if rel_err > 5e-3:
            raise ValueError(f"rope periods 与 HF 解析式差 {rel_err:.2e}（>5e-3），不能当作同一组频率")
        consumed.add("rope_embed.periods")
        dropped.append(("rope_embed.periods",
                        f"HF 按 rope_theta={config.rope_theta} 解析重算；"
                        f"checkpoint 是倒数的 bf16 存储，最大相对误差 {rel_err:.2e}"))
    else:
        rel_err = None

    unused = sorted(set(meta_sd) - consumed)
    if unused:
        raise ValueError(f"checkpoint 里有 {len(unused)} 个键没有映射：{unused}")

    report = {
        "num_source_keys": len(meta_sd),
        "num_hf_keys": len(hf_sd),
        "dropped": dropped,
        "rope_periods_max_rel_err": rel_err,
        "k_bias_all_zero": True,
    }
    return hf_sd, report


class DinoV3Encoder:
    """冻结的 DINOv3 ViT-B/16 空间编码器。encode(images) -> (tokens [B,1600,768], PatchGrid)。"""

    def __init__(self, weights_path=DEFAULT_WEIGHTS, *, image_size=IMAGE_SIZE, device="cuda",
                 dtype=torch.float32):
        if image_size % PATCH_SIZE != 0:
            raise ValueError(f"image_size={image_size} 不是 {PATCH_SIZE} 的倍数")
        if isinstance(dtype, str):
            if dtype not in _DTYPES:
                raise ValueError(f"dtype 只支持 {sorted(_DTYPES)}，收到 {dtype}")
            dtype = _DTYPES[dtype]
        if dtype not in _DTYPES.values():
            raise ValueError(f"dtype 只支持 {sorted(str(d) for d in _DTYPES.values())}，收到 {dtype}")

        self.weights_path = os.fspath(weights_path)
        self.image_size = int(image_size)
        self.dtype = dtype
        self.grid = PatchGrid(image_size // PATCH_SIZE, image_size // PATCH_SIZE, PATCH_SIZE,
                              self.image_size, self.image_size)

        if not os.path.isfile(self.weights_path):
            raise FileNotFoundError(f"找不到 DINOv3 权重：{self.weights_path}")
        meta_sd = torch.load(self.weights_path, map_location="cpu", weights_only=True)
        if not isinstance(meta_sd, dict):
            raise ValueError(f"{self.weights_path} 不是 state_dict（收到 {type(meta_sd).__name__}）")

        config = DINOv3ViTConfig(**{**CONFIG_KWARGS, "image_size": self.image_size})
        hf_sd, self.load_report = convert_meta_state_dict(meta_sd, config)
        self.model = DINOv3ViTModel(config)
        self.config = config

        model_keys = set(self.model.state_dict())
        self.missing_keys = sorted(model_keys - set(hf_sd))
        self.unexpected_keys = sorted(set(hf_sd) - model_keys)
        if self.missing_keys or self.unexpected_keys:
            raise RuntimeError(
                f"DINOv3 权重映射不完整：missing={self.missing_keys[:8]}（共 {len(self.missing_keys)}），"
                f"unexpected={self.unexpected_keys[:8]}（共 {len(self.unexpected_keys)}）")
        loaded = self.model.load_state_dict(hf_sd, strict=True)
        if loaded.missing_keys or loaded.unexpected_keys:   # strict=True 已经会抛，这里留证据
            raise RuntimeError(f"strict 加载有残留：{loaded.missing_keys} / {loaded.unexpected_keys}")
        del meta_sd, hf_sd

        if device == "cuda" or str(device).startswith("cuda"):
            if not torch.cuda.is_available():
                raise RuntimeError("要求 cuda，但当前环境 torch.cuda.is_available()=False；不静默回退 CPU")
        self.device = torch.device(device)
        self.model.to(device=self.device, dtype=self.dtype)
        self.model.eval()
        self.model.requires_grad_(False)

        self.num_parameters = sum(p.numel() for p in self.model.parameters())
        self.num_trainable_parameters = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        if self.num_trainable_parameters != 0:
            raise RuntimeError(f"主干没有完全冻结：可训练参数 {self.num_trainable_parameters}")
        self.num_prefix_tokens = 1 + config.num_register_tokens    # cls + 4 个 register

        self._mean = torch.tensor(IMAGE_MEAN, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self._std = torch.tensor(IMAGE_STD, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)

    @staticmethod
    def sha256(path=DEFAULT_WEIGHTS, chunk_bytes=1 << 20):
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(chunk_bytes), b""):
                digest.update(block)
        return digest.hexdigest()

    def _to_bchw(self, images):
        """uint8/浮点、HWC/CHW -> 浮点 [B, 3, H, W]，值域 [0, 1]。只接受 RGB。"""
        x = torch.as_tensor(images)
        if x.ndim == 3:
            x = x.unsqueeze(0)
        if x.ndim != 4:
            raise ValueError(f"输入应为 [B,3,H,W] / [B,H,W,3]（3 维时自动补 batch），收到 {tuple(x.shape)}")
        if x.shape[-1] == 3 and x.shape[1] != 3:
            x = x.permute(0, 3, 1, 2)
        if x.shape[1] != 3:
            raise ValueError(f"只接受 3 通道 RGB，收到 {tuple(x.shape)}")
        if x.shape[-2:] != (self.image_size, self.image_size):
            raise ValueError(f"输入必须是 {self.image_size}x{self.image_size}，收到 {tuple(x.shape[-2:])}；"
                             "缩放由调用方负责，编码器不隐式 resize")
        # 相机和 PNG 解码的像素相同，步幅不同。统一为连续 BCHW，避免 BF16 回放改变动作。
        x = x.contiguous()
        if x.dtype == torch.uint8:
            x = x.float() / 255.0
        else:
            x = x.float()
            low, high = float(x.min()), float(x.max())
            if low < -1e-4 or high > 1.0 + 1e-4:
                raise ValueError(f"浮点输入应在 [0,1]（uint8 请直接传原始值），实测 [{low:.3f}, {high:.3f}]")
        return x

    @torch.no_grad()
    def encode(self, images):
        """RGB 图像 -> (空间 patch token [B, 1600, 768], PatchGrid)。

        已经是 [0,1] 的浮点 RGB 或 uint8 原始值都可以；不做 resize，不做通道翻转。
        """
        x = self._to_bchw(images).to(device=self.device)
        x = (x - self._mean) / self._std
        outputs = self.model(pixel_values=x.to(self.dtype))
        tokens = outputs.last_hidden_state[:, self.num_prefix_tokens:, :]
        if tokens.shape[1] != self.grid.num_tokens:
            raise RuntimeError(f"模型输出 {tokens.shape[1]} 个 patch token，grid 期望 {self.grid.num_tokens}")
        return tokens, self.grid

    def __repr__(self):
        return (f"DinoV3Encoder(viT-B/16, {self.image_size}px, grid={self.grid.grid_h}x{self.grid.grid_w}, "
                f"device={self.device}, dtype={self.dtype}, params={self.num_parameters:,}, "
                f"trainable={self.num_trainable_parameters})")
