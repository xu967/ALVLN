#!/usr/bin/env python3
"""M4-0 小试验：机上尺寸的小 CNN，能不能从一帧图像直接回归出自己在场地里的位姿。

定位罗盘（proto/locator.py）靠地面站的 CLIP 检索定位，每步要下行一帧图像。要把定位搬上机，得换成机上跑得动的小网络。
这里量它能到多准。每个场地单独训练：图像库（tools/make_compass_data.py 撒的位姿）里的图 -> (x, y, 朝向)。
位姿每 10 个留 2 个不进训练：一份用来挑轮数（开发），一份只在最后报一次（测试，与 proto.locator eval 留出的是同一批）。
判据（计划 M4-0）：测试位姿上位置误差中位 ≤ 0.5 m、朝向误差中位 ≤ 10°，才值得走「机上定位 + 查测地场」这条路。

用 vlm-venv 或 3dgs-venv 跑，从仓库根：
  python -m proto.pose_net --data <compass 数据集> --scene sage3d_841012 --out <新目录>
产物：<新目录>/pose_net.json（成绩）和每档一个 pose_net_w<宽度>.pt（权重，闭环里 run_vln --locator-pose-net 用）。
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import time

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from proto import compass, locator

# ---------------------------------------------------------------- 配置区
IMAGE_W, IMAGE_H = 128, 96      # 网络输入。图像库是 320×240，先缩小；机载相机的画面走同样的缩放
WIDTHS = (6, 16, 32)            # 第一级卷积的通道数；约 4.5 万、32 万、127 万参数三档，最小一档与现在的机载学生同量级
EPOCHS = 60
BATCH = 256
LR = 2e-3                       # AdamW + OneCycle
WEIGHT_DECAY = 1e-4
LIGHT_JITTER = 0.2              # 训练时整幅图的亮度、对比度各随机乘 1 ± 这么多
BEARING_GOALS = 6               # 抽几个目标量「查出的方位」，与 proto.locator eval 相同
SEED = 0
LOAD_THREADS = 16               # 解码 JPEG 的线程数
PIXEL_MEAN, PIXEL_STD = 0.45, 0.25
# ----------------------------------------------------------------


def is_test(index):             # 与 proto.compass.pose_is_val 相同：定位罗盘离线评测留出的那一批
    return index % 10 == 0


def is_dev(index):
    return index % 10 == 1


def conv_block(c_in, c_out):
    """步长 2 的 3×3 卷积把分辨率降一半，再接一个 3×3 卷积。"""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


class PoseNet(nn.Module):
    """图像 [B, 3, 96, 128] -> [B, 4]：归一化的 x、y，朝向的 cos、sin。

    五级降采样到 3×4 格，展平（保留「左边是什么、右边是什么」）后接两层全连接。
    """

    def __init__(self, width):
        super().__init__()
        channels = [3, width, 2 * width, 4 * width, 4 * width, 4 * width]
        self.features = nn.Sequential(*(conv_block(a, b) for a, b in zip(channels, channels[1:])))
        cells = (IMAGE_H // 32) * (IMAGE_W // 32)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(4 * width * cells, 8 * width), nn.ReLU(inplace=True),
                                  nn.Linear(8 * width, 4))

    def forward(self, images):
        return self.head(self.features(images))


def load_images(scene_dir, count):
    """图像库的前 count 张，缩到网络输入大小 -> uint8 [N, 3, H, W]。"""
    def load(index):
        with Image.open(f"{scene_dir}/images/{index:06d}.jpg") as image:
            return np.asarray(image.convert("RGB").resize((IMAGE_W, IMAGE_H), Image.Resampling.BILINEAR))

    with ThreadPoolExecutor(LOAD_THREADS) as pool:
        frames = list(pool.map(load, range(count)))
    return torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).contiguous()


def around_one(count, device, generator):
    """每幅图一个 1 ± LIGHT_JITTER 之间的随机倍数。"""
    return 1.0 + LIGHT_JITTER * (2 * torch.rand(count, 1, 1, 1, device=device, generator=generator) - 1)


def to_input(images, generator=None):
    """uint8 图像 -> 网络输入。给了 generator 就是训练：加光照扰动。不做翻转和平移，它们会改变位姿。"""
    x = images.float() / 255.0
    if generator is not None:
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        contrast, gain = around_one(len(x), x.device, generator), around_one(len(x), x.device, generator)
        x = ((x - mean) * contrast + mean) * gain
    return (x - PIXEL_MEAN) / PIXEL_STD


def target_of(pose, center, scale):
    """位姿 [B, 3]（x, y, 朝向°）-> 回归目标 [B, 4]。"""
    yaw = torch.deg2rad(pose[:, 2])
    return torch.cat([(pose[:, :2] - center) / scale, torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]], dim=1)


def pose_of(output, center, scale):
    """网络输出 [B, 4] -> 位姿 [B, 3]（x, y, 朝向°）。"""
    yaw = torch.rad2deg(torch.atan2(output[:, 3], output[:, 2]))
    return torch.cat([output[:, :2] * scale + center, yaw[:, None]], dim=1)


def pose_error(said, pose):
    """估计位姿与真值位姿 [B, 3] -> 位置误差（米）[B]、朝向误差（度）[B]。"""
    off_m = (said[:, :2] - pose[:, :2]).norm(dim=1)
    off_deg = ((said[:, 2] - pose[:, 2] + 180.0) % 360.0 - 180.0).abs()
    return off_m, off_deg


@torch.no_grad()
def locate(model, images, center, scale):
    """一批图像 -> 网络估计的位姿 [N, 3]。"""
    model.eval()
    output = torch.cat([model(to_input(images[start:start + 1024])).float() for start in range(0, len(images), 1024)])
    return pose_of(output, center, scale)


def error_stats(said, pose):
    off_m, off_deg = pose_error(said, pose)
    return {"n": len(pose),
            "position_median_m": float(off_m.median()), "position_within_0.5m": float((off_m < 0.5).float().mean()),
            "position_within_1m": float((off_m < 1.0).float().mean()),
            "yaw_median_deg": float(off_deg.median()), "yaw_within_22deg": float((off_deg < 22.5).float().mean())}


def bearing_within_one(scene_dir, planner, radius, said, rows):
    """把估计位姿 said [n, 3] 拿去查测地场，方位桶与真值位姿处的标签差一桶以内的比例。

    这是学生真正拿到的东西；proto.locator eval 对检索定位报的是同一个量（7 个场地平均 0.931）。rows 是这些位姿在图像库里的下标。
    """
    goals = compass.read_json(f"{scene_dir}/goals.json")
    true_bins = np.load(f"{scene_dir}/labels.npz")["bearing_bin"][rows]
    picks = np.random.default_rng(SEED).choice(len(goals), size=min(BEARING_GOALS, len(goals)), replace=False)
    labelled, _, within_1, _, _ = sum(
        locator.bearing_counts(planner, (goals[g]["x"], goals[g]["y"]), said, true_bins[:, g], radius) for g in picks)
    return within_1 / labelled


class Estimator:
    """训练好的位姿网络。闭环里每帧调用一次：机载画面 uint8 [H, W, 3] -> 估计位姿 [x, y, 朝向°]。"""

    def __init__(self, path, device):
        saved = torch.load(path, map_location=device)
        self.model = PoseNet(saved["width"]).to(device).eval()
        self.model.load_state_dict(saved["weights"])
        self.center, self.scale, self.device = saved["center"], saved["scale"], device

    @torch.no_grad()
    def __call__(self, rgb):
        small = Image.fromarray(rgb).resize((IMAGE_W, IMAGE_H), Image.Resampling.BILINEAR)
        images = torch.from_numpy(np.asarray(small)).permute(2, 0, 1)[None].to(self.device)
        return pose_of(self.model(to_input(images)).float(), self.center, self.scale)[0].cpu().numpy().astype(float)


def train(width, images, pose, split, device, save_path):
    """训练一个宽度为 width 的网络，开发集上最好那一轮的权重存到 save_path。split = {"train" / "dev" / "test": 下标}。

    返回 (最好那一轮的成绩, 那一轮在测试位姿上估计的位姿 [n, 3])。
    """
    torch.manual_seed(SEED)
    generator = torch.Generator(device=device).manual_seed(SEED)
    center = pose[split["train"], :2].mean(0)
    scale = (pose[split["train"], :2] - center).abs().max()
    model = PoseNet(width).to(device)
    steps_per_epoch = len(split["train"]) // BATCH
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=LR, total_steps=EPOCHS * steps_per_epoch)
    scaler = torch.amp.GradScaler()
    best, best_said = {"dev": {"position_median_m": float("inf")}}, None
    started = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = split["train"][torch.randperm(len(split["train"]), device=device, generator=generator)]
        for step in range(steps_per_epoch):
            rows = order[step * BATCH:(step + 1) * BATCH]
            with torch.autocast("cuda", dtype=torch.float16):
                output = model(to_input(images[rows], generator)).float()
                loss = F.smooth_l1_loss(output, target_of(pose[rows], center, scale), beta=0.05)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
        dev = error_stats(locate(model, images[split["dev"]], center, scale), pose[split["dev"]])
        if dev["position_median_m"] < best["dev"]["position_median_m"]:
            best_said = locate(model, images[split["test"]], center, scale)
            best = {"epoch": epoch, "dev": dev, "test": error_stats(best_said, pose[split["test"]])}
            torch.save({"width": width, "weights": model.state_dict(), "center": center, "scale": scale}, save_path)
        if epoch % 10 == 0:
            print(f"  宽 {width} 第 {epoch} 轮  开发：位置 {dev['position_median_m']:.2f} m，朝向 {dev['yaw_median_deg']:.1f}°"
                  f"  （{time.time() - started:.0f} s）", flush=True)
    sizes = {"width": width, "parameters": sum(p.numel() for p in model.parameters()), "minutes": (time.time() - started) / 60}
    return {**sizes, **best}, best_said


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="tools/make_compass_data.py 的数据集目录")
    p.add_argument("--scene", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--widths", default=",".join(str(w) for w in WIDTHS))
    args = p.parse_args()
    os.makedirs(args.out)
    device = torch.device("cuda")
    scene_dir = f"{args.data}/{args.scene}"
    pose = torch.as_tensor(np.load(f"{scene_dir}/labels.npz")["pose"][:, [0, 1, 3]], device=device)      # x, y, 朝向°
    started = time.time()
    images = load_images(scene_dir, len(pose)).to(device)
    print(f"{args.scene}: {len(pose)} 张图，读入 {time.time() - started:.0f} s", flush=True)
    index = torch.arange(len(pose), device=device)
    split = {"test": index[is_test(index)], "dev": index[is_dev(index)], "train": index[~is_test(index) & ~is_dev(index)]}
    report = {"scene": args.scene, "image": [IMAGE_W, IMAGE_H], "epochs": EPOCHS,
              "poses": {name: len(rows) for name, rows in split.items()}, "models": []}
    planner, radius = locator.site_planner(scene_dir)
    for width in (int(w) for w in args.widths.split(",")):
        result, said = train(width, images, pose, split, device, f"{args.out}/pose_net_w{width}.pt")
        result["test"]["bearing_within_1"] = bearing_within_one(scene_dir, planner, radius, said.cpu().numpy(), split["test"].cpu().numpy())
        report["models"].append(result)
        print(f"宽 {width}（{result['parameters']} 个参数，{result['minutes']:.1f} 分钟，取第 {result['epoch']} 轮）"
              f"  测试：位置误差中位 {result['test']['position_median_m']:.2f} m，0.5 m 内 {result['test']['position_within_0.5m']:.3f}，"
              f"朝向误差中位 {result['test']['yaw_median_deg']:.1f}°，查出的方位差一桶内 {result['test']['bearing_within_1']:.3f}", flush=True)
        with open(f"{args.out}/pose_net.json", "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
