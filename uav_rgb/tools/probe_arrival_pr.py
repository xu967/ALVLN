#!/usr/bin/env python3
"""E1-a：方位网络「到达」头的阈值-PR 与校准探针（只读，不重训）。

M4-0c 闭环里「到了」在 1 m 圈内只报出两成多（记录里 841012 是 0.231、839992 是 0.220），本脚本判定
这是不是 0.9 那个阈值造成的伪影：在 compass-v4 的留出测试位姿（index % 10 == 0，即每 10 个留 2 个里的
测试那一半）上，装载 4 个场地的方位网络，对每个（位姿，目标）取「到达」概率，扫 0.30–0.95，
报每场地的精确率、召回率、F1、报出率、ECE/Brier，并回答：
  - 0.9 阈值下的召回 0.22 是否复现（与 nets/<scene>/bearing_net.json 的 test.arrival 对账）；
  - 要让召回 >= 0.6，精确率还剩多少（阈值取满足约束的最高值，即精确率最大）。

真值用 labels.npz 的 near：真值位姿与目标直线距离 <= meta.json 的 reach_radius_m（1 m），
是造库时用真值算的，不用分类器。到不了的目标（bearing_bin == 255）不计入。

网络代码不在主工作区，从 tag 解出来（不碰仓库里的 proto/）：
  git -C <仓库> show archive/m4-0c-20261130:proto/bearing_net.py > <data-root>/tmp/e1a/src/proto/bearing_net.py
  （pose_net.py / compass.py / locator.py 同理；pose_net 依赖 locator，locator 会 import 仓库的 sim）

从仓库根跑：
  CUDA_VISIBLE_DEVICES=GPU-4910bb04-2d00-ca81-f64a-2031568758ad \
    /root/rivermind-data/uav_rgb/envs/vlm-venv/bin/python tools/probe_arrival_pr.py
产物：<data-root>/tmp/e1a/arrival_pr.json
"""
import argparse
import hashlib
import json
import os
import socket
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np
from PIL import Image
import torch

# ---------------------------------------------------------------- 配置区
DEFAULT_DATA_ROOT = "/root/rivermind-data/uav_rgb"
SCENES = ("sage3d_839992", "sage3d_840139", "sage3d_841012", "sage3d_841150")
NEAR_PROB = 0.9              # M4-0c 闭环里报「到了」的阈值，也是 bearing_net.NEAR_PROB
THRESHOLDS = tuple(round(0.30 + 0.05 * i, 2) for i in range(14))   # 0.30, 0.35, ..., 0.95
RECALL_TARGET = 0.6          # 「要让召回 >= 0.6」这条问题的目标
ECE_BINS = 15                # 等宽分箱数（Guo 等常用的 15）
BATCH_IMAGES = 64            # 每次前向几张图；与 proto/bearing_net.predict 相同
LOAD_THREADS = 16            # 解 JPEG 的线程数；与 proto/pose_net.load_images 相同
# ----------------------------------------------------------------


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_modules(src_dir):
    """把解出来的 proto 包放到 sys.path 最前面，再 import；顺带把仓库根放进去给 locator 的 sim 用。"""
    src_dir = os.path.abspath(src_dir)
    proto_dir = os.path.join(src_dir, "proto")
    for name in ("bearing_net.py", "pose_net.py", "compass.py", "locator.py"):
        path = os.path.join(proto_dir, name)
        assert os.path.isfile(path), f"缺少解出来的 {path}；先按文档用 git show 从 tag 解出网络代码"
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, src_dir)
    sys.path.insert(1, repo_root)                                  # sim.3dgs.geodesic 从这里来
    from proto import bearing_net, pose_net                        # noqa: E402  （必须先改 sys.path）
    assert os.path.abspath(bearing_net.__file__).startswith(proto_dir + os.sep), \
        f"import 到的 bearing_net 不是解出来的那份：{bearing_net.__file__}"
    assert os.path.abspath(pose_net.__file__).startswith(proto_dir + os.sep), \
        f"import 到的 pose_net 不是解出来的那份：{pose_net.__file__}"
    return bearing_net, pose_net


def load_images(scene_dir, rows, pose_net):
    """只读测试位姿那几张图：与 pose_net.load_images 同样的解码和缩放，只是按 rows 取。"""
    def load(index):
        path = os.path.join(scene_dir, "images", f"{index:06d}.jpg")
        with Image.open(path) as image:
            return np.asarray(image.convert("RGB").resize((pose_net.IMAGE_W, pose_net.IMAGE_H),
                                                          Image.Resampling.BILINEAR))

    with ThreadPoolExecutor(LOAD_THREADS) as pool:
        frames = list(pool.map(load, [int(r) for r in rows]))
    stacked = np.stack(frames)
    assert stacked.shape == (len(rows), pose_net.IMAGE_H, pose_net.IMAGE_W, 3), stacked.shape
    assert stacked.dtype == np.uint8, stacked.dtype
    return torch.from_numpy(stacked).permute(0, 3, 1, 2).contiguous()


@torch.no_grad()
def predict_arrival(model, images, n_goals, pose_net, device):
    """[N, 3, H, W] uint8 -> [N, G] 的「到达」概率。每批图对所有目标算一遍，和 bearing_net.predict 一致。"""
    model.eval()
    goals = torch.arange(n_goals, device=device)
    chunks = []
    for start in range(0, len(images), BATCH_IMAGES):
        batch = images[start:start + BATCH_IMAGES].to(device, non_blocking=True)
        output = model(pose_net.to_input(batch), goals[None].expand(len(batch), -1))
        assert output.shape == (len(batch), n_goals, 9), output.shape
        chunks.append(torch.sigmoid(output[..., -1]).float().cpu())
    probability = torch.cat(chunks).numpy()
    assert probability.shape == (len(images), n_goals), probability.shape
    assert np.isfinite(probability).all(), "出现非有限的到达概率"
    assert probability.min() >= 0.0 and probability.max() <= 1.0, (probability.min(), probability.max())
    return probability


def metrics_at(probability, truth, threshold):
    """阈值下的二分类指标。precision/f1 在没报出任何位姿时记 None。"""
    said = probability >= threshold
    true_positive = int(np.count_nonzero(said & truth))
    reported = int(said.sum())
    positive = int(truth.sum())
    precision = true_positive / reported if reported else None
    recall = true_positive / positive if positive else None
    if precision is None or recall is None:
        f1 = None
    elif precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {"threshold": float(threshold), "said": reported, "true": positive, "tp": true_positive,
            "precision": precision, "recall": recall, "f1": f1,
            "reported_rate": reported / len(probability)}


def sweep(probability, truth, thresholds):
    return [metrics_at(probability, truth, t) for t in thresholds]


def calibration(probability, truth, bins):
    """等宽分箱的 ECE + Brier。probability 已在 [0,1]，truth 是 bool。"""
    probability = probability.astype(np.float64)
    target = truth.astype(np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    index = np.clip(np.digitize(probability, edges[1:-1]), 0, bins - 1)
    ece, detail = 0.0, []
    for b in range(bins):
        picked = index == b
        count = int(picked.sum())
        if not count:
            continue
        confidence = float(probability[picked].mean())
        accuracy = float(target[picked].mean())
        ece += count / len(probability) * abs(accuracy - confidence)
        detail.append({"lo": float(edges[b]), "hi": float(edges[b + 1]), "n": count,
                       "confidence": confidence, "accuracy": accuracy})
    return {"bins": bins, "ece": float(ece), "brier": float(np.mean((probability - target) ** 2)),
            "bin_detail": detail}


def threshold_for_recall(probability, truth, target, thresholds):
    """满足召回 >= target 的最高阈值（= 精确率最大的那个）及该点指标；做不到返回 feasible=False。

    按概率排序：报出 k 个里真到的累计 tp[k]，召回 tp/正例数，精确率 tp/k。
    在所有 k 满足召回 >= target 里取精确率最大，阈值取第 k 高的概率。
    """
    positive = int(truth.sum())
    if positive == 0:
        return {"target": target, "feasible": False, "max_recall": 0.0}
    order = np.argsort(-probability, kind="stable")
    sorted_probability = probability[order]
    cumulative = np.cumsum(truth[order].astype(np.int64))
    recall = cumulative / positive
    reached = np.flatnonzero(recall >= target)
    if not len(reached):
        return {"target": target, "feasible": False, "max_recall": float(recall[-1])}
    ranks = np.arange(int(reached[0]) + 1, len(probability) + 1)
    precision = cumulative[ranks - 1] / ranks
    best_rank = int(ranks[int(np.argmax(precision))])
    best = metrics_at(probability, truth, float(sorted_probability[best_rank - 1]))
    best.update({"target": target, "feasible": True, "rank": best_rank,
                 "max_recall": float(recall[-1])})
    grid = [t for t in thresholds if metrics_at(probability, truth, t)["recall"] >= target]
    best["grid_threshold"] = max(grid) if grid else None
    return best


def pool(arrays, thresholds):
    """把所有场地的（位姿，目标）拼起来，算微平均的阈值曲线与校准。"""
    probability = np.concatenate([p for p, _ in arrays])
    truth = np.concatenate([t for _, t in arrays])
    return {"pairs": int(len(probability)), "positive": int(truth.sum()),
            "base_rate": float(truth.mean()),
            "arrival_at_0.9": metrics_at(probability, truth, NEAR_PROB),
            "calibration": calibration(probability, truth, ECE_BINS),
            "sweep": sweep(probability, truth, thresholds),
            "recall_ge_target": threshold_for_recall(probability, truth, RECALL_TARGET, thresholds)}


def run_scene(scene, args, bearing_net, pose_net, device):
    """一个场地：读标签、前向、扫阈值、对账记录。返回（JSON 段，概率数组，真值数组）。"""
    scene_dir = os.path.join(args.data_root, "datasets", "compass-v4", scene)
    net_dir = os.path.join(args.data_root, "exp-m4-0c-bearing-net-20261130", "nets", scene)
    labels_path = os.path.join(scene_dir, "labels.npz")
    meta_path = os.path.join(scene_dir, "meta.json")
    record_path = os.path.join(net_dir, "bearing_net.json")
    weights_path = os.path.join(net_dir, "bearing_net.pt")
    for path in (labels_path, meta_path, record_path, weights_path):
        assert os.path.isfile(path), f"缺少 {path}"

    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    with open(record_path, encoding="utf-8") as f:
        record = json.load(f)
    labels = np.load(labels_path)
    bearing = labels["bearing_bin"]
    near = labels["near"]
    assert bearing.shape == near.shape, (bearing.shape, near.shape)
    assert bearing.shape[0] == meta["n_poses"] == labels["pose"].shape[0], \
        (bearing.shape, meta["n_poses"], labels["pose"].shape)
    assert bearing.shape[1] == meta["n_goals"], (bearing.shape, meta["n_goals"])
    assert int(near.sum()) == meta["near_pairs"], (int(near.sum()), meta["near_pairs"])
    assert int((bearing != 255).sum()) == meta["reachable_pairs"], \
        (int((bearing != 255).sum()), meta["reachable_pairs"])

    # 留出规则：pose_net.is_test(index) = index % 10 == 0；与 bearing_net.json 里记的 poses.test 对账。
    index = np.arange(len(near))
    rows = index[pose_net.is_test(torch.as_tensor(index)).numpy()]
    assert len(rows) == len(near) // 10 == record["poses"]["test"], \
        (len(rows), len(near) // 10, record["poses"]["test"])
    assert (pose_net.IMAGE_W, pose_net.IMAGE_H) == (128, 96), (pose_net.IMAGE_W, pose_net.IMAGE_H)

    started = time.time()
    images = load_images(scene_dir, rows, pose_net)
    saved = torch.load(weights_path, map_location=device)
    assert saved["width"] == record["width"] == 16, (saved["width"], record["width"])
    assert saved["n_goals"] == bearing.shape[1], (saved["n_goals"], bearing.shape[1])
    model = bearing_net.BearingNet(saved["width"], saved["n_goals"]).to(device).eval()
    model.load_state_dict(saved["weights"])
    parameters = sum(p.numel() for p in model.parameters())
    assert parameters == record["parameters"], (parameters, record["parameters"])
    print(f"{scene}: {len(near)} 个位姿 / {bearing.shape[1]} 个目标；测试位姿 {len(rows)}，读图 {time.time() - started:.0f} s",
          flush=True)

    started = time.time()
    probability = predict_arrival(model, images, bearing.shape[1], pose_net, device).reshape(-1)
    truth = near[rows].reshape(-1)
    reachable = bearing[rows].reshape(-1) != 255
    probability, truth = probability[reachable], truth[reachable].astype(bool)
    print(f"  前向 {time.time() - started:.0f} s，{len(probability)} 个（位姿，目标），正例 {int(truth.sum())}"
          f"（{truth.mean():.2%}），可达 {int(reachable.sum())}/{len(reachable)}", flush=True)

    # 自检：0.9 阈值下必须复现 bearing_net.json 的 test.arrival（同一批测试位姿、同一次前向）。
    measured = metrics_at(probability, truth, NEAR_PROB)
    expected = record["test"]["arrival"]
    assert measured["said"] == expected["said"], (measured["said"], expected["said"])
    assert measured["true"] == expected["true"], (measured["true"], expected["true"])
    assert abs(measured["precision"] - expected["precision"]) < 1e-6, \
        (measured["precision"], expected["precision"])
    assert abs(measured["recall"] - expected["recall"]) < 1e-6, (measured["recall"], expected["recall"])

    sweep_rows = sweep(probability, truth, THRESHOLDS)
    calibration_result = calibration(probability, truth, ECE_BINS)
    recall_result = threshold_for_recall(probability, truth, RECALL_TARGET, THRESHOLDS)

    print(f"  0.90 阈值：精确率 {measured['precision']:.4f} 召回 {measured['recall']:.4f} "
          f"F1 {measured['f1']:.4f} 报出 {measured['said']}；记录 {expected['precision']:.4f}/"
          f"{expected['recall']:.4f}/{expected['said']} ✔ 复现", flush=True)
    print(f"  ECE {calibration_result['ece']:.4f}  Brier {calibration_result['brier']:.5f}", flush=True)
    if recall_result["feasible"]:
        print(f"  召回>={RECALL_TARGET:.1f}：阈值 {recall_result['threshold']:.4f}（网格 {recall_result['grid_threshold']}）"
              f" 精确率 {recall_result['precision']:.4f} 召回 {recall_result['recall']:.4f} "
              f"报出 {recall_result['said']}（{recall_result['reported_rate']:.2%}）", flush=True)
    else:
        print(f"  召回>={RECALL_TARGET:.1f}：不可达（最大召回 {recall_result['max_recall']:.4f}）", flush=True)

    result = {
        "scene": scene,
        "data": {"dir": scene_dir, "schema": meta["schema"], "n_poses": meta["n_poses"],
                 "n_goals": meta["n_goals"], "reach_radius_m": meta["reach_radius_m"],
                 "near_definition": "labels.npz near = 真值位姿与目标直线距离 <= reach_radius_m",
                 "split": "test: index % 10 == 0（每 10 个留 2 个里的测试一半）"},
        "poses": {"total": len(near), "test": len(rows)},
        "pairs": {"test": int(len(probability)), "reachable": int(reachable.sum()),
                  "positive": int(truth.sum()), "base_rate": float(truth.mean())},
        "weights": {"path": weights_path, "sha256": sha256_file(weights_path),
                    "width": saved["width"], "parameters": parameters},
        "arrival_at_0.9": {"measured": measured, "recorded": expected, "reproduced": True,
                           "delta_precision": measured["precision"] - expected["precision"],
                           "delta_recall": measured["recall"] - expected["recall"]},
        "calibration": calibration_result,
        "sweep": sweep_rows,
        "recall_ge_target": recall_result,
    }
    return result, probability, truth


def claim_summary(scenes):
    """「0.9 阈值召回 0.22」这条说法在哪些场地上成立。"""
    per_scene = {s["scene"]: {"recall_at_0.9": s["arrival_at_0.9"]["measured"]["recall"],
                              "recorded_recall": s["arrival_at_0.9"]["recorded"]["recall"]}
                 for s in scenes}
    holds = [name for name, item in per_scene.items() if abs(item["recall_at_0.9"] - 0.22) <= 0.02]
    if holds:
        note = "阈值 0.9 的召回约 0.22 只在 " + "、".join(holds) + " 上成立；其余场地更低"
    else:
        note = "没有场地在阈值 0.9 时召回接近 0.22"
    return {"claim": "阈值 0.9 时到达召回约 0.22", "per_scene": per_scene,
            "holds_for": holds, "note": note}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT, help="数据根（含 datasets/、exp-m4-0c-bearing-net-20261130/）")
    parser.add_argument("--src", default=None, help="解出来的网络代码目录，默认 <data-root>/tmp/e1a/src")
    parser.add_argument("--out", default=None, help="结果 JSON，默认 <data-root>/tmp/e1a/arrival_pr.json")
    parser.add_argument("--scenes", nargs="+", default=list(SCENES), help="场地（默认 4 个）")
    parser.add_argument("--device", default="cuda", help="cuda 或 cpu")
    args = parser.parse_args()
    args.data_root = os.path.abspath(args.data_root)
    args.src = os.path.abspath(args.src or os.path.join(args.data_root, "tmp", "e1a", "src"))
    args.out = os.path.abspath(args.out or os.path.join(args.data_root, "tmp", "e1a", "arrival_pr.json"))
    assert os.path.isdir(args.data_root), args.data_root
    assert torch.cuda.is_available() or args.device == "cpu", "CUDA 不可用；只能 --device cpu 慢慢跑"
    device = torch.device(args.device)
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}  CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '(未设)')}",
              flush=True)
    bearing_net, pose_net = load_modules(args.src)

    started = time.time()
    scenes, arrays = [], []
    for scene in args.scenes:
        result, probability, truth = run_scene(scene, args, bearing_net, pose_net, device)
        scenes.append(result)
        arrays.append((probability, truth))
    print(f"{len(scenes)} 个场地前向完成，用时 {time.time() - started:.0f} s", flush=True)

    pooled = pool(arrays, THRESHOLDS)
    pooled["macro"] = {
        "ece": float(np.mean([s["calibration"]["ece"] for s in scenes])),
        "brier": float(np.mean([s["calibration"]["brier"] for s in scenes])),
        "arrival_at_0.9": {
            "precision": float(np.mean([s["arrival_at_0.9"]["measured"]["precision"] for s in scenes])),
            "recall": float(np.mean([s["arrival_at_0.9"]["measured"]["recall"] for s in scenes])),
        },
    }

    src_note = os.path.join(args.src, "SOURCE.txt")
    report = {
        "probe": "e1a-arrival-pr",
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "host": socket.gethostname(),
        "command": " ".join([sys.executable, os.path.abspath(__file__)] + sys.argv[1:]),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "device": str(device),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "code": {"src": args.src,
                 "source_note": open(src_note, encoding="utf-8").read().strip() if os.path.isfile(src_note) else None,
                 "files": {name: sha256_file(os.path.join(args.src, "proto", name))
                           for name in ("bearing_net.py", "pose_net.py", "compass.py", "locator.py")}},
        "data": {"root": args.data_root, "dataset": "compass-v4",
                 "split": "test: index % 10 == 0（每 10 个留 2 个里的测试一半）",
                 "near_definition": "labels.npz near = 真值位姿与目标直线距离 <= meta.reach_radius_m（1 m）",
                 "scenes": list(args.scenes)},
        "config": {"near_prob": NEAR_PROB, "thresholds": list(THRESHOLDS), "ece_bins": ECE_BINS,
                   "recall_target": RECALL_TARGET, "batch_images": BATCH_IMAGES,
                   "metric": "probability = sigmoid(到达 logit)，阈值 >=；只看可达目标"},
        "scenes": {s["scene"]: s for s in scenes},
        "pooled": pooled,
        "claim_0.22": claim_summary(scenes),
        "out": args.out,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)

    print("\n汇总（阈值 0.9 / 召回>=" + f"{RECALL_TARGET:.1f}）：", flush=True)
    for s in scenes:
        at = s["arrival_at_0.9"]["measured"]
        target = s["recall_ge_target"]
        line = (f"  {s['scene']}  0.9: P {at['precision']:.3f} R {at['recall']:.3f} F1 {at['f1']:.3f}"
                f"  ECE {s['calibration']['ece']:.3f}")
        if target["feasible"]:
            line += f"  | R>={RECALL_TARGET:.1f}: t {target['threshold']:.3f} P {target['precision']:.3f} R {target['recall']:.3f}"
        else:
            line += f"  | R>={RECALL_TARGET:.1f}: 不可达（最大 {target['max_recall']:.3f}）"
        print(line, flush=True)
    at = pooled["arrival_at_0.9"]
    target = pooled["recall_ge_target"]
    print(f"  池化  0.9: P {at['precision']:.3f} R {at['recall']:.3f} F1 {at['f1']:.3f}"
          f"  ECE {pooled['calibration']['ece']:.3f}  Brier {pooled['calibration']['brier']:.5f}", flush=True)
    if target["feasible"]:
        print(f"  池化  R>={RECALL_TARGET:.1f}: 阈值 {target['threshold']:.3f} P {target['precision']:.3f} "
              f"R {target['recall']:.3f}", flush=True)
    print(f"\n写好了 {args.out}", flush=True)


if __name__ == "__main__":
    main()
