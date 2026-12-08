#!/usr/bin/env python3
"""场地罗盘的显式做法：先认出自己在哪，再查地图。

proto/compass.py 让一个网络把「图像 + 指令 -> 方位」整个背下来，新位姿上方位桶只有一半对。
这里把三件事拆开，每一件都能单独量：
  1. 定位  机载图像的 CLIP 特征在场地的图像库（tools/make_compass_data.py 撒的位姿）里找最像的几张，取它们的位姿；
           再用自己发出的动作做航位推算，把不连贯的检索结果丢掉。图像这一侧没有要训练的参数。
  2. 选目标  指令的 CLIP 句向量过一个线性分类器，分到场景里的某个目标。分类器用这个场景的训练句子现训，约 1 秒。
  3. 查场  sim/3dgs/geodesic.py 对选中的目标算一次全图最短路，估计位姿处的方位、是否到达、剩余路程直接查出来。
前提与 compass.py 相同：场地预先扫描过，有占据地图和图像库。换一个场地只要重新建库，不用训练图像模型。

用 vlm-venv 跑，从仓库根：
  python -m proto.locator eval --data <compass 数据集> --scenes a,b --out eval.json    留出位姿上的定位误差和方位正确率、留出句子上的选目标正确率
闭环：python -m sim.3dgs.run_vln --grounder locator --locator-data <compass 数据集> …
      消融加 --locator-goal true（给真目标坐标，只量定位）或 --locator-no-odometry（不做航位推算）
      加 --locator-pose-net <权重路径> 时第 1 步换成 proto/pose_net.py 的小网络直接回归位姿，不查图像库
"""
import argparse
import importlib
import json
import math
import re

import numpy as np
import torch
from torch.nn import functional as F

from proto import compass

geodesic = importlib.import_module("sim.3dgs.geodesic")

# ---------------------------------------------------------------- 配置区
TOP_K = 5                  # 每帧取最像的 K 张库图当候选位姿；K = 10 在回放里只多对 0.3%
GATE_M, GATE_DEG = 1.0, 30.0   # 候选位姿离航位推算的结果在这个范围内才采纳
FIX_GAIN = 0.5             # 采纳时向候选位姿靠拢的比例
REINIT_AFTER = 3           # 连续这么多帧没有候选落进门内，就当作跟丢了，用最像的那张重新开始
# 每个动作执行一步（0.5 s）后机体的平均前移（米）和偏航（度），取自真值方位臂 3,635 步的飞行日志。
# 动作窗不是 0.5 s 时按 hold_s / HOLD_S 线性缩放；缩放只在 `run_vln --hold` 改过之后才不是 1。
HOLD_S = 0.5               # 这份表测出来时的动作窗长度（秒）
STEP_MOTION = {0: (0.11, 0.0), 1: (0.14, 0.0), 2: (0.04, 14.5), 3: (0.04, -14.5)}    # 悬停、前进、左转、右转
NEAR_RADIUS_M = 0.7        # 估计位置离目标这么近才报「到了」。成功半径 1 m，定位误差中位 0.24 m，留 0.3 m 余量
SPEED_MPS = 0.2            # 查场时瞄准点前瞻用的地速，与造数据时相同
CLASSIFIER_STEPS = 800     # 指令分类器全量训练的步数
BEARING_UNKNOWN = 8        # 学生条件里的「不知道往哪」：没有指令，或估计位置到不了目标
LIBRARY_CHUNK = 2048       # 图像库的 token 一次搬上显卡这么多行，约 0.5 GB
# train 航线按 scene.json 顺序从 0 编号，第 55 条起是 holdout（55–69）与 final（70 起）。它们的例句不进分类器训练，
# 否则封存航线的句子会被背下来（2026-12-08 审计：旧版只拿掉完全相同的那一句）。
SEALED_FROM_ROUTE = 55
# ----------------------------------------------------------------


def wrap_deg(angle):
    return (angle + 180.0) % 360.0 - 180.0


def describe(tokens):
    """CLIP 图像 token [B, 50, 768] -> 检索用的描述子 [B, 768]：49 个 patch 的均值，再归一化。

    留出位姿上它比 CLS token 定位略准（位置误差中位 0.48 m 对 0.55 m）。
    """
    return F.normalize(tokens[:, 1:].float().mean(1), dim=1)


def library_descriptors(scene_dir, rows, device):
    """场地图像库里的第 rows 行（下标数组）-> 描述子 [n, 768]。

    一个场地的 token 文件有 1.8 GB，整份搬上显卡再转 float32 要 5 GB；六个闭环进程同时起，显存就不够了。
    这里按内存映射一块一块读，显存里同时只有一块。
    """
    tokens = np.load(f"{scene_dir}/clip_image.npy", mmap_mode="r")
    return torch.cat([describe(torch.as_tensor(tokens[rows[start:start + LIBRARY_CHUNK]], device=device))
                      for start in range(0, len(rows), LIBRARY_CHUNK)])


def sentence_feature(tokens, lengths):
    """指令的 token 特征 [T, L, 512] 和有效长度 [T] -> 句向量 [T, 1024]：句末 token 与全部 token 的均值，各自归一化后拼接。"""
    tokens = tokens.float()
    last = tokens[torch.arange(len(tokens)), lengths - 1]
    valid = torch.arange(tokens.shape[1], device=tokens.device)[None] < lengths[:, None]
    mean = (tokens * valid[:, :, None]).sum(1) / lengths[:, None]
    return torch.cat([F.normalize(last, dim=1), F.normalize(mean, dim=1)], dim=1)


def name_prompt(goal):
    """目标表里的物体名（如 downlights_16）写成一句最短的指令。场地扫描只给了名字、没有例句时，靠它认目标。"""
    names = sorted({re.sub(r"_\d+$", "", name).replace("_", " ") for name in goal["objects"]})
    return f"Go to the {' and '.join(names[:3])}."


def fit_goal_classifier(features, goal, name_features):
    """线性分类器：句向量 -> 场景里的第几个目标。

    features [T, 1024] 和 goal [T] 是这个场地的例句；name_features [G, 1024] 是每个目标名字的句向量。
    权重从名字出发（减掉各目标共有的部分），再用例句全量梯度下降。一句例句都没有的场地就停在名字上，等于按名字匹配：
    841980 的 25 句全是测试句，从零出发只能恒选 0 号目标（对 0.20），从名字出发对 0.80；有例句的场地两种出发点一样准。
    """
    start = (name_features - name_features.mean(0, keepdim=True)).T.contiguous()
    weight = start.clone().requires_grad_(True)
    bias = torch.zeros(len(name_features), device=features.device, requires_grad=True)
    optimizer = torch.optim.AdamW([weight, bias], lr=1e-2, weight_decay=1e-3)
    for _ in range(CLASSIFIER_STEPS if len(goal) else 0):
        loss = F.cross_entropy(features @ weight * 20 + bias, goal)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return weight.detach(), bias.detach()


def fuse(pose, misses, candidates):
    """把一帧的检索结果并进位姿估计，返回 (新位姿, 连续落空的帧数)。

    pose 是 [x, y, yaw°] 或 None（还没有估计）；candidates [K, 3] 按相似度从高到低。
    落在门内的候选里取最像的一张，向它靠拢一半；一张都不在门内就先信航位推算，连续落空几帧后重新开始。
    """
    if pose is None:
        return candidates[0].astype(float), 0
    offset = candidates - pose
    offset[:, 2] = wrap_deg(offset[:, 2])
    inside = (np.hypot(offset[:, 0], offset[:, 1]) < GATE_M) & (np.abs(offset[:, 2]) < GATE_DEG)
    if inside.any():
        fixed = pose + FIX_GAIN * offset[np.argmax(inside)]
        fixed[2] = wrap_deg(fixed[2])
        return fixed, 0
    if misses + 1 >= REINIT_AFTER:
        return candidates[0].astype(float), 0
    return pose, misses + 1


def dead_reckon(pose, action, hold_s=HOLD_S):
    """按刚执行的动作把位姿估计往前推一步。动作窗不是 0.5 s 时按比例缩放（执行器的速度/角速度近似线性）。"""
    scale = float(hold_s) / HOLD_S
    forward_m, turn_deg = (value * scale for value in STEP_MOTION[action])
    heading = math.radians(pose[2])
    return np.array([pose[0] + forward_m * math.cos(heading), pose[1] + forward_m * math.sin(heading),
                     wrap_deg(pose[2] + turn_deg)])


def sealed_train_routes(scene_dir):
    """图像库对应场地 scene.json 里第 SEALED_FROM_ROUTE 条起的 train 航线名（holdout 与 final）。"""
    meta = compass.read_json(f"{scene_dir}/meta.json")
    routes = compass.read_json(meta["scene_json"]).get("routes", [])
    train = [route["name"] for route in routes if route.get("sage", {}).get("split") == "train"]
    return set(train[SEALED_FROM_ROUTE:])


class Site:
    """一个预扫描场地：图像库（描述子和位姿）、目标表、指令分类器。"""

    def __init__(self, scene_dir, device, encode_text, library=None):
        """encode_text：一组句子 -> 句向量 [T, 1024]。
        library：只把这些位姿放进图像库（bool 掩码）；缺省全放。离线评测时把留出位姿排除在库外。
        """
        labels = np.load(f"{scene_dir}/labels.npz")
        text = np.load(f"{scene_dir}/clip_text.npz")
        rows = np.arange(len(labels["pose"])) if library is None else np.flatnonzero(library)
        self.pose = labels["pose"][:, [0, 1, 3]][rows].astype(float)                # x, y, yaw°
        self.descriptor = library_descriptors(scene_dir, rows, device)
        self.goals = compass.read_json(f"{scene_dir}/goals.json")
        # 这个场地的例句，下面五样按行对应：原文、来自哪条航线、句向量、说的是第几个目标、进不进分类器的训练。
        rows = [ins for goal in self.goals for ins in goal["instructions"]]
        self.sentences = [ins["text"].strip() for ins in rows]
        self.routes = [(ins.get("split"), ins.get("route")) for ins in rows]
        sealed = sealed_train_routes(scene_dir)
        sealed_rows = torch.tensor([split == "train" and route in sealed for split, route in self.routes],
                                   dtype=torch.bool, device=device)
        self.features = sentence_feature(torch.as_tensor(text["tokens"], device=device), torch.as_tensor(text["length"], device=device))
        self.text_goal = torch.as_tensor(text["goal"], device=device)
        self.seen = ~torch.as_tensor(text["heldout"], device=device) & ~sealed_rows
        self.names = encode_text([name_prompt(goal) for goal in self.goals])
        self.classifier = fit_goal_classifier(self.features[self.seen], self.text_goal[self.seen], self.names)

    def held_for(self, sentence):
        """要分的这句指令所属航线的全部例句（含它自己）。整条航线拿掉，免得同航线的换说法留在训练集里。"""
        text = sentence.strip()
        routes = {key for key, own in zip(self.routes, self.sentences) if own == text}
        mask = [own == text or key in routes for key, own in zip(self.routes, self.sentences)]
        return torch.tensor(mask, dtype=torch.bool, device=self.seen.device)

    def goal_of(self, features, classifier=None):
        """句向量 [T, 1024] -> 目标编号 [T]。"""
        weight, bias = classifier or self.classifier
        return (features @ weight * 20 + bias).argmax(1)

    def pick_goal(self, sentence, feature):
        """一句指令和它的句向量 [1, 1024] -> 目标编号。

        这一句所属的航线要是有例句进了训练，先把整条航线的例句拿掉、重训分类器（约 1 秒）再分：
        要它认的句子和同航线的换说法，它都不能训练过。只拿掉同一句时，量到的是「认出已见航线的换种说法」。
        """
        same = self.held_for(sentence)
        if not (same & self.seen).any():
            return int(self.goal_of(feature))
        rest = self.seen & ~same
        return int(self.goal_of(feature, fit_goal_classifier(self.features[rest], self.text_goal[rest], self.names)))

    def goal_posterior(self, sentence, feature):
        """返回形状为 [G] 的目标概率，沿用选目标时的整航线留出协议和分类器的 20 倍尺度。"""
        same = self.held_for(sentence)
        weight, bias = self.classifier
        if (same & self.seen).any():
            rest = self.seen & ~same
            weight, bias = fit_goal_classifier(self.features[rest], self.text_goal[rest], self.names)
        return (feature @ weight * 20 + bias).softmax(dim=1)[0]

    def candidates(self, descriptor):
        """一帧的描述子 [768] -> 最像的 TOP_K 张库图的位姿 [K, 3]。"""
        return self.pose[(descriptor @ self.descriptor.T).topk(TOP_K).indices.cpu().numpy()]


class Locator:
    """闭环用：每一集先 start，之后每帧调用一次，每执行一个动作调一次 note_action。只用图像、指令和自己的动作。"""

    hold_s = HOLD_S      # 类级默认：proto/test_locator.py 用 __new__ 绕过 __init__ 构造替身，note_action 要有这个值

    def __init__(self, data_root, device="cuda", odometry=True, pose_net_path=None, hold_s=HOLD_S,
                 near_radius_m=NEAR_RADIUS_M, abstain_margin=0.0):
        """odometry=False 是消融：不做航位推算，每帧只信检索到的最像的那一张。

        pose_net_path：proto/pose_net.py 训出的权重，路径里的 {scene} 换成场景名。给了它，定位就不查图像库，
        改由这个小网络从画面直接回归位姿（机上跑得动的路线）；选目标和查场不变。
        hold_s：这一步动作的时长，run_vln 从 --hold 传进来；和 STEP_MOTION 的 0.5 s 不一致时按比例缩放。
        """
        self.data_root, self.device, self.odometry = data_root, torch.device(device), odometry
        self.hold_s = float(hold_s)
        self.near_radius_m, self.abstain_margin = near_radius_m, abstain_margin
        self.vision, self.text_model, self.tokenizer = compass.load_clip(self.device)
        self.sites = {}
        self.pose_net_path, self.estimators = pose_net_path, {}

    def encode_text(self, sentences):
        return sentence_feature(*compass.encode_texts(self.text_model, self.tokenizer, sentences, self.device))

    def start(self, scene_name, planner, instruction, goal_xy=None):
        """新的一集：换到这个场地，按指令选目标并算它的测地场，忘掉上一集的位姿。空指令没有目标。

        goal_xy 是消融用的：跳过选目标，直接飞向这个坐标（只量定位这一半）。
        """
        if scene_name not in self.sites:
            self.sites[scene_name] = Site(f"{self.data_root}/{scene_name}", self.device, self.encode_text)
        if self.pose_net_path and scene_name not in self.estimators:
            from proto import pose_net      # 用到才导入：pose_net 反过来要用本文件的离线评测函数
            self.estimators[scene_name] = pose_net.Estimator(self.pose_net_path.format(scene=scene_name), self.device)
        self.site, self.planner, self.estimator = self.sites[scene_name], planner, self.estimators.get(scene_name)
        self.pose, self.misses, self.goal = None, 0, None
        self.goal_margin = None
        if goal_xy is not None:
            self.goal = {"x": goal_xy[0], "y": goal_xy[1], "objects": ["given"]}
        elif instruction.strip():
            self.goal = self._instruction_goal(scene_name, instruction)
        if self.goal is not None:
            self.field = geodesic.goal_field(planner, (self.goal["x"], self.goal["y"]))

    def _instruction_goal(self, scene_name, instruction):
        feature = self.encode_text([instruction])
        if self.abstain_margin == 0:
            return self.site.goals[self.site.pick_goal(instruction, feature)]
        posterior = self.site.goal_posterior(instruction, feature)
        probs, indices = posterior.topk(min(2, len(posterior)))
        self.goal_margin = float(probs[0] - (probs[1] if len(probs) > 1 else 0.0))
        if self.goal_margin < self.abstain_margin:
            print(f"[locator] {scene_name} 弃权：top1-top2 概率差 {self.goal_margin:.4f} < {self.abstain_margin:g}", flush=True)
            return None
        return self.site.goals[int(indices[0])]

    def note_action(self, action):
        if self.odometry and self.pose is not None:
            self.pose = dead_reckon(self.pose, action, self.hold_s)

    @torch.no_grad()
    def candidates(self, rgb):
        """这一帧的候选位姿 [K, 3]：位姿网络只给一个，图像库检索给最像的 TOP_K 张。"""
        if self.estimator is not None:
            return self.estimator(rgb)[None]
        tokens = self.vision(pixel_values=compass.clip_pixels(rgb[None], self.device)).last_hidden_state
        return self.site.candidates(describe(tokens)[0])

    def __call__(self, rgb):
        """rgb uint8 [H, W, 3] -> {"bin", "near", "path_m", "goal_vec", "pose", "goal"}。"""
        believed = self.pose if self.odometry else None
        self.pose, self.misses = fuse(believed, self.misses, self.candidates(rgb))
        x, y, yaw_deg = (float(v) for v in self.pose)
        out = {"bin": BEARING_UNKNOWN, "near": 0, "path_m": None, "goal_vec": None,
               "pose": [x, y, yaw_deg], "goal": None}
        if self.goal is None:
            return out
        goal_xy = (self.goal["x"], self.goal["y"])
        label = geodesic.bearing_label(self.planner, self.field, (x, y), math.radians(yaw_deg), goal_xy,
                                       SPEED_MPS, self.near_radius_m)
        if label is None:
            return out
        heading = math.radians(yaw_deg)
        east, north = goal_xy[0] - x, goal_xy[1] - y
        ahead_left = [east * math.cos(heading) + north * math.sin(heading), north * math.cos(heading) - east * math.sin(heading)]
        return {**out, "bin": label[0], "near": label[1], "path_m": label[2], "goal_vec": ahead_left,
                "goal": "/".join(self.goal["objects"])}


def bearing_counts(planner, goal_xy, poses, true_bins, radius):
    """一个目标：在估计位姿 poses [n, 3] 处查出的方位桶，与真值位姿的标签 true_bins [n] 比。

    返回五个计数：有标签的位姿、方位全对、差一桶内、标签能归到左 / 中 / 右的、左中右答对。
    """
    field = geodesic.goal_field(planner, goal_xy)
    lcr = compass.LCR_OF_BIN.numpy()
    counts = np.zeros(5, dtype=int)
    for (x, y, yaw_deg), true_bin in zip(poses, true_bins):
        if true_bin == compass.UNREACHABLE:
            continue
        label = geodesic.bearing_label(planner, field, (x, y), math.radians(yaw_deg), goal_xy, SPEED_MPS, radius)
        apart = 4 if label is None else (label[0] - int(true_bin)) % 8          # 估计位置到不了目标，按答错算
        sided = lcr[true_bin] >= 0
        counts += [1, apart == 0, min(apart, 8 - apart) <= 1, sided, sided and label is not None and lcr[label[0]] == lcr[true_bin]]
    return counts


def site_planner(scene_dir):
    """图像库对应的场地 -> (规划器, 到达半径)。只有离线评测要它，闭环里规划器由 run_vln 给。"""
    scene_mod = importlib.import_module("sim.3dgs.scene")
    collision = importlib.import_module("sim.3dgs.collision")
    planner_mod = importlib.import_module("sim.3dgs.planner")
    reach_radius_of = importlib.import_module("sim.3dgs.eval_3dgs").reach_radius_of
    scene = scene_mod.load_scene(compass.read_json(f"{scene_dir}/meta.json")["scene_json"])
    return planner_mod.OccPlanner(collision.from_scene(scene)), reach_radius_of(scene)


def evaluate_site(scene_dir, device, encode_text, rng, goal_count):
    """一个场地的离线成绩。rng 用来抽 goal_count 个目标量方位。"""
    labels = np.load(f"{scene_dir}/labels.npz")
    held = np.array([compass.pose_is_val(n) for n in range(len(labels["pose"]))])
    site = Site(scene_dir, device, encode_text, library=~held)
    queries = library_descriptors(scene_dir, np.flatnonzero(held), device)
    found = site.pose[(queries @ site.descriptor.T).argmax(1).cpu().numpy()]
    truth = labels["pose"][held][:, [0, 1, 3]]
    off_m = np.hypot(found[:, 0] - truth[:, 0], found[:, 1] - truth[:, 1])
    off_deg = np.abs(wrap_deg(found[:, 2] - truth[:, 2]))

    planner, radius = site_planner(scene_dir)
    true_bins = labels["bearing_bin"][held]
    picks = rng.choice(len(site.goals), size=min(goal_count, len(site.goals)), replace=False)
    labelled, exact, within_1, sided, sided_right = sum(
        bearing_counts(planner, (site.goals[g]["x"], site.goals[g]["y"]), found, true_bins[:, g], radius) for g in picks)

    goal_xy = torch.tensor([[goal["x"], goal["y"]] for goal in site.goals], device=device)
    picked, wanted = site.goal_of(site.features[~site.seen]), site.text_goal[~site.seen]
    goal_off = (goal_xy[picked] - goal_xy[wanted]).norm(dim=1)
    return {
        "library_poses": int((~held).sum()), "query_poses": int(held.sum()),
        "position_median_m": float(np.median(off_m)), "position_within_1m": float(np.mean(off_m < 1.0)),
        "yaw_median_deg": float(np.median(off_deg)), "yaw_within_22deg": float(np.mean(off_deg < 22.5)),
        "bin_acc": exact / labelled, "bin_within_1": within_1 / labelled,
        "lcr_acc": sided_right / sided, "bearing_samples": int(labelled),
        "heldout_sentences": int(len(picked)),
        "goal_exact": float((picked == wanted).float().mean()),
        "goal_within_1m": float((goal_off < 1.0).float().mean()),
    }


def evaluate(args):
    """离线评测。定位：留出位姿（每 10 个留 1 个）不进图像库，单帧检索，没有航位推算。选目标：留出句子。"""
    device = torch.device("cuda")
    _, text_model, tokenizer = compass.load_clip(device)
    encode_text = lambda sentences: sentence_feature(*compass.encode_texts(text_model, tokenizer, sentences, device))  # noqa: E731
    rng = np.random.default_rng(0)
    report = {name: evaluate_site(f"{args.data}/{name}", device, encode_text, rng, args.goals)
              for name in args.scenes.split(",")}
    keys = [key for key, value in next(iter(report.values())).items() if isinstance(value, float)]
    report["mean"] = {key: round(float(np.mean([row[key] for row in report.values()])), 4) for key in keys}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(json.dumps(report["mean"], ensure_ascii=False, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    evaluation = sub.add_parser("eval")
    for flag in ("--data", "--scenes", "--out"):
        evaluation.add_argument(flag, required=True)
    evaluation.add_argument("--goals", type=int, default=6, help="每个场景抽几个目标量方位正确率")
    evaluate(p.parse_args())


if __name__ == "__main__":
    main()
