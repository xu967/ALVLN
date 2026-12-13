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
  python -m proto.locator eval --data <compass 数据集> --scenes a,b --out eval.json    留出位姿上的定位误差和方位正确率、开发航线上的选目标正确率
  python -m proto.locator instances --data <compass 数据集> --pairs <v3 任务目录> --out instances.json    四场开发航线的同类选点对照
  python -m proto.locator landmarks --root <数据盘> --out <新目录>    扫描格点 RGB，离线核对物体、观察与停靠
  python -m proto.locator regions --help    用扫描 RGB 复核同类航点的目标与参照物区域
闭环：python -m sim.3dgs.run_vln --grounder locator --locator-data <compass 数据集> …
      消融加 --locator-goal true（给真目标坐标，只量定位）或 --locator-no-odometry（不做航位推算）
      加 --locator-pose-net <权重路径> 时第 1 步换成 proto/pose_net.py 的小网络直接回归位姿，不查图像库
"""
import argparse
import hashlib
import importlib
import json
import math
from pathlib import Path
import re

import numpy as np
import torch
from torch.nn import functional as F

from proto import compass, goal_phrase
from proto.route_split import FRESH_END, STUDENT_END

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
# X3-C 文本匹配选目标：终点短语与目标物体名的词面重合（lex）、CLIP 句向量相似（name）、修饰物与目标周围
# 1.5 m / 2.5 m 内物体名的词面重合（mod15 / mod），与分类器 log 概率加权。权重在整航线留出开发集 A 半上选，
# B 半 top1 0.303 -> 0.366、top5 0.543 -> 0.735（未过 0.40 门禁）。默认关，Locator(goal_text_match=True) 打开。
TEXT_MATCH_WEIGHTS = {"cls": 0.25, "lex": 8.0, "name": 1.0, "mod": 3.0, "mod15": 4.0}
TEXT_MATCH_NEIGHBOR_M = (1.5, 2.5)     # mod15 / mod 的邻域半径
TEXT_MATCH_NAME_SCALE = 100.0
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


def instruction_rows(scene_dir, device, *, development=False):
    """按原场景的航线顺序取例句或离线查询。新场地只用物体名，不训练场内例句。"""
    subset = slice(STUDENT_END, FRESH_END) if development else slice(STUDENT_END)
    _, rows, indices, held = compass.instruction_index(scene_dir, train_slice=subset)
    if not len(indices):
        empty = torch.empty(0, dtype=torch.long, device=device)
        return [], torch.empty((0, 2 * compass.TEXT_DIM), device=device), empty, empty.bool()

    with np.load(f"{scene_dir}/clip_text.npz") as text:
        if not np.array_equal(text["goal"], [i for i, _ in rows]):
            raise ValueError(f"{scene_dir}: 指令缓存与目标表不一致，请重建缓存")
        tokens = torch.as_tensor(text["tokens"][indices], device=device)
        lengths = torch.as_tensor(text["length"][indices], device=device)
        labels = torch.as_tensor(text["goal"][indices], device=device)
        seen = torch.as_tensor(~(held | text["heldout"][indices]), device=device)
    return [rows[i][1] for i in indices], sentence_feature(tokens, lengths), labels, seen


def goal_source(text_match, goal_llm):
    if text_match and goal_llm:
        raise ValueError("X3-C 文本匹配与 X3-D 语言模型只能选一种")
    if goal_llm:
        return "x3d"
    return "x3c" if text_match else "classifier"


def kind_of(name):
    return re.sub(r"_\d+$", "", name)


def kind_words(name):
    return [goal_phrase.norm_word(w) for w in kind_of(name).replace("-", "_").split("_") if w]


def lex_overlap(phrase_words, name):
    """物体名（去编号）里的词有几成出现在短语里。"""
    names = kind_words(name)
    return sum(w in phrase_words for w in names) / len(names) if names and phrase_words else 0.0


def text_match_tables(goals, encode_text):
    """目标表 -> 文本匹配要用的表：物体类别、类别句向量、每个目标的类别、邻域类别、场地词表。只读目标名字和坐标。"""
    kinds = sorted({kind_of(name) for goal in goals for name in goal["objects"]})
    index = {kind: i for i, kind in enumerate(kinds)}
    goal_kinds = [[index[kind_of(name)] for name in goal["objects"]] for goal in goals]
    xy = np.array([[goal["x"], goal["y"]] for goal in goals])
    apart = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
    neighbors = [[sorted({k for b in np.flatnonzero(apart[a] <= radius) for k in goal_kinds[b]}) for a in range(len(goals))]
                 for radius in TEXT_MATCH_NEIGHBOR_M]
    return {"kinds": kinds, "kind_feature": encode_text([f"the {kind.replace('_', ' ').replace('-', ' ')}" for kind in kinds]),
            "goal_kinds": goal_kinds, "neighbors": neighbors,
            "vocab": frozenset(w for kind in kinds for w in kind_words(kind))}


def text_match_scores(sentence, goals, tables, encode_text):
    """一句指令 -> [G]：除分类器以外各项的加权和（lex、name、mod15、mod）。"""
    head, modifier, _ = goal_phrase.split_instruction(sentence, tables["vocab"])
    head_words, mod_words = set(goal_phrase.words(head)), set(goal_phrase.words(modifier))
    weights, kinds = TEXT_MATCH_WEIGHTS, tables["kinds"]
    cos = (encode_text([head or sentence]) @ tables["kind_feature"].T)[0] / 2          # 两段各自归一化，除 2 得余弦
    name = torch.stack([cos[ks].max() for ks in tables["goal_kinds"]])
    score = weights["name"] * torch.log_softmax(TEXT_MATCH_NAME_SCALE * name, dim=0)
    lex = [max(lex_overlap(head_words, n) for n in goal["objects"]) for goal in goals]
    mod15 = [max(lex_overlap(mod_words, kinds[k]) for k in ks) if mod_words else 0.0 for ks in tables["neighbors"][0]]
    mod = [max(lex_overlap(mod_words, kinds[k]) for k in ks) if mod_words else 0.0 for ks in tables["neighbors"][1]]
    extra = weights["lex"] * np.array(lex) + weights["mod15"] * np.array(mod15) + weights["mod"] * np.array(mod)
    return score + torch.as_tensor(extra, dtype=score.dtype, device=score.device)


class GoalCatalog:
    """场地的目标表和指令分类器。只测选点时无须载入位姿和图像库。"""

    def __init__(self, scene_dir, device, encode_text, text_match=False, goal_llm=None):
        self.goal_source = goal_source(text_match, goal_llm)
        meta = compass.read_json(f"{scene_dir}/meta.json")
        self.map_source = {"prior": meta.get("map_prior", "legacy_all_routes"),
                           "scene_sha256": meta.get("scene_json_sha256"),
                           "goals_sha256": hashlib.sha256(Path(scene_dir, "goals.json").read_bytes()).hexdigest()}
        # 目标表来自历史场地先验。候选只含地图数据，不能把评测指令交给选择器。
        self.goals = [{k: goal[k] for k in ("x", "y", "objects")}
                      for goal in compass.read_json(f"{scene_dir}/goals.json")]
        if not self.goals:
            return
        examples, self.features, self.text_goal, self.seen = instruction_rows(scene_dir, device)
        self.sentences = [ins["text"].strip() for ins in examples]
        self.routes = [(ins["split"], ins["route"]) for ins in examples]
        self.names = encode_text([name_prompt(goal) for goal in self.goals])
        self.classifier = fit_goal_classifier(self.features[self.seen], self.text_goal[self.seen], self.names)
        self.encode_text = encode_text
        self.text_tables = text_match_tables(self.goals, encode_text) if text_match else None
        self.goal_llm = goal_llm

    def held_for(self, sentence):
        """自由输入可能正是某条例句，这时仍要留出它所属的整条航线。"""
        text = sentence.strip()
        routes = {key for key, own in zip(self.routes, self.sentences) if own == text}
        return torch.tensor([key in routes for key in self.routes], dtype=torch.bool, device=self.features.device)

    def goal_scores(self, sentence, feature):
        """返回各候选的原始分数 [G]。选目标、弃权和回放必须使用同一次排序。"""
        held = self.held_for(sentence)
        weight, bias = self.classifier
        if (held & self.seen).any():
            keep = self.seen & ~held
            weight, bias = fit_goal_classifier(self.features[keep], self.text_goal[keep], self.names)
        logits = (feature @ weight * 20 + bias)[0]
        if self.goal_llm is not None:
            return self.goal_llm.scores(sentence, self.goals, logits.log_softmax(0))
        if self.text_tables is None:
            return logits
        extra = text_match_scores(sentence, self.goals, self.text_tables, self.encode_text)
        return TEXT_MATCH_WEIGHTS["cls"] * logits.log_softmax(0) + extra

    def pick_goal(self, sentence, feature):
        return int(self.goal_scores(sentence, feature).argmax())

    def goal_posterior(self, sentence, feature):
        """归一化用于比较首选和次选，数值未经概率校准。"""
        return self.goal_scores(sentence, feature).softmax(0)


class Site(GoalCatalog):
    """定位使用预扫描图像库。离线评测时用 library 掩码排除留出位姿。"""

    def __init__(self, scene_dir, device, encode_text, library=None, text_match=False, goal_llm=None):
        super().__init__(scene_dir, device, encode_text, text_match, goal_llm)
        with np.load(f"{scene_dir}/labels.npz") as labels:
            poses = labels["pose"]
        rows = np.arange(len(poses)) if library is None else np.flatnonzero(library)
        self.pose = poses[rows][:, [0, 1, 3]].astype(float)
        self.descriptor = library_descriptors(scene_dir, rows, device)

    def candidates(self, descriptor):
        """一帧的描述子 [768] -> 最像的 TOP_K 张库图的位姿 [K, 3]。"""
        return self.pose[(descriptor @ self.descriptor.T).topk(TOP_K).indices.cpu().numpy()]


class Locator:
    """闭环用：每一集先 start，之后每帧调用一次，每执行一个动作调一次 note_action。只用图像、指令和自己的动作。"""

    hold_s = HOLD_S      # 类级默认：proto/test_locator.py 用 __new__ 绕过 __init__ 构造替身，note_action 要有这个值

    def __init__(self, data_root, device="cuda", odometry=True, pose_net_path=None, hold_s=HOLD_S,
                 near_radius_m=NEAR_RADIUS_M, abstain_margin=0.0, goal_text_match=False, goal_llm_dir=None, manual=False):
        """odometry=False 是消融：不做航位推算，每帧只信检索到的最像的那一张。

        pose_net_path：proto/pose_net.py 训出的权重，路径里的 {scene} 换成场景名。给了它，定位就不查图像库，
        改由这个小网络从画面直接回归位姿（机上跑得动的路线）；选目标和查场不变。
        hold_s：这一步动作的时长，run_vln 从 --hold 传进来；和 STEP_MOTION 的 0.5 s 不一致时按比例缩放。
        """
        goal_source(goal_text_match, goal_llm_dir)  # 在加载模型前拒绝冲突选项
        self.data_root, self.device, self.odometry = data_root, torch.device(device), odometry
        self.hold_s = float(hold_s)
        self.near_radius_m, self.abstain_margin = near_radius_m, abstain_margin
        self.vision, self.text_model, self.tokenizer = compass.load_clip(self.device)
        self.goal_text_match = bool(goal_text_match)
        # X3-D：给了模型目录就在这里载入一次（约 8.3 GiB 显存），所有场地共用；每集只在 start 里选目标时调一次。
        self.goal_llm = None
        if goal_llm_dir:
            from proto import goal_llm
            self.goal_llm = goal_llm.GoalLLM(goal_llm_dir, self.device, manual=manual)
        self.sites = {}
        self.pose_net_path, self.estimators = pose_net_path, {}

    def encode_text(self, sentences):
        return sentence_feature(*compass.encode_texts(self.text_model, self.tokenizer, sentences, self.device))

    def start(self, scene_name, planner, instruction, goal_xy=None):
        """新的一集：换到这个场地，按指令选目标并算它的测地场，忘掉上一集的位姿。空指令没有目标。

        goal_xy 是消融用的：跳过选目标，直接飞向这个坐标（只量定位这一半）。
        """
        if scene_name not in self.sites:
            self.sites[scene_name] = Site(f"{self.data_root}/{scene_name}", self.device, self.encode_text,
                                          text_match=self.goal_text_match, goal_llm=self.goal_llm)
        if self.pose_net_path and scene_name not in self.estimators:
            from proto import pose_net      # 用到才导入：pose_net 反过来要用本文件的离线评测函数
            self.estimators[scene_name] = pose_net.Estimator(self.pose_net_path.format(scene=scene_name), self.device)
        self.site, self.planner, self.estimator = self.sites[scene_name], planner, self.estimators.get(scene_name)
        self.pose, self.misses, self.goal, self.field = None, 0, None, None
        self.goal_source, self.goal_candidates, self.goal_margin = "none", [], None
        if goal_xy is not None:
            self.goal_source = "given"
            self.goal = {"x": goal_xy[0], "y": goal_xy[1], "objects": ["given"]}
        elif instruction.strip() and self.site.goals:
            self.goal = self._instruction_goal(scene_name, instruction)
        if self.goal is not None:
            self.field = geodesic.goal_field(planner, (self.goal["x"], self.goal["y"]))

    def _instruction_goal(self, scene_name, instruction):
        self.goal_source = self.site.goal_source
        scores = self.site.goal_scores(instruction, self.encode_text([instruction]))
        if scores.shape != (len(self.site.goals),) or not torch.isfinite(scores).all():
            raise ValueError(f"{scene_name}: 选目标分数缺失或无效")
        # 分数相同沿用 argmax 的首项优先，保证打开弃权后不会改变排序。
        indices = scores.argsort(descending=True, stable=True)[:3].tolist()
        self.goal_candidates = [dict(self.site.goals[i], index=i, score=float(scores[i])) for i in indices]
        probs = scores.softmax(0)[indices]
        self.goal_margin = float(probs[0] - (probs[1] if len(probs) > 1 else 0.0))
        if self.goal_margin < self.abstain_margin:
            print(f"[locator] {scene_name} 弃权：前两项归一化分差 {self.goal_margin:.4f} < {self.abstain_margin:g}", flush=True)
            return None
        return self.site.goals[indices[0]]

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
        out["goal"] = "/".join(self.goal["objects"])
        goal_xy = (self.goal["x"], self.goal["y"])
        label = geodesic.bearing_label(self.planner, self.field, (x, y), math.radians(yaw_deg), goal_xy,
                                       SPEED_MPS, self.near_radius_m)
        if label is None:
            return out
        heading = math.radians(yaw_deg)
        east, north = goal_xy[0] - x, goal_xy[1] - y
        ahead_left = [east * math.cos(heading) + north * math.sin(heading), north * math.cos(heading) - east * math.sin(heading)]
        return {**out, "bin": label[0], "near": label[1], "path_m": label[2], "goal_vec": ahead_left}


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
    """只用 fresh 的例句和对应目标做离线评测。没有开发航线的场地不计入均值。"""
    queries, features, wanted, _ = instruction_rows(scene_dir, device, development=True)
    if not queries:
        return {"heldout_sentences": 0, "bearing_samples": 0}
    with np.load(f"{scene_dir}/labels.npz") as labels:
        poses, bearing_bin = labels["pose"], labels["bearing_bin"]
    held = np.array([compass.pose_is_val(n) for n in range(len(poses))])
    site = Site(scene_dir, device, encode_text, library=~held)
    descriptors = library_descriptors(scene_dir, np.flatnonzero(held), device)
    found = site.pose[(descriptors @ site.descriptor.T).argmax(1).cpu().numpy()]
    truth = poses[held][:, [0, 1, 3]]
    off_m = np.hypot(found[:, 0] - truth[:, 0], found[:, 1] - truth[:, 1])
    off_deg = np.abs(wrap_deg(found[:, 2] - truth[:, 2]))

    planner, radius = site_planner(scene_dir)
    true_bins = bearing_bin[held]
    targets = wanted.unique().cpu().numpy()
    picks = rng.choice(targets, size=min(goal_count, len(targets)), replace=False)
    labelled, exact, within_1, sided, sided_right = sum(
        bearing_counts(planner, (site.goals[g]["x"], site.goals[g]["y"]), found, true_bins[:, g], radius) for g in picks)

    goal_xy = torch.tensor([[goal["x"], goal["y"]] for goal in site.goals], device=device)
    picked = torch.tensor([site.pick_goal(ins["text"], features[i:i + 1]) for i, ins in enumerate(queries)],
                          device=device)
    goal_off = (goal_xy[picked] - goal_xy[wanted]).norm(dim=1)
    return {
        "map_source": site.map_source,
        "library_poses": int((~held).sum()), "query_poses": int(held.sum()),
        "position_median_m": float(np.median(off_m)), "position_within_1m": float(np.mean(off_m < 1.0)),
        "yaw_median_deg": float(np.median(off_deg)), "yaw_within_22deg": float(np.mean(off_deg < 22.5)),
        "bin_acc": exact / labelled, "bin_within_1": within_1 / labelled,
        "lcr_acc": sided_right / sided, "bearing_samples": int(labelled),
        "train_sentences": int(site.seen.sum()), "heldout_sentences": len(queries),
        "heldout_routes": len({ins["route"] for ins in queries}),
        "goal_exact": float((picked == wanted).float().mean()),
        "goal_within_1m": float((goal_off < 1.0).float().mean()),
    }


def evaluate(args):
    """离线评测。定位：留出位姿（每 10 个留 1 个）不进图像库，单帧检索，没有航位推算。选目标：整批开发航线不进训练。"""
    device = torch.device("cuda")
    _, text_model, tokenizer = compass.load_clip(device)
    encode_text = lambda sentences: sentence_feature(*compass.encode_texts(text_model, tokenizer, sentences, device))  # noqa: E731
    rng = np.random.default_rng(0)
    report = {name: evaluate_site(f"{args.data}/{name}", device, encode_text, rng, args.goals)
              for name in args.scenes.split(",")}
    valid = [row for row in report.values() if row["heldout_sentences"]]
    keys = [key for key, value in next(iter(valid), {}).items() if isinstance(value, float)]
    report["mean"] = {key: round(float(np.mean([row[key] for row in valid])), 4) for key in keys}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(json.dumps(report["mean"], ensure_ascii=False, indent=1))


def evaluate_instances(args):
    from proto import goal_llm, instance_eval
    model = Locator(args.data, goal_llm_dir=args.model or goal_llm.MODEL_DIR)
    instance_eval.evaluate(args, model, GoalCatalog)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    evaluation = sub.add_parser("eval")
    for flag in ("--data", "--scenes", "--out"):
        evaluation.add_argument(flag, required=True)
    evaluation.add_argument("--goals", type=int, default=6, help="每个场景抽几个目标量方位正确率")
    instances = sub.add_parser("instances", help="复算 X3-D，检查同类排序与候选顺序的影响")
    for flag in ("--data", "--pairs", "--out"):
        instances.add_argument(flag, required=True, type=Path)
    instances.add_argument("--model", help="本地 UAV-PUR-4B 目录")
    scan = sub.add_parser("landmarks", help="构建独立扫描目录，离线核对开发航点")
    regions = sub.add_parser("regions", help="在相同开发任务上复核 RGB 区域证据与消融")
    for flag in ("--root", "--out"):
        scan.add_argument(flag, required=True, type=Path)
        regions.add_argument(flag, required=True, type=Path)
    for flag in ("--scan", "--pairs", "--annotations", "--model"):
        regions.add_argument(flag, required=True, type=Path)
    args = p.parse_args()
    if args.command in ("eval", "instances"):
        return {"eval": evaluate, "instances": evaluate_instances}[args.command](args)
    from proto import landmarks, region_eval
    return {"landmarks": landmarks.evaluate, "regions": region_eval.evaluate}[args.command](args)


if __name__ == "__main__":
    main()
