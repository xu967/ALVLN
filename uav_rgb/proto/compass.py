#!/usr/bin/env python3
"""离机罗盘（计划步 A）：一帧机载 RGB + 一句指令 -> 往哪个方位飞、到了没有、还剩多远。

冻结的 CLIP ViT-B/32 提图像 patch 特征和指令 token 特征，只训练上面一个小 Transformer 头。
监督是 tools/make_compass_data.py 的测地方位标签。PyTorch 原型，不进机载 C++ 栈；
它只回答一个问题：「同一张图换一句指令，方向就不同」这种监督学不学得会。

用 vlm-venv 跑（torch + transformers），从仓库根：
  python -m proto.compass features --data <compass-v1>              每个场景缓存一次 CLIP 特征
  python -m proto.compass train --data <compass-v1> --out <run> --scenes a,b --steps N --batch B --lr LR --width W --layers L --seed S
  python -m proto.compass eval --data <compass-v1> --ckpt <run>/compass.pt --seen a,b --unseen c,d --out <run>/eval.json
训练超参数由 train.py 的配置区给出，这里的命令行不设默认值。
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from proto.route_split import TRAIN_SCENES, UNSEEN_SCENES, compass_route_roles, train_routes

# ---------------------------------------------------------------- 固定设置
CLIP_DIR = "/root/rivermind-data/uav_rgb/baselines/clip-vit-base-patch32/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
TEXT_TOKENS = 40          # SAGE 指令中位 14 个词，40 个 token 只截掉极少数长句
IMAGE_TOKENS, IMAGE_DIM, TEXT_DIM = 50, 768, 512     # ViT-B/32：CLS + 7×7 patch
UNREACHABLE = 255
NEAR_POS_WEIGHT = 8.0     # 「已到达」只占约 2% 的样本
GOAL_VEC_UNIT_M = 5.0     # 目标相对位置回归时的长度单位，公寓的尺度
EVAL_SAMPLES = 20000      # 每一层评测抽多少个（位姿，目标，指令）
# 三类方向：正前（桶 0）、左（1–3）、右（5–7）。正后方（桶 4）左右转都对，不计入三类指标。
LCR_OF_BIN = torch.tensor([0, 1, 1, 1, -1, 2, 2, 2])
# ----------------------------------------------------------------


# 留出规则只看编号，训练和评测用同一份：
def pose_is_val(index):          # 起点未见：每 10 个位姿留 1 个
    return index % 10 == 0


def goal_is_heldout(index):      # 终点未见：每 10 个目标留 1 个，它的指令一句都不进训练
    # 这一层偏乐观：4 个训练场景留出的 32 个目标里，26 个离某个训练目标不到 1 m（同一处的另一个物体）。
    return index % 10 == 5


def text_is_heldout(index, sage_split):   # 指令未见：SAGE 的测试航线，加上每 10 句留 1 句
    return sage_split != "train" or index % 10 == 3


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def instruction_index(scene_dir, *, train_slice=None):
    """旧 v4 的目标与位姿仍是任务派生先验。逐行按原始场景复核指令，不信任旧的 heldout 补集。"""
    meta = read_json(f"{scene_dir}/meta.json")
    if not meta.get("scene_json"):
        raise ValueError(f"{scene_dir}: 缺少建库场景来源")
    source = Path(meta["scene_json"]).read_bytes()
    if hashlib.sha256(source).hexdigest() != meta.get("scene_json_sha256"):
        raise ValueError(f"{scene_dir}: 场景哈希缺失或已变更，请核对建库版本")
    scene = json.loads(source)
    if not meta.get("scene") or scene.get("name") != meta["scene"] or Path(scene_dir).name != meta["scene"]:
        raise ValueError(f"{scene_dir}: 场景名与建库来源不符")
    roles = compass_route_roles(scene)
    allowed = None
    if train_slice is not None:
        allowed = set(train_routes(scene)[train_slice]) if scene["name"] in TRAIN_SCENES else set()
    sources = {r["name"]: r["sage"] for r in scene["routes"]}
    goals = read_json(f"{scene_dir}/goals.json")
    rows = [(g, ins) for g, goal in enumerate(goals) for ins in goal["instructions"]]
    if not rows or len(rows) != meta.get("n_instructions") or len(goals) != meta.get("n_goals"):
        raise ValueError(f"{scene_dir}: 目标或指令数量与建库记录不一致")
    keep, held = [], []
    for i, (_, ins) in enumerate(rows):
        route = ins.get("route")
        if route not in roles or ins.get("split") != sources[route]["split"]:
            raise ValueError(f"{scene_dir}: 第 {i} 行缺少合法的航线或 split")
        if roles[route] == "sealed" or (allowed is not None and route not in allowed):
            continue
        if not any(ins["text"] == row["text"] for row in sources[route]["instructions"]):
            raise ValueError(f"{scene_dir}: 第 {i} 行指令不属于原始航线")
        keep.append(i)
        held.append(roles[route] != "train" or text_is_heldout(i, ins["split"]))
    if not keep and train_slice is None:
        raise ValueError(f"{scene_dir}: 没有可用指令")
    return goals, rows, np.asarray(keep, dtype=int), np.asarray(held, dtype=bool)


def load_clip(device):
    from transformers import CLIPModel, CLIPTokenizer, logging
    logging.set_verbosity_error()
    clip = CLIPModel.from_pretrained(CLIP_DIR, torch_dtype=torch.float16).to(device).eval()
    return clip.vision_model, clip.text_model, CLIPTokenizer.from_pretrained(CLIP_DIR)


def clip_pixels(rgb, device):
    """uint8 [B, H, W, 3] -> CLIP 输入。整幅画面缩到 224×224，不裁边：左右两侧正是判断方向要看的地方。"""
    x = torch.as_tensor(rgb, device=device).permute(0, 3, 1, 2).float() / 255.0
    x = F.interpolate(x, size=(224, 224), mode="bilinear", antialias=True, align_corners=False)
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1)
    return ((x - mean) / std).half()


@torch.no_grad()
def encode_texts(text_model, tokenizer, texts, device):
    """-> (token 特征 [T, TEXT_TOKENS, 512] fp16, 有效 token 数 [T])。"""
    features, lengths = [], []
    for start in range(0, len(texts), 256):
        enc = tokenizer(texts[start:start + 256], padding="max_length", max_length=TEXT_TOKENS,
                        truncation=True, return_tensors="pt").to(device)
        features.append(text_model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state)
        lengths.append(enc["attention_mask"].sum(1))
    return torch.cat(features), torch.cat(lengths)


@torch.no_grad()
def cache_features(args):
    """每个场景写 clip_image.npy 和 clip_text.npz；已有就跳过。"""
    from PIL import Image
    device = torch.device("cuda")
    scenes = sorted(name for name in os.listdir(args.data) if os.path.isfile(f"{args.data}/{name}/meta.json"))
    if set(scenes) - set(TRAIN_SCENES + UNSEEN_SCENES):
        raise ValueError("罗盘数据目录含未批准场景，请核对开发场地清单")
    pending = [scene for scene in scenes if not os.path.isfile(f"{args.data}/{scene}/clip_text.npz")]
    if not pending:
        return
    vision, text_model, tokenizer = load_clip(device)
    for scene in pending:
        scene_dir = f"{args.data}/{scene}"
        _, rows, keep, held = instruction_index(scene_dir)
        if len(rows) != len(keep):
            raise ValueError(f"{scene_dir}: 旧库含封存航线，不允许补算全部指令，请在新目录建库")
        n_poses = read_json(f"{scene_dir}/meta.json")["n_poses"]
        tokens = np.zeros((n_poses, IMAGE_TOKENS, IMAGE_DIM), dtype=np.float16)
        for start in range(0, n_poses, 256):
            frames = np.stack([np.asarray(Image.open(f"{scene_dir}/images/{n:06d}.jpg"))
                               for n in range(start, min(start + 256, n_poses))])
            tokens[start:start + len(frames)] = vision(pixel_values=clip_pixels(frames, device)).last_hidden_state.cpu().numpy()
        np.save(f"{scene_dir}/clip_image.npy", tokens)

        features, lengths = encode_texts(text_model, tokenizer, [ins["text"] for _, ins in rows], device)
        np.savez(f"{scene_dir}/clip_text.npz", tokens=features.cpu().numpy(), length=lengths.cpu().numpy(),
                 goal=np.array([g for g, _ in rows]), heldout=held)
        print(f"{scene}: {n_poses} 张图，{len(rows)} 句指令", flush=True)


class SceneData:
    """一个场景的缓存特征、标签和留出划分，全部放在 GPU 上。"""

    def __init__(self, scene_dir, device):
        goals, rows, keep, held = instruction_index(scene_dir)
        self.name = Path(scene_dir).name
        self.map_prior = read_json(f"{scene_dir}/meta.json").get("map_prior", "legacy_all_routes")
        on_gpu = lambda array: torch.as_tensor(array, device=device)      # noqa: E731
        with np.load(f"{scene_dir}/clip_text.npz") as text:
            if not {"goal", "tokens", "length", "heldout"}.issubset(text.files):
                raise ValueError(f"{scene_dir}: 缓存缺少目标索引、文本特征或留出标记")
            if not np.array_equal(text["goal"], [g for g, _ in rows]):
                raise ValueError(f"{scene_dir}: 指令缓存目标索引与 goals.json 不符")
            self.text, self.text_len = on_gpu(text["tokens"][keep]), on_gpu(text["length"][keep])
            self.text_goal = on_gpu(text["goal"][keep])
            self.text_heldout = on_gpu(held | text["heldout"][keep])
        with np.load(f"{scene_dir}/labels.npz") as labels:
            self.pose = on_gpu(labels["pose"])                        # x, y, z, yaw_deg, pitch_deg
            self.bearing = on_gpu(labels["bearing_bin"]).long()
            self.near = on_gpu(labels["near"]).float()
            self.path_m = on_gpu(labels["path_m"])
        n_poses, n_goals = self.bearing.shape
        if n_goals != len(goals):
            raise ValueError(f"{scene_dir}: 方位标签与目标个数不符")
        self.image = on_gpu(np.load(f"{scene_dir}/clip_image.npy"))
        self.goal_xy = on_gpu([[goal["x"], goal["y"]] for goal in goals])
        self.pose_val = on_gpu([pose_is_val(n) for n in range(n_poses)])
        self.goal_heldout = on_gpu([goal_is_heldout(g) for g in range(n_goals)])

    def sample(self, count, generator, poses, goals, texts):
        """从给定的位姿、目标、指令子集里抽 count 个到得了的（位姿，目标，指令）。三个子集都是 bool 掩码。"""
        pose_pool = poses.nonzero().squeeze(1)
        text_pool = (texts & goals[self.text_goal]).nonzero().squeeze(1)
        if len(pose_pool) == 0 or len(text_pool) == 0:
            return pose_pool[:0], pose_pool[:0], pose_pool[:0]
        pick = lambda pool: pool[torch.randint(len(pool), (count,), generator=generator, device=pool.device)]  # noqa: E731
        pose, text = pick(pose_pool), pick(text_pool)
        goal = self.text_goal[text]
        keep = self.bearing[pose, goal] != UNREACHABLE
        return pose[keep], goal[keep], text[keep]

    def goal_vec(self, pose, goal):
        """目标相对机体的直线位置，米：x 朝前，y 朝左。"""
        delta = self.goal_xy[goal] - self.pose[pose, :2]
        yaw = torch.deg2rad(self.pose[pose, 3])
        return torch.stack([torch.cos(yaw) * delta[:, 0] + torch.sin(yaw) * delta[:, 1],
                            torch.cos(yaw) * delta[:, 1] - torch.sin(yaw) * delta[:, 0]], dim=1)

    def batch(self, pose, goal, text):
        return {"image": self.image[pose], "text": self.text[text], "text_len": self.text_len[text],
                "bearing": self.bearing[pose, goal], "near": self.near[pose, goal],
                "path_m": self.path_m[pose, goal], "goal_vec": self.goal_vec(pose, goal)}


class CompassHead(nn.Module):
    """一个查询 token 同时看图像 patch 和指令 token，读出方位、到达、剩余路程和目标的相对位置。

    方位桶是给学生用的输出。剩余路程和目标相对位置是辅助监督：它们随目标连续变化，
    认错目标时误差以米计，比 8 选 1 的方位更能逼着模型读指令。
    """

    def __init__(self, width, layers):
        super().__init__()
        self.image_proj = nn.Linear(IMAGE_DIM, width)
        self.text_proj = nn.Linear(TEXT_DIM, width)
        self.query = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.kind = nn.Parameter(torch.zeros(2, width))          # 区分图像 token 和指令 token
        block = nn.TransformerEncoderLayer(width, max(1, width // 64), 4 * width, dropout=0.1,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.outputs = nn.ModuleDict({"bearing": nn.Linear(width, 8), "near": nn.Linear(width, 1),
                                      "log_path": nn.Linear(width, 1), "goal_vec": nn.Linear(width, 2)})

    def forward(self, image, text, text_len):
        """image [B, 50, 768]，text [B, TEXT_TOKENS, 512]，text_len [B] -> 各输出头的原始值（float32）。"""
        batch = image.shape[0]
        tokens = torch.cat([self.query.expand(batch, -1, -1),
                            self.image_proj(image.float()) + self.kind[0],
                            self.text_proj(text.float()) + self.kind[1]], dim=1)
        padding = torch.arange(text.shape[1], device=text.device)[None] >= text_len[:, None]
        padding = torch.cat([padding.new_zeros(batch, 1 + image.shape[1]), padding], dim=1)
        summary = self.norm(self.encoder(tokens, src_key_padding_mask=padding)[:, 0])
        return {name: layer(summary).float() for name, layer in self.outputs.items()}


def run_head(head, batch):
    with torch.autocast("cuda", dtype=torch.float16):
        return head(batch["image"], batch["text"], batch["text_len"])


def loss_of(head, batch):
    out = run_head(head, batch)
    near_weight = torch.tensor(NEAR_POS_WEIGHT, device=batch["near"].device)
    return (F.cross_entropy(out["bearing"], batch["bearing"])
            + F.binary_cross_entropy_with_logits(out["near"].squeeze(1), batch["near"], pos_weight=near_weight)
            + F.smooth_l1_loss(out["log_path"].squeeze(1), torch.log1p(batch["path_m"]))
            + F.smooth_l1_loss(out["goal_vec"], batch["goal_vec"] / GOAL_VEC_UNIT_M))


def train(args):
    if not set(args.scenes.split(",")) <= set(TRAIN_SCENES):
        raise ValueError("隐式罗盘只能使用训练场景")
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    scenes = [SceneData(f"{args.data}/{name}", device) for name in args.scenes.split(",")]
    for scene in scenes:
        if not (~scene.text_heldout & ~scene.goal_heldout[scene.text_goal]).any():
            raise ValueError(f"{scene.name}: 没有能训练的目标指令")
    weights = torch.tensor([float(len(scene.image)) for scene in scenes])
    head = CompassHead(args.width, args.layers).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)
    scaler = torch.amp.GradScaler("cuda")
    os.makedirs(args.out, exist_ok=True)
    started, running = time.time(), []
    with open(f"{args.out}/train_log.jsonl", "w") as log:
        for step in range(1, args.steps + 1):
            scene = scenes[torch.multinomial(weights, 1).item()]
            triple = scene.sample(args.batch, generator, ~scene.pose_val, ~scene.goal_heldout, ~scene.text_heldout)
            loss = loss_of(head, scene.batch(*triple))
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            running.append(loss.item())
            if step % 500 and step != args.steps:
                continue
            row = {"step": step, "loss": round(sum(running) / len(running), 4),
                   "lr": schedule.get_last_lr()[0], "elapsed_s": round(time.time() - started, 1)}
            running.clear()
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(json.dumps(row), flush=True)
    torch.save({"head": head.state_dict(), "width": args.width, "layers": args.layers,
                "train_scenes": args.scenes.split(","), "map_priors": {s.name: s.map_prior for s in scenes},
                "steps": args.steps, "seed": args.seed}, f"{args.out}/compass.pt")


def load_head(path, device):
    saved = torch.load(path, map_location=device)
    head = CompassHead(saved["width"], saved["layers"]).to(device).eval()
    head.load_state_dict(saved["head"])
    return head, saved


@torch.no_grad()
def predict(head, batch):
    """-> 方位桶 [B]、到达概率 [B]、剩余路程 m [B]、目标相对位置 m [B, 2]。"""
    out = run_head(head, batch)
    return {"bin": out["bearing"].argmax(1), "near_prob": torch.sigmoid(out["near"].squeeze(1)),
            "path_m": torch.expm1(out["log_path"].squeeze(1)).clamp_min(0.0),
            "goal_vec": out["goal_vec"] * GOAL_VEC_UNIT_M}


class Compass:
    """闭环里用的整套罗盘：冻结的 CLIP 加训练好的头。先 set_instruction，之后每帧调用一次。"""

    def __init__(self, ckpt, device="cuda"):
        self.device = torch.device(device)
        self.vision, self.text_model, self.tokenizer = load_clip(self.device)
        self.head, _ = load_head(ckpt, self.device)
        self.set_instruction("")

    def set_instruction(self, text):
        self.text, self.text_len = encode_texts(self.text_model, self.tokenizer, [text], self.device)

    @torch.no_grad()
    def __call__(self, rgb):
        """rgb uint8 [H, W, 3] -> {"bin", "near_prob", "path_m", "goal_vec"}，都是 Python 数。只看图和指令，不看位姿。"""
        image = self.vision(pixel_values=clip_pixels(rgb[None], self.device)).last_hidden_state
        out = predict(self.head, {"image": image, "text": self.text, "text_len": self.text_len})
        return {"bin": int(out["bin"]), "near_prob": float(out["near_prob"]), "path_m": float(out["path_m"]),
                "goal_vec": [float(v) for v in out["goal_vec"][0]]}


def score(pred, truth):
    """一批预测的各项指标。"""
    lcr = LCR_OF_BIN.to(truth["bearing"].device)
    lcr_truth, lcr_pred = lcr[truth["bearing"]], lcr[pred["bin"]]
    apart = (pred["bin"] - truth["bearing"]) % 8
    recalls = [(lcr_pred[lcr_truth == k] == k).float().mean().item() for k in range(3)]
    is_near = truth["near"] > 0.5

    def near_at(threshold):
        """到达概率过这个门限算「到了」时的 (精确率, 召回率)。闭环里一报到达学生就停，门限要按精确率挑。"""
        said_near = pred["near_prob"] >= threshold
        hits = (said_near & is_near).sum().item()
        return hits / max(1, said_near.sum().item()), hits / max(1, is_near.sum().item())

    return {
        "n": len(apart),
        "bin_acc": (apart == 0).float().mean().item(),
        "bin_within_1": (torch.minimum(apart, 8 - apart) <= 1).float().mean().item(),
        "lcr_recall": recalls, "lcr_mean_recall": sum(recalls) / 3,
        "near_precision": near_at(0.5)[0], "near_recall": near_at(0.5)[1],
        "near_precision_at_0.9": near_at(0.9)[0], "near_recall_at_0.9": near_at(0.9)[1],
        "path_mae_m": (pred["path_m"] - truth["path_m"]).abs().mean().item(),
        "goal_vec_median_err_m": (pred["goal_vec"] - truth["goal_vec"]).norm(dim=1).median().item(),
    }


def predict_in_chunks(head, scene, triple, empty_text=None, blank_image=False):
    """分块前向 -> (预测, 真值)，各是一个字典。empty_text / blank_image 是两个对照：指令置零、图像置零。"""
    preds, truths = [], []
    for start in range(0, len(triple[0]), 2048):
        batch = scene.batch(*(index[start:start + 2048] for index in triple))
        if empty_text is not None:
            batch["text"] = empty_text[0].expand(len(batch["text"]), -1, -1)
            batch["text_len"] = empty_text[1].expand(len(batch["text"]))
        if blank_image:
            batch["image"] = torch.zeros_like(batch["image"])
        preds.append(predict(head, batch))
        truths.append({key: batch[key] for key in ("bearing", "near", "path_m", "goal_vec")})
    merge = lambda rows: {key: torch.cat([row[key] for row in rows]) for key in rows[0]}    # noqa: E731
    return merge(preds), merge(truths)


def pair_accuracy(head, scene, generator, poses, goals, texts):
    """同图换指令：同一个位姿配两个三类方向不同的目标，两句都答对才算对。返回 (整对答对的比例, 对数)。"""
    pose, goal_a, text_a = scene.sample(EVAL_SAMPLES, generator, poses, goals, texts)
    _, goal_b, text_b = scene.sample(EVAL_SAMPLES, generator, poses, goals, texts)
    count = min(len(pose), len(goal_b))
    pose, goal_a, text_a, goal_b, text_b = (index[:count] for index in (pose, goal_a, text_a, goal_b, text_b))
    lcr = LCR_OF_BIN.to(pose.device)
    truth_a, truth_b = scene.bearing[pose, goal_a], scene.bearing[pose, goal_b]
    lcr_a, lcr_b = lcr[truth_a], lcr[truth_b.clamp(max=7)]
    usable = (truth_b != UNREACHABLE) & (lcr_a >= 0) & (lcr_b >= 0) & (lcr_a != lcr_b)
    if not usable.any():
        return None, 0
    bin_a = predict_in_chunks(head, scene, (pose[usable], goal_a[usable], text_a[usable]))[0]["bin"]
    bin_b = predict_in_chunks(head, scene, (pose[usable], goal_b[usable], text_b[usable]))[0]["bin"]
    both = (lcr[bin_a] == lcr_a[usable]) & (lcr[bin_b] == lcr_b[usable])
    return both.float().mean().item(), int(usable.sum())


SUMMARY_KEYS = ("bin_acc", "bin_within_1", "lcr_mean_recall", "pair_both_correct", "near_precision", "near_recall",
                "near_precision_at_0.9", "near_recall_at_0.9", "path_mae_m", "goal_vec_median_err_m",
                "no_instruction_lcr", "no_image_lcr")


def evaluate(args):
    if not set(args.seen.split(",")) <= set(TRAIN_SCENES):
        raise ValueError("已见场地与罗盘训练场地清单不符")
    if not set(filter(None, args.unseen.split(","))) <= set(UNSEEN_SCENES):
        raise ValueError("新场地与罗盘开发场地清单不符")
    device = torch.device("cuda")
    head, saved = load_head(args.ckpt, device)
    _, text_model, tokenizer = load_clip(device)
    empty_text = encode_texts(text_model, tokenizer, [""], device)
    generator = torch.Generator(device=device).manual_seed(0)
    report = {"ckpt": os.path.abspath(args.ckpt), "train_scenes": saved["train_scenes"], "tiers": {}, "map_priors": {}}

    def run(tier, scene, poses, goals, texts):
        report["map_priors"][scene.name] = scene.map_prior
        triple = scene.sample(EVAL_SAMPLES, generator, poses, goals, texts)
        if len(triple[0]) == 0:
            return
        row = score(*predict_in_chunks(head, scene, triple))
        row["pair_both_correct"], row["pairs"] = pair_accuracy(head, scene, generator, poses, goals, texts)
        row["no_instruction_lcr"] = score(*predict_in_chunks(head, scene, triple, empty_text=empty_text))["lcr_mean_recall"]
        row["no_image_lcr"] = score(*predict_in_chunks(head, scene, triple, blank_image=True))["lcr_mean_recall"]
        report["tiers"].setdefault(tier, {})[scene.name] = row

    everything = torch.ones_like
    for name in args.seen.split(","):
        scene = SceneData(f"{args.data}/{name}", device)
        run("训练拟合", scene, ~scene.pose_val, ~scene.goal_heldout, ~scene.text_heldout)
        run("起点未见", scene, scene.pose_val, ~scene.goal_heldout, ~scene.text_heldout)
        run("指令未见", scene, scene.pose_val, ~scene.goal_heldout, scene.text_heldout)
        run("终点未见", scene, scene.pose_val, scene.goal_heldout, everything(scene.text_heldout))
        del scene
    for name in filter(None, args.unseen.split(",")):
        scene = SceneData(f"{args.data}/{name}", device)
        run("场景未见", scene, everything(scene.pose_val), everything(scene.goal_heldout), everything(scene.text_heldout))
        del scene
    report["summary"] = {
        tier: {key: round(float(np.mean([row[key] for row in rows.values() if row[key] is not None])), 4)
               for key in SUMMARY_KEYS}
        for tier, rows in report["tiers"].items()}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(json.dumps(report["summary"], ensure_ascii=False, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("features").add_argument("--data", required=True)
    training = sub.add_parser("train")
    for flag, kind in (("--data", str), ("--out", str), ("--scenes", str), ("--steps", int), ("--batch", int),
                       ("--lr", float), ("--width", int), ("--layers", int), ("--seed", int)):
        training.add_argument(flag, type=kind, required=True)
    evaluation = sub.add_parser("eval")
    for flag in ("--data", "--ckpt", "--seen", "--unseen", "--out"):
        evaluation.add_argument(flag, required=True)
    args = p.parse_args()
    {"features": cache_features, "train": train, "eval": evaluate}[args.command](args)


if __name__ == "__main__":
    main()
