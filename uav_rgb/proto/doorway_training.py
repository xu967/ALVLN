"""从原始拟合回合联合训练门洞导航网络。统一入口为 train.py doorway。"""
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

from proto import doorway_data as data
from proto.doorway_student import DoorwayStudent, SCHEMA, SEED, backbone, restore_model
from proto.doorway_vision import DoorwayLanguage, FOCUS, language_digest

EPOCHS, BATCH = 48, 16
LR, MIN_LR, WEIGHT_DECAY, CLIP = .0008, .00004, .01, 1.
OFFSETS = (0, 5, 10, 15)
PAIR_WEIGHT = {"imitation": 0., "paired": .25}


def rewrites(order):
    # 按轮循环错位，四个槽都完整遍历原句序，且同一对示范始终拿到对应的两句话。
    table = torch.stack([order.roll(-n, dims=0) for n in OFFSETS], dim=-1)
    if table.sort(dim=-1).values.diff(dim=-1).eq(0).any():
        raise ValueError("每条示范同一轮需有四种不同改写")
    return table


def class_weights(batch):
    # 重复示范或补采改变动作频次。两个实验都从首批不同的原始回合计算权重。
    mask = batch["valid"] & batch["reference"][:, None]
    counts = torch.bincount(batch["actions"][mask], minlength=4).float()
    if counts.min() == 0:
        raise ValueError("初始示范须覆盖四种动作")
    stops = batch["stops"][mask].sum()
    return counts.rsqrt(), ((mask.sum() - stops) / stops).sqrt()


def imitation_loss(logits, stop, batch, rows, weights):
    """每句都按有效动作权重和有效窗数归一化，再在不同改写之间等权平均。"""
    valid = batch["valid"][rows]
    actions = batch["actions"][rows]
    mask = valid[:, None]
    labels = actions.masked_fill(~valid, 0)[:, None].expand_as(stop)
    targets = batch["stops"][rows].masked_fill(~valid, 0)[:, None].expand_as(stop)
    scores = logits.masked_fill(~mask[..., None], 0).permute(0, 3, 1, 2)
    ce = F.cross_entropy(scores, labels, weight=weights[0], reduction="none")
    bce = F.binary_cross_entropy_with_logits(stop.masked_fill(~mask, 0), targets,
                                             pos_weight=weights[1], reduction="none")
    move = (ce * mask).sum(-1) / weights[0][actions[valid]].sum()
    halt = (bce * mask).sum(-1) / valid.sum()
    return move.sum() / stop.size(1) + halt.sum() / stop.size(1)


def assignment_loss(net, batch, words, rows, current, memory, logits):
    """同一真实分歧窗，正确的两句与两动作配对得分应高于交换后的得分。"""
    matched = torch.where(batch["mate"][rows] >= 0)[0]
    if not len(matched):
        return logits.new_zeros(())
    own = rows[matched]
    mate, t = batch["mate"][own], batch["fork"][own]
    # 另一条示范可以在本批之外。只换这句话，不使用它分叉后的画面或动作史。
    other, _ = net.scores(current[matched, t, None], memory[matched, t, None], net.project(words[mate]))
    delta = logits[matched, t] - other[:, 0]
    a = batch["actions"][own, t, None]
    b = batch["actions"][mate, t, None]
    gap = delta.gather(1, a) - delta.gather(1, b)
    return F.softplus(-gap).sum() / len(own)


def objective(net, batch, words, rows, weights, pair_weight):
    images = batch["features"][batch["index"][rows]]
    current, memory, _ = net.observe(images, batch["previous"][rows])
    count = words.size(1)
    # 全程视觉和记忆只算一次，语言从融合层开始影响动作与停止。
    text = net.project(words[rows].flatten(0, 1))
    logits, stop = net.scores(current.repeat_interleave(count, 0), memory.repeat_interleave(count, 0), text)
    logits = logits.unflatten(0, (len(rows), count))
    stop = stop.unflatten(0, (len(rows), count))
    loss = imitation_loss(logits, stop, batch, rows, weights)
    if not pair_weight:
        return loss
    terms = [assignment_loss(net, batch, words[:, k], rows, current, memory, logits[:, k]) for k in range(count)]
    return loss + pair_weight * torch.stack(terms).mean()


def fit(batch, order, vectors, pair_weight):
    torch.manual_seed(SEED)
    device = vectors.device
    net = DoorwayStudent(vectors.cpu().mean((0, 1))).to(device)
    weights = class_weights(batch)
    optimizer = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, len(order) - 1, eta_min=MIN_LR)
    sampler = torch.Generator().manual_seed(SEED)
    losses = []
    for epoch, slots in enumerate(order, 1):
        indices = torch.randperm(len(slots), generator=sampler)
        words = vectors[slots, batch["column"][:, None]]
        for rows in indices.to(device).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            loss = objective(net, batch, words, rows, weights, pair_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP, error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.item())
        schedule.step()
        print(f"第 {epoch} 轮完成，累计 {len(losses)} 步，末批损失 {losses[-1]:.6f}", flush=True)
    return net.eval(), losses


def save_model(path, net, fit_sha, language_sha, vision_sha, loss):
    if not all(torch.isfinite(v).all() for v in net.state_dict().values()):
        raise ValueError("不保存含非有限参数的模型")
    with path.open("xb") as file:
        torch.save(dict(schema=SCHEMA, state=net.state_dict(), fit_sha256=fit_sha, seed=SEED, loss=loss,
                        language_sha256=language_sha, vision_sha256=vision_sha, prompt=FOCUS), file)


def collect_features(flights, phrases, model_dir):
    language = DoorwayLanguage(model_dir)
    vectors = torch.cat([language.sentence(text).cpu() for pair in phrases for text in pair])
    del language
    encoder, vision_sha = backbone()
    images = data.encode_flights(flights, encoder)
    return images, vectors.reshape(len(phrases), 2, -1), vision_sha


def original_examples(flights):
    seen = set()
    mask = []
    for sample in flights:
        key = sample.images, sample.actions
        original = sample.source == data.PRIMARY and key not in seen
        mask.append(original)
        if original:
            seen.add(key)
    return torch.tensor(mask)


def verify_receipt(out, fit_path, loss):
    """工具解释器没有 PyTorch，在训练环境的独立 CPU 进程中核对最终产物。"""
    receipt = json.loads((out / "fit.json").read_bytes())
    flights, phrases, order = data.read_fit(fit_path)
    mate, _ = data.pair_indices(flights, order)
    pairs = int((mate >= 0).sum()) // 2
    if len(order) != EPOCHS or (PAIR_WEIGHT[loss] and not pairs):
        raise ValueError("门洞训练回执与示范对或句序不符")
    path = out / "student.pt"
    record = torch.load(path, weights_only=True, map_location="cpu")
    expected = dict(seed=SEED, loss=loss, pair_weight=PAIR_WEIGHT[loss], rewrite_offsets=list(OFFSETS),
                    episodes=len(flights), pairs=pairs, updates=EPOCHS * math.ceil(len(flights) / BATCH),
                    frames=sum(len(f.actions) for f in flights), original=int(original_examples(flights).sum()),
                    unique_images=len({key for f in flights for key in f.images}), phrase_pairs=len(phrases),
                    checkpoint=str(path), model_sha256=sha256(path.read_bytes()).hexdigest(),
                    fit_sha256=sha256(fit_path.read_bytes()).hexdigest(), language_sha256=record["language_sha256"],
                    vision_sha256=record["vision_sha256"])
    if (type(receipt.get("last_loss")) is not float or not math.isfinite(receipt["last_loss"])
            or record.get("loss") != loss or record["fit_sha256"] != expected["fit_sha256"]
            or any(type(receipt.get(k)) is not type(v) or receipt[k] != v for k, v in expected.items())):
        raise ValueError("门洞训练回执与实际训练配置或权重不符")
    restore_model(record, receipt["language_sha256"], receipt["vision_sha256"])


def train(out):
    path = Path(os.environ["UAVRGB_DOORWAY_FIT"])
    model_dir = Path(os.environ["UAVRGB_VLM_MODEL"])
    digest = sha256(path.read_bytes()).hexdigest()
    flights, phrases, order = data.read_fit(path)
    if len(order) != EPOCHS:
        raise ValueError(f"门洞拟合清单需要 {EPOCHS} 轮句序")
    mate, fork = data.pair_indices(flights, order)
    slots = rewrites(order)
    loss = os.environ["UAVRGB_DOORWAY_LOSS"]
    if PAIR_WEIGHT[loss] and not (mate >= 0).any():
        raise ValueError("配对监督需要至少一组同图同历史、实际动作不同的示范")
    reference = original_examples(flights)
    if {a for i, f in enumerate(flights) if reference[i] for a in f.actions} != set(range(4)):
        raise ValueError("初始示范须覆盖四种动作")
    language_sha = language_digest(model_dir)
    if out is None:
        print(f"已校验 {len(flights)} 条拟合记录、句序、评分和语言模型摘要。训练时另查原图与视觉模型。")
        return
    if not torch.cuda.is_available():
        raise RuntimeError("门洞学生训练需要 CUDA")
    batch, vectors, vision_sha = collect_features(flights, phrases, model_dir)
    batch.update(column=torch.tensor([f.column for f in flights]), reference=reference,
                 mate=mate, fork=fork)
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("特征提取期间拟合清单被修改")
    print(f"示范 {len(flights)} 条，共 {batch['valid'].sum()} 窗，{len(phrases)} 对原句", flush=True)
    net, losses = fit({k: v.cuda() for k, v in batch.items()}, slots.cuda(), vectors.cuda(), PAIR_WEIGHT[loss])
    dest = out / "student.pt"
    save_model(dest, net.cpu(), digest, language_sha, vision_sha, loss)
    receipt = dict(seed=SEED, loss=loss, pair_weight=PAIR_WEIGHT[loss], rewrite_offsets=OFFSETS,
                   episodes=len(flights), frames=int(batch["valid"].sum()),
                   original=int(batch["reference"].sum()), pairs=int((mate >= 0).sum()) // 2,
                   unique_images=len(batch["features"]), phrase_pairs=len(phrases),
                   updates=len(losses), last_loss=losses[-1], fit_sha256=digest,
                   language_sha256=language_sha, vision_sha256=vision_sha,
                   model_sha256=sha256(dest.read_bytes()).hexdigest(), checkpoint=str(dest))
    with (out / "fit.json").open("x") as file:
        json.dump(receipt, file, indent=2, allow_nan=False)


if __name__ == "__main__":
    if sys.argv[1] == "--verify":
        verify_receipt(Path(sys.argv[2]), Path(os.environ["UAVRGB_DOORWAY_FIT"]), os.environ["UAVRGB_DOORWAY_LOSS"])
    else:
        train(None if sys.argv[1] == "--check" else Path(sys.argv[1]))
