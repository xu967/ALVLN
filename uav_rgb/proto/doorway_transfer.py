"""近门自采迁移检查，统一从 train.py doorway_transfer 启动。"""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
import math
import multiprocessing
import os
from pathlib import Path
import sys
import time

import torch
from torch.nn import functional as F

from proto.doorway_coverage import admitted, summary
from proto.doorway_returns import prefix_returns
from proto.doorway_sampling import FIT_SHA, GOALS, Sampler, draws, roll, single_frame_encoder, views
from proto.doorway_transformer import DoorwayTransformer, WINDOWS
from proto.doorway_vision import DoorwayLanguage, FOCUS, backbone, language_digest, pool_rgb

LANGUAGE_SHA = "e8b93cb4697216345f7bb1d7a10b29161d97846f00dcefe809ccc2d3ddc7abcd"
SEED = 421
BATCHES = 8
LR = .0003
# 每条路径均飞满，再从地面复演每一窗并做完整余滑。实际开销仍按实执计。
MAX_PATH_STEPS = roll.cost(WINDOWS) + sum(roll.cost(k + 1 + roll.door.EXTRA_STEPS) for k in range(WINDOWS))
TRAIN_LIMIT = BATCHES * 24 * MAX_PATH_STEPS


def _write(path, data):
    with path.open("x") as out:
        json.dump(data, out, ensure_ascii=False, allow_nan=False, indent=2)


def _sentences(directory):
    language = DoorwayLanguage(directory)
    vectors, tokens, permissions = [], [], []
    for goal in GOALS:
        text = roll.door.INSTRUCTIONS[goal]
        ids = language._inputs(FOCUS + text)["input_ids"][0].tolist()
        if FOCUS + text not in language.processor.tokenizer.decode(ids):
            raise ValueError("指令被截断")
        tokens.append(ids)
        vectors.append(language.sentence(text))
        permissions.append(language.instruction(text)[0])
    if tokens[0] == tokens[1] or torch.equal(*vectors) or tuple(permissions) != GOALS:
        raise ValueError("两句原话无法区分或移动授权异常")
    return torch.cat(vectors), dict(tokens=tokens, authorization=permissions)


def _measure(camera, encoder, encode, spawn):
    from contextlib import closing

    with closing(roll.Flight(spawn)) as flight:
        view = flight.dyn.camera_viewmat(camera.nav_to_world)
    reference, _, _ = camera.render_view(view)
    rgb = camera.render_rgb_tensor(view)
    if not torch.equal(rgb.cpu(), torch.from_numpy(reference)):
        raise ValueError("单目相机与原相机像素不一致")
    if not torch.equal(encode(rgb), pool_rgb(encoder, reference)[0]):
        raise ValueError("单帧加速与原特征不一致")
    torch.cuda.synchronize()
    start = time.monotonic()
    for _ in range(32):
        camera.render_rgb_tensor(view)
    torch.cuda.synchronize()
    middle = time.monotonic()
    for _ in range(32):
        encode(rgb)
    torch.cuda.synchronize()
    return dict(render_ms=(middle - start) * 1000 / 32, encode_ms=(time.monotonic() - middle) * 1000 / 32,
                camera_reset_steps=roll.cost(0))


def _targets(rows, device):
    lengths = torch.tensor([len(r["actions"]) for r in rows], device=device)
    actions = torch.tensor([r["actions"] + [0] * (WINDOWS - len(r["actions"])) for r in rows], device=device)
    previous = F.pad(actions[:, :-1], (1, 0), value=4)
    status = [r["status"].ljust(WINDOWS, "-") for r in rows]
    rewards = torch.tensor([[[c == side for c in path] for side in "AB"] for path in status], device=device)
    return actions, previous, rewards, lengths


def _norm(grads):
    return torch.stack([g.detach().square().sum() for g in grads if g is not None]).sum().sqrt().item()


def _gradients(model, values):
    sides = values.mean(0)
    params = list(model.parameters())
    norms = [_norm(torch.autograd.grad(x, params, retain_graph=True)) for x in sides]
    model.zero_grad(set_to_none=True)
    (-sides.mean()).backward()
    grad = _norm(p.grad for p in params)
    if not all(map(math.isfinite, [*norms, grad])):
        raise ValueError("梯度非有限值")
    return dict(returns=sides.detach().tolist(), gradient=norms, joint_norm=grad)


def _apply(optimizer, stats):
    # 无梯度时须跳过整个 step，防止前批的 Adam 动量改变模型。
    if stats["joint_norm"] == 0:
        return False
    optimizer.step()
    return True


def learn(model, language_motion, sentences, batch, uniform):
    rows, images, online, timing = batch
    actions, previous, rewards, lengths = _targets(rows, images.device)
    scores = [model(images, sentence.expand(len(rows), -1), previous, language_motion=language_motion)
              for sentence in sentences]
    move, stop = [torch.stack(part, 1) for part in zip(*scores)]
    if not language_motion and not torch.equal(move[:, 0], move[:, 1]):
        raise ValueError("无文本运动分支受到指令影响")
    source = [GOALS.index(r["goal"]) for r in rows]
    full = torch.cat((move, stop.unsqueeze(-1)), -1)[range(len(rows)), source]
    valid = torch.arange(WINDOWS, device=images.device) < lengths[:, None]
    torch.testing.assert_close(full[valid], online[valid], rtol=1e-5, atol=1e-5)
    # 近似相等的分数也可能跨过同一个随机数，必须核对离散动作。
    cdf = full.detach()[..., :4].double().softmax(-1).cumsum(-1)
    replay = (torch.as_tensor(uniform, device=images.device)[..., None] >= cdf[..., :3]).sum(-1)
    if not torch.equal(replay[valid], actions[valid]):
        raise RuntimeError("整段重算改变了实际采样动作")
    values = prefix_returns(move, stop, actions, rewards, lengths)
    stats = _gradients(model, values)
    positives = [len({r["group"] for r in rows if side in r["status"]}) for side in "AB"]
    return dict(**timing, **stats, positions=positives, zero_reward=not any(positives),
                first_stop=stop[:, :, 0].detach().sigmoid().mean(0).tolist(),
                max_score_error=(full[valid] - online[valid]).abs().max().item())


def _batch(sampler, model, arm, near, index, path):
    sources, uniform = draws(1 if index == 0 else 2, index, len(near))
    start = time.monotonic()
    batch = sampler.collect(model, arm == "A", near, sources, uniform, "train", index)
    rows, _, online, _ = batch
    _write(path / f"{arm}-{index:02}.json", rows)
    stats = learn(model, arm == "A", sampler.sentences, batch, uniform)
    stats.update(updated=False, elapsed_s=time.monotonic() - start)
    return stats, (rows, online)


def probe(sampler, model, near, path):
    initial = deepcopy(model.state_dict())
    a, (rows, scores) = _batch(sampler, model, "A", near, 0, path)
    b, other = _batch(sampler, model, "B", near, 0, path)
    _same_start(rows, scores, *other)
    if any(not torch.equal(before, model.state_dict()[key]) for key, before in initial.items()):
        raise RuntimeError("无更新检查改变了权重")
    return dict(batches=0, A=a, B=b)


def _same_start(rows, scores, other, logits):
    lengths = scores.new_tensor([len(row["actions"]) for row in rows])
    valid = torch.arange(WINDOWS, device=scores.device) < lengths[:, None]
    if rows != other or not torch.equal(scores[valid], logits[valid]):
        raise RuntimeError("两组的初始分数、采样或物理轨迹不同")
    actual = scores[valid]
    if actual[:, :4].count_nonzero() or not torch.allclose(actual[:, 4].sigmoid(), actual.new_tensor(1/65)):
        raise ValueError("初始运动或 STOP 分布与登记不符")


def _train(sampler, models, near, path):
    if len(near) != 24 or any(v["region"] != "near" for v in near):
        raise ValueError("训练只允许完整的近门批次")
    optimizers = {arm: torch.optim.Adam(models[arm].parameters(), lr=LR) for arm in ("A", "B")}
    history = {"A": [], "B": []}
    for index in range(1, BATCHES + 1):
        a, first = _batch(sampler, models["A"], "A", near, index, path)
        b, second = _batch(sampler, models["B"], "B", near, index, path)
        if index == 1:
            _same_start(*first, *second)
        if max(a["steps"], b["steps"]) > 24 * MAX_PATH_STEPS:
            raise RuntimeError("单批物理成本超过登记上限")
        for arm, stats in (("A", a), ("B", b)):
            stats["updated"] = _apply(optimizers[arm], stats)
            history[arm].append(stats)
        _write(path / f"batch-{index:02}.json", dict(A=a, B=b))
        print("完成共同批次", index, "物理步数", a["steps"], b["steps"], flush=True)
    return history


def _diagnose(sampler, model, arm, outer, path):
    rows = []
    # 两句独立从 READY 出发。每个来源句的四条随机路径只为本句打分。
    requests = [("greedy", i, 0) for i in range(2)]
    requests += [("sample", i, rep) for i in range(2) for rep in range(4)]
    for kind, source, rep in requests:
        uniform = None if kind == "greedy" else draws(3, 4 * source + rep, len(outer))[1]
        part, _, _, timing = sampler.collect(model, arm != "B", outer, [source] * len(outer), uniform, kind, rep)
        _write(path / f"{arm}-{kind}-{source}-{rep}.json", part)
        print(arm, kind, source, rep, timing, flush=True)
        rows.extend(part)
    return summary(rows)


def pilot(sampler, model, near, outer, path):
    models = dict(initial=model, A=deepcopy(model), B=deepcopy(model))
    history = _train(sampler, models, near, path)
    weights = {}
    for arm, net in models.items():
        dest = path / f"{arm}.pt"
        torch.save(net.state_dict(), dest)
        weights[arm] = sha256(dest.read_bytes()).hexdigest()
    _write(path / "weights.json", weights)
    results = {arm: _diagnose(sampler, net, arm, outer, path) for arm, net in models.items()}
    gate = {arm: admitted(results["initial"], results[arm]) for arm in ("A", "B")}
    steps = {arm: sum(line["steps"] for line in logs) for arm, logs in history.items()}
    return dict(batches=BATCHES, train_steps=steps, weights=weights, results=results, coverage_passed=gate)


def run(path, pool, near, outer, mode):
    directory = os.environ["UAVRGB_VLM_MODEL"]
    if language_digest(directory) != LANGUAGE_SHA:
        raise ValueError("冻结语言模型摘要不符")
    sentences, language = _sentences(directory)
    torch.cuda.empty_cache()
    camera = roll.run.renderer.make_renderer(roll.world)
    encoder, vision_sha = backbone()
    encode = single_frame_encoder(encoder)
    times = _measure(camera, encoder, encode, near[0]["spawn"])
    sampler = Sampler(camera, encode, sentences, pool)
    torch.manual_seed(SEED)
    model = DoorwayTransformer().cuda().eval()
    inputs = dict(mode=mode, seed=SEED, episode=0, fit=FIT_SHA, firmware=roll.FIRMWARE_SHA256,
                  scene=roll.SCENE_SHA256, language=LANGUAGE_SHA, vision=vision_sha, **language,
                  near=[r["view"] for r in near], outer=[r["view"] for r in outer], **times)
    inputs.update(instructions=roll.door.INSTRUCTIONS, windows=WINDOWS, workers=int(os.environ["UAVRGB_EVAL_WORKERS"]),
                  initial_sha256=sha256(b"".join(t.cpu().numpy().tobytes() for t in model.state_dict().values())).hexdigest(),
                  startup_peak_bytes=torch.cuda.max_memory_allocated())
    if mode == "pilot":
        inputs.update(batches=BATCHES, optimizer="Adam", lr=LR, training_limit_per_arm=TRAIN_LIMIT)
    _write(path / "inputs.json", inputs)
    print("单帧复核", times, flush=True)
    torch.cuda.reset_peak_memory_stats()
    result = probe(sampler, model, near, path) if mode == "probe" else pilot(sampler, model, near, outer, path)
    _write(path / "transfer.json", dict(mode=mode, seed=SEED, peak_bytes=torch.cuda.max_memory_allocated(), **result))


def main(target):
    root = Path(os.environ["UAVRGB_DOOR_ROOT"])
    mode = os.environ["UAVRGB_TRANSFER"]
    if os.environ["UAVRGB_SEED"] != "421" or mode not in ("probe", "pilot"):
        raise ValueError("仅开放 seed 421 的无更新检查或迁移小试")
    near, outer = views(root / "student-design/fit.json")
    roll.load(root / "imported/sage3d_840865/scene.json")
    if target == "--check":
        return
    # 在 CUDA 初始化前创建 CPU 进程，复用已核验的只读网格。
    if torch.cuda.is_initialized():
        raise RuntimeError("创建物理进程前不可启动 CUDA")
    workers = int(os.environ["UAVRGB_EVAL_WORKERS"])
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork")) as pool:
        pool.submit(roll.cost, 0).result()
        run(Path(target), pool, near, outer, mode)


if __name__ == "__main__":
    main(sys.argv[1])
