"""同一批冷启动飞行。策略看单句、图块和实执，评分在独立的 CPU 进程中进行。"""
from contextlib import closing, ExitStack
from hashlib import sha256
from importlib import import_module
import json
import time

import numpy as np
import torch

from proto.doorway_transformer import WINDOWS

roll = import_module("sim.3dgs.doorway_rollout")
GOALS = ("after", "before")
FIT_SHA = "70b7b0e44765c8b0c16ddc3c1858834d8477ff2dd609ecf71b01f5d0bdd3a9a2"


def views(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != FIT_SHA:
        raise ValueError("训练起点清单与登记不符")
    rows = sorted(json.loads(raw), key=lambda r: r["view"])
    held = set()
    for region in ("near", "far", "side"):
        groups = {r["group"] for r in rows if r["region"] == region}
        order = sorted(groups, key=lambda g: sha256(("421/" + g).encode()).digest())
        held.update(order[:len(order) // 4])
    allowed = [r for r in rows if r["group"] not in held]
    near = [r for r in allowed if r["region"] == "near"]
    outer = [r for r in allowed if r["region"] != "near"]
    if (len(held), len(near), len(outer)) != (16, 24, 72) or any(r["role"] != "fit" for r in rows):
        raise ValueError("位置划分与登记不符")
    return near, outer


def draws(stream, batch, size):
    # 预先抽满 64 窗。某一条提前首碰不会改变其余路径或另一组的随机数。
    rng = np.random.default_rng([421, stream, batch])
    return rng.integers(2, size=size).tolist(), rng.random((size, WINDOWS))


def commands(move, stop, uniform):
    if not torch.isfinite(move).all() or not torch.isfinite(stop).all():
        raise ValueError("策略分数无效")
    if uniform is None:
        halt = stop >= 0
        return move.argmax(-1).masked_fill(halt, 0).tolist(), halt.tolist()
    cdf = move.double().softmax(-1).cumsum(-1)
    action = (torch.as_tensor(uniform, device=move.device)[:, None] >= cdf[:, :3]).sum(-1)
    return action.tolist(), [False] * len(move)


def _finish(pool, flight, goal, kind):
    snapshot = flight.snapshot()
    if kind == "greedy":
        return pool.submit(roll.greedy, snapshot, goal)
    if not flight.actions[-1]["collision"] and len(flight.actions) != WINDOWS:
        raise ValueError("未碰撞的采样路径必须跑满 64 窗")
    return pool.submit(roll.branches, snapshot, goal if kind == "sample" else None)


def _record(flight, view, future, goal, kind, rep):
    _, initial, actions, trace = flight.snapshot()
    digest = sha256(json.dumps([initial, trace], allow_nan=False).encode()).hexdigest()
    row = dict(view=view["view"], group=view["group"], region=view["region"], goal=goal,
               kind=kind, rep=rep, actions=[a["action_executed"] for a in actions], trace=digest,
               stop=actions[-1]["stop_requested"], collision=actions[-1]["collision"])
    grade, ticks = future.result()
    if kind == "greedy":
        return dict(row, result=grade, steps=ticks + roll.cost(len(actions)))
    if len(grade) != len(actions):
        raise ValueError("停机分支与实执窗数不符")
    return dict(row, status=grade, steps=ticks)


class Sampler:
    def __init__(self, camera, encode, sentences, pool):
        self.camera = camera
        self.encode = encode
        self.sentences = sentences
        self.pool = pool

    def _observe(self, flight):
        view = flight.dyn.camera_viewmat(self.camera.nav_to_world)
        return self.encode(self.camera.render_rgb_tensor(view))

    @torch.no_grad()
    def collect(self, model, language_motion, views, sources, uniform, kind, rep):
        if kind not in ("train", "greedy", "sample") or (uniform is None) != (kind == "greedy"):
            raise ValueError("贪心请求与随机采样必须分开")
        if not views or len(sources) != len(views) or any(type(i) is not int or i not in (0, 1) for i in sources):
            raise ValueError("每个朝向须指定一条登记的来源句")
        if uniform is not None and (not isinstance(uniform, np.ndarray) or uniform.shape != (len(views), WINDOWS)
                                    or not ((uniform >= 0) & (uniform < 1)).all()):
            raise ValueError("每个朝向需要 64 个 [0,1) 的随机数")
        start = time.monotonic()
        with ExitStack() as stack:
            flights = [stack.enter_context(closing(roll.Flight(v["spawn"]))) for v in views]
            goals = [GOALS[i] for i in sources]
            images, online, jobs = self._fly(model, language_motion, flights, sources, goals, uniform, kind)
        motion_s = time.monotonic() - start
        rows = [_record(f, v, j, g, kind, rep) for f, v, j, g in zip(flights, views, jobs, goals, strict=True)]
        timing = dict(motion_s=motion_s, total_s=time.monotonic() - start,
                      windows=sum(len(r["actions"]) for r in rows), steps=sum(r["steps"] for r in rows))
        return rows, images, online, timing

    def _fly(self, model, language_motion, flights, sources, goals, uniform, kind):
        words = self.sentences[sources]
        batch = len(flights)
        images = words.new_zeros(batch, WINDOWS, 25, 768)
        online = words.new_zeros(batch, WINDOWS, 5)
        previous = torch.full((batch,), 4, dtype=torch.long, device=words.device)
        jobs, state = [None] * batch, None
        for k in range(WINDOWS):
            active = [i for i, job in enumerate(jobs) if job is None]
            if not active:
                break
            for i in active:
                images[i, k].copy_(self._observe(flights[i]))
            move, stop, state = model.step(images[:, k], words, previous, state, language_motion=language_motion)
            online[:, k] = torch.cat((move, stop[:, None]), -1)
            actions, halt = commands(move, stop, None if uniform is None else uniform[:, k])
            previous = self._execute(flights, active, actions, halt, jobs, goals, kind, k)
        return images, online, jobs

    def _execute(self, flights, active, actions, halt, jobs, goals, kind, k):
        executed = [0] * len(flights)
        for i in active:
            flight = flights[i]
            hit = flight.step(actions[i], stop=halt[i])
            executed[i] = flight.actions[-1]["action_executed"]
            if hit or halt[i] or k + 1 == WINDOWS:
                jobs[i] = _finish(self.pool, flight, goals[i], kind)
        return torch.tensor(executed, device=self.sentences.device)


def single_frame_encoder(encoder):
    """批量大小会改变 BF16 特征。固定单帧计算图，避免不同路径互相影响。"""
    from proto.doorway_vision import pool_rgb

    pixels = torch.zeros(640, 640, 3, dtype=torch.uint8, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(5):
            pool_rgb(encoder, pixels)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = pool_rgb(encoder, pixels)

    def encode(rgb):
        if rgb.shape != pixels.shape or rgb.dtype != pixels.dtype:
            raise ValueError("单帧编码只接受 640×640 的 RGB uint8")
        pixels.copy_(rgb)
        graph.replay()
        return output[0].clone()

    return encode
