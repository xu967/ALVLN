"""从门洞拟合示范恢复原图、执行动作和 STOP。审计用的位姿及目标不进入网络。"""
from dataclasses import dataclass
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import unicodedata

import numpy as np
from PIL import Image
import torch
from torch.nn.utils.rnn import pad_sequence

from proto.direct_vln import PREV_ACTION_NONE
from proto.doorway_student import pool_rgb

PRIMARY = "doorway-demonstration-v1"
SEARCH = "doorway-offline-search-fit-v1"
SOURCES = (PRIMARY, "doorway-reobserve-demonstration-v1", SEARCH)
LOGS = ("episode_manifest.json", "actions.jsonl", "trace.jsonl", "coast.jsonl")
SCENE_SHA256 = "7daff296195651071ebd82113dce223e0de057d1827f96e1960329f1cf770f61"


@dataclass(frozen=True)
class Flight:
    folder: Path
    source: str
    column: int
    pair: int
    images: tuple[str, ...]
    actions: tuple[int, ...]


def check_manifest(man, text, door, params):
    expected = dict(schema="navlab.episode.v1", split="train", geometry_gid="c8e12ade08798e73",
                    seed=door.SEED, episode_id=0, hold_s=door.HOLD_S, completed=True,
                    stopped_on_collision=False, truncated_on_collision=False,
                    requested_steps=door.STEPS, teacher="doorway_rgb", executed_by="doorway_rgb",
                    dynamics_backend="cf_sitl", collision_model="v2", terminal_reason="agent_stop",
                    stop_on_request=True, stopped_by_agent=True, dagger_round=0, beta=0.)
    if man.get("split_policy") not in SOURCES or any(man.get(k) != v for k, v in expected.items()):
        raise ValueError("只接收来自训练划分的合规门洞示范")
    scene = man["scene"]
    if (scene["name"] != door.SCENE or scene["ply_sha256"] != door.PLY_SHA256
            or scene["scene_json_sha256"] != SCENE_SHA256 or scene.get("waypoint") or scene.get("route")):
        raise ValueError("示范场景不符")
    dynamics, camera = man["dynamics_params"], man["camera"]
    if (dynamics["seed"] != door.SEED or dynamics["params_sha256"] != params.sha256
            or dynamics["lib_version"] != params.lib_version or dynamics["camera_mount"] != params.camera_mount):
        raise ValueError("示范动力学与登记参数不符")
    if (camera["level_horizon"] is not False or camera["mount"] != params.camera_mount
            or any(camera[k] != door.CAMERA[k] for k in ("width", "height", "fov_deg"))):
        raise ValueError("示范相机不符")
    if man.get("stopped_on_goal") or any(man.get(k) is not None for k in (
            "error", "dynamics_anomaly", "planner", "route", "waypoint", "depth_ref", "n_expert_executed",
            "student_ckpt", "student_ckpt_sha256")):
        raise ValueError("示范有异常或额外导航输入")
    if not all(man["validity"].get(k) is True for k in ("camera_verified", "physics_verified", "episode_executed")):
        raise ValueError("示范相机或动力学未通过验证")
    if man["vln"] != dict(text=text, supplied_text=text, manual_demo=False, blind_rgb=False):
        raise ValueError("示范原句与目标不符")


def checked_files(folder, hashes):
    if set(hashes) != set(LOGS):
        raise ValueError("拟合清单须登记四份原始记录")
    for name in LOGS:
        path = folder / name
        raw = path.read_bytes()
        if path.is_symlink() or sha256(raw).hexdigest() != hashes[name]:
            raise ValueError(f"示范记录摘要不符 {path}")
        yield json.loads(raw) if name.endswith(".json") else list(map(json.loads, raw.splitlines()))


def check_frame(i, row, source, goal, trace, door):
    ts = round(i * door.HOLD_S * 1e9)
    label = SEARCH if source == SEARCH else None
    if (row["frame"] != f"rgb_{i:05d}.png" or row.get("rgb_ok") is not True
            or any(row.get(k) != ts for k in ("timestamp_ns", "pose_ts", "rgb_ts"))
            or row["sim_dt"] != door.HOLD_S or row["collision"] is not False
            or row["action_expert"] is not None or row["depth_file"] is not None
            or row.get("stop_expert") is not None or row.get("demonstration") != label):
        raise ValueError(f"示范第 {i} 窗的帧、动作来源或时序不符")
    start = i * door.PER_STEP
    # 旧回合没有这些可选字段。有值时必须和真正执行的示范相符。
    previous = trace[start - 1]["action"] if i else PREV_ACTION_NONE
    proposed = row.get("action_proposed", row["action_executed"])
    if (row.get("intent", goal) != goal or row.get("previous", previous) != previous
            or row.get("action_intervention") is not None
            or (not row["stop_requested"] and proposed != row["action_executed"])):
        raise ValueError(f"示范第 {i} 窗的指令或执行历史不符")
    if i and [row["pose_before"][k] for k in "xyz"] != trace[start - 1]["pos"]:
        raise ValueError(f"示范第 {i} 窗的起始位置与遥测不符")
    if [row["pose_gt"][k] for k in "xyz"] != trace[start + door.PER_STEP - 1]["pos"]:
        raise ValueError(f"示范第 {i} 窗的结束位置与遥测不符")
    return row["rgb_sha256"]


def read_receipts(path):
    receipts = {}
    for row in json.loads(path.read_bytes()):
        if "task_id" not in row:
            continue
        key = row["task_id"], row["goal"]
        if key in receipts:
            raise ValueError(f"重复的拟合回执 {key}")
        receipts[key] = row
    return receipts


def read_flight(root, entry, results, door, params):
    folder = (root / entry["directory"]).resolve()
    goal, pair = entry["goal"], entry["pair"]
    if type(pair) is not int or pair < 0 or goal not in door.INSTRUCTIONS:
        raise ValueError("任务或配对编号错误")
    text = door.INSTRUCTIONS[goal]
    man, actions, trace, coast = checked_files(folder, entry["hashes"])
    check_manifest(man, text, door, params)
    # 延迟碰撞只保存在批次结果里，不能从动作窗末帧推断。
    receipt = folder.parent.parent / "results.json"
    if receipt not in results:
        results[receipt] = read_receipts(receipt)
    row = results[receipt].get((man["task_id"], goal), {})
    source = man["split_policy"]
    if (row.get("role") != "fit" or row.get("error") or row.get("success") is not True
            or row.get("collision") is not False or row.get("delayed_collision") is not False
            or row.get("hashes") != entry["hashes"] or row.get("instruction") != text
            or row.get("steps") != len(actions) or row.get("spawn") != man["scene"]["spawn"]
            or ((source == SEARCH or "source" in row) and row.get("source") != source)):
        raise ValueError(f"缺少成功的拟合回执 {folder}")
    # 离线搜索的旧回执没有 READY 和终止字段。有记录时必须与原始飞行一致。
    start = dict(ready=actions[0]["pose_before"], ready_yaw=actions[0]["yaw_before"],
                 terminal_reason=man["terminal_reason"], stopped=man["stopped_by_agent"])
    if any(row.get(k) != v for k, v in start.items() if source != SEARCH or k in row):
        raise ValueError(f"拟合回执与起飞或停止记录不符 {folder}")
    score = door.evaluate(goal, actions, trace, coast)
    if len(actions) != man["num_steps"] or not score["success"] or not (score.items() <= row.items()):
        raise ValueError(f"示范未通过门洞验收 {folder}")
    images = tuple(check_frame(i, a, source, goal, trace, door) for i, a in enumerate(actions))
    return Flight(folder, source, list(door.INSTRUCTIONS).index(goal), pair, images,
                  tuple(a["action_executed"] for a in actions))


def read_fit(path):
    door = import_module("sim.3dgs.doorway")
    doc = json.loads(path.read_bytes())
    if doc.get("schema") != "uavrgb.doorway-fit.v1" or not doc.get("episodes"):
        raise ValueError("需要非空的门洞拟合清单")
    phrases = doc["phrases"]
    if (not phrases or phrases[0] != list(door.INSTRUCTIONS.values())
            or any(not isinstance(p, list) or len(p) != 2 for p in phrases)):
        raise ValueError("首对文本须为示范原句，每对文本都须指定两侧")
    words = [text for pair in phrases for text in pair]
    if any(not isinstance(t, str) or not t.strip() or len(t.encode()) > 128 for t in words):
        raise ValueError("拟合文本为空或过长")
    if len({unicodedata.normalize("NFKC", t).strip() for t in words}) != len(words):
        raise ValueError("拟合文本重复")
    if any(type(slot) is not int for row in doc["order"] for slot in row):
        raise ValueError("拟合句序须为整数")
    slots = torch.tensor(doc["order"])
    if (slots.dtype != torch.long or slots.ndim != 2 or not len(slots)
            or slots.size(1) != len(doc["episodes"]) or set(slots.flatten().tolist()) != set(range(len(phrases)))):
        raise ValueError("拟合句序与示范不符")
    results = {}
    # 已登记的示范来自 lib31。离线核查不能依赖本机正在使用的飞控进程。
    params = import_module("sim.3dgs.dynamics").CfSitlParams.from_json(lib_version=31)
    flights = [read_flight(path.parent, entry, results, door, params) for entry in doc["episodes"]]
    return flights, phrases, slots


def read_rgb(folder, i, checksum):
    path = folder / f"rgb_{i:05d}.png"
    with Image.open(path) as image:
        if path.is_symlink() or image.mode != "RGB" or image.size != (640, 640):
            raise ValueError(f"示范 RGB 规格不符 {path}")
        rgb = np.array(image)
    if sha256(rgb.tobytes()).hexdigest() != checksum:
        raise ValueError(f"示范 RGB 摘要不符 {path}")
    return rgb


def pair_indices(flights, slots):
    groups = {}
    for i, flight in enumerate(flights):
        groups.setdefault(flight.pair, []).append(i)
    mate = torch.full((len(flights),), -1, dtype=torch.long)
    fork = torch.full_like(mate, -1)
    # 对照实验会重复旧轨迹。按登记的示范对分组，避免同一画面的副本跨组串配。
    for rows in groups.values():
        if len(rows) == 1:
            continue
        i, j = rows
        a, b = flights[i], flights[j]
        if a.column == b.column or not torch.equal(slots[:, i], slots[:, j]):
            raise ValueError("同一示范对须使用同一组相反指令")
        first = next((t for t, (x, y) in enumerate(zip(a.actions, b.actions)) if x != y), None)
        if (first is None or first >= min(len(a.actions), len(b.actions)) - 1
                or a.images[:first+1] != b.images[:first+1]):
            raise ValueError("示范没有共享画面和执行历史的有效分歧窗")
        mate[i], mate[j] = j, i
        fork[i] = fork[j] = first
    return mate, fork


def encode_flights(flights, encoder):
    bank = {}
    indices = []
    for flight in flights:
        indices.append(frame_indices(flight, encoder, bank))
    actions = [torch.tensor(f.actions) for f in flights]
    previous = [torch.cat((torch.tensor([PREV_ACTION_NONE]), a[:-1])) for a in actions]
    # 只接收主动 STOP 且通过验收的轨迹。途中执行中立不等于 STOP。
    stops = [torch.arange(len(a)).eq(len(a) - 1).float() for a in actions]
    return dict(features=torch.cat([value for _, value in bank.values()]),
                index=pad_sequence(indices, batch_first=True), actions=pad_sequence(actions, batch_first=True),
                valid=pad_sequence([a >= 0 for a in actions], batch_first=True),
                stops=pad_sequence(stops, batch_first=True),
                previous=pad_sequence(previous, batch_first=True, padding_value=PREV_ACTION_NONE))


def frame_indices(flight, encoder, bank):
    indices = []
    for i, key in enumerate(flight.images):
        rgb = read_rgb(flight.folder, i, key)
        if key not in bank:
            bank[key] = len(bank), pool_rgb(encoder, rgb).cpu()
        indices.append(bank[key][0])
    return torch.tensor(indices)
