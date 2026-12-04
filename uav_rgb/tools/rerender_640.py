#!/usr/bin/env python3
"""T05 数据准备原型：把已有 320x240 的 3DGS 采集轨迹重渲染为原生 640x640。

不重跑策略、不训练：读 episode 目录里的 episode_manifest.json / actions.jsonl / scene.json，
按 actions.jsonl 的 action_executed 用 cf_sitl 固件逐步重放位姿，每步用 gsplat 以 640x640
重渲染 RGB，并写出这套 640 数据自己的 manifest / actions / oracle / replay_report。

为什么能精确重放：cf_sitl_proc 的噪声种子 = --seed ^ episode，动作窗口是固定 1 ms 锁步；
同一 seed + 同一参数文件 + 同一动作序列得到的位姿逐位相同（m3-retrain tr_10_13 实测 17/17 步
dxy = dz = dyaw = 0）。所以重放不需要策略，也不需要在线决策，只要动作序列与起点。

用法（仓库根，必须用 3dgs-venv，不能用 .venv-tools；3dgs-venv 有 torch/gsplat）：
  D=/root/rivermind-data/uav_rgb
  $D/3dgs-venv/bin/python tools/rerender_640.py \
      --input $D/exp-m3-retrain-20261202/s1_subgoal/collect_train/sage3d_840139/tr_10_13 \
      --out-root $D/tmp/t05-rerender640-20261204-0200
  # 批量（父目录下递归找 episode_manifest.json）：
  $D/3dgs-venv/bin/python tools/rerender_640.py --input <父目录> --out-root <新目录> --limit 2
纯 CPU 单测（不渲染、不需要 GPU）：
  .venv-tools/bin/python tools/test_rerender_640.py

产物：<out-root>/<相对输入路径>/{episode_manifest.json, actions.jsonl, oracle.jsonl,
rgb_%05d.png, replay_report.json, scene.json}。绝不写回输入目录；输出目录已存在且非空时直接拒绝。
replay_report.json 里有每步位姿、与原始 oracle.jsonl / trace.jsonl 的偏差、耗时与显存。
"""
import argparse
import copy
import datetime
import hashlib
import importlib
import json
import math
import os
import struct
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# ---- 配置区（改这几个数就够；都可用环境变量覆盖） ----
DATA_ROOT = os.environ.get("DATA_ROOT", "/root/rivermind-data")
WIDTH = int(os.environ.get("UAVRGB_RERENDER_W", "640"))      # 目标宽度；T01 口径：原生正方形 640
HEIGHT = int(os.environ.get("UAVRGB_RERENDER_H", "640"))     # 目标高度；非正方形时 cy != cx，语义仍按水平 FOV
FOV_DEG = None            # None = 沿用 manifest/scene 的水平 FOV（本批集是 60°，与 320x240 同视角）
SUPERSAMPLE = None        # None = 沿用 scene.render.supersample（SAGE 场景是 2，原生 640 也保持 2）
SAVE_DEPTH = os.environ.get("UAVRGB_RERENDER_DEPTH", "0") == "1"   # 是否同时落 640 深度 npy（默认不落）
MAX_START_MISMATCH_M = 1e-6    # 重放起点与 actions[0].pose_before 的容差；超过说明原始集带 spawn 抖动
MAX_REPLAY_POS_TOL_M = 1e-4    # 重放位姿与原始 oracle 的容差，超过就标 unfaithful（不静默通过）
MAX_REPLAY_YAW_TOL_DEG = 1e-3

SCHEMA_EPISODE = "navlab.episode.v1"
SCHEMA_REPORT = "navlab.rerender640.v1"
SCHEMA_INDEX = "navlab.rerender640.index.v1"
VALID_ACTIONS = (0, 1, 2, 3)
ACTION_NAMES = {0: "SAFE", 1: "FORWARD", 2: "YAW_LEFT", 3: "YAW_RIGHT"}
_STACK = {}


class EpisodeError(ValueError):
    """输入 episode 不满足重渲染前提；消息要能直接告诉人缺什么。"""


def _log(msg):
    print(msg, file=sys.stderr, flush=True)


def _now_iso():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def default_out_root():
    return os.path.join(DATA_ROOT, "uav_rgb", "tmp",
                        "t05-rerender640-" + time.strftime("%Y%m%d-%H%M%S"))


# ---- 读写小工具（与 collect_3dgs 的落盘格式一致） ----

def _read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise EpisodeError(f"{path} 第 {lineno} 行: JSON 解析失败（{e}）") from e
    return rows


def _write_json_atomic(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def _write_jsonl(path, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def png_size(path):
    """只读 PNG 头拿 (w, h)，不解码像素；不是 PNG 就报错（拒绝把别的东西当帧）。"""
    with open(path, "rb") as f:
        head = f.read(24)
    if len(head) < 24 or head[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{path}: 不是 PNG（头 8 字节不对）")
    if head[12:16] != b"IHDR":
        raise ValueError(f"{path}: PNG 第一个块不是 IHDR")
    w, h = struct.unpack(">II", head[16:24])
    if w <= 0 or h <= 0:
        raise ValueError(f"{path}: PNG 尺寸非法 {w}x{h}")
    return int(w), int(h)


def _write_png(path, rgb):
    """rgb: numpy uint8 (H, W, 3) -> PNG。复用 sim/tools/save_frame._png（纯 stdlib）。"""
    if "save_frame" not in _STACK:
        tools_dir = os.path.join(REPO_ROOT, "sim", "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        _STACK["save_frame"] = importlib.import_module("save_frame")
    save_frame = _STACK["save_frame"]
    h, w, nch = rgb.shape
    if nch != 3:
        raise ValueError(f"RGB 必须是 3 通道，实际 {nch}")
    with open(path, "wb") as f:
        f.write(save_frame._png(w, h, nch, rgb.tobytes()))


def _import_stack():
    """延迟导入 3dgs 模块：纯 CPU 单测只 import 本文件，不碰 torch/gsplat。"""
    if not _STACK.get("_ready"):
        _STACK["run_vln"] = importlib.import_module("sim.3dgs.run_vln")
        _STACK["scene"] = importlib.import_module("sim.3dgs.scene")
        _STACK["dynamics"] = importlib.import_module("sim.3dgs.dynamics")
        _STACK["renderer"] = importlib.import_module("sim.3dgs.renderer")
        _STACK["_ready"] = True
    return _STACK


def _percentile(xs, p):
    if not xs:
        return None
    ordered = sorted(xs)
    k = max(0, min(len(ordered) - 1, int(math.ceil(p / 100.0 * len(ordered))) - 1))
    return ordered[k]


# ---- 相机内参：与 run_vln.camera_intrinsics（T01a）同一实现，不另写公式 ----

def camera_block(width, height, fov_deg):
    """水平 FOV -> 像素内参，与 T01a 的 run_vln.camera_intrinsics 完全一致。

    fx = fy = (W/2)/tan(hfov/2)，cx = W/2，cy = H/2；正方形时 cx = cy = W/2。
    """
    runner = _import_stack()["run_vln"]
    return runner.camera_intrinsics(int(width), int(height), float(fov_deg))


# ---- 输入发现与校验（纯 CPU，单测直接打这些函数） ----

def load_episode(ep_dir, width=WIDTH, height=HEIGHT):
    """读并校验一个 episode 目录；返回重放需要的全部输入（不做任何 I/O 写）。

    只接受能被 manifest + scene.json + actions.jsonl 精确重建的集；缺什么报什么，不猜。
    """
    ep_dir = os.path.abspath(ep_dir)
    man_path = os.path.join(ep_dir, "episode_manifest.json")
    if not os.path.isfile(man_path):
        raise EpisodeError(f"缺 manifest：{man_path}（输入必须是 collect_3dgs 的 episode 目录或它的父目录）")
    man = _read_json(man_path)
    if not isinstance(man, dict):
        raise EpisodeError(f"{man_path}: 顶层必须是 JSON 对象")
    if man.get("schema") != SCHEMA_EPISODE:
        raise EpisodeError(f"{man_path}: schema={man.get('schema')!r}，本工具只接受 {SCHEMA_EPISODE}")
    if man.get("dynamics_backend") != "cf_sitl":
        raise EpisodeError(f"{man_path}: dynamics_backend={man.get('dynamics_backend')!r}，"
                           "本工具只支持 cf_sitl 集（cf_blackbox 是一阶黑盒，没有固件在环轨迹）")
    vln = man.get("vln") or {}
    if vln.get("manual_demo"):
        raise EpisodeError(f"{man_path}: manual_demo 集的起点来自 --spawn/--spawn-yaw 覆盖，"
                           "没有写进 scene.json，按 manifest 重建会得到错起点")
    if vln.get("route_contract") == "sage.multi_stage.v2":
        raise EpisodeError(f"{man_path}: 多阶段集（sage.multi_stage.v2）的 spawn 来自 "
                           "scene.multi_stage_routes[...]，manifest 没记 index，起点不可精确重建")
    cam = man.get("camera") or {}
    src_w, src_h = cam.get("width"), cam.get("height")
    for name, value in (("camera.width", src_w), ("camera.height", src_h)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise EpisodeError(f"{man_path}: {name} 必须是正整数，得到 {value!r}")
    if src_w >= int(width) and src_h >= int(height):
        raise EpisodeError(f"{man_path}: 源相机已是 {src_w}x{src_h}，重渲染到 {width}x{height} 没有意义"
                           "（本工具只做原生更高分辨率重渲染，不做插值放大）")
    n_steps = man.get("num_steps")
    if isinstance(n_steps, bool) or not isinstance(n_steps, int) or n_steps <= 0:
        raise EpisodeError(f"{man_path}: num_steps 必须是正整数，得到 {n_steps!r}")
    hold_s = man.get("hold_s")
    if isinstance(hold_s, bool) or not isinstance(hold_s, (int, float)) or not (0.0 < float(hold_s)):
        raise EpisodeError(f"{man_path}: hold_s 必须是正数，得到 {hold_s!r}")
    actions_path = os.path.join(ep_dir, man.get("actions_ref") or "actions.jsonl")
    if not os.path.isfile(actions_path):
        raise EpisodeError(f"缺动作文件：{actions_path}（manifest.actions_ref）")
    actions = _read_jsonl(actions_path)
    if len(actions) != n_steps:
        raise EpisodeError(f"{actions_path}: {len(actions)} 行 != manifest.num_steps {n_steps}（文件被截断？）")
    for i, row in enumerate(actions):
        if not isinstance(row, dict):
            raise EpisodeError(f"{actions_path} 第 {i + 1} 行: 必须是 JSON 对象")
        if row.get("step") != i or isinstance(row.get("step"), bool):
            raise EpisodeError(f"{actions_path} 第 {i + 1} 行: step={row.get('step')!r}，要求连续 0..{n_steps - 1}")
        a = row.get("action_executed")
        if isinstance(a, bool) or not isinstance(a, int) or a not in VALID_ACTIONS:
            raise EpisodeError(f"{actions_path} 第 {i + 1} 行: action_executed={a!r} 不是 {VALID_ACTIONS} 之一")
        pb = row.get("pose_before")
        if not isinstance(pb, dict) or any(k not in pb for k in ("x", "y", "z")):
            raise EpisodeError(f"{actions_path} 第 {i + 1} 行: pose_before 缺 x/y/z（重放起点核对需要）")
    scene_json = os.path.join(ep_dir, "scene.json")
    if not os.path.isfile(scene_json):
        raise EpisodeError(f"缺 scene.json：{scene_json}（重建场景几何与起点必需）")
    scene_block = man.get("scene") or {}
    if not isinstance(scene_block.get("spawn"), dict):
        raise EpisodeError(f"{man_path}: 缺 scene.spawn")
    missing, bad = [], []
    for i in range(n_steps):
        path = os.path.join(ep_dir, "rgb_%05d.png" % i)
        if not os.path.isfile(path):
            missing.append(path)
            continue
        try:
            size = png_size(path)
        except ValueError as e:
            bad.append(str(e))
            continue
        if size != (src_w, src_h):
            bad.append(f"{path}: {size[0]}x{size[1]} != manifest camera {src_w}x{src_h}")
    if missing:
        raise EpisodeError(f"缺 RGB 帧 {len(missing)}/{n_steps}：{missing[0]}"
                           "（源帧是重渲染前的原始采集，缺了就没法核对同视角）")
    if bad:
        raise EpisodeError("源 RGB 与 manifest camera 不一致：" + bad[0])
    oracle_path = os.path.join(ep_dir, man.get("oracle_ref") or "oracle.jsonl")
    oracle = _read_jsonl(oracle_path) if os.path.isfile(oracle_path) else []
    if oracle and len(oracle) != n_steps:
        raise EpisodeError(f"{oracle_path}: {len(oracle)} 行 != num_steps {n_steps}（文件被截断？）")
    trace = []
    if man.get("trace_ref"):
        trace_path = os.path.join(ep_dir, man["trace_ref"])
        if os.path.isfile(trace_path):
            trace = _read_jsonl(trace_path)
    return {
        "dir": ep_dir,
        "manifest": man,
        "manifest_path": man_path,
        "actions": actions,
        "actions_path": actions_path,
        "oracle": oracle,
        "trace": trace,
        "scene_json": scene_json,
        "n_steps": n_steps,
        "hold_s": float(hold_s),
        "src_camera": {"width": src_w, "height": src_h,
                       "fx": cam.get("fx"), "fy": cam.get("fy"),
                       "cx": cam.get("cx"), "cy": cam.get("cy"),
                       "fov_deg": cam.get("fov_deg"), "mount": cam.get("mount")},
    }


def discover_episodes(root):
    """单个 episode 目录返回它自己；父目录递归找 episode_manifest.json（找到就不再往下钻）。"""
    root = os.path.abspath(root)
    if not os.path.isdir(root):
        raise EpisodeError(f"输入不是目录：{root}")
    if os.path.isfile(os.path.join(root, "episode_manifest.json")):
        return [root]
    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        if "episode_manifest.json" in filenames:
            found.append(os.path.abspath(dirpath))
            dirnames[:] = []
    if not found:
        raise EpisodeError(f"{root} 下没有 episode_manifest.json（需要 episode 目录或它的父目录）")
    return sorted(found)


def plan_out_dir(ep_dir, input_root, out_root):
    """算输出目录并做防覆盖校验；返回 (out_dir, rel)。"""
    ep_dir = os.path.abspath(ep_dir)
    input_root = os.path.abspath(input_root)
    out_root = os.path.abspath(out_root)
    if os.path.realpath(ep_dir) == os.path.realpath(input_root):
        rel = os.path.basename(os.path.normpath(ep_dir))
    else:
        rel = os.path.relpath(ep_dir, input_root)
        if rel.startswith(".." + os.sep) or rel == "..":
            raise EpisodeError(f"{ep_dir} 不在输入根 {input_root} 下，无法算相对输出路径")
    out_dir = os.path.abspath(os.path.join(out_root, rel))
    src, dst = os.path.realpath(ep_dir), os.path.realpath(out_dir)
    if dst == src:
        raise EpisodeError(f"输出目录与输入同一路径：{dst}（本工具不覆盖原始采集）")
    if dst.startswith(src + os.sep):
        raise EpisodeError(f"输出目录在输入 episode 内：{dst}（本工具不覆盖原始采集）")
    if src.startswith(dst + os.sep):
        raise EpisodeError(f"输入 episode 在输出目录内：{dst}（会与输出混在一起）")
    if os.path.isdir(out_dir) and os.listdir(out_dir):
        raise EpisodeError(f"输出目录已存在且非空：{out_dir}（本工具不覆盖已有产物，换 --out-root 或先清空）")
    return out_dir, rel


# ---- 产物构造（纯函数，单测直接打） ----

def build_actions(actions, replay_steps, save_depth=False):
    """新 actions.jsonl：标签/stop 原样保留，位姿与帧/渲染耗时换成重放结果。"""
    if len(actions) != len(replay_steps):
        raise ValueError(f"动作行 {len(actions)} != 重放步 {len(replay_steps)}")
    rows = []
    for row, st in zip(actions, replay_steps):
        out = dict(row)
        out["frame"] = "rgb_%05d.png" % int(row["step"])
        out["rgb_ok"] = True
        out["render_ms"] = st["render_ms"]
        out["pose_before"] = dict(st["render_pose"])
        out["yaw_before"] = st["render_yaw_deg"]
        out["pose_gt"] = dict(st["pose_after"])
        out["depth_file"] = st.get("depth_file") if save_depth else None
        rows.append(out)
    return rows


def build_oracle(oracle, replay_steps):
    """新 oracle.jsonl：时间戳沿原始记录，pose_gt 换成重放结果。"""
    rows = []
    for i, st in enumerate(replay_steps):
        row = dict(oracle[i]) if oracle and i < len(oracle) else {"step": i}
        row["step"] = i
        row["pose_gt"] = dict(st["pose_after"])
        rows.append(row)
    return rows


def build_manifest(man, camera, renderer_stats, rerender_block, performance, save_depth=False):
    """新 manifest：camera 换 640 内参，其余（vln.text/split/动作/stop 标签）原样保留。"""
    out = copy.deepcopy(man)
    out["camera"] = {**camera, "mount": (man.get("camera") or {}).get("mount")}
    out["renderer"] = copy.deepcopy(renderer_stats)
    out["performance"] = dict(performance)
    out["rerender"] = copy.deepcopy(rerender_block)
    if not save_depth:
        out["depth_ref"] = None
        out["depth_format"] = None
    return out


def build_report(ep, camera, replay, timing, gpu, content=None):
    man = ep["manifest"]
    return {
        "schema": SCHEMA_REPORT,
        "created_at": _now_iso(),
        "tool": "tools/rerender_640.py",
        "source_episode": ep["dir"],
        "source_camera": ep["src_camera"],
        "output_camera": camera,
        "n_steps": ep["n_steps"],
        "hold_s": ep["hold_s"],
        "episode": {
            "scene": (man.get("scene") or {}).get("name"),
            "scene_id": man.get("scene_id"),
            "episode_id": man.get("episode_id"),
            "seed": man.get("seed"),
            "split": man.get("split"),
            "route": man.get("route"),
            "vln_text": (man.get("vln") or {}).get("text"),
            "terminal_reason": man.get("terminal_reason"),
            "stop_on_request": man.get("stop_on_request"),
            "requested_steps": man.get("requested_steps"),
        },
        "replay": replay,
        "timing": timing,
        "gpu": gpu,
        "content": content,
    }


# ---- 重放与渲染（GPU，只有这一段需要 3dgs-venv） ----

def _check_spawn(scene, man, ep):
    """按 manifest.route 还原的起点必须与 manifest.scene.spawn 一致。"""
    ms, ss = man["scene"]["spawn"], scene["spawn"]
    for key in ("x", "y", "z"):
        if abs(float(ss[key]) - float(ms[key])) > 1e-6:
            raise EpisodeError(
                f"按 manifest.route={man.get('route')!r} 还原的 spawn[{key}]={ss[key]!r} 与 "
                f"manifest.scene.spawn[{key}]={ms[key]!r} 不一致：原始集起点不是这条 route，重放会飞错")
    yaw_s = float(ss.get("yaw_deg", 0.0))
    yaw_m = float(ms.get("yaw_deg", 0.0))
    if abs((yaw_s - yaw_m + 180.0) % 360.0 - 180.0) > 1e-6:
        raise EpisodeError(f"还原的 spawn yaw={yaw_s} 与 manifest.scene.spawn yaw={yaw_m} 不一致")


def _resolve_params(ep, dyn_mod):
    """manifest 记的动力学参数文件；路径不存在时回退仓库单源，但必须按 sha256 校验一致。"""
    man = ep["manifest"]
    dynp = man.get("dynamics_params") or {}
    path = dynp.get("params_file")
    if not (isinstance(path, str) and os.path.isfile(path)):
        fallback = os.path.join(REPO_ROOT, "sim", "dynamics", "e1_mini.json")
        if not os.path.isfile(fallback):
            raise EpisodeError(f"manifest.dynamics_params.params_file 不存在（{path!r}），"
                               f"仓库内也找不到 {fallback}")
        _log(f"注意：manifest 记的参数路径不存在，改用仓库单源 {fallback}（下面按 sha256 校验）")
        path = fallback
    sha = _sha256_file(path)
    if dynp.get("params_sha256") and sha != dynp["params_sha256"]:
        raise EpisodeError(f"动力学参数 sha256={sha} 与 manifest 记的 {dynp['params_sha256']} 不一致："
                           "参数已改，重放位姿不再忠实")
    try:
        params = dyn_mod.CfSitlParams.from_json(path)
    except (FileNotFoundError, RuntimeError) as e:
        raise EpisodeError(f"初始化 cf_sitl 失败（cf_sitl_proc / 参数文件）：{e}") from e
    want_lib = dynp.get("lib_version")
    if want_lib is not None and params.lib_version != int(want_lib):
        raise EpisodeError(f"cf_sitl_proc lib_version={params.lib_version} 与 manifest 记的 {want_lib} 不一致："
                           "固件库已换，重放位姿不再忠实")
    if dynp.get("params_values_sha256") and params.values_sha256 != dynp["params_values_sha256"]:
        raise EpisodeError("动力学参数 values_sha256 与 manifest 不一致：参数已改，重放位姿不再忠实")
    profile = params.profile()
    if man.get("dynamics_profile") and profile != man["dynamics_profile"]:
        raise EpisodeError(f"dynamics_profile={profile} 与 manifest 记的 {man['dynamics_profile']} 不一致")
    return params, profile, sha


def _trace_dev(replay, n0, recorded, i, per_step):
    """本步新增 trace 与原始 trace 同段对比；对不上返回 None + 计数。"""
    if per_step <= 0:
        return None
    got = replay[n0:]
    want = recorded[i * per_step:(i + 1) * per_step]
    if len(got) != len(want) or not got:
        return {"n": len(got), "expected": len(want), "matched": False}
    pos = max(math.hypot(float(g["pos"][0]) - float(w["pos"][0]),
                         float(g["pos"][1]) - float(w["pos"][1]))
              for g, w in zip(got, want))
    z = max(abs(float(g["pos"][2]) - float(w["pos"][2])) for g, w in zip(got, want))
    quat = max(abs(float(a) - float(b)) for g, w in zip(got, want)
               for a, b in zip(g["quat"], w["quat"]))
    t_s = max(abs(float(g["t"]) - float(w["t"])) for g, w in zip(got, want))
    return {"n": len(got), "expected": len(want), "matched": True,
            "max_pos_xy_m": pos, "max_z_m": z, "max_quat_abs": quat, "max_t_s": t_s}


def rerender_episode(ep, out_dir, width=WIDTH, height=HEIGHT, fov_deg=FOV_DEG,
                     save_depth=SAVE_DEPTH, compare_source=False, supersample=SUPERSAMPLE):
    """重放一集并写 640 产物；返回 (manifest, report, summary)。"""
    stack = _import_stack()
    scene_mod, dyn_mod, renderer_mod = stack["scene"], stack["dynamics"], stack["renderer"]
    man, actions = ep["manifest"], ep["actions"]
    os.makedirs(out_dir, exist_ok=True)

    t_load0 = time.perf_counter()
    scene = scene_mod.load_scene(ep["scene_json"])
    route = man.get("route")
    if scene.get("routes"):
        if not isinstance(route, dict) or route.get("index") is None:
            raise EpisodeError("scene.json 有 routes 列表但 manifest 缺 route.index，无法确定原始航线起点")
        scene_mod.apply_route(scene, route["index"])
    else:
        if isinstance(route, dict) and route.get("index") not in (None, 0):
            raise EpisodeError(f"scene.json 没有 routes，manifest 却记 route.index={route.get('index')}，起点不可信")
        scene_mod.apply_route(scene, None)
    _check_spawn(scene, man, ep)
    scene_cam = scene.get("camera") or {}
    src_fov = ep["src_camera"].get("fov_deg")
    if fov_deg is None:
        fov = float(src_fov if src_fov else (scene_cam.get("fov_deg") or 60.0))
    else:
        fov = float(fov_deg)
    if src_fov and scene_cam.get("fov_deg") and abs(float(src_fov) - float(scene_cam["fov_deg"])) > 1e-6:
        raise EpisodeError(f"源 manifest camera.fov_deg={src_fov} 与 scene.camera.fov_deg={scene_cam['fov_deg']} 不一致，"
                           "同视角前提不成立")
    camera = camera_block(width, height, fov)

    params, profile, params_sha = _resolve_params(ep, dyn_mod)
    opts = {"width": int(width), "height": int(height)}
    if fov_deg is not None:
        opts["fov_deg"] = float(fov_deg)
    if supersample is not None:
        opts["supersample"] = int(supersample)
    renderer = renderer_mod.make_renderer(scene, **opts)
    if (renderer.width, renderer.height) != (int(width), int(height)):
        raise RuntimeError(f"renderer 分辨率未按请求生效：{renderer.width}x{renderer.height} != {width}x{height}")

    spawn = scene["spawn"]
    dyn = dyn_mod.CfSitlDynamics(scene, params, seed=int(man["seed"]))
    try:
        state = dyn.reset(float(spawn["x"]), float(spawn["y"]), float(spawn.get("yaw_deg", 0.0)), episode=0)
        ready = dict(state)               # READY 位姿单独留一份：循环里 state 会被每步覆盖
        pb = actions[0]["pose_before"]
        start_dev = {
            "pos_m": math.hypot(state["x"] - float(pb["x"]), state["y"] - float(pb["y"])),
            "z_m": abs(state["z"] - float(pb["z"])),
            "yaw_deg": abs((state["yaw_deg"] - float(actions[0].get("yaw_before") or 0.0) + 180.0) % 360.0 - 180.0),
        }
        worst_start = max(start_dev.values())
        if worst_start > MAX_START_MISMATCH_M:
            raise EpisodeError(
                f"重放起点与 actions[0].pose_before 差 {worst_start:.6f}（{start_dev}）："
                "原始集可能带 spawn 抖动或换过起点，按 manifest 重放会飞错")
        init_quat = man.get("initial_body_quat_wxyz")
        init_quat_dev = (max(abs(float(a) - float(b)) for a, b in zip(state["quat"], init_quat))
                         if init_quat else None)

        recorded_trace = ep["trace"]
        per_trace = (len(recorded_trace) // ep["n_steps"]
                     if recorded_trace and len(recorded_trace) % ep["n_steps"] == 0 else 0)
        replay_steps, render_ms = [], []
        t_render0 = time.perf_counter()
        for i, row in enumerate(actions):
            view = dyn.camera_viewmat(scene["_nav_to_world"])
            rgb, depth, ms = renderer.render_view(view, int(width), int(height))
            frame = "rgb_%05d.png" % i
            _write_png(os.path.join(out_dir, frame), rgb)
            depth_file = None
            if save_depth:
                import numpy as np
                os.makedirs(os.path.join(out_dir, "depth"), exist_ok=True)
                depth_file = "depth/depth_%05d.npy" % i
                np.save(os.path.join(out_dir, depth_file), depth)
            render_pose = {"x": dyn.x, "y": dyn.y, "z": dyn.z}
            render_yaw = math.degrees(dyn.yaw)
            render_quat = list(dyn.quat)
            n_tr0 = len(dyn.trace)
            t_step0 = time.perf_counter()
            state = dyn.step(int(row["action_executed"]), ep["hold_s"])
            step_ms = (time.perf_counter() - t_step0) * 1e3
            dev = {"pos_m": None, "z_m": None, "yaw_deg": None}
            if i < len(ep["oracle"]):
                o = ep["oracle"][i].get("pose_gt")
                if isinstance(o, dict):
                    dev = {"pos_m": math.hypot(state["x"] - float(o["x"]), state["y"] - float(o["y"])),
                           "z_m": abs(state["z"] - float(o["z"])),
                           "yaw_deg": abs((state["yaw_deg"] - float(o["yaw_deg"]) + 180.0) % 360.0 - 180.0)}
            replay_steps.append({
                "step": i,
                "action_executed": int(row["action_executed"]),
                "action_name": ACTION_NAMES.get(int(row["action_executed"])),
                "render_pose": render_pose,
                "render_yaw_deg": render_yaw,
                "render_quat_wxyz": render_quat,
                "pose_after": {"x": state["x"], "y": state["y"], "z": state["z"], "yaw_deg": state["yaw_deg"]},
                "oracle_dev": dev,
                "trace_dev": _trace_dev(dyn.trace, n_tr0, recorded_trace, i, per_trace),
                "render_ms": ms,
                "step_ms": step_ms,
                "depth_file": depth_file,
            })
            render_ms.append(ms)
        wall = time.perf_counter() - t_render0
    finally:
        dyn.close()

    wp = man.get("waypoint") or {}
    final = replay_steps[-1]["pose_after"]
    reach_r = float(scene.get("reach_radius_m") or man.get("stop_radius") or 1.0)
    final_dist = math.hypot(final["x"] - float(wp["x"]), final["y"] - float(wp["y"])) if wp else None
    orig_final = (ep["oracle"][-1].get("pose_gt") if ep["oracle"] else None)
    orig_dist = (math.hypot(float(orig_final["x"]) - float(wp["x"]), float(orig_final["y"]) - float(wp["y"]))
                 if orig_final and wp else None)
    devs = [s["oracle_dev"] for s in replay_steps]
    pos_devs = [d["pos_m"] for d in devs if d["pos_m"] is not None]
    z_devs = [d["z_m"] for d in devs if d["z_m"] is not None]
    yaw_devs = [d["yaw_deg"] for d in devs if d["yaw_deg"] is not None]
    trace_devs = [s["trace_dev"] for s in replay_steps if s["trace_dev"] and s["trace_dev"].get("matched")]
    replay = {
        "dynamics": {"profile": profile, "params_path": params.path, "params_sha256": params_sha,
                     "lib_version": params.lib_version, "seed": man.get("seed"), "hold_s": ep["hold_s"],
                     "sitl_proc": (man.get("dynamics_params") or {}).get("sitl_proc")},
        "ready_pose": {"x": ready["x"], "y": ready["y"], "z": ready["z"],
                       "yaw_deg": ready["yaw_deg"], "quat_wxyz": list(ready["quat"])},
        "start_check": {"start_dev": start_dev, "initial_quat_abs_dev": init_quat_dev},
        "oracle_dev": {
            "n_compared": len(pos_devs),
            "max_pos_m": max(pos_devs) if pos_devs else None,
            "mean_pos_m": (sum(pos_devs) / len(pos_devs)) if pos_devs else None,
            "max_z_m": max(z_devs) if z_devs else None,
            "max_yaw_deg": max(yaw_devs) if yaw_devs else None,
            "faithful": (max(pos_devs) <= MAX_REPLAY_POS_TOL_M and max(z_devs) <= MAX_REPLAY_POS_TOL_M
                         and max(yaw_devs) <= MAX_REPLAY_YAW_TOL_DEG) if pos_devs else None,
        },
        "trace_dev": {
            "matched_steps": len(trace_devs), "n_steps": ep["n_steps"],
            "max_pos_xy_m": max((d["max_pos_xy_m"] for d in trace_devs), default=None),
            "max_z_m": max((d["max_z_m"] for d in trace_devs), default=None),
            "max_quat_abs": max((d["max_quat_abs"] for d in trace_devs), default=None),
            "max_t_s": max((d["max_t_s"] for d in trace_devs), default=None),
        },
        "final_vs_waypoint_m": final_dist,
        "replay_reached_radius": (final_dist is not None and final_dist <= reach_r),
        "original_final_vs_waypoint_m": orig_dist,
        "original_reached_radius": (orig_dist is not None and orig_dist <= reach_r),
        "reach_radius_m": reach_r,
        "arrival_matches_original": ((final_dist is not None and orig_dist is not None
                                      and (final_dist <= reach_r) == (orig_dist <= reach_r)) or None),
        "per_step": replay_steps,
    }
    renderer_stats = renderer.stats()
    torch = renderer.torch
    gpu = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1),
        "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 2 ** 20, 1),
        "total_mb": round(torch.cuda.get_device_properties(0).total_memory / 2 ** 20, 1)
        if torch.cuda.is_available() else None,
    }
    timing = {
        "load_s": round(t_render0 - t_load0, 3),      # 场景加载 + 参数探测 + renderer/动力学初始化 + reset
        "render_s": round(wall, 3),                    # 全部帧渲染 + 动力学步进
        "wall_s": round(time.perf_counter() - t_load0, 3),
        "render_ms": {"mean": sum(render_ms) / len(render_ms),
                      "p50": _percentile(render_ms, 50), "p95": _percentile(render_ms, 95),
                      # 第 1 帧含 gsplat 核首次加载（约 1 s）；稳态看 mean_after_first / p50
                      "mean_after_first": (sum(render_ms[1:]) / len(render_ms[1:])
                                           if len(render_ms) > 1 else None),
                      "n": len(render_ms)},
        "n_frames": len(render_ms),
    }

    content = None
    if compare_source:
        content = compare_with_source(ep, out_dir, camera)
    report = build_report(ep, camera, replay, timing, gpu, content)
    rerender_block = {
        "tool": "tools/rerender_640.py",
        "created_at": _now_iso(),
        "source_episode": ep["dir"],
        "source_camera": ep["src_camera"],
        "source_scene_json_sha256": _sha256_file(ep["scene_json"]),
        "width": int(width), "height": int(height), "fov_deg": float(fov),
        "supersample": renderer.supersample,
        "replay_faithful": replay["oracle_dev"]["faithful"],
        "max_oracle_pos_dev_m": replay["oracle_dev"]["max_pos_m"],
        "render_ms_p50": timing["render_ms"]["p50"],
        "n_frames": len(render_ms),
    }
    performance = {"steps": len(render_ms),
                   "render_ms": timing["render_ms"],
                   "wall_s": timing["render_s"]}
    new_manifest = build_manifest(man, camera, renderer_stats, rerender_block, performance, save_depth)
    _write_jsonl(os.path.join(out_dir, "actions.jsonl"), build_actions(actions, replay_steps, save_depth))
    _write_jsonl(os.path.join(out_dir, "oracle.jsonl"), build_oracle(ep["oracle"], replay_steps))
    _write_json_atomic(os.path.join(out_dir, "episode_manifest.json"), new_manifest)
    _write_json_atomic(os.path.join(out_dir, "replay_report.json"), report)
    _write_scene_copy(ep["scene_json"], out_dir, camera)
    summary = {
        "source": ep["dir"], "out": out_dir,
        "n_steps": len(render_ms),
        "camera": {"width": camera["width"], "height": camera["height"],
                   "fx": camera["fx"], "cx": camera["cx"], "cy": camera["cy"], "fov_deg": camera["fov_deg"]},
        "max_oracle_pos_dev_m": replay["oracle_dev"]["max_pos_m"],
        "max_oracle_yaw_dev_deg": replay["oracle_dev"]["max_yaw_deg"],
        "max_trace_pos_dev_m": replay["trace_dev"]["max_pos_xy_m"],
        "render_ms_mean": timing["render_ms"]["mean"],
        "render_s": timing["render_s"],
        "peak_allocated_mb": gpu["peak_allocated_mb"],
        "content_pearson_mean": (content or {}).get("pearson_mean"),
        "sharpness_ratio_mean": (content or {}).get("sharpness_ratio_mean"),
    }
    return new_manifest, report, summary


def _write_scene_copy(src, out_dir, camera):
    """把源 scene.json 复制到输出目录，只把 camera 换成这套帧的实际内参。"""
    scene = _read_json(src)
    cam = dict(scene.get("camera") or {})
    cam.update({"width": int(camera["width"]), "height": int(camera["height"]),
                "fov_deg": float(camera["fov_deg"]),
                "fov_source": "rerender640：水平 FOV 与原场景一致；本目录帧按此内参渲染"})
    scene["camera"] = cam
    _write_json_atomic(os.path.join(out_dir, "scene.json"), scene)


# ---- 与原始 320 帧的同视角相关性（证明是原生重渲染，不是放大） ----

def _lapvar(gray):
    """四邻域拉普拉斯方差（清晰度指标）。"""
    import numpy as np
    g = np.asarray(gray, dtype=np.float64)
    lap = -4.0 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(lap.var())


def compare_with_source(ep, out_dir, camera):
    """把 640 帧按同一水平 FOV 裁中心 4:3 区再缩到 320x240，与原帧比相关性。

    同视角（水平 FOV 相同）下原 320x240 对应 640x640 的中心 640x480 行：
    crop_h = width * src_h / src_w。裁剪 + BOX 缩小后与原帧做 Pearson / MAE。
    另外给 sharpness_ratio = 原生 640 拉普拉斯方差 / bicubic 放大 的拉普拉斯方差：
    插值放大没有新高频信息，比值应明显大于 1；接近 1 就说明可能是放大冒充。
    """
    try:
        import numpy as np
        from PIL import Image
    except ImportError as e:
        raise RuntimeError(f"--compare-source 需要 numpy 与 PIL（3dgs-venv 自带）：{e}") from e
    src_w, src_h = ep["src_camera"]["width"], ep["src_camera"]["height"]
    w, h = int(camera["width"]), int(camera["height"])
    crop_h = int(round(w * src_h / float(src_w)))
    if crop_h > h:
        raise RuntimeError(f"源 {src_w}x{src_h} 的纵向视场超出目标 {w}x{h}，无法做同视角比较")
    top = (h - crop_h) // 2
    rows = []
    for i in range(ep["n_steps"]):
        src = np.asarray(Image.open(os.path.join(ep["dir"], "rgb_%05d.png" % i)).convert("RGB"), dtype=np.float32)
        out = np.asarray(Image.open(os.path.join(out_dir, "rgb_%05d.png" % i)).convert("RGB"), dtype=np.float32)
        if src.shape[:2] != (src_h, src_w) or out.shape[:2] != (h, w):
            raise RuntimeError(f"第 {i} 步帧尺寸异常：src {src.shape[:2]} out {out.shape[:2]}")
        crop = out[top:top + crop_h, :, :]
        aligned = np.asarray(
            Image.fromarray(crop.astype(np.uint8)).resize((src_w, src_h), Image.BOX), dtype=np.float32)
        pearson = float(np.corrcoef(aligned.ravel(), src.ravel())[0, 1])
        mae = float(np.abs(aligned - src).mean())
        lv_native = _lapvar(crop.mean(axis=2))
        lv_up = _lapvar(np.asarray(
            Image.fromarray(src.astype(np.uint8)).resize((w, crop_h), Image.BICUBIC),
            dtype=np.float32).mean(axis=2))
        rows.append({"step": i,
                     "pearson": round(pearson, 5), "mae_u8": round(mae, 3),
                     "lapvar_native": round(lv_native, 2), "lapvar_bicubic": round(lv_up, 2),
                     "sharpness_ratio": round(lv_native / lv_up, 3) if lv_up > 0 else None})
    pears = [r["pearson"] for r in rows]
    maes = [r["mae_u8"] for r in rows]
    ratios = [r["sharpness_ratio"] for r in rows if r["sharpness_ratio"] is not None]
    return {
        "method": "640 帧裁中心 crop_h=%d 行（同水平 FOV 的 4:3 视场）再 BOX 缩到 %dx%d，与原帧逐帧比"
                  % (crop_h, src_w, src_h),
        "crop_rows": [top, top + crop_h],
        "pearson_mean": round(sum(pears) / len(pears), 5) if pears else None,
        "pearson_min": round(min(pears), 5) if pears else None,
        "mae_u8_mean": round(sum(maes) / len(maes), 3) if maes else None,
        "sharpness_ratio_mean": round(sum(ratios) / len(ratios), 3) if ratios else None,
        "sharpness_ratio_min": round(min(ratios), 3) if ratios else None,
        "native_detail": (min(ratios) >= 1.3) if ratios else None,
        "per_frame": rows,
    }


# ---- CLI ----

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="episode 目录，或这类目录的父目录（批量）")
    p.add_argument("--out-root", default=None,
                   help="输出根目录；缺省 $D/uav_rgb/tmp/t05-rerender640-<时间戳>")
    p.add_argument("--width", type=int, default=WIDTH)
    p.add_argument("--height", type=int, default=HEIGHT)
    p.add_argument("--fov", type=float, default=FOV_DEG,
                   help="水平 FOV（度）；缺省沿用 manifest camera.fov_deg")
    p.add_argument("--limit", type=int, default=0, help="批量时只跑前 N 集（0 = 全部）")
    p.add_argument("--save-depth", action="store_true", help="同时落 640 深度 npy（默认不落）")
    p.add_argument("--compare-source", action="store_true",
                   help="与原始 320 帧做同视角相关性 + 清晰度对比，写进 replay_report")
    p.add_argument("--dry-run", action="store_true", help="只做输入校验与输出路径规划，不渲染")
    args = p.parse_args(argv)

    out_root = args.out_root or default_out_root()
    try:
        episodes = discover_episodes(args.input)
    except EpisodeError as e:
        _log(f"错误：{e}")
        return 2
    if args.limit and args.limit > 0:
        episodes = episodes[:args.limit]
    _log(f"输入 {args.input}：{len(episodes)} 集；输出根 {out_root}")

    index_rows, failures = [], []
    for n, ep_dir in enumerate(episodes, 1):
        _log(f"[{n}/{len(episodes)}] {ep_dir}")
        out_dir = None
        try:
            ep = load_episode(ep_dir, args.width, args.height)
            out_dir, rel = plan_out_dir(ep_dir, args.input, out_root)
            if args.dry_run:
                index_rows.append({"source": ep_dir, "out": out_dir, "status": "dry_run",
                                   "n_steps": ep["n_steps"]})
                _log(f"  ok: {ep['n_steps']} 步，{ep['src_camera']['width']}x{ep['src_camera']['height']}"
                     f" -> {args.width}x{args.height}，输出 {out_dir}")
                continue
            _man, _report, summary = rerender_episode(
                ep, out_dir, width=args.width, height=args.height, fov_deg=args.fov,
                save_depth=args.save_depth, compare_source=args.compare_source)
            index_rows.append({"source": ep_dir, "out": out_dir, "status": "ok", **summary})
            _log(f"  ok: {summary['n_steps']} 帧，oracle 最大位姿偏差 "
                 f"{summary['max_oracle_pos_dev_m']} m，渲染均值 {summary['render_ms_mean']:.1f} ms/帧，"
                 f"峰值显存 {summary['peak_allocated_mb']} MB")
            if summary["content_pearson_mean"] is not None:
                _log(f"  content: pearson_mean={summary['content_pearson_mean']} "
                     f"sharpness_ratio_mean={summary['sharpness_ratio_mean']}")
        except EpisodeError as e:
            failures.append({"source": ep_dir, "error": str(e)})
            _log(f"  拒绝：{e}")
            if out_dir is not None and os.path.isdir(out_dir):
                try:
                    _write_json_atomic(os.path.join(out_dir, "rerender_error.json"),
                                       {"source": ep_dir, "created_at": _now_iso(), "error": str(e)})
                except OSError:
                    pass
        except Exception as e:  # noqa: BLE001 - 单集异常不影响批量，但要留痕
            failures.append({"source": ep_dir, "error": f"{type(e).__name__}: {e}"})
            _log(f"  失败：{type(e).__name__}: {e}")
            if out_dir is not None and os.path.isdir(out_dir):
                try:
                    _write_json_atomic(os.path.join(out_dir, "rerender_error.json"),
                                       {"source": ep_dir, "created_at": _now_iso(),
                                        "error": f"{type(e).__name__}: {e}"})
                except OSError:
                    pass

    if not args.dry_run and index_rows:
        os.makedirs(out_root, exist_ok=True)
        _write_json_atomic(os.path.join(out_root, "rerender_index.json"),
                           {"schema": SCHEMA_INDEX, "created_at": _now_iso(),
                            "input": os.path.abspath(args.input),
                            "width": args.width, "height": args.height,
                            "episodes": index_rows, "failures": failures})
    _log(f"完成：成功 {len(index_rows)} 集，失败/拒绝 {len(failures)} 集")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
