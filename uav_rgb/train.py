#!/usr/bin/env python3
# uav_rgb 唯一实验入口：数据 → 训练 → 评测 → 录像汇总。
# 参数都在下面的配置区，改字面量，或用同名环境变量临时覆盖：
#   python3 train.py --check                只检查配置、显卡和依赖文件，打印预计耗时，不启动任何阶段
#   UAVRGB_DOOR_ROOT="$J" UAVRGB_SEED=421 python3 train.py doorway_transfer --check
#   UAVRGB_DOORWAY_FIT=<拟合清单.json> UAVRGB_SEED=421 python3 train.py doorway
#   UAVRGB_SEED=421 python3 train.py doorway_offline --check
#   UAVRGB_NAME=<目录名> UAVRGB_OUT_ROOT=/root/rivermind-data/uav_rgb/tmp UAVRGB_SEED=421 python3 train.py doorway_offline
#   UAVRGB_SEED=421 UAVRGB_OFFLINE_VARIANT=contrast UAVRGB_NAME=<目录名> UAVRGB_OUT_ROOT=/root/rivermind-data/uav_rgb/tmp python3 train.py doorway_offline
#   python3 train.py                        locator：场地定位罗盘（图像库定位 + 指令选目标 + 查测地场），建库 → 离线评测 → 闭环对照
#   python3 train.py direct_vln             端到端 DirectVLN（CLIP-448 + 图文联合注意力 + 因果 ALiBi Transformer）同超参消融与闭环评测
#   python3 train.py compass                对照：隐式罗盘（一个网络把 指令 + 图像 -> 方位 背下来），训练 → 离线评测
#   UAVRGB_COMPASS_CKPT=<compass.pt> python3 train.py     闭环对照里加跑隐式罗盘的两条臂
#   UAVRGB_EVAL_GROUPS=pairs UAVRGB_EVAL_ARMS=locator,locator_x3c,locator_x3d python3 train.py locator
#   python3 train.py s1_subgoal             机载学生拿 A* 局部方位训练，再做闭环评测
#   python3 train.py s1_direct              对照：学生只拿到终点的直线方位，没有绕障信息
#   UAVRGB_STUDENT_CKPT=<权重> python3 train.py g3_vlm    零样本 VLM 给方位，正确 / 交换 / 空指令三臂
#   UAVRGB_NAME=<目录名> UAVRGB_GPU=1 python3 train.py     换输出目录、换显卡
# 每次运行要一个新的输出目录。长任务用守护进程起，进程号在 <输出目录>/run.pid，结束时写 <输出目录>/DONE：
#   OUT=/root/rivermind-data/uav_rgb/<目录名>; mkdir -p "$OUT"
#   UAVRGB_NAME=<目录名> setsid nohup .venv-tools/bin/python train.py >> "$OUT/run.log" 2>&1 < /dev/null &
from concurrent.futures import ThreadPoolExecutor
import contextlib
import difflib
from hashlib import sha256
import html
import json
import os
from pathlib import Path
from threading import Lock
import subprocess
import sys
import time

from proto.route_split import DEV_END, FRESH_END, HOLDOUT_END, STUDENT_END
from proto.route_split import TRAIN_SCENES as COMPASS_TRAIN_SCENES, UNSEEN_SCENES as COMPASS_UNSEEN_SCENES

# ======================================================================= 配置区
# 名字 -> 默认值，行尾写取值依据。环境里出现表外的 UAVRGB_* 会拒绝启动，免得拼错的开关悄悄不生效。
ENV_REGISTRY = {
    # ---- 运行 ----
    "UAVRGB_MODE": "locator",                           # 可用模式见 MODES
    "UAVRGB_DOOR_ROOT": "",                            # 含训练起点登记和带门构件的 840865 场景副本
    "UAVRGB_TRANSFER": "probe",                        # 默认只测接口和耗时，pilot 才更新无教师策略
    # ---- 门前措辞三臂离线复测（train.py doorway_offline）----
    "UAVRGB_OFFLINE_DATA": "/root/rivermind-data/uav_rgb/tmp",  # 只读输入目录：0835、1256、0831
    "UAVRGB_OFFLINE_VARIANT": "0851",                      # 0851 为 A/B/C 同义约束；contrast 为 A/B/D/E 同采样动作不同回报辅助项
    "UAVRGB_DOORWAY_FIT": "",                          # 从门洞示范原图、原句和执行记录联合训练
    "UAVRGB_DOORWAY_LOSS": "paired",                   # imitation 对照只去掉分歧窗配对监督
    "UAVRGB_NAME": "",                                  # 输出目录名；空 = exp-<模式>-<月日-时分>
    "UAVRGB_OUT_ROOT": "/root/rivermind-data/uav_rgb",  # 产物都放数据盘：根分区只剩 1.5G，rivermind-fs 的 inode 已满
    "UAVRGB_GPU": "",                    # 单卡自动按当前 UUID 锁定，多卡显式指定
    "UAVRGB_GPU_TRAIN": "",              # 留空复用 UAVRGB_GPU
    "UAVRGB_SEED": "20261117",                          # 训练随机种子
    "UAVRGB_VIDEOS_PER_SCENE": "999",                   # s1 和 g3 模式每个场景录几集四格视频；999 = 全录
    # ---- 场地的图像库和测地方位标签（tools/make_compass_data.py）：定位器拿它当库，隐式罗盘拿它当训练集 ----
    "UAVRGB_COMPASS_DATA": "/root/rivermind-data/uav_rgb/datasets/compass-v4",  # 已有 meta.json 的场景直接复用，缺的现做
    "UAVRGB_COMPASS_POSES": "24000",    # 每个场景至少撒这么多位姿。8000 时留出位姿的定位误差中位 0.52 m，24000 时 0.31 m；渲染加标签每千个约 26 秒
    "UAVRGB_COMPASS_POSES_PER_CELL": "3",  # 场地大就按每个可撒点的格子（0.1 m 见方）3 个加，取整到千：840139 要 78000 个。
                                           # 它每格只有 0.92 个时，定位给方位的闭环 SR 0.333；加到 3 个后 0.533（45 集）
    # ---- 闭环对照（locator 模式的最后一步）：同一个学生，换「谁告诉它目标在哪」----
    "UAVRGB_STUDENT_CKPT": "/root/rivermind-data/uav_rgb/exp-s1-dagger-r2-cleanaug-20261123/train_r2_subgoal/model/ckpt_best.bin",  # 闭环对照和 g3_vlm 用的学生权重；默认是 R2-subgoal
    "UAVRGB_COMPASS_CKPT": "",          # 填一个 compass.pt，闭环对照就加跑隐式罗盘的两条臂
    "UAVRGB_PAIRS_DATA": "/root/rivermind-data/uav_rgb/datasets/same-start-pairs-v3",  # 同起点、同预算、同句式
    "UAVRGB_EVAL_SEED": "0",            # 仿真噪声种子
    "UAVRGB_INSTRUCTION_SEED": "0",     # 单独轮换句式，复现旧命令时设为同一个 seed
    "UAVRGB_EVAL_WORKERS": "4",         # 闭环对照同时跑几个 run_vln；单卡 12 核、闭环一个进程 0.8–2.2 GB，
                                        # 4 个约 8 核 / 9 GB，给用户的另一个项目和渲染留余量；两张卡时可用 6
    "UAVRGB_EVAL_GROUPS": "",           # 空时只跑开发组。holdout、final 不自动启动
    "UAVRGB_EVAL_ARMS": "",             # 空时跑常规对照。4B 的 locator_x3d 和历史阈值消融需点名
    # ---- 隐式罗盘（PyTorch 原型 proto/compass.py：冻结 CLIP + 小 Transformer 头）----
    "UAVRGB_COMPASS_STEPS": "12000",    # 批 512 时约 610 万个样本；宽 384 的头在 2080 Ti 上约 27 分钟
    "UAVRGB_COMPASS_BATCH": "512",
    "UAVRGB_COMPASS_LR": "0.0003",      # AdamW + OneCycle
    "UAVRGB_COMPASS_WIDTH": "384",      # 头的宽度；4 层时约 760 万参数
    "UAVRGB_COMPASS_LAYERS": "4",
    # ---- 机载学生（C++/CUDA，双帧 + 15 维导航条件 + 独立 STOP 头 + 深度辅助头）----
    "UAVRGB_EXISTING_S1_COLLECT": "/root/rivermind-data/uav_rgb/exp-full_1019-1117-0828/s1_direct",  # 复用这 90 集教师示范；设为空就重采（约 8 分钟）
    "UAVRGB_S1_DEMO_LIMIT": "25",       # 每个训练场景的教师示范集数（3 个场景共 75 集）
    "UAVRGB_S1_VAL_LIMIT": "15",        # 验证场景 839992 的示范集数，只用来选模
    "UAVRGB_S1_DAGGER_LIMIT": "15",     # 每个训练场景的 DAgger 集数：学生自己飞，教师给标签
    "UAVRGB_S1_DAGGER_BETA": "0.3",     # DAgger 时 30% 的步执行教师动作，避免学生早早撞墙采不到后半程
    "UAVRGB_S1_SEARCH_DROPOUT": "0.45",  # 左转帧按这个比例把方位改成「未知」，让学生学会出生后先转圈找方向
    "UAVRGB_S1_EPOCHS_R0": "15",        # 第一轮只有教师数据，15 轮够收敛
    "UAVRGB_S1_EPOCHS_DAGGER": "25",    # 加入 DAgger 数据后重训的轮数
    "UAVRGB_S1_BATCH": "32",            # 显存不到 1.5 GiB
    "UAVRGB_S1_LR": "0.001",            # AdamW 初始学习率，配余弦退火
    "UAVRGB_S1_WEIGHT_DECAY": "0.0001",
    "UAVRGB_S1_AUGMENT": "all",         # photo,shift,flip；深度监督只跟着水平镜像变
    "UAVRGB_S1_AUX_LAMBDA": "1.5",      # 深度辅助损失权重；机载避障门控靠这个头的输出
    "UAVRGB_S1_CLASS_WEIGHTS": "1.0,0.75,1.35,1.35",  # SAFE, FORWARD, LEFT, RIGHT：抬高转向，压一点前进
    # ---- 零样本 VLM 基线 ----
    "UAVRGB_VLM_MODEL": "/root/rivermind-fs/data/Drone-PUR/models/UAV-PUR-4B",  # 只读挂载
    "UAVRGB_VLM_EVERY": "2",            # 每 2 步（1 Hz）问一次 VLM
    "UAVRGB_DIRECT_ARMS": "E10a_clip448_p0_clean_control,E10b_clip448_dualstream_v2,E10c_clip448_geosubgoal_onboard",   # direct_vln 模式同超参并行对比臂（P0清洗对照 / 路线B双流单网 / 路线A全机载双层耦合）
    "UAVRGB_DIRECT_CACHE": "/root/rivermind-data/uav_rgb/cache/direct-vln-feats-v1",  # 冻结 DINO/CLIP448/位姿图特征缓存
    "UAVRGB_DIRECT_DAGGER_CKPT": "",    # 填 E8c best.pt 则先并行采集第二轮在线闭环恢复 DAgger（前 25 条训练航线）
    "UAVRGB_DIRECT_DAGGER_R2": "/root/rivermind-data/uav_rgb/t5-640-dagger-r2-e8c-20261207",  # 第二轮在线 DAgger 数据集目录
    "UAVRGB_DIRECT_BENCHMARKS": "task73_retest,val_unseen_apt,fresh_unseen_routes,sage_test_unseen,same_start_pairs,unseen_3apts",
    "UAVRGB_CUDA_BLOCKING_SYNC": "1",   # C++ 训练器读：等 GPU 时阻塞而不是忙等，省 0.8 个核
}
# 由 env.sh 和仿真模块读取的变量，不是本文件的参数；列出来只为通过上面的拼写检查。
OTHER_UAVRGB_ENV = (
    "UAVRGB_RENDER_BACKEND", "UAVRGB_GZ_PYTHON", "UAVRGB_3DGS_PYTHON", "UAVRGB_FFMPEG", "UAVRGB_VIDEO_QUALITY",
    "UAVRGB_TRAIN_BIN", "UAVRGB_SOURCE_GIT", "UAVRGB_REPO_ROOT", "UAVRGB_XDG_RUNTIME_DIR", "UAVRGB_CF_SITL_PLUGIN_DIR",
    "UAVRGB_CLIP_DIR", "UAVRGB_DIRECT_EVAL_WORKERS", "UAVRGB_DIRECT_PG_JOBS",
)

REPO_ROOT = Path(__file__).resolve().parent
TRAIN_SCENES = ("sage3d_840139", "sage3d_841012", "sage3d_841150")  # 840865 / 841980 留作未见场景
VAL_SCENE = "sage3d_839992"                                         # 只取它的 train split 选模
S1_MODES = ("s1_subgoal", "s1_direct")
DOORWAY_MODULES = {"doorway": "proto.doorway_training", "doorway_transfer": "proto.doorway_transfer",
                   "doorway_offline": "proto.doorway_offline"}
MODES = ("locator", "compass", "direct_vln", *DOORWAY_MODULES, *S1_MODES, "g3_vlm")
# 隐式罗盘在前 4 个场景上训练，后 3 个它从没见过。定位器不训练图像模型，7 个场景都只建图像库。840818 封存，不在这里。
STUDENT_ROUTES = str(STUDENT_END)
# 闭环对照的任务组，每条臂各飞多少集。各组飞什么写在 _closed_loop_plan 里；这里的集数只用来按要飞的组折算预计耗时。
GROUP_EPISODES = {"fresh": 60, "holdout": 60, "final": 60, "seen_test": 13, "unseen": 21, "pairs": 22}
# --check 的阶段分钟数。迁移小试先用预算估计，其余沿用 RTX 2080 Ti 上的实测值。
STAGE_MINUTES = {"collect": 7.5, "train": 6.5, "eval": 7.5, "vlm": 8.5, "gallery": 0.5,
                 "doorway_features": 2.5, "doorway_train": .5,
                 "doorway_offline": 1.5,  # 108 条新图文前向 + 三臂训练与 240 条评分，实测约一到两分钟
                 "transfer_probe": 1.5, "transfer_pilot": 22,
                 "compass_data": 105.0, "compass_train": 30.0, "compass_eval": 2.0,  # compass_data 是 7 个场景（24.1 万个位姿）全部重做的时间
                 "locator_eval": 6.0, "direct_dagger": 4.5, "direct_train": 14.0, "direct_eval": 34.0}
# 闭环对照的标定：2026-12-02 单卡、4 个 run_vln、每个种子 6 条臂 × 153 集 = 918 集，
# 种子 0 的闭环段 02:16:58→02:43:50 约 27 分钟（三个种子合计 2754 集、墙钟 101 分钟）。
CLOSED_LOOP_MIN_PER_EPISODE = 0.0293
# =======================================================================


def _paths():
    data = Path("/root/rivermind-data/uav_rgb")
    return {
        "data": data,
        "py_3dgs": data / "3dgs-venv/bin/python",
        "py_tools": REPO_ROOT / ".venv-tools/bin/python",
        "py_vlm": data / "envs/vlm-venv/bin/python",
        "train_bin": REPO_ROOT / "build/check/uavrgb_train",
        "infer_bin": REPO_ROOT / "build/check/uavrgb_infer",
        "cf_sitl_proc": data / "tmp/build-cf-sitl/cf_sitl_proc",
        "gsplat_ext": data / "torch-cache/extensions-sm75-20261109",
        "cache_root": data / "cache",
        "soc100_json": data / "exp-wanderland-10nvb-20261114/soc100/e1_mini_soc100.json",
    }


def _scene_json(name):
    return _paths()["data"] / f"3dgs-scenes/{name}/scene.json"


def _visible_gpus():
    """本机显卡的编号和 UUID；没有 nvidia-smi 或没有卡时为空。"""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True)
    except (OSError, subprocess.CalledProcessError):
        return set()
    return {field.strip() for line in out.splitlines() for field in line.split(",")}


def _load_config(argv):
    """环境变量 + 配置区默认值 -> (只检查, 模式, 输出目录)。任何一项不对就在这里退出。"""
    check_only = "--check" in argv
    positional = [a for a in argv if a != "--check"]
    if len(positional) > 1:
        raise SystemExit(f"[train.py] 最多给 1 个模式参数 {MODES}，收到: {positional}")

    known = {*ENV_REGISTRY, *OTHER_UAVRGB_ENV}
    unknown = sorted(k for k in os.environ if k.startswith("UAVRGB_") and k not in known)
    if unknown:
        lines = []
        for name in unknown:
            near = difflib.get_close_matches(name, list(ENV_REGISTRY), n=1, cutoff=0.6)
            lines.append(f"  {name}" + (f"（是不是 {near[0]}）" if near else ""))
        raise SystemExit("[train.py] 拒绝启动：环境里有未登记的 UAVRGB_* 变量：\n" + "\n".join(lines)
                         + "\n  拼错的开关不会生效。核对名字，或登记到 train.py 顶部的 ENV_REGISTRY。")
    for name, default in ENV_REGISTRY.items():
        os.environ.setdefault(name, default)

    mode = positional[0].lower() if positional else os.environ["UAVRGB_MODE"].strip()
    if mode not in MODES:
        raise SystemExit(f"[train.py] 未知模式 {mode!r}，可选: {', '.join(MODES)}")
    os.environ["UAVRGB_MODE"] = mode

    present = _visible_gpus()
    uuids = [gpu for gpu in present if gpu.startswith("GPU-")]
    if not os.environ["UAVRGB_GPU"].strip() and len(uuids) == 1:
        os.environ["UAVRGB_GPU"] = uuids[0]
    if not os.environ["UAVRGB_GPU_TRAIN"].strip():
        os.environ["UAVRGB_GPU_TRAIN"] = os.environ["UAVRGB_GPU"]
    for name in ("UAVRGB_GPU", "UAVRGB_GPU_TRAIN"):
        if os.environ[name].strip() not in present:
            raise SystemExit(f"[train.py] {name}={os.environ[name]!r} 不在本机。nvidia-smi -L 现在是：\n"
                             + "\n".join(f"  {uuid}" for uuid in sorted(present))
                             + f"\n把 {name} 改成上面某个 UUID（或设同名环境变量），别改错卡。")

    name = os.environ["UAVRGB_NAME"].strip() or f"exp-{mode.replace('_', '-')}-{time.strftime('%m%d-%H%M')}"
    if Path(name).name != name or name in (".", ".."):
        raise SystemExit("[train.py] UAVRGB_NAME 必须是单个目录名")
    os.environ["UAVRGB_NAME"] = name
    try:
        workers = int(os.environ["UAVRGB_EVAL_WORKERS"])
    except ValueError:
        raise SystemExit(f"[train.py] UAVRGB_EVAL_WORKERS={os.environ['UAVRGB_EVAL_WORKERS']!r} 不是整数")
    if not 1 <= workers <= 8:
        raise SystemExit(f"[train.py] UAVRGB_EVAL_WORKERS={workers} 超出 1..8（单卡 12 核建议 4）")
    out_root = Path(os.environ["UAVRGB_OUT_ROOT"]).resolve()
    if str(out_root).startswith("/root/rivermind-fs"):
        raise SystemExit("[train.py] 输出目录不能放在 /root/rivermind-fs（inode 已满）")
    run_dir = out_root / name
    # run.log 是守护进程启动命令的重定向先建出来的，不算旧产物。
    if run_dir.exists() and any(p.name != "run.log" for p in run_dir.iterdir()):
        raise SystemExit(f"[train.py] 拒绝启动：{run_dir} 里已有产物，换一个 UAVRGB_NAME")
    return check_only, mode, run_dir


def _collection_episodes(directory, scenes, limit, policy):
    """核对一次采集的协议、场景和集数，返回各集目录。"""
    report = json.loads((directory / "vln_eval.json").read_text())
    rows = [json.loads(line) for line in (directory / "episodes.jsonl").read_text().splitlines() if line.strip()]
    expected = len(scenes) * limit
    if (report.get("policy") != policy or report.get("collect") is not True
            or report.get("teacher_clearance") != "braking" or report.get("split_filter") != ["train"]
            or report["overall"]["n_requested"] != expected or report["failures"] or len(rows) != expected
            or any(sum(row["scene"] == scene for row in rows) != limit for scene in scenes)):
        raise ValueError(f"采集协议、场景或集数与本次设置不符: {directory}")
    # 报告只列有效集；按采集目录解析相对路径，不会混进没跑完的集。
    episodes = [directory / row["scene"] / Path(row["dir"]).name for row in rows]
    if len(set(episodes)) != expected or any(
        not (episode / "episode_manifest.json").is_file() or not (episode / "depth/depth_00000.npy").is_file()
        for episode in episodes
    ):
        raise ValueError(f"采集记录缺失或重复: {directory}")
    return sorted(episodes)


def _base_collection_episodes(base):
    return (
        _collection_episodes(base / "collect_train", TRAIN_SCENES, int(os.environ["UAVRGB_S1_DEMO_LIMIT"]), "teacher")
        + _collection_episodes(base / "collect_val", (VAL_SCENE,), int(os.environ["UAVRGB_S1_VAL_LIMIT"]), "teacher")
    )


def _scene_assets(scene_paths):
    """scene.json 以及它引用的高斯 PLY 和碰撞网格。"""
    assets = []
    for scene_path in scene_paths:
        assets.append(scene_path)
        if not scene_path.is_file():
            continue
        scene = json.loads(scene_path.read_text())
        geometry = (scene.get("collision") or {}).get("geometry")
        for ref in (scene.get("ply") or scene.get("ply_path"), geometry):
            if isinstance(ref, str) and ref:
                assets.append(Path(ref) if Path(ref).is_absolute() else scene_path.parent / ref)
    return assets


def _preflight_transfer(paths):
    root = Path(os.environ["UAVRGB_DOOR_ROOT"])
    if not root.is_absolute():
        raise SystemExit("UAVRGB_DOOR_ROOT 需要指向门洞实验目录的绝对路径")
    if os.environ["UAVRGB_TRANSFER"] not in ("probe", "pilot"):
        raise SystemExit("UAVRGB_TRANSFER 只能是 probe 或 pilot")
    if os.environ["UAVRGB_SEED"] != "421":
        raise SystemExit("门洞迁移固定 UAVRGB_SEED=421")
    model = os.environ["UAVRGB_VLM_MODEL"].strip()
    if not model or not Path(model).is_dir():
        raise SystemExit("门洞迁移需要 UAVRGB_VLM_MODEL 指向本地 4B 模型目录")
    required = [paths["py_vlm"], paths["cf_sitl_proc"], root / "student-design/fit.json"]
    required += _scene_assets([root / "imported/sage3d_840865/scene.json"])
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise SystemExit("门洞迁移缺少文件：\n  " + "\n  ".join(missing))


def _preflight_offline(paths):
    """只检查离线门前复测的数据和解释器；不要求任何飞行二进制。"""
    if os.environ["UAVRGB_SEED"] != "421":
        raise SystemExit("离线门前对照固定 UAVRGB_SEED=421")
    variant = os.environ.get("UAVRGB_OFFLINE_VARIANT", "0851")
    if variant not in ("0851", "contrast"):
        raise SystemExit("UAVRGB_OFFLINE_VARIANT 只能是 0851 或 contrast")
    root = Path(os.environ["UAVRGB_OFFLINE_DATA"])
    if not root.is_absolute():
        raise SystemExit("UAVRGB_OFFLINE_DATA 需要绝对路径")
    model = os.environ["UAVRGB_VLM_MODEL"].strip()
    if not model or not Path(model).is_dir():
        raise SystemExit("离线门前对照需要 UAVRGB_VLM_MODEL 指向本地 4B 模型目录")
    required = [paths["py_vlm"],
                root / "doorway-decision-20261217-0835/inputs/manifest.json",
                root / "doorway-decision-20261217-0835/inputs/features.pt",
                root / "doorway-joint-reward-20261217-1256/run/batches.jsonl",
                root / "doorway-parallel-20261219-0831/inputs/manifest.json",
                root / "doorway-parallel-20261219-0831/inputs/features_240.pt",
                root / "doorway-parallel-20261219-0831/eval/BC_240.npy"]
    if variant == "contrast":
        required += [root / "doorway-wording-20261219-0851/joint_cache.pt",
                     root / "doorway-wording-20261219-0851/joint_cache_index.json"]
    missing = [str(path) for path in required if not Path(path).is_file()]
    rgb = root / "doorway-decision-20261217-0835/inputs/rgb"
    if not rgb.is_dir():
        missing.append(str(rgb))
    if missing:
        raise SystemExit("[train.py] 离线门前对照预检失败，缺少:\n  " + "\n  ".join(missing))


def _preflight(mode):
    """启动前把要用到的文件查一遍，缺哪个一次列全。"""
    p = _paths()
    if mode == "doorway_offline":
        return _preflight_offline(p)
    if mode == "doorway_transfer":
        return _preflight_transfer(p)
    if mode == "doorway":
        fit = Path(os.environ["UAVRGB_DOORWAY_FIT"])
        if not fit.is_absolute() or not fit.is_file():
            raise SystemExit("UAVRGB_DOORWAY_FIT 需要指向已有拟合清单的绝对路径")
        if os.environ["UAVRGB_SEED"] != "421":
            raise SystemExit("门洞实验固定 UAVRGB_SEED=421")
        if os.environ["UAVRGB_DOORWAY_LOSS"] not in ("paired", "imitation"):
            raise SystemExit("UAVRGB_DOORWAY_LOSS 只能是 paired 或 imitation")
        if not p["py_vlm"].is_file() or not Path(os.environ["UAVRGB_VLM_MODEL"]).is_dir():
            raise SystemExit("门洞训练需要本地 4B 模型和对应的 Python 环境")
        return
    required = [p["py_tools"], p["py_3dgs"]]
    if mode in ("locator", "compass"):
        required += [p["py_vlm"]]
        required += _scene_assets([_scene_json(name) for name in (*COMPASS_TRAIN_SCENES, *COMPASS_UNSEEN_SCENES)])
    if mode == "direct_vln":
        if "same_start_pairs" in os.environ["UAVRGB_DIRECT_BENCHMARKS"].split(","):
            _check_pair_version()
        required += [p["py_vlm"], p["cf_sitl_proc"]]
        required += _scene_assets([_scene_json(name) for name in COMPASS_TRAIN_SCENES])
        if dagger_ckpt := os.environ["UAVRGB_DIRECT_DAGGER_CKPT"].strip():
            required += [Path(dagger_ckpt)]
    if mode not in ("compass", "direct_vln"):
        required += [p["infer_bin"], p["cf_sitl_proc"]]
    if mode in ("locator", "g3_vlm"):
        ckpt = os.environ["UAVRGB_STUDENT_CKPT"].strip()
        if not ckpt or not Path(ckpt).is_file():
            raise SystemExit(f"[train.py] {mode} 需要 UAVRGB_STUDENT_CKPT 指向已有的学生权重")
    if mode == "locator":
        groups, arms = _closed_loop_plan()
        if "locator_x3d" in arms and not Path(os.environ["UAVRGB_VLM_MODEL"]).is_dir():
            raise SystemExit("locator_x3d 需要 UAVRGB_VLM_MODEL 指向本地 4B 模型目录")
        if "pairs" in groups:
            _check_pair_version()
    if mode == "locator" and (compass_ckpt := os.environ["UAVRGB_COMPASS_CKPT"].strip()):
        required += [Path(compass_ckpt)]
    if mode in S1_MODES:
        if int(os.environ["UAVRGB_S1_DEMO_LIMIT"]) > int(STUDENT_ROUTES):
            raise SystemExit(f"[train.py] 闭环对照只避开每个场景的前 {STUDENT_ROUTES} 条航线（STUDENT_ROUTES），"
                             "UAVRGB_S1_DEMO_LIMIT 比它大，示范就会取到评测用的航线。两个一起改")
        required += [p["train_bin"], p["soc100_json"]]
        required += _scene_assets([_scene_json(name) for name in
                                   (*TRAIN_SCENES, VAL_SCENE, "sage3d_841980", "wanderland_1MlUucug")])
        if existing := os.environ["UAVRGB_EXISTING_S1_COLLECT"].strip():
            try:
                _base_collection_episodes(Path(existing))
            except (OSError, ValueError, KeyError) as exc:
                raise SystemExit(f"[train.py] 无法复用采集: {exc}") from exc
    if mode == "g3_vlm":
        required += [p["py_vlm"], Path(os.environ["UAVRGB_VLM_MODEL"])]
        required += _scene_assets([_scene_json(name) for name in ("sage3d_840865", "sage3d_841980")])
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise SystemExit("[train.py] 预检失败，缺少:\n  " + "\n  ".join(missing))


def _poses_wanted(band_cells):
    """可撒点的格子数 -> 这个场景该有多少位姿。规则与 tools/make_compass_data.py 的 pose_count 相同；库由它建，这里只核对。"""
    at_least, per_cell = int(os.environ["UAVRGB_COMPASS_POSES"]), float(os.environ["UAVRGB_COMPASS_POSES_PER_CELL"])
    return max(at_least, round(per_cell * band_cells / 1000) * 1000)


def _compass_scenes_to_make():
    """图像库里还没做的场景。做完的场景有 meta.json；它的位姿数与本次的设置对不上就停下，不悄悄沿用。"""
    data = Path(os.environ["UAVRGB_COMPASS_DATA"])
    scenes = (*COMPASS_TRAIN_SCENES, *COMPASS_UNSEEN_SCENES)
    made = {scene: json.loads((data / scene / "meta.json").read_text())
            for scene in scenes if (data / scene / "meta.json").is_file()}
    stale = [f"{scene}: 已有 {meta['n_poses']} 个位姿，本次要 {_poses_wanted(meta['band_cells'])} 个"
             for scene, meta in made.items() if meta["n_poses"] != _poses_wanted(meta["band_cells"])]
    if stale:
        raise SystemExit(f"[train.py] {data} 是按另一个位姿数做的，换 UAVRGB_COMPASS_DATA，"
                         "或改 UAVRGB_COMPASS_POSES / UAVRGB_COMPASS_POSES_PER_CELL：\n  " + "\n  ".join(stale))
    return [scene for scene in scenes if scene not in made]


def _eval_groups():
    """默认只飞开发组。旧 holdout 已飞过，原 final 有借句暴露，两组均不再视为独立证据。"""
    named = [name.strip() for name in os.environ["UAVRGB_EVAL_GROUPS"].split(",") if name.strip()]
    unknown = [name for name in named if name not in GROUP_EPISODES]
    if unknown:
        raise SystemExit(f"[train.py] UAVRGB_EVAL_GROUPS 里没有这样的任务组: {', '.join(unknown)}（可选 {', '.join(GROUP_EPISODES)}）")
    if not named:
        return [name for name in GROUP_EPISODES if name not in ("holdout", "final")]
    return [name for name in GROUP_EPISODES if name in named]


def _eta_stages(mode):
    if mode == "doorway_offline":
        return ["doorway_offline"]
    if mode == "doorway_transfer":
        return [f"transfer_{os.environ['UAVRGB_TRANSFER']}"]
    if mode == "doorway":
        return ["doorway_features", "doorway_train"]
    data = ["compass_data"] if mode in ("locator", "compass") and _compass_scenes_to_make() else []
    if mode == "locator":
        return [*data, "locator_eval", "closed_loop", "gallery"]
    if mode == "compass":
        return [*data, "compass_train", "compass_eval"]
    if mode == "direct_vln":
        need_dag = (bool(os.environ["UAVRGB_DIRECT_DAGGER_CKPT"].strip())
                    and not (Path(os.environ["UAVRGB_DIRECT_DAGGER_R2"]) / "DONE").is_file())
        return [*([ "direct_dagger"] if need_dag else []), "direct_train", "direct_eval", "gallery"]
    if mode == "g3_vlm":
        return ["vlm", "gallery"]
    collect = [] if os.environ["UAVRGB_EXISTING_S1_COLLECT"].strip() else ["collect"]
    return [*collect, "train", "eval", "gallery"]


def _eval_workers(arms):
    workers = int(os.environ["UAVRGB_EVAL_WORKERS"])
    return min(workers, 2) if "locator_x3d" in arms else workers


def _closed_loop_minutes():
    """闭环对照的预计分钟数：按「每条臂每组多少集」折算总集数，再按并行度折算。基准见 CLOSED_LOOP_MIN_PER_EPISODE。"""
    groups, arms = _closed_loop_plan()
    episodes = len(arms) * sum(GROUP_EPISODES[group] for group in groups)
    return round(CLOSED_LOOP_MIN_PER_EPISODE * episodes * 4 / _eval_workers(arms), 1)


def _print_config(mode, run_dir):
    print(f"[train.py] 模式={mode} | 输出目录={run_dir}", flush=True)
    for name, default in ENV_REGISTRY.items():
        current = os.environ.get(name, "")
        changed = f"   <- 默认 {default!r}" if current != default and name != "UAVRGB_NAME" else ""
        print(f"    {name}={current}{changed}", flush=True)
    stages = _eta_stages(mode)
    minutes = dict(STAGE_MINUTES, closed_loop=_closed_loop_minutes())
    detail = "，".join(f"{stage} {minutes[stage]:g}" for stage in stages)
    total = sum(minutes[stage] for stage in stages) * 1.12
    print(f"[train.py] 预计 {total:.0f} 分钟（{detail}；含 12% 余量，共享显卡时更久）", flush=True)


def _base_env():
    p = _paths()
    env = os.environ.copy()
    env.update({
        "DATA_ROOT": "/root/rivermind-data",
        # 与 env.sh 相同。torch 现编 gsplat 的 CUDA 扩展时把这个路径写进编译命令，命令一变 ninja 就整个重编（约 5 分钟，
        # 六个 run_vln 还会同时抢着编）。不钉死的话，source 过 env.sh 的终端和没 source 的终端轮流起任务，每换一次就重编一次。
        "CUDA_HOME": "/usr/local/cuda-12.8",
        "UAV_RGB_BUILD_DIR": str(REPO_ROOT / "build/check"),
        "CF_SITL_PROC": str(p["cf_sitl_proc"]),
        "TORCH_EXTENSIONS_DIR": str(p["gsplat_ext"]),
        "UAV_RGB_VLM_PYTHON": str(p["py_vlm"]),
        "UAV_RGB_CACHE_ROOT": str(p["cache_root"]),
        "TORCH_HOME": str(p["data"] / "torch-cache"),
        "HF_HOME": str(p["data"] / "hf-cache"),
        "TRANSFORMERS_CACHE": str(p["data"] / "hf-cache/hub"),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TMPDIR": str(p["data"] / "tmp"),
        "CUDA_VISIBLE_DEVICES": os.environ["UAVRGB_GPU"],
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
    })
    return env


def _run_cmd(cmd, env, allow_rc1=False, log=None):
    """跑一个阶段。闭环评测有失败集时 run_vln 返回 1，这种情况用 allow_rc1 放行。

    log：把这条命令的输出写进这个文件。几条命令并行跑时用，不然它们的输出会在 run.log 里搅在一起。
    """
    print(f"\n[CMD {time.strftime('%H:%M:%S')}] {' '.join(str(c) for c in cmd)}", flush=True)
    with (open(log, "w") if log else contextlib.nullcontext()) as sink:
        result = subprocess.run([str(c) for c in cmd], cwd=str(REPO_ROOT), env=env, check=False,
                                stdout=sink, stderr=subprocess.STDOUT if sink else None)
    if result.returncode != 0 and not (allow_rc1 and result.returncode == 1):
        raise RuntimeError(f"命令失败 rc={result.returncode}: {' '.join(str(c) for c in cmd)}")


def _run_vln(out_dir, flags, env, allow_rc1=False):
    _run_cmd([_paths()["py_3dgs"], "-m", "sim.3dgs.run_vln", *flags, "--out", out_dir], env, allow_rc1)


def _scene_flags(names):
    return [item for name in names for item in ("--scene", _scene_json(name))]


def _build_library(env):
    """场地图像库：缺哪个场景就撒位姿、渲染、算测地方位标签；再给图像和指令缓存 CLIP 特征（缓存过的场景跳过）。"""
    p = _paths()
    data = Path(os.environ["UAVRGB_COMPASS_DATA"])
    for scene in _compass_scenes_to_make():
        _run_cmd([p["py_3dgs"], "tools/make_compass_data.py", "--scene", _scene_json(scene), "--out", data / scene,
                  "--poses", os.environ["UAVRGB_COMPASS_POSES"], "--per-cell", os.environ["UAVRGB_COMPASS_POSES_PER_CELL"]], env)
    _run_cmd([p["py_vlm"], "-m", "proto.compass", "features", "--data", data],
             dict(env, CUDA_VISIBLE_DEVICES=os.environ["UAVRGB_GPU_TRAIN"]))
    return data


def _check_pair_version():
    for scene in COMPASS_TRAIN_SCENES:
        path = Path(os.environ["UAVRGB_PAIRS_DATA"]) / scene / "scene.json"
        if path.exists() and json.loads(path.read_text()).get("pair_protocol") != "same_start.v3":
            raise SystemExit(f"{path}: 旧任务对不满足 same_start.v3，请指定新的 UAVRGB_PAIRS_DATA 目录")


def _prepare_pairs(env):
    pairs = Path(os.environ["UAVRGB_PAIRS_DATA"])
    for scene in COMPASS_TRAIN_SCENES:
        if (pairs / scene / "scene.json").is_file():
            continue
        _run_cmd([_paths()["py_3dgs"], "tools/make_same_start_pairs.py", "make",
                  "--scene", _scene_json(scene), "--out", pairs / scene, "--skip", STUDENT_ROUTES], env)


def _closed_loop_plan():
    """闭环对照的两张表：任务组 -> run_vln 的场景与筛选参数，臂 -> run_vln 的策略参数。"""
    pairs = Path(os.environ["UAVRGB_PAIRS_DATA"])
    groups = {
        # 各组任务里飞的每一句，定位罗盘的指令分类器都没训练过（proto/locator.py 的 pick_goal 会把它从例句里拿掉）。
        # 前 4 个场景的 train 航线，每场景第 26–40 条。前 25 条不用：学生 R2 的示范、DAgger 和选模都取自它们，
        # 定位罗盘的滤波参数也是在前 10 条的回放上挑的。
        "fresh": [*_scene_flags(COMPASS_TRAIN_SCENES), "--split", "train", "--skip", STUDENT_ROUTES, "--limit", str(FRESH_END - STUDENT_END)],
        # 同样 4 个场景，每场景第 56–70 条 train 航线。fresh 那一组的结果看过很多遍，图像库的疏密就是看着它定的；
        # 这一组 2026-11-30 已经飞过（三种子），之后不能再当「没看过」的证据。留着给旧结果对照，报数不要再用它。
        "holdout": [*_scene_flags(COMPASS_TRAIN_SCENES), "--split", "train", "--skip", str(DEV_END), "--limit", str(HOLDOUT_END - DEV_END)],
        # 旧正式候选组有指令被 v2 任务对借用。仅为追溯旧协议保留入口。
        # 841012 的 train 航线到第 87 条为止，所以 --limit 15 实际取 71–85；其它三个场景够 15 条。
        "final": [*_scene_flags(COMPASS_TRAIN_SCENES), "--split", "train", "--skip", str(HOLDOUT_END), "--limit", "15"],
        # 同样 4 个场景里 SAGE 的测试航线。其中 Trajectory_Unseen 的目标一句例句都没有，只能靠名字认。
        "seen_test": [*_scene_flags(COMPASS_TRAIN_SCENES),
                      "--split", "test_Instruction_Unseen", "--split", "test_Trajectory_Unseen"],
        # 后 3 个场景，每场景前 8 条：学生和隐式罗盘都没在这里训练过；定位罗盘给它们建了图像库。
        "unseen": [*_scene_flags(COMPASS_UNSEEN_SCENES), "--limit", "8"],
        # 同起点换目标，按合格的原始航线配对，实际分母取 requests。
        "pairs": [item for name in COMPASS_TRAIN_SCENES for item in ("--scene", pairs / name / "scene.json")],
    }
    groups = {name: groups[name] for name in _eval_groups()}
    student = ["--policy", "student", "--ckpt", os.environ["UAVRGB_STUDENT_CKPT"], "--infer-bin", _paths()["infer_bin"]]
    locator = [*student, "--grounder", "locator", "--locator-data", os.environ["UAVRGB_COMPASS_DATA"]]
    arms = {
        "teacher": ["--policy", "teacher", "--teacher-clearance", "braking", "--videos", "1"],   # 上界：A* 加真值位姿
        "gt_bearing": [*student, "--g0-mode", "subgoal", "--videos", "1"],          # 学生拿真值方位：方位来源能到的上限
        "no_bearing": [*student, "--grounder", "blind_unknown", "--videos", "0"],   # 学生拿不到方位：下界
        "locator": [*locator, "--videos", "3"],
        "locator_x3c": [*locator, "--locator-text-match", "--videos", "0"],
        "locator_x3d": [*locator, "--locator-goal-llm", os.environ["UAVRGB_VLM_MODEL"], "--videos", "0"],
        # 定位罗盘没有「空指令」臂：没有指令它就报方位未知，和 no_bearing 逐集相同。指令起没起作用看 pairs 这一组。
        "locator_true_goal": [*locator, "--locator-goal", "true", "--videos", "0"],   # 消融：给真目标坐标，只量定位这一半
        "locator_no_odometry": [*locator, "--locator-no-odometry", "--videos", "0"],  # 消融：不做航位推算
        "locator_near09": [*locator, "--locator-near-radius", "0.9", "--videos", "0"],
        "locator_hold2": [*locator, "--locator-near-hold", "2", "--videos", "0"],
        "locator_abstain": [*locator, "--locator-abstain-margin", "0.25", "--videos", "0"],
    }
    if ckpt := os.environ["UAVRGB_COMPASS_CKPT"].strip():
        compass = [*student, "--grounder", "compass", "--compass-ckpt", ckpt]
        arms["compass"] = [*compass, "--videos", "3"]
        arms["compass_zero"] = [*compass, "--counterfactual", "zero", "--videos", "0"]
    named = [name.strip() for name in os.environ["UAVRGB_EVAL_ARMS"].split(",") if name.strip()]
    unknown = [name for name in named if name not in arms]
    if unknown:
        raise SystemExit(f"[train.py] UAVRGB_EVAL_ARMS 里没有这样的臂: {', '.join(unknown)}（可选 {', '.join(arms)}）")
    if not named:
        named = ["teacher", "gt_bearing", "no_bearing", "locator", "locator_x3c", "locator_true_goal",
                 "compass", "compass_zero"]
    protocol = ["--collision-model", "v2", "--level-horizon", "--instruction-seed", os.environ["UAVRGB_INSTRUCTION_SEED"]]
    return groups, {name: [*flags, *protocol] for name, flags in arms.items() if name in named}


def run_closed_loop(run_dir, env):
    """每条臂在每组任务上跑一遍，同一批任务、同一个种子。返回 {臂: {组: 总体指标}}。

    UAVRGB_EVAL_WORKERS 个 run_vln 同时跑，两张卡轮流用；每个的输出在 <臂>/<组>.log。
    """
    groups, arms = _closed_loop_plan()
    gpus = (os.environ["UAVRGB_GPU"], os.environ["UAVRGB_GPU_TRAIN"])
    jobs = [(arm, group) for group in groups for arm in arms]
    llm_lock = Lock()  # 4B 常驻约 8.3 GiB，给渲染和共享显卡的其他项目留出余量

    def fly(numbered_job):
        number, (arm, group) = numbered_job
        out = run_dir / arm / group
        out.parent.mkdir(parents=True, exist_ok=True)
        cmd = [_paths()["py_vlm"], "-m", "sim.3dgs.run_vln", *groups[group], *arms[arm],
               "--seed", os.environ["UAVRGB_EVAL_SEED"], "--out", out]
        with llm_lock if arm == "locator_x3d" else contextlib.nullcontext():
            _run_cmd(cmd, dict(env, CUDA_VISIBLE_DEVICES=gpus[number % 2]), allow_rc1=True, log=f"{out}.log")
        # run_vln 中途崩掉也返回 1，和「有失败集」分不开；分得开的是崩掉时没有报告。
        if not (out / "vln_eval.json").is_file():
            raise RuntimeError(f"{arm}/{group} 没写出报告，原因在 {out}.log 末尾")
        return json.loads((out / "vln_eval.json").read_text())["overall"]

    with ThreadPoolExecutor(_eval_workers(arms)) as pool:
        overall = list(pool.map(fly, enumerate(jobs)))
    results = {arm: {} for arm in arms}
    for (arm, group), row in zip(jobs, overall):
        results[arm][group] = row
    return results


def run_stage_locator(run_dir, env):
    """场地定位罗盘：图像库 → 离线评测（定位误差、方位、选目标）→ 闭环对照 → 同起点任务按对汇总。"""
    p = _paths()
    data = _build_library(env)
    _run_cmd([p["py_vlm"], "-m", "proto.locator", "eval", "--data", data,
              "--scenes", ",".join(COMPASS_TRAIN_SCENES), "--out", run_dir / "locator_eval.json"],
             dict(env, CUDA_VISIBLE_DEVICES=os.environ["UAVRGB_GPU_TRAIN"]))

    if "pairs" in _eval_groups():
        _prepare_pairs(env)

    closed_loop = run_closed_loop(run_dir, env)
    summary = {"offline_eval": json.loads((run_dir / "locator_eval.json").read_text())["mean"], "closed_loop": closed_loop}
    if "pairs" not in _eval_groups():
        return summary
    _run_cmd([p["py_3dgs"], "tools/make_same_start_pairs.py", "score", *(run_dir / arm / "pairs" for arm in closed_loop)],
             env, log=run_dir / "pairs_score.txt")
    return {**summary, "pairs_score": str(run_dir / "pairs_score.txt")}


def run_stage_compass(run_dir, env):
    """隐式罗盘（定位器的对照）：图像库 → 训练小头 → 分层离线评测。"""
    data = _build_library(env)
    train_env = dict(env, CUDA_VISIBLE_DEVICES=os.environ["UAVRGB_GPU_TRAIN"])
    compass = [_paths()["py_vlm"], "-m", "proto.compass"]
    out = run_dir / "compass"
    seen, unseen = ",".join(COMPASS_TRAIN_SCENES), ",".join(COMPASS_UNSEEN_SCENES)
    _run_cmd([*compass, "train", "--data", data, "--out", out, "--scenes", seen,
              "--steps", os.environ["UAVRGB_COMPASS_STEPS"], "--batch", os.environ["UAVRGB_COMPASS_BATCH"],
              "--lr", os.environ["UAVRGB_COMPASS_LR"], "--width", os.environ["UAVRGB_COMPASS_WIDTH"],
              "--layers", os.environ["UAVRGB_COMPASS_LAYERS"], "--seed", os.environ["UAVRGB_SEED"]], train_env)
    _run_cmd([*compass, "eval", "--data", data, "--ckpt", out / "compass.pt", "--seen", seen, "--unseen", unseen,
              "--out", out / "eval.json"], train_env)
    return {"ckpt": str(out / "compass.pt"), "offline_eval": json.loads((out / "eval.json").read_text())["summary"]}


def _collect_teacher_demos(s1_dir, env):
    """教师示范：有现成的就复用，没有就采 3 个训练场景和 1 个验证场景。"""
    if existing := os.environ["UAVRGB_EXISTING_S1_COLLECT"].strip():
        print(f"[S1] 复用教师示范 {existing}", flush=True)
        return Path(existing)
    teacher = ["--split", "train", "--policy", "teacher", "--teacher-clearance", "braking",
               "--collect", "--save-depth"]
    _run_vln(s1_dir / "collect_train", [*_scene_flags(TRAIN_SCENES), *teacher,
                                        "--limit", os.environ["UAVRGB_S1_DEMO_LIMIT"], "--seed", "101"], env)
    _run_vln(s1_dir / "collect_val", [*_scene_flags((VAL_SCENE,)), *teacher,
                                      "--limit", os.environ["UAVRGB_S1_VAL_LIMIT"], "--seed", "201"], env)
    return s1_dir


def run_stage_s1(run_dir, env, g0_mode):
    """机载学生：教师示范 → 打包 → 第一轮训练 → DAgger → 重训 → 闭环评测。

    g0_mode 是学生运行时拿到的方位：subgoal = 占据栅格 A* 的局部子目标，direct = 到终点的直线。
    """
    p = _paths()
    s1_dir = run_dir / f"s1_{g0_mode}"
    s1_dir.mkdir(parents=True)
    base = _collect_teacher_demos(s1_dir, env)
    base_episodes = _base_collection_episodes(base)
    videos = os.environ["UAVRGB_VIDEOS_PER_SCENE"]

    pack = [p["py_tools"], "tools/preprocess.py", "--drop-collision", "--cond", "vln-nav",
            "--vln-bearing-source", "direct" if g0_mode == "direct" else "recorded",
            "--vln-search-dropout", os.environ["UAVRGB_S1_SEARCH_DROPOUT"]]
    class_weights = os.environ["UAVRGB_S1_CLASS_WEIGHTS"].strip()
    train_flags = [
        "--batch", os.environ["UAVRGB_S1_BATCH"], "--lr", os.environ["UAVRGB_S1_LR"],
        "--seed", os.environ["UAVRGB_SEED"],
        "--two-frame", "--vln-nav", "--stop-head", "--depth-aux", "--aux-lambda", os.environ["UAVRGB_S1_AUX_LAMBDA"],
        "--augment", os.environ["UAVRGB_S1_AUGMENT"], "--weight-decay", os.environ["UAVRGB_S1_WEIGHT_DECAY"],
        *(["--class-weights", class_weights] if class_weights else []),
        "--cosine-lr", "--drop-collision",
    ]
    student = ["--policy", "student", "--infer-bin", p["infer_bin"], "--g0-mode", g0_mode]

    # 第一轮：只有教师数据。
    _run_cmd([*pack, "--out", s1_dir / "ds_r0", *sorted(base_episodes)], env)
    _run_cmd([p["train_bin"], "--data", s1_dir / "ds_r0/dataset.uavr", "--out", s1_dir / "run_r0",
              "--epochs", os.environ["UAVRGB_S1_EPOCHS_R0"], *train_flags], env)

    # DAgger：学生自己飞，教师给标签，补上学生会走到而教师不会走到的状态。
    dagger_limit = os.environ["UAVRGB_S1_DAGGER_LIMIT"]
    _run_vln(s1_dir / "collect_dagger", [
        *_scene_flags(TRAIN_SCENES), "--split", "train", *student, "--ckpt", s1_dir / "run_r0/ckpt_best.bin",
        "--teacher-clearance", "braking", "--collect", "--save-depth",
        "--dagger-beta", os.environ["UAVRGB_S1_DAGGER_BETA"], "--dagger-round", "1",
        "--limit", dagger_limit, "--seed", "301"], env)
    dagger_episodes = _collection_episodes(s1_dir / "collect_dagger", TRAIN_SCENES, int(dagger_limit), "student")
    _run_cmd([*pack, "--out", s1_dir / "ds_dagger", *sorted(base_episodes + dagger_episodes)], env)
    _run_cmd([p["train_bin"], "--data", s1_dir / "ds_dagger/dataset.uavr", "--out", s1_dir / "run_dagger",
              "--epochs", os.environ["UAVRGB_S1_EPOCHS_DAGGER"], *train_flags], env)
    ckpt = s1_dir / "run_dagger/ckpt_best.bin"

    # 闭环：留出指令（839992）和未见场景（841980），学生、蒙眼学生、无方位学生、教师四臂。
    heldout = [*_scene_flags(("sage3d_839992", "sage3d_841980")),
               "--split", "test_Instruction_Unseen", "--split", "test_Scene_Unseen"]
    arms = {
        f"student_g0_{g0_mode}": [*student, "--ckpt", ckpt, "--videos", videos],
        f"student_blind_rgb_{g0_mode}": [*student, "--ckpt", ckpt, "--blind-rgb", "--videos", videos],
        "student_blind_unknown": ["--policy", "student", "--ckpt", ckpt, "--infer-bin", p["infer_bin"],
                                  "--grounder", "blind_unknown", "--videos", "2"],
        "teacher_v5": ["--policy", "teacher", "--teacher-clearance", "braking", "--videos", "4"],
    }
    results = {}
    for arm, flags in arms.items():
        arm_dir = s1_dir / f"eval_{arm}"
        _run_vln(arm_dir, [*heldout, *flags], env, allow_rc1=True)
        report = json.loads((arm_dir / "vln_eval.json").read_text())
        results[arm] = {"overall": report["overall"], "by_split": report.get("by_split")}

    outdoor_dir = s1_dir / f"eval_wanderland_{g0_mode}"
    _run_vln(outdoor_dir, [*_scene_flags(("wanderland_1MlUucug",)), *student, "--ckpt", ckpt,
                           "--dynamics-params", p["soc100_json"], "--limit", "3", "--videos", videos],
             env, allow_rc1=True)
    return {
        "g0_mode": g0_mode,
        "ckpt_best": str(ckpt),
        "teacher_demos": str(base),
        "heldout_eval": results,
        "wanderland_outdoor_long_eval": json.loads((outdoor_dir / "vln_eval.json").read_text())["overall"],
    }


G3_CF_SOURCE_SHA256 = "72a742f577ab0a2ae868c7debf2e096c62a6d5b5b6c87aa78020a955065ebcd6"


def _build_unseen_vlm_cf_scene(out_json):
    """从 840865 取出 11 月 23 日登记的一对同起点、不同目标的指令（tr_74/7 与 tr_87/8），写成一个两条航线的场景。"""
    from importlib import import_module

    vln = import_module("sim.3dgs.vln")
    source_dir = _scene_json("sage3d_840865").parent
    data = (source_dir / "scene.json").read_bytes()
    if sha256(data).hexdigest() != G3_CF_SOURCE_SHA256:
        raise ValueError("840865 的 scene.json 与登记哈希不符，三臂均未启动")
    scene = json.loads(data)
    by_name = {route["name"]: route for route in scene["routes"]}
    routes = []
    for name, index in (("tr_74", 7), ("tr_87", 8)):
        route = by_name[name]
        route["sage"]["instructions"] = [route["sage"]["instructions"][index]]
        routes.append(route)
    scene.update(name="sage3d_840865_tr_74_tr_87", routes=routes, multi_stage_routes=[],
                 spawn=routes[0]["spawn"], waypoint=routes[0]["waypoint"], max_steps=routes[0]["max_steps"])
    scene["ply"] = str(source_dir / scene["ply"])
    scene["collision"]["geometry"] = str(source_dir / scene["collision"]["geometry"])
    requested = vln.episodes(scene)
    if len(requested) != 2 or len(vln.swap_partners(scene, requested, requested)) != 2:
        raise ValueError("登记的两条指令没有互为交换对象，三臂均未启动")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(scene, indent=2, ensure_ascii=False) + "\n")
    return out_json


EPISODE_KEYS = (
    "route_name", "key", "seed", "goal_object", "supplied_text", "supplied_goal_object", "counterfactual",
    "success", "oracle_success", "ne_m", "spl", "stopped", "collision",
    "supplied_goal_success", "supplied_goal_ne_m", "supplied_goal_stopped", "supplied_goal_collision", "video",
)
REPORT_KEYS = ("overall", "supplied_goal_metrics", "paired_supplied_goal_metrics", "vlm_latency_ms", "counterfactual")


def _summarize_vln_dir(arm_dir):
    report = json.loads((arm_dir / "vln_eval.json").read_text())
    rows = [json.loads(line) for line in (arm_dir / "episodes.jsonl").read_text().splitlines() if line.strip()]
    summary = {key: report.get(key) for key in REPORT_KEYS}
    summary["episodes"] = [{key: row.get(key) for key in EPISODE_KEYS} for row in rows]
    return summary


def run_stage_g3_vlm(run_dir, env, student_ckpt):
    """零样本 VLM 给方位：840865 登记的一对指令跑正确 / 交换 / 空指令三臂，另跑 841980 的 5 条正确指令。"""
    p = _paths()
    g3_dir = run_dir / "g3_vlm"
    cf_scene = _build_unseen_vlm_cf_scene(g3_dir / "sage3d_840865_tr_74_tr_87.json")
    vlm_student = ["--policy", "student", "--ckpt", student_ckpt, "--infer-bin", p["infer_bin"],
                   "--grounder", "vlm", "--vlm-model", os.environ["UAVRGB_VLM_MODEL"],
                   "--vlm-every", os.environ["UAVRGB_VLM_EVERY"], "--videos", os.environ["UAVRGB_VIDEOS_PER_SCENE"]]

    counterfactual = {}
    for arm in ("correct", "swap", "zero"):
        arm_dir = g3_dir / cf_scene.stem / f"vlm_student_{arm}"
        _run_vln(arm_dir, ["--scene", cf_scene, *vlm_student, "--counterfactual", arm], env, allow_rc1=True)
        counterfactual[arm] = _summarize_vln_dir(arm_dir)

    unseen_dir = g3_dir / "unseen_841980_vlm_correct"
    _run_vln(unseen_dir, [*_scene_flags(("sage3d_841980",)), "--split", "test_Scene_Unseen", "--limit", "5",
                          *vlm_student], env, allow_rc1=True)
    return {
        "student_ckpt": str(student_ckpt),
        "unseen_840865_counterfactual": counterfactual,
        "unseen_841980_scene_eval": _summarize_vln_dir(unseen_dir),
    }


def _episode_badge(row):
    if row.get("success"):
        return "SUCCESS", "#1b7f3b"
    if row.get("collision"):
        return "COLLISION", "#b91c1c"
    return ("STOPPED" if row.get("stopped") else "TIMEOUT"), "#92400e"


def build_video_gallery(run_dir):
    """把本次运行的全部四格视频链接到 videos/，生成可以直接点播的 index.html。"""
    video_dir = run_dir / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)
    cards = []
    for eval_json in sorted(run_dir.glob("*/*/vln_eval.json")):
        arm_dir = eval_json.parent
        episodes = arm_dir / "episodes.jsonl"
        if not episodes.is_file():
            continue
        for row in (json.loads(line) for line in episodes.read_text().splitlines() if line.strip()):
            source = arm_dir / row["video"] if row.get("video") else None
            if source is None or not source.is_file():
                continue
            name = (f"{arm_dir.parent.name}__{arm_dir.name}__{row['scene']}"
                    f"__{row['route_name']}_{row['instruction_index']}.mp4")
            link = video_dir / name
            if link.is_symlink() or link.exists():
                link.unlink()
            os.symlink(os.path.relpath(source, video_dir), link)
            spl = row.get("spl")
            badge, color = _episode_badge(row)
            cards.append(
                '<div class="card">'
                f'<div class="hdr"><b>{html.escape(arm_dir.parent.name)} / {html.escape(arm_dir.name)}</b> — '
                f'{html.escape(row["scene"])} / {html.escape(row["route_name"])} '
                f'({html.escape(str(row.get("goal_object", "")))}) '
                f'<span class="badge" style="background:{color}">{badge}</span></div>'
                f'<div class="meta">SR={int(bool(row.get("success")))} | OSR={int(bool(row.get("oracle_success")))} '
                f'| NE={row.get("ne_m", 0):.2f}m | SPL={f"{spl:.2f}" if isinstance(spl, (int, float)) else "N/A"}</div>'
                f'<div class="ins">{html.escape(row.get("supplied_text", ""))}</div>'
                f'<video controls preload="metadata" src="videos/{html.escape(name)}"></video></div>'
            )
    title = html.escape(run_dir.name)
    page = (
        "<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>"
        f"<title>闭环视频：{title}</title>"
        "<style>body{font-family:system-ui,sans-serif;background:#0f172a;color:#e2e8f0;margin:24px}"
        ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(460px,1fr));gap:16px}"
        ".card{background:#1e293b;border:1px solid #334155;border-radius:10px;padding:12px}"
        ".hdr{font-size:14px;margin-bottom:6px}"
        ".badge{color:#fff;padding:2px 8px;border-radius:4px;font-size:12px;float:right}"
        ".meta{font-size:12px;color:#94a3b8;margin-bottom:6px}"
        ".ins{font-size:12px;color:#cbd5e1;margin-bottom:8px;max-height:48px;overflow:auto}"
        "video{width:100%;border-radius:6px;background:#000}</style></head><body>"
        f"<h2>{title}：共 {len(cards)} 段视频</h2><div class='grid'>{''.join(cards)}</div></body></html>\n"
    )
    (run_dir / "index.html").write_text(page, encoding="utf-8")
    return {"total_videos": len(cards), "videos_dir": str(video_dir), "index_html": str(run_dir / "index.html")}


def _collect_direct_dagger_r2(py_vlm, env):
    """以指定 DirectVLN 权重在 3 个训练公寓前 25 条航线上 6 进程并行采集第二轮在线闭环恢复 DAgger（零未见航线接触）。"""
    dagger_ckpt = os.environ["UAVRGB_DIRECT_DAGGER_CKPT"].strip()
    r2_root = Path(os.environ["UAVRGB_DIRECT_DAGGER_R2"]).resolve()
    if not dagger_ckpt or (r2_root / "DONE").is_file():
        return dagger_ckpt, r2_root
    r2_root.mkdir(parents=True, exist_ok=True)
    passes = (
        ("pass_a", "25", "202", "0.25"),
        ("pass_b", "15", "303", "0.15"),
    )
    jobs = [
        (tag, scene, limit, seed, beta)
        for tag, limit, seed, beta in passes
        for scene in TRAIN_SCENES
    ]

    def _run_one(item):
        tag, scene, limit, seed, beta = item
        out_sub = r2_root / f"{tag}_{scene}"
        if (out_sub / "vln_eval.json").is_file():
            return
        log_file = r2_root / f"{tag}_{scene}.log"
        cmd = [
            py_vlm, "-m", "sim.3dgs.run_vln",
            "--scene", _scene_json(scene), "--split", "train",
            "--skip", "0", "--limit", limit, "--seed", seed,
            "--policy", "direct_dino", "--ckpt", dagger_ckpt,
            "--collect", "--teacher-clearance", "braking",
            "--dagger-beta", beta, "--dagger-round", "2",
            "--width", "640", "--height", "640", "--videos", "0",
            "--out", out_sub,
        ]
        _run_cmd(cmd, env, allow_rc1=True, log=log_file)

    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        list(pool.map(_run_one, jobs))
    manifests = list(r2_root.glob("*/*/*/episode_manifest.json"))
    if len(manifests) < 120:
        raise RuntimeError(f"第二轮在线 DAgger 有效集数不足：期望 120，实得 {len(manifests)}（目录 {r2_root}）")
    (r2_root / "DONE").write_text(f"rc=0 episodes={len(manifests)} finished_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n")
    return dagger_ckpt, r2_root


def run_stage_direct_vln(run_dir, env):
    """端到端 DirectVLN：可选在线 DAgger R2 采集 → 冻结特征缓存 → 锁死超参多臂并行训练 → 3DGS+CF-SITL 多基准并行闭环与失败归因。"""
    py_vlm = _paths()["py_vlm"]
    if "same_start_pairs" in os.environ["UAVRGB_DIRECT_BENCHMARKS"].split(","):
        _prepare_pairs(env)
    suite_dir = run_dir / "ablation"
    dagger_ckpt, r2_root = _collect_direct_dagger_r2(py_vlm, env)
    train_env = dict(env, CUDA_VISIBLE_DEVICES=os.environ["UAVRGB_GPU_TRAIN"])
    train_cmd = [
        py_vlm, "proto/train_direct_vln.py", "--mode", "parallel_ablation",
        "--arms", os.environ["UAVRGB_DIRECT_ARMS"],
        "--feature-cache", os.environ["UAVRGB_DIRECT_CACHE"],
        "--dagger-r2-root", r2_root,
        *(["--init-ckpt", dagger_ckpt] if dagger_ckpt else []),
        "--out", suite_dir,
    ]
    _run_cmd(train_cmd, train_env, log=run_dir / "direct_train.log")
    eval_cmd = [
        py_vlm, "tools/eval_direct_vln_suite.py", "--suite-dir", suite_dir,
        "--benchmarks", os.environ["UAVRGB_DIRECT_BENCHMARKS"],
        "--out", run_dir, "--workers", os.environ["UAVRGB_EVAL_WORKERS"],
        "--with-counterfactuals",
    ]
    _run_cmd(eval_cmd, env, log=run_dir / "direct_eval.log")
    return json.loads((run_dir / "closed_loop_summary.json").read_text())


def run_stage_doorway(run_dir, env):
    train_env = dict(env, CUDA_VISIBLE_DEVICES=env["UAVRGB_GPU_TRAIN"])
    command = [_paths()["py_vlm"], "-m", DOORWAY_MODULES["doorway"]]
    _run_cmd([*command, run_dir], train_env)
    receipt = json.loads((run_dir / "fit.json").read_bytes())
    checkpoint = run_dir / "student.pt"
    fit = Path(env["UAVRGB_DOORWAY_FIT"])
    # 两个消融实验共用同一个拟合清单，仅凭清单和权重摘要无法区分。
    if (receipt.get("loss") != env["UAVRGB_DOORWAY_LOSS"] or receipt.get("seed") != int(env["UAVRGB_SEED"])
            or type(receipt.get("updates")) is not int or receipt["updates"] <= 0):
        raise ValueError("门洞训练回执与指定的损失、种子或更新次数不符")
    if (receipt.get("checkpoint") != str(checkpoint) or not checkpoint.is_file()
            or receipt.get("model_sha256") != sha256(checkpoint.read_bytes()).hexdigest()
            or receipt.get("fit_sha256") != sha256(fit.read_bytes()).hexdigest()):
        raise ValueError("门洞训练回执与权重或拟合清单不符")
    _run_cmd([*command, "--verify", run_dir], dict(env, CUDA_VISIBLE_DEVICES=""))
    return receipt


OFFLINE_DENOMINATORS = {"main_five_total": 72, "before_double_total": 72, "flip_total": 72,
                        "before_stay_total": 72, "before_exit_total": 72, "far_total": 48,
                        "passed_exit_total": 24, "passed_stay_total": 24, "unique_solvable_total": 216}
OFFLINE_COUNT_LIMITS = {"main_five": 72, "before_double": 72, "flip_correct": 72, "reverse_flip": 72,
                        "before_stay_wrong_forward": 72, "before_exit_early_stop": 72,
                        "far_early_stop": 48, "passed_continue_forward": 24,
                        "passed_stay_stop": 24, "passed_stay_forward": 24,
                        "unique_solvable_correct": 216}
OFFLINE_TRAIN_DENOMINATORS = {"train_before_pairs_total": 24, "train_far_pairs_total": 24,
                              "train_passed_exit_total": 24,
                              "last32_before_exit_greedy_total": 599}
OFFLINE_TRAIN_LIMITS = {"train_before_pairs_correct": 24, "train_far_pairs_correct": 24,
                        "train_passed_exit_correct": 24,
                        "last32_before_exit_greedy_correct": 599}
OFFLINE_ARMS = {"0851": ("A", "B", "C"), "contrast": ("A", "B", "D", "E")}
OFFLINE_CACHE_SHA256 = "202c61cc2d2eebdb5498a8720e1001be8750e4f247067d7731a7502db6796e3b"


def _offline_outputs(variant):
    arms = OFFLINE_ARMS[variant]
    return (*[f"{arm}.pt" for arm in arms], "weights.json", "batches.jsonl", "joint_cache.pt",
            "joint_cache_index.json", *[f"scores_{arm}.npy" for arm in arms],
            "request_results.json", "metrics.json", "report.md")



def _validate_offline_training(training, where, arms):
    if not isinstance(training, dict) or set(training) != set(arms):
        raise ValueError(f"离线门前训练回执 {where} 缺臂训练指标")
    for arm in arms:
        item = training[arm]
        if not isinstance(item, dict):
            raise ValueError(f"离线门前训练回执 {where} 缺 {arm} 训练指标")
        for key, expected in OFFLINE_TRAIN_DENOMINATORS.items():
            if type(item.get(key)) is not int or item[key] != expected:
                raise ValueError(f"离线门前训练回执 {where} 训练分母不符: {arm}.{key}")
        for key, limit in OFFLINE_TRAIN_LIMITS.items():
            if type(item.get(key)) is not int or not 0 <= item[key] <= limit:
                raise ValueError(f"离线门前训练回执 {where} 训练指标不符: {arm}.{key}")
        resolved = item.get("train_distribution_resolved")
        expected_resolved = (item["train_before_pairs_correct"] == 24
                             and item["train_far_pairs_correct"] == 24
                             and item["train_passed_exit_correct"] == 24)
        if type(resolved) is not bool or resolved is not expected_resolved:
            raise ValueError(f"离线门前训练回执 {where} 训练解决标记不符: {arm}")


def _validate_offline_metrics(metrics, where, arms):
    if not isinstance(metrics, dict) or set(metrics) != set(arms):
        raise ValueError(f"离线门前训练回执 {where} 缺臂指标")
    for arm in arms:
        item = metrics[arm]
        if not isinstance(item, dict):
            raise ValueError(f"离线门前训练回执 {where} 缺 {arm} 指标")
        for key, expected in OFFLINE_DENOMINATORS.items():
            if type(item.get(key)) is not int or item[key] != expected:
                raise ValueError(f"离线门前训练回执 {where} 分母不符: {arm}.{key}")
        for key, limit in OFFLINE_COUNT_LIMITS.items():
            if type(item.get(key)) is not int or not 0 <= item[key] <= limit:
                raise ValueError(f"离线门前训练回执 {where} 指标不符: {arm}.{key}")


def validate_offline_receipt(run_dir, receipt, variant="0851"):
    if variant not in OFFLINE_ARMS:
        raise ValueError("离线门前训练回执变体未知")
    arms_expected = OFFLINE_ARMS[variant]
    if (not isinstance(receipt, dict) or receipt.get("schema") != "uavrgb.doorway_offline.receipt.v1"
            or type(receipt.get("seed")) is not int or receipt["seed"] != 421
            or type(receipt.get("episode")) is not int or receipt["episode"] != 0
            or type(receipt.get("updates")) is not int or receipt["updates"] != 192
            or type(receipt.get("steps")) is not int or receipt["steps"] != 192):
        raise ValueError("离线门前训练回执与模式、种子、回合或步数不符")
    if variant == "0851":
        if receipt.get("variant", "0851") != "0851" or receipt.get("valid_pairs_total_c") != 17696:
            raise ValueError("离线门前训练回执与 0851 模式或配对数不符")
    else:
        weight = receipt.get("contrast_weight")
        if (receipt.get("variant") != "contrast" or isinstance(weight, bool)
                or not isinstance(weight, (int, float)) or float(weight) != 1.0
                or type(receipt.get("valid_pairs_total_d")) is not int or receipt["valid_pairs_total_d"] < 0
                or type(receipt.get("valid_pairs_total_e")) is not int or receipt["valid_pairs_total_e"] < 0):
            raise ValueError("离线门前训练回执与 contrast 配置或配对数不符")
    arms = receipt.get("arms")
    if not isinstance(arms, dict) or set(arms) != set(arms_expected):
        raise ValueError("离线门前训练回执缺臂")
    initials = set()
    for arm in arms_expected:
        info = arms[arm]
        checkpoint = run_dir / f"{arm}.pt"
        if (not isinstance(info, dict) or info.get("checkpoint") != str(checkpoint)
                or not checkpoint.is_file()
                or info.get("model_sha256") != sha256(checkpoint.read_bytes()).hexdigest()
                or not isinstance(info.get("initial_digest"), str) or not info["initial_digest"]
                or not isinstance(info.get("final_digest"), str)
                or info["final_digest"] == info["initial_digest"]
                or type(info.get("updates")) is not int or info["updates"] != 192):
            raise ValueError(f"离线门前训练回执与 {arm} 权重或摘要不符")
        initials.add(info["initial_digest"])
    if len(initials) != 1:
        raise ValueError("离线门前训练回执各臂初值不同")
    expected = "6167e50e4ce552e5df562aba6e756525e74844721dbea1b6f35eec0591e39afa"
    if receipt.get("a_matches_expected") is not True or receipt.get("expected_a_final") != expected or arms["A"]["final_digest"] != expected:
        raise ValueError("离线门前训练回执 A 臂未复现 1256 BC")
    if variant == "contrast":
        expected_b = "c9e66dde17b2672f15c6e5f1e6d26c6aaf4fb84c5ccaf4c0c36f158ae3c8ce41"
        if (receipt.get("b_matches_expected") is not True or receipt.get("expected_b_final") != expected_b
                or arms["B"]["final_digest"] != expected_b):
            raise ValueError("离线门前训练回执 B 臂未复现 0851")
    ref = receipt.get("A_reference_check")
    if not isinstance(ref, dict) or ref.get("actions_exact") is not True or ref.get("action_mismatches") != 0:
        raise ValueError("离线门前训练回执 A 臂对 0831 BC_240 动作未完全一致")
    sources = receipt.get("sources")
    if not isinstance(sources, dict):
        raise ValueError("离线门前训练回执缺少 sources")
    if variant == "contrast":
        if sources.get("frozen_cache_sha256") != OFFLINE_CACHE_SHA256:
            raise ValueError("离线门前训练回执冻结缓存摘要不符")
        source_cache = sources.get("frozen_cache")
        if not isinstance(source_cache, str) or not source_cache:
            raise ValueError("离线门前训练回执缺少冻结缓存路径")
        for cache_file in (run_dir / "joint_cache.pt", Path(source_cache)):
            if not cache_file.is_file() or sha256(cache_file.read_bytes()).hexdigest() != OFFLINE_CACHE_SHA256:
                raise ValueError("离线门前训练回执冻结缓存实际文件摘要不符")
    _validate_offline_metrics(receipt.get("metrics"), "回执", arms_expected)
    missing = []
    for name in _offline_outputs(variant):
        path = run_dir / name
        if not path.is_file() or path.stat().st_size == 0:
            missing.append(name)
    if missing:
        raise ValueError("离线门前训练回执缺少目标文件: " + ", ".join(missing))
    metrics = json.loads((run_dir / "metrics.json").read_bytes())
    _validate_offline_metrics(metrics.get("models"), "metrics.json", arms_expected)
    if metrics.get("models") != receipt.get("metrics"):
        raise ValueError("离线门前训练回执指标与 metrics.json 不一致")
    if variant == "contrast":
        receipt_tm = receipt.get("training_metrics")
        _validate_offline_training(receipt_tm, "回执", arms_expected)
        metrics_tm = metrics.get("training_metrics")
        _validate_offline_training(metrics_tm, "metrics.json", arms_expected)
        if metrics_tm != receipt_tm:
            raise ValueError("离线门前训练回执训练指标与 metrics.json 不一致")
    return receipt


def run_stage_doorway_offline(run_dir, env):
    variant = env.get("UAVRGB_OFFLINE_VARIANT", "0851")
    command = [_paths()["py_vlm"], "-m", DOORWAY_MODULES["doorway_offline"], str(run_dir)]
    _run_cmd(command, dict(env, CUDA_VISIBLE_DEVICES=env["UAVRGB_GPU_TRAIN"]))
    receipt = json.loads((run_dir / "offline.json").read_bytes())
    return validate_offline_receipt(run_dir, receipt, variant)


def run_stage_doorway_transfer(run_dir, env):
    command = [_paths()["py_vlm"], "-m", DOORWAY_MODULES["doorway_transfer"], run_dir]
    _run_cmd(command, dict(env, CUDA_VISIBLE_DEVICES=env["UAVRGB_GPU_TRAIN"]))
    receipt = json.loads((run_dir / "transfer.json").read_bytes())
    mode = env["UAVRGB_TRANSFER"]
    if (not isinstance(receipt, dict) or receipt.get("mode") != mode
            or type(receipt.get("seed")) is not int or receipt["seed"] != 421):
        raise ValueError("门洞迁移回执与指定模式或种子不符")
    batches = receipt.get("batches")
    if type(batches) is not int or (mode == "probe" and batches != 0) or (mode == "pilot" and batches <= 0):
        raise ValueError("门洞迁移回执的批次数不符，probe 只能为 0，pilot 必须为正整数")
    return receipt


# 模式 -> 要跑的阶段。用 lambda 包一层，测试给阶段函数打桩时这里取到的是替身。
RUNNERS = {
    "locator": lambda run_dir, env: run_stage_locator(run_dir, env),
    "compass": lambda run_dir, env: run_stage_compass(run_dir, env),
    "direct_vln": lambda run_dir, env: run_stage_direct_vln(run_dir, env),
    "doorway": run_stage_doorway,
    "doorway_transfer": run_stage_doorway_transfer,
    "doorway_offline": run_stage_doorway_offline,
    "s1_subgoal": lambda run_dir, env: run_stage_s1(run_dir, env, g0_mode="subgoal"),
    "s1_direct": lambda run_dir, env: run_stage_s1(run_dir, env, g0_mode="direct"),
    "g3_vlm": lambda run_dir, env: run_stage_g3_vlm(run_dir, env, Path(os.environ["UAVRGB_STUDENT_CKPT"].strip())),
}


def _execute(mode, run_dir):
    started = time.time()
    summary = {"schema": "uavrgb.unified_train_summary.v1", "mode": mode, "run_dir": str(run_dir)}
    summary[mode] = RUNNERS[mode](run_dir, _base_env())
    if mode not in DOORWAY_MODULES:
        summary["video_gallery"] = build_video_gallery(run_dir)
    summary["elapsed_s"] = round(time.time() - started, 2)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return summary["elapsed_s"]


def main(argv=None):
    check_only, mode, run_dir = _load_config(sys.argv[1:] if argv is None else list(argv))
    _preflight(mode)
    _print_config(mode, run_dir)
    if check_only:
        if mode in DOORWAY_MODULES:
            _run_cmd([_paths()["py_vlm"], "-m", DOORWAY_MODULES[mode], "--check"],
                     dict(_base_env(), CUDA_VISIBLE_DEVICES=""))
        print("[train.py] --check 通过，没有启动任何阶段。", flush=True)
        return 0

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run.pid").write_text(f"{os.getpid()}\n")
    (run_dir / "run_config.json").write_text(
        json.dumps({name: os.environ.get(name, "") for name in ENV_REGISTRY}, indent=2, ensure_ascii=False) + "\n")
    finished = "%Y-%m-%dT%H:%M:%S%z"
    try:
        elapsed = _execute(mode, run_dir)
    except Exception as exc:
        (run_dir / "DONE").write_text(f"rc=1 failed_at={time.strftime(finished)} error={type(exc).__name__}: {exc}\n")
        raise
    (run_dir / "DONE").write_text(f"rc=0 finished_at={time.strftime(finished)} elapsed_s={elapsed}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
