#!/usr/bin/env python3
"""DirectVLN 多模型并行 3DGS+CF-SITL 闭环评测与五类物理失败归因入口。

运行方式（仓库根，vlm-venv 含 torch + transformers + gsplat）：
  PY=/root/rivermind-data/uav_rgb/envs/vlm-venv/bin/python
  $PY tools/eval_direct_vln_suite.py --suite-dir <ablation_suite_dir> --out <closed_loop_dir>

为什么并行跑：RTX 4080 SUPER 有 32 GiB 显存，单个 3DGS+CLIP 闭环进程峰值约 1.6 GiB；
默认 4 个 worker 并行执行独立评测子任务，不修改任何策略参数、步长或物理窗口。
严禁触碰 final 封存航线（skip=70）。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

# ====================================================================== 配置区
DATA_ROOT = "/root/rivermind-data/uav_rgb"
SCENE_DIR = DATA_ROOT + "/3dgs-scenes"
PAIRS_DIR = DATA_ROOT + "/datasets/same-start-pairs-v2"
CF_SITL_PROC = DATA_ROOT + "/tmp/build-cf-sitl/cf_sitl_proc"
GSPLAT_EXT_DIR = DATA_ROOT + "/torch-cache/extensions-sm75-20261109"
EVAL_WORKERS = int(os.environ.get("UAVRGB_DIRECT_EVAL_WORKERS", "5"))   # 5 进程约占 8 GiB 显存与 10 核 CPU
EVAL_SEED = 0
VIDEOS_PER_TASK = 2                                                     # 每组保留前 2 条四格对比视频

TRAIN_APARTMENTS = ("sage3d_840139", "sage3d_841012", "sage3d_841150")
VAL_APARTMENT = "sage3d_839992"
TEST_APARTMENTS = ("sage3d_840139", "sage3d_841012", "sage3d_839992")
ALL_DEV_APARTMENTS = ("sage3d_839992", "sage3d_840139", "sage3d_841012", "sage3d_841150")
ZERO_SHOT_APARTMENTS = ("sage3d_840865", "sage3d_841980", "sage3d_839934")
# ==============================================================================

REPO_ROOT = Path(__file__).resolve().parents[1]


def _utc_now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _scene_flags(names: tuple[str, ...], root: str = SCENE_DIR) -> list[str]:
    flags = []
    for name in names:
        flags.extend(["--scene", f"{root}/{name}/scene.json"])
    return flags


def build_eval_benchmarks() -> dict[str, list[str]]:
    """定义四类严禁触碰 final 的闭环评测集 + 语言反事实集。"""
    return {
        # 1. 历史失败单集复测（task-73：sage3d_839992/tr_1_0，旧版原地摆头 40 次 SR=0）
        "task73_retest": [
            "--scene", f"{SCENE_DIR}/{VAL_APARTMENT}/scene.json",
            "--split", "train", "--limit", "1", "--seed", "0", "--videos", "1",
        ],
        # 2. 未见公寓验证集闭环（sage3d_839992 全部 15 条开发集航线）
        "val_unseen_apt": [
            "--scene", f"{SCENE_DIR}/{VAL_APARTMENT}/scene.json",
            "--split", "train", "--limit", "15", "--seed", "201", "--videos", str(VIDEOS_PER_TASK),
        ],
        # 3. 已见公寓的未见新航线（跳过训练/DAgger 用过的前 25 条，每公寓取 5 条共 15 集）
        "fresh_unseen_routes": [
            *_scene_flags(TRAIN_APARTMENTS),
            "--split", "train", "--skip", "25", "--limit", "5", "--seed", str(EVAL_SEED),
            "--videos", "1",
        ],
        # 4. SAGE 官方未见指令与未见轨迹测试集（共 13 集）
        "sage_test_unseen": [
            *_scene_flags(TEST_APARTMENTS),
            "--split", "test_Instruction_Unseen", "--split", "test_Trajectory_Unseen",
            "--seed", str(EVAL_SEED), "--videos", "1",
        ],
        # 5. 同起点异目标配对集（直接检验目的性与语言驱动决策：每公寓 2 对共 12 集）
        "same_start_pairs": [
            *_scene_flags(TRAIN_APARTMENTS, root=PAIRS_DIR),
            "--limit", "4", "--seed", str(EVAL_SEED), "--videos", "2",
        ],
    }


def build_extended_benchmarks() -> dict[str, list[str]]:
    """扩展验证集：4 公寓 20 对（40 集）大样本同起点任务对 + 后 3 个完全零样本新公寓（21 集）。"""
    return {
        "pairs_20": [
            *_scene_flags(ALL_DEV_APARTMENTS, root=PAIRS_DIR),
            "--limit", "10", "--seed", str(EVAL_SEED), "--videos", "0",
        ],
        "unseen_3apts": [
            *_scene_flags(ZERO_SHOT_APARTMENTS),
            "--limit", "8", "--seed", str(EVAL_SEED), "--videos", "1",
        ],
    }


def classify_episode_outcome(row: dict) -> str:
    """将每集闭环轨迹归入互斥的五类物理结果，用于单因素根因消融验证。"""
    if bool(row.get("success")):
        return "Success"
    if bool(row.get("collision")):
        return "Collision_or_OffCourse"
    if bool(row.get("stopped")):
        return "Premature_Stop"
    if bool(row.get("oracle_success")):
        return "Fly_Past_Missed_Stop"
    path_m = float(row.get("path_m") or 0.0)
    switches_per_m = float(row.get("action_switches_per_m") or 0.0)
    if path_m < 1.2 or switches_per_m > 15.0:
        return "Yaw_Spin_Stall"
    return "Collision_or_OffCourse"


def summarize_failure_modes(episodes_jsonl: Path) -> dict:
    categories = ("Success", "Premature_Stop", "Fly_Past_Missed_Stop", "Yaw_Spin_Stall", "Collision_or_OffCourse")
    counts = {name: 0 for name in categories}
    rows = [json.loads(line) for line in episodes_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    for row in rows:
        counts[classify_episode_outcome(row)] += 1
    total = max(len(rows), 1)
    return {
        "n_episodes": len(rows),
        "counts": counts,
        "rates": {k: round(v / total, 4) for k, v in counts.items()},
    }


def _worker_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONHOME", "PYTHONPATH", "LD_LIBRARY_PATH")}
    env.update({
        "DATA_ROOT": "/root/rivermind-data",
        "CUDA_HOME": "/usr/local/cuda-12.8",
        "CF_SITL_PROC": CF_SITL_PROC,
        "TORCH_EXTENSIONS_DIR": GSPLAT_EXT_DIR,
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
    })
    return env


def _run_single_eval_job(job: tuple[str, str, str, list[str], Path, str]) -> dict:
    arm_name, bench_name, ckpt_path, bench_flags, out_root, cf_mode = job
    out_dir = out_root / arm_name / bench_name
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    log_path = out_root / arm_name / f"{bench_name}.log"
    eval_json = out_dir / "vln_eval.json"

    if not eval_json.is_file():
        cmd = [
            sys.executable, "-m", "sim.3dgs.run_vln",
            "--policy", "direct_dino", "--ckpt", ckpt_path,
            "--width", "640", "--height", "640",
            "--counterfactual", cf_mode,
            "--direct-dino-trace",
            *bench_flags,
            "--out", str(out_dir),
        ]
        with open(log_path, "w", encoding="utf-8") as log_fh:
            res = subprocess.run(cmd, cwd=str(REPO_ROOT), env=_worker_env(),
                                 stdout=log_fh, stderr=subprocess.STDOUT, check=False)
        if res.returncode not in (0, 1) or not eval_json.is_file():
            raise RuntimeError(f"闭环评测失败 {arm_name}/{bench_name} rc={res.returncode}，见 {log_path}")

    doc = json.loads(eval_json.read_text(encoding="utf-8"))
    modes = summarize_failure_modes(out_dir / "episodes.jsonl")
    return {
        "arm": arm_name,
        "benchmark": bench_name,
        "counterfactual": cf_mode,
        "overall": doc["overall"],
        "supplied_goal_metrics": doc.get("supplied_goal_metrics"),
        "paired_supplied_goal_metrics": doc.get("paired_supplied_goal_metrics"),
        "failure_attribution": modes,
        "out_dir": str(out_dir),
    }


def _score_pair_group(out_root: Path, arm_names: list[str], group_name: str, out_file: str) -> dict[str, str]:
    pair_dirs = [str(out_root / arm / group_name) for arm in arm_names
                 if (out_root / arm / group_name / "episodes.jsonl").is_file()]
    if not pair_dirs:
        return {}
    cmd = [sys.executable, "tools/make_same_start_pairs.py", "score", *pair_dirs]
    res = subprocess.run(cmd, cwd=str(REPO_ROOT), env=_worker_env(),
                         capture_output=True, text=True, check=False)
    score_txt = out_root / out_file
    score_txt.write_text(res.stdout + ("\n" + res.stderr if res.stderr else ""), encoding="utf-8")
    return {f"{group_name}_score_file": str(score_txt), f"{group_name}_score_table": res.stdout.strip()}


def _score_same_start_pairs(out_root: Path, arm_names: list[str]) -> dict[str, str]:
    info = _score_pair_group(out_root, arm_names, "same_start_pairs", "same_start_pairs_score.txt")
    info.update(_score_pair_group(out_root, arm_names, "pairs_20", "pairs_20_score.txt"))
    return info


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="DirectVLN 并行 3DGS 闭环评测与归因")
    parser.add_argument("--suite-dir", required=True, help="parallel_ablation 产物根目录")
    parser.add_argument("--out", required=True, help="闭环评测输出目录")
    parser.add_argument("--arms", default="", help="逗号分隔的模型臂；空=suite 下全部含 best.pt 的臂")
    parser.add_argument("--benchmarks", default="", help="逗号分隔的评测集；空=全部 5 组")
    parser.add_argument("--workers", type=int, default=EVAL_WORKERS)
    parser.add_argument("--with-counterfactuals", action="store_true",
                        help="对最后一个模型臂额外加跑 swap 与 zero 语言反事实闭环")
    args = parser.parse_args(argv)

    suite_dir = Path(args.suite_dir).resolve()
    out_root = Path(args.out).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    default_benchmarks = build_eval_benchmarks()
    all_benchmarks = {**default_benchmarks, **build_extended_benchmarks()}
    chosen_bench = ([b.strip() for b in args.benchmarks.split(",") if b.strip()]
                    if args.benchmarks else list(default_benchmarks))
    if args.arms:
        arm_names = [a.strip() for a in args.arms.split(",") if a.strip()]
    else:
        arm_names = sorted(p.parent.name for p in suite_dir.glob("*/best.pt"))
    if not arm_names:
        raise SystemExit(f"在 {suite_dir} 下未找到任何 */best.pt")

    jobs = []
    for arm in arm_names:
        ckpt = str(suite_dir / arm / "best.pt")
        for bname in chosen_bench:
            jobs.append((arm, bname, ckpt, all_benchmarks[bname], out_root, "correct"))

    if args.with_counterfactuals and arm_names:
        cf_val_flags = [
            "--scene", f"{SCENE_DIR}/{VAL_APARTMENT}/scene.json",
            "--split", "train", "--limit", "15", "--seed", "201", "--videos", "1",
        ]
        cf_fresh_flags = [
            *_scene_flags(TRAIN_APARTMENTS),
            "--split", "train", "--skip", "25", "--limit", "5", "--seed", str(EVAL_SEED), "--videos", "1",
        ]
        cf_arms = arm_names[-2:] if len(arm_names) >= 2 else arm_names[-1:]
        for cf_arm in cf_arms:
            cf_ckpt = str(suite_dir / cf_arm / "best.pt")
            jobs.append((cf_arm, "cf_zero_val", cf_ckpt, cf_val_flags, out_root, "zero"))
            jobs.append((cf_arm, "cf_zero_fresh", cf_ckpt, cf_fresh_flags, out_root, "zero"))

    t0 = time.monotonic()
    print(f"[closed-loop] 启动 {len(jobs)} 个闭环评测子任务（并行度={args.workers}）", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        job_results = list(pool.map(_run_single_eval_job, jobs))

    grouped: dict[str, dict] = {arm: {} for arm in arm_names}
    for item in job_results:
        grouped[item["arm"]][item["benchmark"]] = {
            "overall": item["overall"],
            "failure_attribution": item["failure_attribution"],
            "supplied_goal_metrics": item["supplied_goal_metrics"],
            "paired_supplied_goal_metrics": item["paired_supplied_goal_metrics"],
            "out_dir": item["out_dir"],
        }

    pairs_info = _score_same_start_pairs(out_root, arm_names)
    summary = {
        "created_at": _utc_now(),
        "suite_dir": str(suite_dir),
        "out_root": str(out_root),
        "workers": args.workers,
        "wall_seconds": round(time.monotonic() - t0, 2),
        "results": grouped,
        **pairs_info,
    }
    summary_path = out_root / "closed_loop_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_root / "DONE").write_text(f"rc=0 finished_at={_utc_now()}\n", encoding="utf-8")
    print(f"[closed-loop] 全部完成（耗时 {summary['wall_seconds']}s），汇总：{summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
