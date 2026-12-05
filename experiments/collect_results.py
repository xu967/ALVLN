#!/usr/bin/env python3
"""Collect experiment outputs into machine-readable RESULTS.json files.

Reads only aggregate metrics; per-episode rows stay in the data directories.
Missing inputs set status=partial instead of inventing numbers.

Usage:
  python3 -I experiments/collect_results.py [--line A|B|C|D]
"""
import argparse
import glob
import json
import math
import os
import subprocess

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = "/root/rivermind-data/uav_rgb"
EXP = os.path.join(REPO, "experiments")
LINES = {
    "A": os.path.join(EXP, "alvln-next-gen-20261205-A"),
    "B": os.path.join(EXP, "alvln-next-gen-20261205-B"),
    "C": os.path.join(EXP, "alvln-next-gen-20261205-C"),
    "D": os.path.join(EXP, "alvln-next-gen-20261205-D"),
    "E": os.path.join(EXP, "alvln-next-gen-20261205-E"),
    "F": os.path.join(EXP, "alvln-next-gen-20261205-F"),
}
DATA_DIR = {
    "A": os.path.join(DATA, "exp-alvln-nextgen-20261205-A"),
    "B": os.path.join(DATA, "exp-alvln-nextgen-20261205-B"),
    "C": os.path.join(DATA, "exp-alvln-nextgen-20261205-C"),
    "D": os.path.join(DATA, "exp-alvln-nextgen-20261205-D"),
    "E": os.path.join(DATA, "exp-alvln-nextgen-20261205-E"),
    "F": os.path.join(DATA, "exp-alvln-nextgen-20261205-F"),
}


def load(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path) as handle:
        text = handle.read()
    start = text.find("{")
    if start > 0:
        text = text[start:]
    return json.loads(text)


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "-C", REPO, "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None


def small_conditions(path):
    data = load(path)
    if not data:
        return None
    return {c: {k: v[k] for k in ("episodes", "frames", "changed_steps", "changed_rate",
                                  "left_rate", "right_rate", "forward_rate", "stop_rate",
                                  "turn_frames", "toward_rate", "away_rate",
                                  "turn_bias_right_minus_left", "accuracy_vs_expert")}
            for c, v in data.get("conditions", {}).items()}


def paired_toward(path):
    """Per-episode toward-rate difference against the true instruction, sign test."""
    data = load(path)
    if not data:
        return None
    base = {r["episode_id"]: r for r in data["conditions"]["true"]["per_episode"]}
    out = {}
    for cond, value in data["conditions"].items():
        if cond == "true":
            continue
        diffs = []
        wins = losses = 0
        for row in value["per_episode"]:
            b = base.get(row["episode_id"])
            if not b or row["turn_frames"] == 0 or b["turn_frames"] == 0:
                continue
            a_rate = row["toward_steps"] / row["turn_frames"]
            b_rate = b["toward_steps"] / b["turn_frames"]
            diffs.append(a_rate - b_rate)
            wins += int(a_rate > b_rate)
            losses += int(a_rate < b_rate)
        n = wins + losses
        if n == 0:
            p = None
        else:
            k = min(wins, losses)
            p = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
        out[cond] = {
            "episodes": len(diffs),
            "mean_toward_delta": round(sum(diffs) / len(diffs), 6) if diffs else None,
            "wins": wins,
            "losses": losses,
            "ties": len(diffs) - n,
            "sign_test_p": None if p is None else round(p, 8),
        }
    return out


def group_means(path):
    data = load(path)
    if not data:
        return None
    out = {}
    for group, s in data.get("groups", {}).items():
        out[group] = {k: v["mean"] for k, v in s.items() if isinstance(v, dict)}
        out[group]["runs"] = s.get("runs")
        out[group]["episodes_per_run"] = s.get("episodes_per_run")
    return out


def offline_eval(run_dir):
    report = load(os.path.join(run_dir, "eval", "report.json"))
    if not report:
        return None
    keep = ("episodes", "loss", "accuracy", "macro_f1", "stop_precision",
            "stop_recall", "final_step_stop_rate", "steps")
    return {split: {k: report[split].get(k) for k in keep}
            for split in ("val_seen", "val_unseen") if split in report}


def stop_summary(path):
    data = load(path)
    if not data:
        return None
    out = {}
    for split, s in data.get("splits", {}).items():
        best = min(s.get("sweep", []), key=lambda r: -r["f1"]) if s.get("sweep") else None
        out[split] = {
            "episodes": s.get("episodes"),
            "frames": s.get("frames"),
            "stop_prob_auc_arrival": s.get("stop_prob_auc_arrival"),
            "argmax_stop": s.get("argmax_stop"),
            "best_f1_threshold": best["threshold"] if best else None,
            "best_f1": best["f1"] if best else None,
            "sweep": s.get("sweep"),
        }
    return out


def base(line, status, metrics, artifacts, limitations, resources=None, reproduce=None):
    cfg = load(os.path.join(LINES[line], "config.json"), {})
    return {
        "schema": "alvln.next_gen.results.v1",
        "line": cfg.get("line", line),
        "status": status,
        "date": "2026-12-05",
        "branch": cfg.get("branch"),
        "source_commit": git_commit(),
        "config": cfg,
        "metrics": metrics,
        "artifacts": artifacts,
        "resources": resources,
        "reproduce": reproduce,
        "limitations": limitations,
    }


def build_a():
    models = ["v1", "v2", "v3", "v4", "v5", "v6"]
    fixed = {}
    for m in models:
        path = os.path.join(DATA_DIR["A"], f"frame_cf_{m}.json")
        value = small_conditions(path)
        if value:
            fixed[m] = {"conditions": value, "paired_vs_true": paired_toward(path)}
    closed = group_means(os.path.join(DATA_DIR["A"], "closed_loop.json"))
    path_report = load(os.path.join(DATA_DIR["A"], "instruction_path.json"))
    path = None
    if path_report:
        path = {mode: {k: v for k, v in value.items() if k != "per_row"}
                for mode, value in path_report.get("groups", {}).items()}
    status = "completed" if fixed and closed and path else (
        "partial" if fixed or closed else "running")
    metrics = {"fixed_frames": fixed, "closed_loop": closed, "path": path}
    artifacts = {
        "fixed_frame_reports": sorted(glob.glob(os.path.join(DATA_DIR["A"], "frame_cf_*.json"))),
        "closed_loop_predictions": sorted(glob.glob(os.path.join(DATA_DIR["A"], "cl_A_*.jsonl"))),
        "path_analysis": os.path.join(DATA_DIR["A"], "instruction_path.json"),
        "frame_source": "/root/rivermind-data/uav_rgb/airvln-smoke/frames_scene3",
    }
    limitations = [
        "closed-loop path uses 5 scene-3 episodes that have both partner and opposite controls",
        "single closed-loop run is not reproducible; means over 3 repeats, never best-of",
        "empty condition is scored against the true goal for reference only",
    ]
    resources = {
        "fixed_frames": {"episodes": 29, "frames": 2123, "models": 6},
        "closed_loop": {"episodes": 5, "conditions": 4, "repeats": 3,
                        "simulator": "AirSim env_3, port 41451, serialized"},
        "gpu": "RTX 4080 SUPER 32 GB, shared with training",
    }
    reproduce = [
        "python3 -I tools/frame_counterfactual.py --frames .../frames_scene3 --gt ... "
        "--scene 3 --ckpt .../best.pt --out frame_cf_v1.json",
        "python3 -I tools/airvln_adapter.py --backend airsim --split val_seen --scene 3 "
        "--policy model --instruction-mode true --require-control both --out cl_A_true_r1.jsonl",
        "python3 -I tools/closed_loop_analysis.py --gt ... --scene 3 --preds ... --out closed_loop.json",
        "python3 -I tools/instruction_path_analysis.py --gt ... --scene 3 --preds ... --out instruction_path.json",
    ]
    return base("A", status, metrics, artifacts, limitations, resources, reproduce)


def build_b():
    models = ["v1", "v2", "v3", "v4", "v5", "v6"]
    offline = {}
    for m in models:
        value = stop_summary(os.path.join(DATA_DIR["B"], f"stop_{m}.json"))
        if value:
            offline[m] = value
    closed = group_means(os.path.join(DATA_DIR["B"], "closed_loop.json"))
    status = "completed" if offline and closed else ("partial" if offline else "running")
    metrics = {"offline_stop": offline, "closed_loop": closed}
    artifacts = {
        "stop_reports": sorted(glob.glob(os.path.join(DATA_DIR["B"], "stop_*.json"))),
        "closed_loop_predictions": sorted(glob.glob(os.path.join(DATA_DIR["B"], "cl_*.jsonl"))),
        "step_logs": sorted(glob.glob(os.path.join(DATA_DIR["B"], "steps_*.jsonl"))),
    }
    limitations = [
        "offline early stop is measured on the expert path, not on the policy's own states",
        "the independent STOP head is not used by the argmax closed-loop baseline",
        "wrong-goal stop uses the same-start farthest-goal partner as the other goal",
    ]
    resources = {
        "offline": {"models": 6, "val_seen_episodes": 63, "val_unseen_episodes": 37},
        "closed_loop": {"episodes": 29, "groups": 4, "repeats": 3,
                        "simulator": "AirSim env_3, port 41451, serialized"},
    }
    reproduce = [
        "ALVLN_OUT=... ALVLN_TEXT_FILE=text.npy python3 -I tools/stop_diagnosis.py "
        "--ckpt .../best.pt --out stop_v1.json",
        "python3 -I tools/closed_loop_analysis.py --gt ... --scene 3 --preds ... --out closed_loop.json",
        "python3 -I tools/airvln_adapter.py --backend airsim --split val_seen --scene 3 "
        "--policy model --stop-threshold 0.01 --out cl_v1t_r1.jsonl",
    ]
    return base("B", status, metrics, artifacts, limitations, resources, reproduce)


def build_c():
    arms = {}
    for i in range(1, 5):
        arm = f"C{i}"
        run_dir = os.path.join(DATA, f"alvln-nextgen-20261205-{arm}")
        entry = {"run_dir": run_dir,
                 "offline": offline_eval(run_dir),
                 "stop_offline": stop_summary(os.path.join(DATA_DIR["C"], f"stop_{arm}.json"))}
        if entry["offline"] or entry["stop_offline"]:
            arms[arm] = entry
    closed = group_means(os.path.join(DATA_DIR["C"], "closed_loop.json"))
    if closed:
        for arm, value in arms.items():
            value["closed_loop"] = closed.get(f"cl_{arm}")
    complete = closed and len(arms) == 4 and all(
        closed.get(f"cl_{arm}", {}).get("runs", 0) >= 3 for arm in arms)
    status = "completed" if complete else ("partial" if arms else "running")
    metrics = {"arms": arms}
    artifacts = {
        "run_dirs": [os.path.join(DATA, f"alvln-nextgen-20261205-C{i}") for i in range(1, 5)],
        "closed_loop_predictions": sorted(glob.glob(os.path.join(DATA_DIR["C"], "cl_C*_r*.jsonl"))),
    }
    limitations = [
        "model selection uses val_seen single-step accuracy, not closed-loop success",
        "one seed only; arm differences below seed noise are not interpretable",
        "C1 has no STOP-head loss, so its stop precision/recall are untrained diagnostics",
    ]
    resources = {
        "training": {"processes": 4, "threads_per_process": 4, "epochs": 30,
                     "wall_time_s": 351, "started": "2026-12-05T21:26:34+08:00",
                     "finished": "2026-12-05T21:32:25+08:00"},
        "closed_loop": {"episodes": 29, "arms": 4, "repeats": 3,
                        "simulator": "AirSim env_3, port 41451, serialized"},
    }
    reproduce = [
        "env ALVLN_OUT=... ALVLN_AUX=0 ALVLN_CF=0 ALVLN_W_STOP=0.0 ALVLN_EPOCHS=30 "
        "ALVLN_SELECT=acc ALVLN_SEED=20261205 python3 -I tools/offline_baseline.py train",
        "python3 -I tools/airvln_adapter.py --backend airsim --split val_seen --scene 3 "
        "--policy model --ckpt .../best.pt --out cl_C1_r1.jsonl",
        "python3 -I tools/closed_loop_analysis.py --gt ... --scene 3 --preds ... --out closed_loop.json",
    ]
    return base("C", status, metrics, artifacts, limitations, resources, reproduce)


def build_d():
    run_dir = os.path.join(DATA, "alvln-nextgen-20261205-D")
    capture = load(os.path.join(DATA_DIR["D"], "capture_dagger1.json"))
    build_meta = load(os.path.join(run_dir, "dagger_meta.json"))
    train_log = os.path.join(run_dir, "train.log")
    last_epoch = None
    if os.path.exists(train_log):
        for line in open(train_log):
            if "epoch" in line:
                last_epoch = line.strip()
    closed = group_means(os.path.join(DATA_DIR["D"], "closed_loop.json"))
    status = "completed" if closed and build_meta else ("partial" if capture else "running")
    metrics = {
        "capture": capture,
        "dagger_data": build_meta,
        "train_last_epoch": last_epoch,
        "offline": offline_eval(run_dir),
        "closed_loop": closed,
    }
    artifacts = {
        "run_dir": run_dir,
        "frames": os.path.join(DATA_DIR["D"], "frames_dagger1"),
        "step_log": os.path.join(DATA_DIR["D"], "steps_dagger1.jsonl"),
        "closed_loop_predictions": sorted(glob.glob(os.path.join(DATA_DIR["D"], "cl_D_r*.jsonl"))),
        "baseline_predictions": sorted(glob.glob(
            os.path.join(DATA, "airvln-smoke", "cl_v1_r*.jsonl"))),
    }
    limitations = [
        "one DAgger round only; no iteration to convergence",
        "expert labels come from a geometric controller that uses goal coordinates at training time only",
        "baseline and DAgger runs use the same 29 scene-3 episodes, 3 repeats each",
    ]
    resources = {
        "capture": {"episodes": 29, "steps": 2312, "frames_dir_mb": 150,
                    "simulator": "AirSim env_3, port 41451"},
        "training": {"epochs": 3, "wall_time_s": 28, "threads": 4},
        "closed_loop": {"episodes": 29, "repeats": 3},
    }
    reproduce = [
        "python3 -I tools/airvln_adapter.py --backend airsim --split val_seen --scene 3 "
        "--policy model --save-frames frames_dagger1 --step-log steps_dagger1.jsonl",
        "python3 -I tools/dagger_build.py --steps steps_dagger1.jsonl --frames frames_dagger1 "
        "--gt ... --base-run ... --out-run ... --tag dagger1",
        "env ALVLN_OUT=... ALVLN_INIT_CKPT=... ALVLN_EPOCHS=3 ALVLN_LR=1e-4 "
        "ALVLN_AUX=0 ALVLN_CF=0 python3 -I tools/offline_baseline.py train",
    ]
    return base("D", status, metrics, artifacts, limitations, resources, reproduce)


def build_e():
    baselines = group_means(os.path.join(DATA_DIR["E"], "closed_loop.json"))
    probes = {}
    for model in ("v1", "v5", "c3"):
        data = load(os.path.join(DATA_DIR["E"], f"probe_{model}.json"))
        if data:
            probes[model] = {"episodes": data.get("episodes"), "frames": data.get("frames"),
                             "folds": data.get("folds"), "probes": data.get("probes")}
    status = "completed" if baselines and len(probes) == 3 else (
        "partial" if baselines or probes else "running")
    metrics = {"baselines": baselines, "probes": probes}
    artifacts = {
        "baseline_predictions": sorted(glob.glob(os.path.join(DATA_DIR["E"], "*_r*.jsonl"))),
        "probe_reports": sorted(glob.glob(os.path.join(DATA_DIR["E"], "probe_*.json"))),
    }
    resources = {
        "baselines": {"episodes": 29, "policies": 3, "repeats": 3,
                      "simulator": "AirSim env_3, port 41451, serialized"},
        "probes": {"episodes": 73, "frames": 9906, "folds": 5, "models": 3},
    }
    reproduce = [
        "python3 -I tools/airvln_adapter.py --backend airsim --split val_seen --scene 3 "
        "--policy oracle --max-steps 500 --out oracle_r1.jsonl --score",
        "python3 -I tools/airvln_adapter.py --backend airsim --split val_seen --scene 3 "
        "--policy forward --max-steps 200 --out forward_r1.jsonl --score",
        "ALVLN_OUT=... python3 -I tools/state_probe.py --ckpt .../best.pt "
        "--splits val_seen,val_unseen --out probe_v1.json",
    ]
    limitations = [
        "oracle uses goal coordinates and is a diagnostic ceiling, not a deployable model",
        "forward/random have no STOP action and a 200-step cap, below the model's 500 steps",
        "probes are linear on the final layer only; no per-layer or nonlinear probe",
    ]
    return base("E", status, metrics, artifacts, limitations, resources, reproduce)


def build_f():
    per_scene = {}
    for path in sorted(glob.glob(os.path.join(DATA_DIR["F"], "analysis_*.json"))):
        name = os.path.basename(path)[len("analysis_"):-len(".json")]
        data = load(path)
        if not data:
            continue
        per_scene[name] = group_means(path)
    # Weighted aggregate across scenes, per model and split.
    aggregate = {}
    for key, groups in per_scene.items():
        split = "val_unseen" if key.startswith("val_unseen") else "val_seen"
        for group, value in (groups or {}).items():
            model = group.split("_s")[0].replace("cl_", "")
            entry = aggregate.setdefault(f"{split}:{model}", {"episodes": 0,
                                                               "sr_sum": 0.0, "ne_sum": 0.0})
            n = value.get("episodes_per_run") or 0
            entry["episodes"] += n
            entry["sr_sum"] += value.get("sr", 0.0) * n
            entry["ne_sum"] += value.get("ne", 0.0) * n
    agg = {}
    for key, value in aggregate.items():
        n = max(value["episodes"], 1)
        agg[key] = {"episodes": value["episodes"],
                    "sr_weighted": round(value["sr_sum"] / n, 6),
                    "ne_weighted": round(value["ne_sum"] / n, 4)}
    status = "completed" if os.path.exists(os.path.join(DATA_DIR["F"], "CROSS_DONE")) else (
        "partial" if per_scene else "running")
    metrics = {"per_scene": per_scene, "aggregate": agg}
    artifacts = {
        "predictions": sorted(glob.glob(os.path.join(DATA_DIR["F"], "cl_*.jsonl"))),
        "analysis": sorted(glob.glob(os.path.join(DATA_DIR["F"], "analysis_*.json"))),
    }
    resources = {
        "scenes": {"val_seen": [10, 12, 5], "val_unseen": [13, 24]},
        "models": 2, "repeats": 2, "simulator": "AirSim, one scene at a time, port 41451",
    }
    reproduce = [
        "python3 -I tools/airvln_adapter.py --backend airsim --split val_seen --scene 10 "
        "--policy model --ckpt .../best.pt --out cl_v5_s10_r1.jsonl --score",
        "python3 -I tools/closed_loop_analysis.py --gt ... --scene 10 --preds ... --out analysis.json",
    ]
    limitations = [
        "only 3 of 8 val_seen scenes and 2 of 5 val_unseen scenes",
        "two repeats per model per scene; scene-level SR noise is not resolved",
        "val_unseen scenes were never used for model selection but also never inspected",
    ]
    return base("F", status, metrics, artifacts, limitations, resources, reproduce)


BUILDERS = {"A": build_a, "B": build_b, "C": build_c, "D": build_d,
            "E": build_e, "F": build_f}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--line", choices=sorted(BUILDERS), default=None)
    args = parser.parse_args()
    for line in ([args.line] if args.line else sorted(BUILDERS)):
        report = BUILDERS[line]()
        path = os.path.join(LINES[line], "RESULTS.json")
        with open(path, "w") as handle:
            json.dump(report, handle, indent=2)
        print(f"{line}: {report['status']} -> {path}")


if __name__ == "__main__":
    main()
