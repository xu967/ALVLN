#!/usr/bin/env python3
"""实验探针：只读地汇总一个实验目录的状态，或阻塞等它写出 DONE，或找出新完成的实验。

  python3 tools/experiment_probe.py status <实验目录>...                         # JSON：DONE 的 rc/时间、各臂各组的报告数
  python3 tools/experiment_probe.py wait <实验目录> [--timeout-min 360]          # 阻塞到 DONE（或超时），再打印 status
  python3 tools/experiment_probe.py new --since <时间戳文件> [--root <数据根>]     # DONE 比这个文件新的实验目录
  python3 tools/experiment_probe.py --self-check                                # 不碰真实数据的自检

`new` 只报最外层的实验目录：子目录（种子目录）也有 DONE 时，父目录一并处理，不重复触发；
同目录里有 AI_HANDLED 标记的跳过，给定时探针做幂等用。
"""
import argparse
import json
import os
import sys
import time
import tempfile

DEFAULT_ROOT = "/root/rivermind-data/uav_rgb"


def read_done(directory):
    """DONE 文件 -> {"rc", "finished_at", "raw"}；没有 DONE 返回 None。rc 解析不出来就是 None。"""
    path = os.path.join(directory, "DONE")
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8", errors="replace") as f:
        raw = f.read().strip()
    rc = finished = None
    for token in raw.replace(",", " ").split():
        if token.startswith("rc="):
            try:
                rc = int(token[3:])
            except ValueError:
                pass
        elif token.startswith("finished_at="):
            finished = token.split("=", 1)[1]
    return {"rc": rc, "finished_at": finished, "raw": raw}


def reports(directory):
    """<臂>/<组>/vln_eval.json -> [(臂, 组)]。"""
    found = []
    try:
        arms = sorted(os.listdir(directory))
    except OSError:
        return found
    for arm in arms:
        arm_dir = os.path.join(directory, arm)
        if not os.path.isdir(arm_dir):
            continue
        try:
            groups = sorted(os.listdir(arm_dir))
        except OSError:
            continue
        for group in groups:
            if os.path.isfile(os.path.join(arm_dir, group, "vln_eval.json")):
                found.append((arm, group))
    return found


def status(directory):
    """一个实验目录的只读摘要。"""
    found = reports(directory)
    return {"dir": os.path.abspath(directory), "done": read_done(directory),
            "reports": len(found),
            "arms": sorted({arm for arm, _ in found}), "groups": sorted({group for _, group in found})}


def _has_ai_handled(directory, root):
    """这个目录或它的任一上级（不含 root 本身）有没有 AI_HANDLED 标记。"""
    here = os.path.abspath(directory)
    root = os.path.abspath(root)
    while here != root and here.startswith(root):
        if os.path.isfile(os.path.join(here, "AI_HANDLED")):
            return True
        here = os.path.dirname(here)
    return False


def _parent_done_newer(directory, root):
    """上级（到 root 为止）有没有比本单位 DONE 更新的 DONE；有就说明父目录会被单独处理，这个子目录不用再报。"""
    done = os.path.join(directory, "DONE")
    if not os.path.isfile(done):
        return False
    mine = os.path.getmtime(done)
    here = os.path.dirname(os.path.abspath(directory))
    root = os.path.abspath(root)
    while here.startswith(root) and here != root:
        parent_done = os.path.join(here, "DONE")
        if os.path.isfile(parent_done) and os.path.getmtime(parent_done) > mine:
            return True
        here = os.path.dirname(here)
    return False


def _experiment_dirs(root):
    """实验目录：root 下一层的实验目录与种子目录；父目录有 DONE 时也扫它的种子层（父目录可能比新种子旧）。"""
    try:
        names = sorted(os.listdir(root))
    except OSError as exc:
        raise SystemExit(f"experiment_probe: 读不了数据根 {root}: {exc}")
    for name in names:
        directory = os.path.join(root, name)
        if not os.path.isdir(directory):
            continue
        if os.path.isfile(os.path.join(directory, "DONE")):
            yield directory
        try:
            subs = sorted(os.listdir(directory))
        except OSError:
            continue
        for sub in subs:
            candidate = os.path.join(directory, sub)
            if os.path.isdir(candidate) and os.path.isfile(os.path.join(candidate, "DONE")):
                yield candidate


def _report_count(directory):
    """这个目录（含子目录，任意深度）里有多少个 vln_eval.json；用来把门禁之类的普通 DONE 排除掉。"""
    total = 0
    for _, _, files in os.walk(directory):
        total += sum(name == "vln_eval.json" for name in files)
    return total


def find_new(root, since_path):
    """DONE 比 since_path 新、没有 AI_HANDLED、不是「父目录有更新的 DONE」、且真有评估报告的实验目录。

    数据根下的 tmp/check-* 这类目录也会写 DONE（门禁日志），它们没有 vln_eval.json，不当实验报。
    """
    since = os.path.getmtime(since_path) if os.path.isfile(since_path) else 0.0
    found = []
    for directory in _experiment_dirs(root):
        if os.path.getmtime(os.path.join(directory, "DONE")) <= since:
            continue
        if _has_ai_handled(directory, root) or _parent_done_newer(directory, root):
            continue
        if _report_count(directory) == 0:
            continue
        found.append(status(directory))
    return found


def wait(directory, timeout_min, interval_s):
    """阻塞到 DONE 出现或超时；返回 status，超时返回 None。"""
    deadline = time.monotonic() + timeout_min * 60.0
    while time.monotonic() < deadline:
        if read_done(directory) is not None:
            return status(directory)
        time.sleep(interval_s)
    return None


def _self_check():
    with tempfile.TemporaryDirectory() as root:
        experiment = os.path.join(root, "exp-x")
        seed = os.path.join(experiment, "seed0")
        os.makedirs(os.path.join(seed, "locator", "fresh"))
        with open(os.path.join(seed, "locator", "fresh", "vln_eval.json"), "w") as f:
            f.write("{}")
        with open(os.path.join(seed, "DONE"), "w") as f:
            f.write("rc=0 finished_at=2026-12-02T03:00:00+0800 elapsed_s=1.5\n")
        os.utime(os.path.join(seed, "DONE"), (100, 100))
        since = os.path.join(root, ".since")
        with open(since, "w") as f:
            f.write("")
        os.utime(since, (50, 50))
        # 子目录先有 DONE、父目录还没有：父目录没 DONE，子目录应该被报出来。
        found = find_new(root, since)
        assert [os.path.basename(item["dir"]) for item in found] == ["seed0"], found
        assert found[0]["done"]["rc"] == 0 and found[0]["reports"] == 1, found
        # 父目录也写了 DONE，且比种子新：只报父目录。
        with open(os.path.join(experiment, "DONE"), "w") as f:
            f.write("rc=1 finished_at=2026-12-02T03:10:00+0800\n")
        os.utime(os.path.join(experiment, "DONE"), (200, 200))
        found = find_new(root, since)
        assert [os.path.basename(item["dir"]) for item in found] == ["exp-x"], found
        assert found[0]["done"]["rc"] == 1, found
        # 标记 AI_HANDLED 之后不再报。
        with open(os.path.join(experiment, "AI_HANDLED"), "w") as f:
            f.write("done\n")
        assert find_new(root, since) == [], find_new(root, since)
        # 父目录的 DONE 比种子旧（基线在父目录之后）：父目录是上一轮的，新完成的种子要报出来。
        os.remove(os.path.join(experiment, "AI_HANDLED"))
        os.utime(os.path.join(experiment, "DONE"), (100, 100))
        os.utime(os.path.join(seed, "DONE"), (200, 200))
        os.utime(since, (150, 150))
        assert [os.path.basename(item["dir"]) for item in find_new(root, since)] == ["seed0"]
        # 比 since 旧的 DONE 不报。
        os.utime(os.path.join(seed, "DONE"), (10, 10))
        assert find_new(root, since) == [], find_new(root, since)
    print("experiment_probe: self-check ok")
    print("experiment_probe: self-check ok")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--self-check", action="store_true", help="用临时目录自检，不碰真实数据")
    sub = p.add_subparsers(dest="command")
    s = sub.add_parser("status", help="一个或几个实验目录的只读摘要")
    s.add_argument("dir", nargs="+")
    w = sub.add_parser("wait", help="阻塞到 DONE 出现")
    w.add_argument("dir")
    w.add_argument("--timeout-min", type=float, default=360.0)
    w.add_argument("--interval-s", type=float, default=30.0)
    n = sub.add_parser("new", help="找出新完成、还没标记 AI_HANDLED 的实验")
    n.add_argument("--since", required=True)
    n.add_argument("--root", default=DEFAULT_ROOT)
    args = p.parse_args()
    if args.self_check:
        _self_check()
        return 0
    if args.command == "status":
        for directory in args.dir:
            print(json.dumps(status(directory), ensure_ascii=False))
        return 0
    if args.command == "new":
        print(json.dumps(find_new(args.root, args.since), ensure_ascii=False, indent=1))
        return 0
    if args.command == "wait":
        result = wait(args.dir, args.timeout_min, args.interval_s)
        if result is None:
            print(json.dumps({"dir": os.path.abspath(args.dir), "timeout_min": args.timeout_min}, ensure_ascii=False))
            return 4
        print(json.dumps(result, ensure_ascii=False))
        return 0 if (result["done"] or {}).get("rc") == 0 else 3
    p.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
