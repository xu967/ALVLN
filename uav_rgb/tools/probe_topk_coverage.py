#!/usr/bin/env python3
"""E1-c 探针：闭环里真飞过的句子，指令分类器的 top-k 里有几个含真目标——决定 MHGD 的候选数 k 取几。

只读。对每个场地建一次 `proto/locator.py` 的 `Site`（与闭环同一条代码路径：heldout 掩码、名字起步的分类器），
把 `locator/<组>/episodes.jsonl` 里的 text 去重后逐条打分，看真目标排第几。

两种命中口径（只比目标，不碰定位与图像库）：
  exact@1  排第一的目标编号就在「objects 里有这句的 goal_object」的集合里；
  hit@k    前 k 名里任意一个目标满足上面那条，或它的坐标离本集的真目标航点不超过 SAME_PLACE_M
           （一个坐标上堆着好几个物体，选中同簇的另一个，飞过去的落点一样）。
  hit@k 是 MHGD 取 k 个候选时的先验上界：分类器前 k 名里没有的真目标，多假设也补不出来。
  hit@1 − exact@1 = 「飞到同一个地方、只是物体名不同」的那部分。

打分规矩照 `Site.pick_goal`：要认的句子如果在例句里，先把它拿掉、重训（800 步，约 1 s）再分，
否则九成训练句上量到的只是背下来了没有。所以本探针的分数逐句与闭环一致，差别只在取前 k 名而不是第一名。

用法（仓库根、vlm-venv、单卡，实跑 4 分半：4 个场地建站共 15 s，其余是 365 次留一重训、约 0.7 s 一次）：
  CUDA_VISIBLE_DEVICES=GPU-4910bb04-2d00-ca81-f64a-2031568758ad \\
    python tools/probe_topk_coverage.py --out $D/uav_rgb/tmp/e1c/topk_coverage.json
  runs 位置参数缺省是 $D/uav_rgb/exp-locator-dense-seed{0,1,2}-20261130。

shortcut: 本探针要 import proto 的 Site，因此连带 import torch。docs/ENGINEERING_RULES.md §6 只准 proto/ 用
PyTorch，这里按「proto 原型线的离线探针」处理：数字一律标 proto，不进 src/ 主线，也不进 tools/check.sh 的门禁；
真要把 top-k 覆盖率做成主线指标，得先把分类器搬进 C++。
"""
import argparse
import collections
import json
import math
import os
import re
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from proto import compass, locator      # noqa: E402

# ---------------------------------------------------------------- 配置区
DATA_ROOT = "/root/rivermind-data/uav_rgb"
COMPASS = f"{DATA_ROOT}/datasets/compass-v4"       # goals.json / clip_text.npz / labels.npz 所在
RUNS = [f"{DATA_ROOT}/exp-locator-dense-seed{seed}-20261130" for seed in (0, 1, 2)]
GROUPS = ("fresh", "seen_test", "pairs")           # 闭环的三个任务组；目录里没有的组自然记 0 集
TOP_K = 4                                          # 只报到 4：再往上覆盖率贴着 1，没有决策价值
SAME_PLACE_M = 1.0                                 # 「同一个地方」的半径，与 EVAL_STANDARD §5.7 的成功半径一致
# ----------------------------------------------------------------


def episodes(path):
    """episodes.jsonl -> 字典列表。文件不在就是空表，让缺组显形在句数上。"""
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def seed_of(run):
    """运行目录名 -> 种子标签（`exp-locator-dense-seed0-20261130` -> `0`）。"""
    found = re.search(r"seed(\d+)", os.path.basename(os.path.normpath(run)))
    return found.group(1) if found else os.path.basename(os.path.normpath(run))


def targets_of(goals, name):
    """目标类名为 name 的目标编号；不在场地里返回空。"""
    return [index for index, goal in enumerate(goals) if name in goal["objects"]]


def place_count(goals, name):
    """这个类在场地里有几处：同名目标按 SAME_PLACE_M 贪心聚类后的簇数。"""
    places = []
    for goal in goals:
        if name not in goal["objects"]:
            continue
        if not any(math.hypot(goal["x"] - x, goal["y"] - y) <= SAME_PLACE_M for x, y in places):
            places.append((goal["x"], goal["y"]))
    return len(places)


def top_goals(site, feature, text):
    """一句指令 -> (前 TOP_K 名的目标编号, 是否重训, 重训用的训练掩码)。规矩同 Site.pick_goal。"""
    stripped = text.strip()
    same = torch.tensor([s == stripped for s in site.sentences], device=site.seen.device)
    mask, retrained = site.seen, bool((same & site.seen).any())
    if retrained:
        mask = site.seen & ~same
    weight, bias = (locator.fit_goal_classifier(site.features[mask], site.text_goal[mask], site.names)
                    if retrained else site.classifier)
    with torch.no_grad():
        scores = (feature @ weight * 20 + bias)[0]
    return scores.topk(TOP_K).indices.cpu().tolist(), retrained, mask


def records_of(site, scene, seed, entries, encode_text):
    """一个场地一个种子的飞行记录 -> 每句一条（同组内同一句去重）。entries 是 (组, episode) 对。"""
    unknown = sorted({episode["goal_object"] for _, episode in entries
                      if not targets_of(site.goals, episode["goal_object"])})
    if unknown:
        raise SystemExit(f"{scene}: episodes 里的 goal_object 不在 goals.json：{unknown}")
    grouped = collections.OrderedDict()
    for group, episode in entries:
        grouped.setdefault((group, episode["text"].strip()), episode)
    out = []
    for (group, text), episode in grouped.items():
        picked, retrained, mask = top_goals(site, encode_text([text]), text)
        want = targets_of(site.goals, episode["goal_object"])
        waypoint = episode["supplied_goal_waypoint"]
        offset = [math.hypot(goal["x"] - waypoint["x"], goal["y"] - waypoint["y"]) for goal in site.goals]
        out.append({
            "seed": seed, "group": group, "scene": scene, "text": text,
            "goal_object": episode["goal_object"], "places": place_count(site.goals, episode["goal_object"]),
            "has_examples": bool(torch.isin(site.text_goal[mask], torch.tensor(want, device=mask.device)).any()),
            "retrained": retrained, "picked": picked, "exact1": picked[0] in want,
            "hits": [any(index in want or offset[index] <= SAME_PLACE_M for index in picked[:k])
                     for k in range(1, TOP_K + 1)],
        })
    return out


def summarize(rows):
    """一批记录 -> 句数、top-1 准确率、top-k 覆盖率。分母都是句数；没有样本给 None 而不是 0。"""
    if not rows:
        return {"n": 0, "exact1": None, **{f"hit{k}": None for k in range(1, TOP_K + 1)}}
    return {"n": len(rows), "exact1": round(float(np.mean([r["exact1"] for r in rows])), 4),
            **{f"hit{k}": round(float(np.mean([r["hits"][k - 1] for r in rows])), 4) for k in range(1, TOP_K + 1)}}


def layer_of(record):
    """一条记录落在哪些分层键上。places 分 1 / 2–3 / 4+；例句按重训后这个类还剩不剩例句分。"""
    places = record["places"]
    return {"group": record["group"], "scene": record["scene"],
            "places": "1" if places == 1 else ("2-3" if places <= 3 else "4+"),
            "examples": "有例句" if record["has_examples"] else "无例句"}


def tabulate(rows):
    """-> {"all": 汇总, 分层名: {层内取值: 汇总}}。取值按固定顺序排，好让表在文档里逐次一致。"""
    buckets = collections.defaultdict(lambda: collections.defaultdict(list))
    for row in rows:
        for name, value in layer_of(row).items():
            buckets[name][value].append(row)
    order = {"places": ("1", "2-3", "4+"), "examples": ("有例句", "无例句")}
    tables = {}
    for name, inner in buckets.items():
        rank = order.get(name, ())
        values = sorted(inner, key=lambda value: (rank.index(value) if value in rank else len(rank), value))
        tables[name] = {value: summarize(inner[value]) for value in values}
    return {"all": summarize(rows)} | tables


def merge(rows, keys=("scene", "text")):
    """同一句只留第一条。分数与种子无关（Site 是确定性的），所以去重不丢信息。"""
    seen, out = set(), []
    for row in rows:
        key = tuple(row[name] for name in keys)
        if key not in seen:
            seen.add(key)
            out.append(row)
    return out


def answer(rows):
    """架构师判据要的那几句：k=1..4 的先验覆盖率、相对 k=1 的提升、k=4 是否 ≥ 0.92。

    组内各自去重（同一句在一组里飞过三次只算一句），所以各组的 n 相加会大于混合的 n——
    一句同时出现在 fresh 和 pairs 里时两边都算，混合那张表只算一次。
    """
    overall = summarize(merge(rows))
    coverage = {str(k): overall[f"hit{k}"] for k in range(1, TOP_K + 1)}
    return {"n": overall["n"], "coverage": coverage, "exact1": overall["exact1"],
            "gain_vs_k1": {str(k): round(overall[f"hit{k}"] - overall["hit1"], 4) for k in range(2, TOP_K + 1)},
            "k4_ge_0.92": overall[f"hit{TOP_K}"] is not None and overall[f"hit{TOP_K}"] >= 0.92,
            "by_group": {group: summarize(merge([row for row in rows if row["group"] == group]))
                         for group in GROUPS}}


def print_table(title, table):
    print(f"\n{title}")
    print("| 层 | 取值 | 句数 | exact@1 | hit@1 | hit@2 | hit@3 | hit@4 |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    cells = [("all", "-", table["all"])]
    cells += [(name, value, row) for name, inner in table.items() if name != "all"
              for value, row in inner.items()]
    for name, value, row in cells:
        numbers = " | ".join("-" if row[key] is None else f"{row[key]:.3f}"
                             for key in ("exact1", "hit1", "hit2", "hit3", "hit4"))
        print(f"| {name} | {value} | {row['n']} | {numbers} |")


def probe(runs, data, out):
    """主流程：建 Site（每个场地一次）-> 逐句打分 -> 分层汇总 -> 写 JSON。"""
    device = torch.device("cuda")
    _, text_model, tokenizer = compass.load_clip(device)
    encode_text = lambda sentences: locator.sentence_feature(*compass.encode_texts(text_model, tokenizer, sentences, device))  # noqa: E731

    flown = collections.defaultdict(list)          # (种子, 场地) -> [(组, episode)]
    for run in runs:
        for group in GROUPS:
            for episode in episodes(f"{run}/locator/{group}/episodes.jsonl"):
                flown[(seed_of(run), episode["scene"])].append((group, episode))
    print(f"{len(runs)} 个运行目录 {[seed_of(run) for run in runs]}，{len({c for _, c in flown})} 个场地，"
          f"{sum(len(v) for v in flown.values())} 集", flush=True)

    sites, rows = {}, []
    for (seed, scene), entries in sorted(flown.items()):
        if scene not in sites:
            start = time.time()
            sites[scene] = locator.Site(f"{data}/{scene}", device, encode_text)
            print(f"{scene}: {len(sites[scene].goals)} 个目标，{len(sites[scene].sentences)} 句例句，"
                  f"{int(sites[scene].seen.sum())} 句进训练，建站 {time.time() - start:.1f} s", flush=True)
        added = records_of(sites[scene], scene, seed, entries, encode_text)
        rows.extend(added)
        print(f"  种子 {seed}: {len(added)} 句去重后，重训 {sum(row['retrained'] for row in added)} 句", flush=True)

    seeds = sorted({row["seed"] for row in rows})
    merged = merge(rows)
    report = {
        "meta": {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "data": data, "runs": runs,
                 "groups": list(GROUPS), "top_k": TOP_K, "same_place_m": SAME_PLACE_M,
                 "definition": "hit@k：前 k 名里有一个目标与这句的 goal_object 同名，或它的坐标离本集"
                               " supplied_goal_waypoint ≤1 m；exact@1：第一名与 goal_object 同名。"
                               "分数来自 proto/locator.py 的 Site 分类器，这句在例句里时先拿掉重训。"},
        "answer": answer(rows),
        "merged": {"tables": tabulate(merged),
                   "groups_separately": {group: tabulate(merge([row for row in rows if row["group"] == group]))
                                         for group in GROUPS}},
        "per_seed": {seed: {"tables": tabulate(merge([row for row in rows if row["seed"] == seed])),
                            "groups": {group: summarize(merge([row for row in rows
                                                               if row["seed"] == seed and row["group"] == group]))
                                       for group in GROUPS}}
                     for seed in seeds},
        "sentences": [{key: row[key] for key in ("seed", "group", "scene", "text", "goal_object", "places",
                                                 "has_examples", "retrained", "exact1", "picked", "hits")}
                      for row in rows],
    }
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)

    print_table("合并：三种子九组去重后（全部）", report["merged"]["tables"])
    for group in GROUPS:
        print_table(f"合并：{group}", report["merged"]["groups_separately"][group])
    for seed, cells in report["per_seed"].items():
        print_table(f"种子 {seed}", cells["tables"])
    print("\n" + json.dumps(report["answer"], ensure_ascii=False, indent=1))
    print(f"\n写出 {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="*", default=RUNS, help="闭环运行目录（每个种子一个），缺省三种子")
    p.add_argument("--data", default=COMPASS, help="compass 数据集根（含 goals.json / clip_text.npz）")
    p.add_argument("--out", required=True, help="结果 JSON 写到这（放数据盘，不进仓库）")
    args = p.parse_args()
    probe(args.runs, args.data, args.out)


if __name__ == "__main__":
    main()
