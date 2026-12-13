"""已知场地的开发集选点对照。只从 proto.locator instances 进入，不参与闭环。"""
from collections import defaultdict
import hashlib
import json
import math
import re

import numpy as np
import torch

from proto import compass, goal_llm
from proto.route_split import DEV_END, FRESH_END, STUDENT_END, TRAIN_SCENES, relation_index

RADIUS_M = 1.0
BOOTSTRAP_SEED, RESAMPLES = 20261213, 10_000
METHODS = ("base", "reverse", "uniform", "raw", "cal", "calrev", "shuffle")
METRICS = ("near", "id", "strict", "top3", "near3")


def route_task(route, index):
    position = relation_index(route)
    if position is None:
        raise ValueError(f"{route['name']} 缺少有效关系句，不能静默缩小分母")
    instruction = route["sage"]["instructions"][position]
    if any(ins.get("end") != instruction["end"] for ins in route["sage"]["instructions"]):
        raise ValueError(f"{route['name']} 同一航线存在多个目标")
    return dict(route=route["name"], source_index=index, text=instruction["text"].strip(),
                target=instruction["end"], xy=[route["waypoint"][k] for k in ("x", "y")])


def prior_routes(scene, routes, pairs):
    """重放清单须能逐条追溯到同场地的原始开发航线。"""
    if pairs.get("pair_protocol") != "same_start.v3" or pairs.get("name") != scene or not pairs.get("routes"):
        raise ValueError(f"{scene} 缺少对应的 v3 配对清单")
    available = {r["name"]: r for r in routes[STUDENT_END:DEV_END]}
    prior, starts = {}, {}
    sides = defaultdict(set)
    for item in pairs["routes"]:
        name, source = item["name"], item.get("source_route")
        if not re.fullmatch(r"p[0-9]+_(own|other)", name) or source not in available or source in prior:
            raise ValueError(f"{scene}/{name} 来源无效或重复")
        route = available[source]
        index = relation_index(route)
        if index is None or item.get("source_instruction_index") != index:
            raise ValueError(f"{scene}/{name} 指令索引不符")
        expected = dict(route["sage"], instructions=[route["sage"]["instructions"][index]])
        if item.get("sage") != expected:
            raise ValueError(f"{scene}/{name} 指令与原航线不符")
        number, side = name.rsplit("_", 1)
        if item["waypoint"] != route["waypoint"] or item["spawn"] != route["spawn"]:
            raise ValueError(f"{scene}/{name} 起点或终点与原航线不符")
        if starts.setdefault(number, item["spawn"]) != item["spawn"] or side in sides[number]:
            raise ValueError(f"{scene}/{name} 配对起点不一致或任务重复")
        sides[number].add(side)
        prior[source] = name
    if any(group != {"own", "other"} for group in sides.values()):
        raise ValueError(f"{scene} 配对缺侧")
    return prior


def target_groups(tasks):
    """同一物体可有多个停靠点，一个点也可能服务多个物体，按两者的传递闭包分组。"""
    group = list(range(len(tasks)))
    seen = {}
    for i, task in enumerate(tasks):
        point = tuple(round(v, 2) for v in task["xy"])
        for key in (task["target"], point):
            other = seen.setdefault(key, i)
            keep, merge = sorted((group[i], group[other]))
            group = [keep if g == merge else g for g in group]
    return group


def development_tasks(scene, pairs):
    name = scene["name"]
    routes = [r for r in scene["routes"] if r["sage"]["split"] == "train"][:DEV_END]
    if name not in TRAIN_SCENES or len(routes) != DEV_END or len({r["name"] for r in routes}) != DEV_END:
        raise ValueError(f"{name} 需要四个已知场地中一处完整且无重复的开发航线")
    prior = prior_routes(name, routes, pairs)
    tasks = [route_task(route, i) for i, route in enumerate(routes)]
    groups = target_groups(tasks)
    exposed = {i for i, task in enumerate(tasks) if i < FRESH_END or task["route"] in prior}
    seen = {groups[i] for i in exposed}
    result = []
    for i in range(STUDENT_END, DEV_END):
        task = tasks[i]
        split = "overlap" if groups[i] in seen else "review"
        result.append(dict(scene=name, **task, group=f"{name}/{groups[i]}", prior=prior.get(task["route"]),
                           split="explore" if i in exposed else split))
    return result


def rankings(model, sentence, goals, classifier_log_prob):
    """一次类别推断，所有实例对照共享同一份先验。倒排要重新推断，不能只翻转得分。"""
    prior, top, members = model.category_scores(sentence, goals, classifier_log_prob)
    if len(members) < 2:
        return {key: prior for key in METHODS}
    if len(members) > len(goal_llm.LETTERS):
        raise ValueError("同类候选超过原字母表容量，无法在同一候选集上对照")

    def independent(indices, evidence):
        ratio = torch.log_softmax(evidence, 0) + math.log(len(indices))
        return goal_llm.add_instance_scores(prior, indices, ratio)

    reverse = members[::-1]
    full, neutral = model.instance_evidence(sentence, goals, members, top).T
    back, back_neutral = model.instance_evidence(sentence, goals, reverse, top).T
    delta = full - neutral
    return dict(base=model.rank_instances(sentence, goals, prior, top, members),
                reverse=model.rank_instances(sentence, goals, prior, top, reverse),
                uniform=prior, raw=independent(members, full), cal=independent(members, delta),
                calrev=independent(reverse, back - back_neutral),
                shuffle=independent(members, torch.roll(delta, 1)))


def measure(scores, goals, task):
    if scores.shape != (len(goals),) or not torch.isfinite(scores).all():
        raise ValueError(f"{task['route']} 分数缺失或无效")
    indices = scores.argsort(descending=True, stable=True)[:3].tolist()
    objects = goals[indices[0]]["objects"]
    target = task["target"]
    distances = [math.dist(task["xy"], (goals[i]["x"], goals[i]["y"])) for i in indices]
    return dict(chosen=indices[0], indices=indices, id=target in objects, strict=objects == [target],
                near=distances[0] <= RADIUS_M, top3=any(target in goals[i]["objects"] for i in indices),
                near3=min(distances) <= RADIUS_M)


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(int(row["cal"]["near"]) - int(row["base"]["near"]))
    report = dict(routes=len(rows), groups=len(groups))
    if not rows:
        return report
    # 按目标组等权抽样，避免把同一个终点的多条航线当成独立证据。
    diff = np.array([np.mean(values) for values in groups.values()])
    bootstrap = np.random.default_rng(BOOTSTRAP_SEED).choice(diff, (RESAMPLES, len(diff))).mean(1)
    report.update(group_delta=float(diff.mean()), ci95=np.quantile(bootstrap, [0.025, 0.975]).tolist())
    for key in METHODS:
        counts = {metric: sum(r[key][metric] for r in rows) for metric in METRICS}
        reference = "cal" if key == "calrev" else "base"
        counts["changed"] = sum(r[key]["chosen"] != r[reference]["chosen"] for r in rows)
        counts["won"] = sum(r[key]["near"] and not r["base"]["near"] for r in rows)
        counts["lost"] = sum(not r[key]["near"] and r["base"]["near"] for r in rows)
        report[key] = counts
    return report


def evaluate(args, model, catalog_type):
    rows, sources = [], {}
    for name in TRAIN_SCENES:
        root = args.data / name
        catalog = catalog_type(root, model.device, model.encode_text)
        if not catalog.goals:
            raise ValueError(f"{name} 没有候选目标")
        meta = compass.read_json(root / "meta.json")
        scene = compass.read_json(meta["scene_json"])
        pairs = (args.pairs / name / "scene.json").read_bytes()
        tasks = development_tasks(scene, json.loads(pairs))
        sources[name] = dict(catalog.map_source, pairs_sha256=hashlib.sha256(pairs).hexdigest(),
                             train_sentences=int(catalog.seen.sum()))
        for task in tasks:
            text = task["text"]
            logits = catalog.goal_scores(text, model.encode_text([text]))
            scores = rankings(model.goal_llm, text, catalog.goals, logits.log_softmax(0))
            rows.append(dict(task, **{key: measure(s, catalog.goals, task) for key, s in scores.items()}))
        print(f"{name} 完成 {len(tasks)} 条", flush=True)
    summary = {split: summarize([r for r in rows if r["split"] == split]) for split in ("explore", "review", "overlap")}
    summary.update(prior=summarize([r for r in rows if r["prior"]]), all=summarize(rows))
    report = dict(schema="uavrgb.instances.v1", sources=sources, model=args.model or goal_llm.MODEL_DIR,
                  summary=summary, rows=rows)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary["review"], ensure_ascii=False))
