"""仅供已曝光任务回归。区域排序只读取扫描 RGB 和文本预标，不读取 catalog 的框和深度。"""
from collections import defaultdict
from itertools import islice
import json
import math
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from proto import compass, goal_llm, instance_eval, landmarks
from proto.route_split import DEV_END, TRAIN_SCENES

MAX_VIEWS = 4     # 同一相机不同偏航只计一次
BATCH = 12        # 448 短边的 Grounding DINO tiny，单次推理共用三种名词
MIN_SCORE = 0.4   # 沿用历史 Grounding DINO 对照的框与词阈值
MIN_TEXT = 0.3
METHODS = ("relation", "noun", "wrong", "masked", "full", "noun_only")


def hard_points(routes, task):
    """只用准入航线重建第二轮的异 ID、同类、成功圈不相交的配对。"""
    grouped, positions = defaultdict(set), {}
    for row in routes:
        key = tuple(round(v, 2) for v in row["xy"])
        grouped[key].add(row["target"])
        positions.setdefault(key, row["xy"])
    target = task["target"]
    kind = goal_llm.kind(target)
    return [positions[key] for key, labels in grouped.items() if target not in labels
            and math.dist(task["xy"], positions[key]) > 2 * instance_eval.RADIUS_M
            and any(goal_llm.kind(label) == kind for label in labels)]


def select_views(frames, point):
    ranked = []
    for index, frame in enumerate(frames):
        dx, dy = np.subtract(point, frame["xy"])
        distance = math.hypot(dx, dy)
        angle = abs((math.degrees(math.atan2(dy, dx)) - frame["yaw"] + 180) % 360 - 180)
        if .8 <= distance <= 3.5 and angle <= 25:
            ranked.append((abs(distance - 2) + angle / 25, index))
    unique = {}
    for _, index in sorted(ranked):
        unique.setdefault(tuple(frames[index]["xy"]), index)
    return list(unique.values())[:MAX_VIEWS]


def queries(tasks, annotations):
    if len(tasks) != len(annotations):
        raise ValueError("文本预标数量不符")
    result = []
    for i, (task, row) in enumerate(zip(tasks, annotations, strict=True)):
        valid = all(isinstance(row.get(k), str) for k in ("noun", "anchor", "relation"))
        if not valid or not row["noun"].strip() or any(row.get(k) != task[k] for k in ("scene", "route", "text")):
            raise ValueError(f"{task['route']} 预标与原始指令不符")
        others = annotations[i + 1:] + annotations[:i]
        foil = next((r["anchor"] for r in others if r["anchor"] not in ("", row["noun"], row["anchor"])), "")
        if row["anchor"] and not foil:
            raise ValueError("缺少可交换的参照物")
        result.append(dict(noun=row["noun"], anchor=row["anchor"], relation=row["relation"],
                           wrong=foil if row["anchor"] else "", text=row["text"]))
    return result


def overlap(a, b):
    extent = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
    area = float(extent.prod())
    union = np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - area
    return area / union if union > 0 else 0.


def pair_score(target, ref, relation):
    """只检验图像里的共现、邻近和上下。没有三维朝向时不猜哪一侧是物体背面。"""
    a, b = np.array(target["box"]), np.array(ref["box"])
    if overlap(a, b) >= .5:
        return 0.
    delta = (a[:2] + a[2:] - b[:2] - b[2:]) / 2
    sign = {"above": -1, "on": -1, "below": 1}.get(relation)
    if sign and sign * delta[1] <= 0:
        return 0.
    return target["score"] * ref["score"] / (1 + math.hypot(*delta))


def score_view(boxes, query, anchor):
    targets = [b for b in boxes if b["label"] == query["noun"]]
    refs = [b for b in boxes if anchor and b["label"] == anchor]
    scores = [pair_score(a, b, query["relation"]) for a in targets for b in refs]
    return max(scores, default=0.), max((b["score"] for b in targets), default=0.)


def mask_refs(rgb, boxes, anchor):
    masked = rgb.copy()
    for box in boxes:
        if not anchor or box["label"] != anchor:
            continue
        x, y, right, bottom = np.clip(box["box"], 0, 1) * np.tile(rgb.shape[1::-1], 2)
        masked[int(y):math.ceil(bottom), int(x):math.ceil(right)] = 127
    return masked


def detections_for_view(result):
    labels, boxes, scores = result["text_labels"], result["boxes"].tolist(), result["scores"].tolist()
    # transformers 5.23 的 batch_decode([]) 返回 [""]。只在确实没有框和分数时忽略它。
    if not boxes and not scores and labels == [""]:
        return []
    return [dict(label=label, box=box, score=score)
            for label, box, score in zip(labels, boxes, scores, strict=True)]


class RegionProbe:
    def __init__(self, model):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, CLIPModel, CLIPTokenizer
        self.processor = AutoProcessor.from_pretrained(model, local_files_only=True)
        self.detector = AutoModelForZeroShotObjectDetection.from_pretrained(model, local_files_only=True).cuda().eval()
        self.clip = CLIPModel.from_pretrained(compass.CLIP_DIR, torch_dtype=torch.float16).cuda().eval()
        self.tokenizer = CLIPTokenizer.from_pretrained(compass.CLIP_DIR)

    def detect(self, rgb, prompts):
        x = self.processor(images=rgb, text=prompts, return_tensors="pt", padding=True,
                           size={"shortest_edge": 448, "longest_edge": 640}).to("cuda")
        output = self.detector(**x)
        detections = self.processor.post_process_grounded_object_detection(
            output, x.input_ids, threshold=MIN_SCORE, text_threshold=MIN_TEXT, target_sizes=[(1, 1)] * len(rgb))
        return [detections_for_view(d) for d in detections]

    def full_sentence(self, rgb, queries):
        tokens = self.tokenizer([q["text"] for q in queries], padding=True, truncation=True,
                                max_length=77, return_tensors="pt").to("cuda")
        text = self.clip.text_projection(self.clip.text_model(**tokens).pooler_output)
        image = self.clip.vision_model(pixel_values=compass.clip_pixels(np.stack(rgb), "cuda")).pooler_output
        return F.cosine_similarity(self.clip.visual_projection(image).float(), text.float()).tolist()

    @torch.inference_mode()
    def run(self, batch):
        rgb = [read_frame(row["path"], row["sha256"]) for row in batch]
        phrases = [row["query"] for row in batch]
        labels = [dict.fromkeys((q["noun"], q["anchor"], q["wrong"])) for q in phrases]
        prompts = [". ".join(w for w in words if w) + "." for words in labels]
        boxes = self.detect(rgb, prompts)
        noun_boxes = self.detect(rgb, [q["noun"] + "." for q in phrases])
        full = self.full_sentence(rgb, phrases)
        masks = [mask_refs(im, b, q["anchor"]) for im, b, q in zip(rgb, boxes, phrases)]
        changed = [i for i, image in enumerate(masks) if not np.array_equal(image, rgb[i])]
        erased = list(boxes)
        if changed:
            redetected = self.detect([masks[i] for i in changed], [prompts[i] for i in changed])
            for i, detection in zip(changed, redetected, strict=True):
                erased[i] = detection
        for i, row in enumerate(batch):
            q = phrases[i]
            relation, noun = score_view(boxes[i], q, q["anchor"])
            wrong, _ = score_view(boxes[i], q, q["wrong"])
            masked, _ = score_view(erased[i], q, q["anchor"])
            _, noun_only = score_view(noun_boxes[i], q, "")
            row["view"].update(boxes=boxes[i], noun_boxes=noun_boxes[i],
                               masked_boxes=erased[i] if i in changed else None,
                               scores=dict(relation=relation, noun=noun, noun_only=noun_only,
                                           wrong=wrong, masked=masked, full=full[i]))


def read_frame(path, expected):
    if landmarks.digest(path) != expected:
        raise ValueError(f"扫描 RGB 摘要不符 {path}")
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def group_auc(rows, method):
    by_group = defaultdict(list)
    for row in rows:
        positive, *negatives = [candidate["scores"][method] for candidate in row["candidates"]]
        wins = (np.sign(positive - np.asarray(negatives)) + 1) / 2
        by_group[row["group"]].append(float(wins.mean()))
    if not by_group:
        return dict(groups=0, auc=None, ci95=None)
    means = np.array([np.mean(values) for values in by_group.values()])
    rng = np.random.default_rng(instance_eval.BOOTSTRAP_SEED)
    draws = rng.choice(means, (instance_eval.RESAMPLES, len(means))).mean(1)
    return dict(groups=len(means), auc=float(means.mean()), ci95=np.quantile(draws, [.025, .975]).tolist())


def summarize(rows):
    candidates = [c for row in rows for c in row["candidates"]]
    return dict(tasks=len(rows), pairs=len(candidates) - len(rows), candidates=len(candidates),
                with_anchor=sum(bool(r["query"]["anchor"]) for r in rows),
                with_views=sum(bool(c["views"]) for c in candidates),
                target_detected=sum(c["scores"]["noun"] > 0 for c in candidates),
                supported=sum(c["scores"]["relation"] > 0 for c in candidates),
                **{key: group_auc(rows, key) for key in METHODS})


def prepare_site(args, name, annotations):
    scene = compass.read_json(args.root / "3dgs-scenes" / name / "scene.json")
    if scene["name"] != name:
        raise ValueError(f"{name} 场景标识不符")
    pairs = compass.read_json(args.pairs / name / "scene.json")
    tasks = instance_eval.development_tasks(scene, pairs)
    routes = islice((r for r in scene["routes"] if r["sage"]["split"] == "train"), DEV_END)
    allowed = [instance_eval.route_task(r, i) for i, r in enumerate(routes)]
    folder = args.scan / name
    source = compass.read_json(folder / "views.json")
    if source["scene"] != name or not source["frames"]:
        raise ValueError(f"{name} 缺少对应的扫描视角")
    rows, work = [], []
    for task, query in zip(tasks, queries(tasks, annotations), strict=True):
        negatives = hard_points(allowed, task)
        if not negatives:
            continue
        candidates = [dict(xy=point, views=[]) for point in [task["xy"], *negatives]]
        rows.append(dict(task, query=query, candidates=candidates))
        work.extend(view_jobs(folder, source["frames"], query, candidates))
    return rows, work


def view_jobs(folder, frames, query, candidates):
    for candidate in candidates:
        for index in select_views(frames, candidate["xy"]):
            frame = frames[index]
            view = dict(frame=index)
            candidate["views"].append(view)
            yield dict(query=query, path=folder / frame["file"], sha256=frame["sha256"], view=view)


def aggregate(candidate):
    views = candidate["views"]
    candidate["scores"] = {key: max((v["scores"][key] for v in views), default=0.) for key in METHODS}


def evaluate(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    annotations = compass.read_json(args.annotations)
    if any(r["scene"] not in TRAIN_SCENES for r in annotations):
        raise ValueError("预标含非开发场地")
    rows, work, sources = [], [], {}
    for name in TRAIN_SCENES:
        site, jobs = prepare_site(args, name, [r for r in annotations if r["scene"] == name])
        rows.extend(site)
        work.extend(jobs)
        sources[name] = dict(views=landmarks.digest(args.scan / name / "views.json"),
                             scene=landmarks.digest(args.root / "3dgs-scenes" / name / "scene.json"),
                             pairs=landmarks.digest(args.pairs / name / "scene.json"))
    print(f"{len(rows)} 条同类任务，{len(work)} 张候选视图", flush=True)
    probe = RegionProbe(args.model)
    start = time.monotonic()
    for i in range(0, len(work), BATCH):
        probe.run(work[i:i + BATCH])
    elapsed = time.monotonic() - start
    for row in rows:
        for candidate in row["candidates"]:
            aggregate(candidate)
    summary = {part: summarize([r for r in rows if part == "all" or r["split"] == part])
               for part in ("all", "review", "explore", "overlap")}
    landmarks.save(args.out, dict(schema="uavrgb.regions.v2", sources=sources, rows=rows, summary=summary,
                                  annotations=landmarks.digest(args.annotations), model=str(args.model),
                                  detector_sha256=landmarks.digest(args.model / "model.safetensors"),
                                  clip=compass.CLIP_DIR, inference_s=elapsed, images=len(work)))
    print(json.dumps(summary["review"], ensure_ascii=False))
