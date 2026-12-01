#!/usr/bin/env python3
"""E1-b 离线探针。在仓库根目录运行 python -B tools/probe_goal_likelihood.py。"""

import argparse
from collections import Counter
from hashlib import sha256
import importlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch
from torch.nn.functional import normalize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from proto import compass, locator
from tools import closed_loop_report as report

DATA = Path('/root/rivermind-data/uav_rgb')
SEEDS = (0, 1, 2)             # 密集库 fresh 的已有重复实验
STEPS = (0, 5, 10)            # 只看前 11 步，短集使用已有步
NEAR_M = 1.5                 # 航点附近库相机位姿的水平半径
MATCH_M = 0.02               # 容许目标表厘米去重与 trace 坐标舍入
BATCH = 16                   # 限制闭环帧前向显存
BOOTSTRAPS = 10_000          # 百分位区间按场景和航线重采样
BOOTSTRAP_SEED = 0
CUT = 0.6                    # 预设决策门槛


def xy(point):
    return point['x'], point['y']


def goal_index(goals, names, position):
    matches = sorted((math.dist(xy(goal), position), i) for i, goal in enumerate(goals)
                     if set(names).intersection(goal['objects']))
    if not matches or matches[0][0] > MATCH_M or (len(matches) > 1 and matches[0][0] == matches[1][0]):
        raise ValueError(f'目标表匹配缺失或歧义: {names}, {position}, {matches}')
    return matches[0][1]


def select_episodes():
    picked, counts, hashes = [], {}, {}
    for seed in SEEDS:
        root = DATA / f'exp-locator-dense-seed{seed}-20261130/locator/fresh'
        source = root / 'episodes.jsonl'
        hashes[str(source)] = sha256(source.read_bytes()).hexdigest()
        count = Counter(total=0, wrong=0, same_class=0, unknown=0, exactly_1m=0)
        for row in report.read_jsonl(source):
            count['total'] += 1
            why = report.explain(root, row)
            distance = why['goal_off_m'] if why else None
            if distance is None:
                count['unknown'] += 1
                continue
            count['exactly_1m'] += distance == report.REACH_M
            if distance <= report.REACH_M:
                continue
            count['wrong'] += 1
            count['same_class'] += why['same_class']
            ep = root / row['scene'] / Path(row['dir']).name
            picked.append((seed, row, why, ep))
        counts[seed] = dict(count)
    return picked, counts, hashes


def make_prototypes(scene_dir, goals, device):
    with np.load(scene_dir / 'labels.npz') as labels:
        pose_xy = labels['pose'][:, :2]
    near = [np.flatnonzero(np.linalg.norm(pose_xy - xy(g), axis=1) <= NEAR_M) for g in goals]
    rows = np.unique(np.concatenate(near))
    prototypes = torch.zeros((len(goals), compass.IMAGE_DIM), device=device)
    if len(rows):
        descriptors = locator.library_descriptors(scene_dir, rows, device)
        for i, indices in enumerate(near):
            if len(indices):
                prototypes[i] = descriptors[np.searchsorted(rows, indices)].mean(0)
    details = [dict(index=i, objects=g['objects'], xy=xy(g), n_near_poses=len(indices),
                    source='library_image' if len(indices) else 'clip_goal_name')
               for i, (g, indices) in enumerate(zip(goals, near))]
    return normalize(prototypes, dim=1), details, len(rows)


def shared_space(prototypes, details, goals, model, device):
    missing = [g['index'] for g in details if g['source'] == 'clip_goal_name']
    if not missing:
        return prototypes, lambda img: img, 'patch_descriptor_768'

    # 原生文本句向量是 512 维，不能直接与 768 维 patch 描述子求余弦。
    from transformers import CLIPModel
    vision, text, tokenizer = model
    clip = CLIPModel.from_pretrained(compass.CLIP_DIR, local_files_only=True)
    visual_head = clip.visual_projection.to(device=device, dtype=torch.float32)
    text_head = clip.text_projection.to(device=device, dtype=torch.float32)
    del clip

    def project(img):
        # shortcut: 视觉投影头按 CLS 训练，投影 patch 均值只用于文本回退。
        return normalize(visual_head(vision.post_layernorm(img.to(vision.dtype)).float()), dim=1)

    prompts = [locator.name_prompt(goals[i]) for i in missing]
    inputs = tokenizer(prompts, padding=True, return_tensors='pt').to(device)
    projected = project(prototypes)
    projected[missing] = normalize(text_head(text(**inputs).pooler_output.float()), dim=1)
    return projected, project, 'projected_clip_512'


def project_waypoint(waypoint, pos, quat, cam, renderer):
    # 位姿和航点均在 nav 坐标系。相同刚体变换不改变相机坐标。
    scene = importlib.import_module('sim.3dgs.scene')
    view = scene.viewmat_from_quat(pos, quat, cam['mount'])
    point = np.array([waypoint['x'], waypoint['y'], waypoint['z'], 1.0])
    right, down, depth = view[:3] @ point
    if not renderer['near_plane_m'] <= depth <= renderer['far_plane_m']:
        return dict(in_frame=False, uv=None, camera_depth_m=float(depth))
    u = cam['cx'] + cam['fx'] * right / depth
    v = cam['cy'] + cam['fy'] * down / depth
    return dict(in_frame=bool(0 <= u < cam['width'] and 0 <= v < cam['height']),
                uv=[float(u), float(v)], camera_depth_m=float(depth))


def episode_frames(item, goals):
    seed, row, why, ep = item
    manifest = report.read_json(ep / 'episode_manifest.json')
    wp = manifest['waypoint']
    grounding = report.read_jsonl(ep / 'grounding_trace.jsonl')
    chosen_vec = next(s for s in grounding if s.get('goal_vec_m') is not None and s.get('pose_est') is not None)
    true_id = goal_index(goals, [why['wanted']], xy(wp))
    chosen_id = goal_index(goals, why['chosen'].split('/'), report.chosen_goal_xy(chosen_vec))
    if true_id == chosen_id:
        raise ValueError(f'错选集匹配到同一目标: {ep}')
    trace = {round(t['t'] * 1e9): t for t in report.read_jsonl(ep / manifest['trace_ref'])}
    actions = {a['step']: a for a in report.read_jsonl(ep / manifest['actions_ref'])}
    frames, missing = [], []
    for step in STEPS:
        action = actions.get(step)
        frame = ep / f'rgb_{step:05d}.png'
        if action is None or action.get('frame') != frame.name or not action.get('rgb_ok') or not frame.is_file():
            missing.append(dict(episode=str(ep), step=step, reason='step_or_rgb_missing'))
            continue
        pos = [action['pose_before'][k] for k in 'xyz']
        quat = manifest['initial_body_quat_wxyz']
        if step:
            state = trace[action['rgb_ts']]
            if not np.allclose(state['pos'], pos, rtol=0, atol=1e-6):
                raise ValueError(f'相机时间戳与动作前位置不一致: {frame}')
            quat = state['quat']
        projection = project_waypoint(wp, pos, quat, manifest['camera'], manifest['renderer'])
        frames.append(dict(seed=seed, scene=row['scene'], route=row['route_name'], episode=str(ep),
                           step=step, frame=str(frame), true_goal=true_id, chosen_goal=chosen_id,
                           goal_off_m=why['goal_off_m'], same_class=why['same_class'], **projection))
    return frames, missing


def summarize(rows):
    if not rows:
        return dict(n_episodes=0, n_routes=0, n_frames=0, wins=0, ties=0, top1_count=0,
                    auc=None, auc_ci95=None, top1=None, top1_ci95=None)
    route_counts = {}
    for row in rows:
        key = row['scene'], row['route']
        route_counts.setdefault(key, np.zeros(3, dtype=np.int64))[:] += [row['score'] > 0, row['top1'], 1]
    counts = np.stack(list(route_counts.values()))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sampled = counts[rng.integers(len(counts), size=(BOOTSTRAPS, len(counts)))].sum(axis=1)
    ci = np.percentile(sampled[:, :2] / sampled[:, 2:], [2.5, 97.5], axis=0).T.tolist()
    wins, top1, n_frames = (int(v) for v in counts.sum(axis=0))
    return dict(n_episodes=len({r['episode'] for r in rows}), n_routes=len(counts), n_frames=n_frames,
                wins=wins, ties=sum(r['score'] == 0 for r in rows), top1_count=top1,
                auc=wins / n_frames, auc_ci95=ci[0], top1=top1 / n_frames, top1_ci95=ci[1])


def load_rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert('RGB'))


def score_frames(frames, prototypes, project, vision, device):
    for offset in range(0, len(frames), BATCH):
        batch = frames[offset:offset + BATCH]
        rgb = np.stack([load_rgb(item['frame']) for item in batch])
        tokens = vision(pixel_values=compass.clip_pixels(rgb, device)).last_hidden_state
        scores = (project(locator.describe(tokens)) @ prototypes.T).cpu().numpy()
        for row, sims in zip(batch, scores):
            true, chosen = float(sims[row['true_goal']]), float(sims[row['chosen_goal']])
            rank = 1 + int(np.count_nonzero(sims > true))
            top1 = rank == 1 and int(np.count_nonzero(sims == true)) == 1
            row.update(sim_true=true, sim_chosen=chosen, score=true - chosen, true_rank=rank, top1=top1)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=DATA / 'tmp/e1b/goal_likelihood.json')
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f'拒绝覆盖现有输出: {args.out}')
    if not torch.cuda.is_available():
        raise RuntimeError('需要 CUDA，检查 CUDA_VISIBLE_DEVICES')
    start = time.perf_counter()
    marked, counts, hashes = select_episodes()
    if not marked:
        raise RuntimeError('未读到错选集')
    device = torch.device('cuda')
    model = compass.load_clip(device)
    library, rows, missing = {}, [], []
    for name in sorted({row['scene'] for _, row, _, _ in marked}):
        scene_dir = DATA / 'datasets/compass-v4' / name
        goals = report.read_json(scene_dir / 'goals.json')
        frames = []
        for item in (item for item in marked if item[1]['scene'] == name):
            kept, skipped = episode_frames(item, goals)
            frames.extend(kept)
            missing.extend(skipped)
        prototypes, details, n_union = make_prototypes(scene_dir, goals, device)
        prototypes, project, space = shared_space(prototypes, details, goals, model, device)
        library[name] = dict(path=str(scene_dir), metric_space=space, n_union_poses=n_union, goals=details,
                             sha256={n: sha256((scene_dir / n).read_bytes()).hexdigest()
                                     for n in ('goals.json', 'labels.npz', 'meta.json')})
        score_frames(frames, prototypes, project, model[0], device)
        rows.extend(frames)
        print(f'{name}: {len(goals)} 个目标，{n_union} 个近位姿，{len(frames)} 帧，{time.perf_counter()-start:.1f}s', flush=True)
    if not rows:
        raise RuntimeError('无可评分 RGB 帧')
    strata = {'all': rows, 'same_class': [r for r in rows if r['same_class']],
              'different_class': [r for r in rows if not r['same_class']],
              'in_frame': [r for r in rows if r['in_frame']],
              'out_of_frame': [r for r in rows if not r['in_frame']]}
    summary = {name: summarize(group) for name, group in strata.items()}
    assert len(rows) + len(missing) == len(marked) * len(STEPS)
    assert all(s['top1_count'] <= s['wins'] for s in summary.values())
    result = dict(schema='uavrgb.e1b.v1', summary=summary, selection=counts, episodes_sha256=hashes,
                  config=dict(near_xy_m=NEAR_M, steps=STEPS, seeds=SEEDS, threshold=CUT,
                              bootstrap=dict(n=BOOTSTRAPS, seed=BOOTSTRAP_SEED, cluster=['scene', 'route']),
                              auc='P(sim_true > sim_chosen), ties are non-wins',
                              top1='unique first of all goals in the scene',
                              visibility='route waypoint in camera frustum, no occlusion test'),
                  decision='drop' if summary['all']['auc'] < CUT else 'retain',
                  library=library, frames=rows, missing_frames=missing,
                  elapsed_s=time.perf_counter() - start, cuda_peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                  gpu=torch.cuda.get_device_name(), cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                  torch_version=torch.__version__, clip_path=compass.CLIP_DIR)
    payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as file:
        file.write(payload)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
