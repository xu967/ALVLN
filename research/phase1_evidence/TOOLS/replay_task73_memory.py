#!/usr/bin/env python3
"""Offline replay of task73's 75 saved frames through the frozen v1 checkpoint.

Diagnostic only: no training, no weight changes, no simulator, no actuator.
Compares the closed-loop 'carry hidden across whole episode' behaviour with a
16-frame reset schedule (the schedule used in training/eval) and with a
single-frame reset. Writes only to the audit directory.
"""
import json, sys, hashlib
from pathlib import Path
import numpy as np
import torch
from PIL import Image

ROOT = Path('/root/claude-code-backup-20261028/code/uav_rgb')
EP = Path('/root/rivermind-data/uav_rgb/task73-v1-cfsitl-Yqw7XH/episode/sage3d_839992/tr_1_0')
CKPT = Path('/root/rivermind-data/uav_rgb/exp-direct-dino-v1-20261204-025625/best.pt')
OUT = Path('/root/claude-code-backup-20261028/audit-2026-12-04-alvln/STATISTICS/task73_memory_replay.json')
sys.path.insert(0, str(ROOT))
from proto import direct_vln as dv

assert hashlib.sha256(CKPT.read_bytes()).hexdigest() == '0cea7cf67e32b0f99e632964e0e05509944c6ea08ffe947a18f04190ffa705a0'
meta = json.loads((EP.parent.parent / 'episode.json').read_text()) if (EP.parent.parent / 'episode.json').exists() else None
episodes = [json.loads(l) for l in (EP.parent.parent / 'episodes.jsonl').open() if l.strip()]
ep = episodes[0]
text = ep['text']
frames = []
for i in range(75):
    with Image.open(EP / f'rgb_{i:05d}.png') as im:
        frames.append(np.asarray(im.convert('RGB'), dtype=np.uint8))
actual = [json.loads(l) for l in (EP / 'actions.jsonl').open() if l.strip()]
actual_actions = [int(r['action_executed']) for r in actual]

device = torch.device('cuda:0')
model, ckpt = dv.load_policy_from_checkpoint(str(CKPT), device=device, map_location='cpu')
tokens = dv.encode_instruction(text, model.vocab, model.config.max_instruction_len)

def run(mode):
    hidden = None
    rows = []
    for i, frame in enumerate(frames):
        if mode == 'carry':
            pass
        elif mode == 'reset16':
            if i % 16 == 0:
                hidden = None
        elif mode == 'reset_each':
            hidden = None
        out = model.act(frame, tokens, hidden)
        hidden = out['hidden']
        rows.append({
            'step': i,
            'action': int(out['action'][0]),
            'action_name': out['action_name'][0],
            'action_logits': [float(x) for x in out['action_logits'][0].detach().cpu()],
            'stop_prob': float(out['stop_prob'][0].detach().cpu()),
            'stop_logit': float(out['stop_logit'][0].detach().cpu()),
            'hidden_norm': float(torch.linalg.vector_norm(out['hidden'].float()).detach().cpu()),
        })
    return rows

results = {mode: run(mode) for mode in ('carry', 'reset16', 'reset_each')}
for mode in ('carry', 'reset16', 'reset_each'):
    rows = results[mode]
    acts = [r['action'] for r in rows]
    results[mode + '_summary'] = {
        'n': len(rows),
        'action_counts': {dv.ACTION_NAMES[a]: acts.count(a) for a in range(4)},
        'switch_count': sum(1 for a,b in zip(acts, acts[1:]) if a != b),
        'match_actual': sum(1 for a,b in zip(acts, actual_actions) if a == b),
        'stop_max': max(r['stop_prob'] for r in rows),
        'stop_mean': sum(r['stop_prob'] for r in rows)/len(rows),
        'hidden_norm_first': rows[0]['hidden_norm'],
        'hidden_norm_last': rows[-1]['hidden_norm'],
        'hidden_norm_max': max(r['hidden_norm'] for r in rows),
    }
payload = {
    'source': {'episode': str(EP), 'checkpoint': str(CKPT), 'instruction': text,
               'actual_action_counts': {dv.ACTION_NAMES[a]: actual_actions.count(a) for a in range(4)},
               'actual_switch_count': sum(1 for a,b in zip(actual_actions, actual_actions[1:]) if a != b)},
    'results': results,
    'note': 'offline replay of saved frames; carry=closed-loop, reset16=training/eval clip schedule, reset_each=single-frame baseline',
}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(payload, indent=2))
print(json.dumps({k:v for k,v in payload.items() if k != 'results'}, indent=2, ensure_ascii=False))
for mode in ('carry','reset16','reset_each'):
    print(mode, results[mode + '_summary'])
