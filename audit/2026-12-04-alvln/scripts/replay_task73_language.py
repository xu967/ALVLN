#!/usr/bin/env python3
"""Offline language-sensitivity replay on task73's 75 saved frames (frozen v1).

No training, no simulator, no actuator. Same frames, same carry-hidden policy,
different instruction strings. Diagnostic only.
"""
import json, sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image
ROOT = Path('/root/claude-code-backup-20261028/code/uav_rgb')
EP = Path('/root/rivermind-data/uav_rgb/task73-v1-cfsitl-Yqw7XH/episode/sage3d_839992/tr_1_0')
CKPT = Path('/root/rivermind-data/uav_rgb/exp-direct-dino-v1-20261204-025625/best.pt')
OUT = Path('/root/claude-code-backup-20261028/audit-2026-12-04-alvln/STATISTICS/task73_language_replay.json')
sys.path.insert(0, str(ROOT))
from proto import direct_vln as dv

texts = {
    'original': 'Please bring the book from the shelf over to the section illuminated by track lighting.',
    'forward': 'Go forward along the corridor.',
    'left': 'Turn left and move forward.',
    'right': 'Turn right and move forward.',
    'stop': 'You have arrived. Stop now.',
}
frames = []
for i in range(75):
    with Image.open(EP / f'rgb_{i:05d}.png') as im:
        frames.append(np.array(im.convert('RGB'), dtype=np.uint8, copy=True))
model, ckpt = dv.load_policy_from_checkpoint(str(CKPT), device=torch.device('cuda:0'), map_location='cpu')
out = {}
for name, text in texts.items():
    tokens = dv.encode_instruction(text, model.vocab, model.config.max_instruction_len)
    hidden = None; actions = []; stop = []
    for frame in frames:
        r = model.act(frame, tokens, hidden)
        hidden = r['hidden']
        actions.append(int(r['action'][0])); stop.append(float(r['stop_prob'][0]))
    out[name] = {
        'text': text,
        'action_counts': {dv.ACTION_NAMES[a]: actions.count(a) for a in range(4)},
        'switch_count': sum(1 for a,b in zip(actions, actions[1:]) if a != b),
        'stop_max': max(stop), 'stop_mean': sum(stop)/len(stop),
    }
Path(OUT).write_text(json.dumps({'source_episode': str(EP), 'checkpoint': str(CKPT), 'results': out}, indent=2))
print(json.dumps(out, indent=2))
