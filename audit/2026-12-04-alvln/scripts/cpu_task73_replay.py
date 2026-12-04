#!/usr/bin/env python3
"""CPU-only independent replay of task73's 75 saved frames with frozen v1.

No GPU, no training, no simulator. DINO runs float32 on CPU, so logits can
differ numerically from the GPU bfloat16 closed-loop run; the purpose is to
independently check that the qualitative action pattern does not depend on
GRU carry vs reset.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

torch.set_num_threads(8)

ROOT = Path("/root/claude-code-backup-20261028/code/uav_rgb")
EP = Path("/root/rivermind-data/uav_rgb/task73-v1-cfsitl-Yqw7XH/episode/sage3d_839992/tr_1_0")
CKPT = Path("/root/rivermind-data/uav_rgb/exp-direct-dino-v1-20261204-025625/best.pt")
OUT = Path(__file__).with_name("task73_cpu_replay.json")

import sys
sys.path.insert(0, str(ROOT))
from proto import direct_vln as dv
from proto.dino_encoder import DinoV3Encoder

manifest = json.loads((EP / "episode_manifest.json").read_text())
text = manifest["vln"]["text"]
actual = [json.loads(line) for line in (EP / "actions.jsonl").read_text().splitlines() if line.strip()]
actual_actions = [int(row["action_executed"]) for row in actual]

frames = []
for index in range(75):
    with Image.open(EP / f"rgb_{index:05d}.png") as image:
        frames.append(np.asarray(image.convert("RGB"), dtype=np.uint8, copy=True))

started = time.time()
encoder = DinoV3Encoder(device="cpu", dtype=torch.float32)
model, checkpoint = dv.load_policy_from_checkpoint(str(CKPT), device="cpu", encoder=encoder, map_location="cpu")
tokens = dv.encode_instruction(text, model.vocab, model.config.max_instruction_len)


def run(mode):
    hidden = None
    rows = []
    for index, frame in enumerate(frames):
        if mode == "reset16" and index % 16 == 0:
            hidden = None
        elif mode == "reset_each":
            hidden = None
        out = model.act(frame, tokens, hidden)
        hidden = out["hidden"]
        rows.append({
            "step": index,
            "action": int(out["action"][0]),
            "action_name": out["action_name"][0],
            "action_logits": [float(value) for value in out["action_logits"][0]],
            "stop_prob": float(out["stop_prob"][0]),
            "hidden_norm": float(torch.linalg.vector_norm(out["hidden"].float())),
        })
    return rows


payload = {
    "device": "cpu",
    "dino_dtype": "float32",
    "checkpoint": str(CKPT),
    "instruction": text,
    "actual_actions": actual_actions,
    "results": {},
}
for mode in ("carry", "reset16", "reset_each"):
    rows = run(mode)
    actions = [row["action"] for row in rows]
    payload["results"][mode] = rows
    payload["results"][mode + "_summary"] = {
        "n": len(rows),
        "action_counts": {dv.ACTION_NAMES[a]: actions.count(a) for a in range(4)},
        "switch_count": sum(1 for a, b in zip(actions, actions[1:]) if a != b),
        "match_actual": sum(1 for a, b in zip(actions, actual_actions) if a == b),
        "stop_max": max(row["stop_prob"] for row in rows),
        "stop_mean": sum(row["stop_prob"] for row in rows) / len(rows),
        "hidden_norm_first": rows[0]["hidden_norm"],
        "hidden_norm_last": rows[-1]["hidden_norm"],
    }
payload["elapsed_seconds"] = round(time.time() - started, 2)
OUT.write_text(json.dumps(payload, indent=2))
print(json.dumps({key: value for key, value in payload.items() if key != "results"}, ensure_ascii=False, indent=2))
for mode in ("carry", "reset16", "reset_each"):
    print(mode, payload["results"][mode + "_summary"])
