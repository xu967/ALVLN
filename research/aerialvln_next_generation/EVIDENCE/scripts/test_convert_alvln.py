#!/usr/bin/env python3
"""Small synthetic tests for convert_alvln.py. No real data needed."""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
CONVERT = os.path.join(HERE, "convert_alvln.py")


def episode(eid, actions, ref_len=None, instruction="go forward and stop"):
    ref_len = ref_len or len(actions)
    return {
        "episode_id": eid,
        "trajectory_id": f"t_{eid}",
        "scene_id": 1,
        "start_position": [0.0, 0.0, 0.0],
        "start_rotation": [1.0, 0.0, 0.0, 0.0],
        "instruction": {"instruction_text": instruction},
        "goals": [{"position": [5.0 * (ref_len - 1), 0.0, 0.0]}],
        "reference_path": [[5.0 * i, 0.0, 0.0, 0.0, 0.0, 0.0] for i in range(ref_len)],
        "actions": actions,
    }


def write_split(root, name, episodes):
    with open(os.path.join(root, f"synthetic_{name}.json"), "w") as handle:
        json.dump({"episodes": episodes}, handle)


def run(root, manifest, sample):
    cmd = [
        sys.executable, "-I", CONVERT,
        "--data-root", root,
        "--dataset", "synthetic",
        "--manifest", manifest,
        "--sample", sample,
    ]
    return subprocess.run(cmd, text=True, capture_output=True)


def main():
    with tempfile.TemporaryDirectory() as root:
        valid = episode("e1", [1, 0])
        valid_val = episode("e1_val", [1, 0])
        valid_unseen = episode("e1_unseen", [1, 0])
        illegal = episode("e2", [8, 0])
        write_split(root, "train", [valid, illegal])
        write_split(root, "val_seen", [valid_val])
        write_split(root, "val_unseen", [valid_unseen])
        write_split(root, "test", [{"episode_id": "e3", "trajectory_id": "t3", "scene_id": 1,
                                     "start_position": [0, 0, 0], "start_rotation": [1, 0, 0, 0],
                                     "instruction": {"instruction_text": "test only"}}])
        manifest = os.path.join(root, "manifest.json")
        sample = os.path.join(root, "sample.json")
        result = run(root, manifest, sample)
        assert result.returncode == 1, result.stdout + result.stderr
        data = json.load(open(manifest))
        assert data["status"] == "fail", data
        assert any("illegal_action" in e for e in data["hard_errors"]), data["hard_errors"]

        # Remove the illegal episode and expect a pass.
        write_split(root, "train", [valid])
        result = run(root, manifest, sample)
        assert result.returncode == 0, result.stdout + result.stderr
        data = json.load(open(manifest))
        assert data["status"] == "pass", data
        assert data["splits"]["train"]["episodes"] == 1
        assert data["splits"]["test"]["labels_available"] is False
        print("test_convert_alvln: OK")


if __name__ == "__main__":
    main()
