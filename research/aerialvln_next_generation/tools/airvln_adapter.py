#!/usr/bin/env python3
"""Adapter for AerialVLN episode annotations and the official AirSim simulator.

Backends:
  dry-run: kinematic point world using the official 8-action step sizes; no RGB.
  airsim:  direct AirSim VehicleClient; set pose + simGetImages at 224x224.

The adapter does not train and does not modify AerialVLN. The AirSim backend is
the only one that can produce real observations; it requires a running Unreal
environment and a working AirSim client. The dry-run backend is a contract test.

Usage:
  python3 -I tools/airvln_adapter.py --backend dry-run --split val_seen \
    --policy replay --episodes 3 --out /tmp/pred.jsonl --score

  /root/rivermind-data/uav_rgb/envs/airvln-adapter/bin/python tools/airvln_adapter.py \
    --backend airsim --split val_seen --policy random --episodes 1 \
    --port 41451 --out /tmp/airsim_pred.jsonl
"""
import argparse
import json
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eval_metrics as em  # noqa: E402

FORWARD_M = 5.0
UP_DOWN_M = 2.0
LATERAL_M = 5.0
TURN_RAD = math.radians(15.0)
SPLITS = ["train", "val_seen", "val_unseen", "test"]


def yaw_from_quaternion(w, x, y, z):
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def apply_action(pose, action):
    x, y, z, yaw = pose
    if action == 0:
        return [x, y, z, yaw]
    if action == 1:
        return [x + FORWARD_M * math.cos(yaw), y + FORWARD_M * math.sin(yaw), z, yaw]
    if action == 2:
        return [x, y, z, yaw - TURN_RAD]
    if action == 3:
        return [x, y, z, yaw + TURN_RAD]
    if action == 4:
        return [x, y, z - UP_DOWN_M, yaw]
    if action == 5:
        return [x, y, z + UP_DOWN_M, yaw]
    if action == 6:
        return [x + LATERAL_M * math.sin(yaw), y - LATERAL_M * math.cos(yaw), z, yaw]
    if action == 7:
        return [x - LATERAL_M * math.sin(yaw), y + LATERAL_M * math.cos(yaw), z, yaw]
    raise ValueError(f"illegal action {action}")


def counterfactual_partners(episodes, max_start_m=1.0, min_goal_m=10.0):
    """Same-start episode with the farthest goal, used as an instruction counterfactual.

    AerialVLN val_seen has episodes that start from the identical pose but fly to
    different goals under different instructions. Feeding episode A the
    instruction of B (same start, goal >= min_goal_m away) is a controlled test
    of whether the policy's behaviour depends on language at all.
    """
    out = {}
    for a in episodes:
        best = None
        for b in episodes:
            if b["episode_id"] == a["episode_id"]:
                continue
            start_gap = math.dist(a["start_position"], b["start_position"])
            if start_gap > max_start_m:
                continue
            goal_gap = math.dist(a["goals"][0]["position"], b["goals"][0]["position"])
            if goal_gap < min_goal_m:
                continue
            if best is None or goal_gap > best["goal_gap_m"]:
                best = {
                    "partner_episode_id": b["episode_id"],
                    "instruction": b["instruction"]["instruction_text"],
                    "goal": b["goals"][0]["position"],
                    "start_gap_m": round(start_gap, 6),
                    "goal_gap_m": round(goal_gap, 6),
                }
        if best is not None:
            out[a["episode_id"]] = best
    return out


def instruction_mode_episode(mode, episode, episodes, rng, min_goal_m=10.0):
    """Pick the episode whose instruction is fed to the policy under a control mode."""
    if mode == "true":
        return episode
    if mode == "empty":
        return None
    if mode == "random":
        others = [e for e in episodes if e["episode_id"] != episode["episode_id"]]
        return rng.choice(others) if others else episode
    if mode == "partner":
        best = None
        for other in episodes:
            if other["episode_id"] == episode["episode_id"]:
                continue
            if math.dist(episode["start_position"], other["start_position"]) > 1.0:
                continue
            gap = math.dist(episode["goals"][0]["position"], other["goals"][0]["position"])
            if gap >= min_goal_m and (best is None or gap > best[0]):
                best = (gap, other)
        return best[1] if best else None
    if mode == "opposite":
        sp = episode["start_position"]
        sr = episode["start_rotation"]
        yaw = yaw_from_quaternion(*sr)
        true_goal = episode["goals"][0]["position"]
        true_dir = math.atan2(true_goal[1] - sp[1], true_goal[0] - sp[0])
        best = None
        for other in episodes:
            if other["episode_id"] == episode["episode_id"]:
                continue
            goal = other["goals"][0]["position"]
            if math.dist(true_goal, goal) < min_goal_m:
                continue
            start_gap = math.dist(sp, other["start_position"])
            direction = math.atan2(goal[1] - sp[1], goal[0] - sp[0])
            diff = abs((direction - true_dir + math.pi) % (2 * math.pi) - math.pi)
            if diff < math.radians(120):
                continue
            # larger angular difference first; smaller start gap as tie-break
            score = (diff, -start_gap)
            if best is None or score > best[0]:
                best = (score, other)
        return best[1] if best else None
    raise ValueError(f"unknown instruction mode {mode}")


def expert_action(position, yaw, goal, stop_radius=2.0, turn_deg=15.0):
    """Geometric teacher used only to label DAgger frames at training time."""
    dx = float(goal[0]) - position[0]
    dy = float(goal[1]) - position[1]
    dz = float(goal[2]) - position[2]
    dist = math.hypot(dx, dy)
    bearing = (math.atan2(dy, dx) - yaw + math.pi) % (2 * math.pi) - math.pi
    if dist <= stop_radius and abs(dz) <= 1.0:
        return 0
    if bearing > math.radians(turn_deg):
        return 3
    if bearing < -math.radians(turn_deg):
        return 2
    if dz < -1.0:
        return 4
    if dz > 1.0:
        return 5
    return 1


def load_split(data_root, dataset, split):
    for path in [
        os.path.join(data_root, dataset, f"{split}.json"),
        os.path.join(data_root, f"{dataset}_{split}.json"),
        os.path.join(data_root, f"{split}.json"),
    ]:
        if os.path.exists(path):
            with open(path) as handle:
                return json.load(handle)["episodes"]
    raise FileNotFoundError(f"no {split}.json under {data_root}/{dataset}")


class DryRunBackend:
    name = "dry-run"

    def __init__(self, bounds=1000.0):
        self.bounds = bounds
        self.episode = None
        self.pose = None
        self.positions = []
        self.actions = []
        self.steps = 0
        self.stopped = False
        self.ended = False
        self.collision = False
        self.max_steps = 500

    def reset(self, episode, max_steps=500):
        self.episode = episode
        self.max_steps = max_steps
        sp = episode["start_position"]
        sr = episode["start_rotation"]
        yaw = yaw_from_quaternion(*sr)
        self.pose = [float(sp[0]), float(sp[1]), float(sp[2]), yaw]
        self.positions = [self.pose[:3]]
        self.actions = []
        self.steps = 0
        self.stopped = False
        self.ended = False
        self.collision = False
        return self.obs()

    def obs(self):
        return {
            "rgb": None,
            "instruction": self.episode["instruction"]["instruction_text"],
            "position": self.pose[:3],
            "yaw": self.pose[3],
            "steps": self.steps,
        }

    def step(self, action):
        if self.ended:
            raise RuntimeError("step after end")
        self.actions.append(action)
        if action == 0:
            self.stopped = True
            self.ended = True
        else:
            self.pose = apply_action(self.pose, action)
            self.positions.append(self.pose[:3])
            if any(abs(v) > self.bounds for v in self.pose[:3]):
                self.collision = True
                self.ended = True
        self.steps += 1
        if not self.ended and self.steps >= self.max_steps:
            self.ended = True
        return self.obs(), self.ended, {"stopped": self.stopped, "collision": self.collision}

    def close(self):
        pass


class AirSimBackend:
    name = "airsim"

    def __init__(self, host="127.0.0.1", port=41451, vehicle="Drone_1", timeout=30.0):
        import airsim  # lazy
        import numpy as np  # lazy

        self.airsim = airsim
        self.np = np
        self.vehicle = vehicle
        self.client = airsim.VehicleClient(ip=host, port=port, timeout_value=timeout)
        self.client.confirmConnection()
        self.episode = None
        self.pose = None
        self.positions = []
        self.actions = []
        self.steps = 0
        self.stopped = False
        self.ended = False
        self.collision = False
        self.max_steps = 500

    def _set_pose(self, pose):
        self.client.simSetVehiclePose(
            self.airsim.Pose(
                self.airsim.Vector3r(float(pose[0]), float(pose[1]), float(pose[2])),
                self.airsim.to_quaternion(0.0, 0.0, float(pose[3])),
            ),
            ignore_collision=True,
            vehicle_name=self.vehicle,
        )

    def _set_start_pose(self, position, rotation_wxyz):
        self.client.simSetVehiclePose(
            self.airsim.Pose(
                self.airsim.Vector3r(float(position[0]), float(position[1]), float(position[2])),
                self.airsim.Quaternionr(
                    x_val=float(rotation_wxyz[1]),
                    y_val=float(rotation_wxyz[2]),
                    z_val=float(rotation_wxyz[3]),
                    w_val=float(rotation_wxyz[0]),
                ),
            ),
            ignore_collision=True,
            vehicle_name=self.vehicle,
        )

    def _get_rgb(self):
        responses = self.client.simGetImages(
            [self.airsim.ImageRequest("front_0", self.airsim.ImageType.Scene, False, False)],
            vehicle_name=self.vehicle,
        )
        response = responses[0]
        raw = self.np.frombuffer(response.image_data_uint8, dtype=self.np.uint8)
        if raw.size != response.height * response.width * 3:
            raise RuntimeError(f"unexpected RGB size {raw.size} for {response.height}x{response.width}")
        return raw.reshape(response.height, response.width, 3).copy()

    def reset(self, episode, max_steps=500):
        self.episode = episode
        self.max_steps = max_steps
        sp = episode["start_position"]
        sr = episode["start_rotation"]
        self.pose = [float(sp[0]), float(sp[1]), float(sp[2]), yaw_from_quaternion(*sr)]
        self._set_start_pose(sp, sr)
        self.positions = [self.pose[:3]]
        self.actions = []
        self.steps = 0
        self.stopped = False
        self.ended = False
        self.collision = False
        return self.obs()

    def obs(self):
        return {
            "rgb": self._get_rgb(),
            "instruction": self.episode["instruction"]["instruction_text"],
            "position": self.pose[:3],
            "yaw": self.pose[3],
            "steps": self.steps,
        }

    def step(self, action):
        if self.ended:
            raise RuntimeError("step after end")
        self.actions.append(action)
        if action == 0:
            self.stopped = True
            self.ended = True
        else:
            self.pose = apply_action(self.pose, action)
            self._set_pose(self.pose)
            self.positions.append(self.pose[:3])
            try:
                self.collision = bool(self.client.simGetCollisionInfo(vehicle_name=self.vehicle).has_collided)
            except Exception:
                self.collision = False
            if self.collision:
                self.ended = True
        self.steps += 1
        if not self.ended and self.steps >= self.max_steps:
            self.ended = True
        return self.obs(), self.ended, {"stopped": self.stopped, "collision": self.collision}

    def close(self):
        try:
            self.client.close()
        except Exception:
            pass


class RandomPolicy:
    name = "random"

    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def act(self, obs):
        return self.rng.choice([1, 2, 3, 4, 5, 6, 7])


class ForwardPolicy:
    """Goal-blind baseline: always fly forward, never stop."""

    name = "forward"

    def act(self, obs):
        return 1


class ReplayPolicy:
    name = "replay"

    def __init__(self, actions):
        self.actions = list(actions)
        self.index = 0

    def act(self, obs):
        if self.index >= len(self.actions):
            return 0
        action = self.actions[self.index]
        self.index += 1
        return action


class ModelPolicy:
    """Closed-loop policy supporting both SG-PGFormer (spatial patches + 225-token text)
    and legacy offline_baseline checkpoints.

    Input: 224x224 RGB from AirSim + instruction text (+ optional onboard IMU roll/pitch).
    Zero depth, world position, goal, or expert path leakage.
    """

    name = "model"

    def __init__(self, ckpt, clip_dir, instruction, device=None, stop_threshold=None, confirm_steps=2):
        import numpy as np
        import torch

        self.np = np
        self.torch = torch
        self.confirm_steps = max(1, int(confirm_steps))
        self.stop_streak = 0
        self.last_stop_prob = None
        self.last_progress = None
        self.last_raw_action = None
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        state = torch.load(ckpt, map_location="cpu")
        self.is_sgpg = "arch" in state and "config" in state and "use_spatial_patches" in state["config"]

        if self.is_sgpg:
            parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            if parent_dir not in sys.path:
                sys.path.insert(0, parent_dir)
            from sg_pgformer.baselines import MODEL_BUILDERS
            from sg_pgformer.encoder import ClipSpatialTextEncoder
            from sg_pgformer.model import SGPGConfig, START_ACTION_TOKEN, compose_official_probs

            self._start_token = START_ACTION_TOKEN
            self._compose = compose_official_probs
            self.cfg = SGPGConfig(**state["config"])
            self.max_len = self.cfg.max_frames
            self.stop_threshold = (
                float(stop_threshold) if stop_threshold is not None
                else float(state.get("calibrated_stop_threshold", 0.50))
            )
            self.model = MODEL_BUILDERS[self.cfg.arch](self.cfg).to(self.device).eval()
            self.model.load_state_dict(state["model"])
            self.encoder = ClipSpatialTextEncoder(clip_dir, device=self.device)
            toks, msks = self.encoder.encode_long_texts([instruction])
            self.txt = torch.from_numpy(toks.astype(np.float32)).to(self.device)
            self.txt_mask = torch.from_numpy(msks.astype(bool)).to(self.device)
            self.patches_hist = []
            self.imu_hist = []
            self.prev_hist = [START_ACTION_TOKEN]
            return

        from transformers import CLIPModel, CLIPProcessor
        import offline_baseline as ob

        self.stop_threshold = stop_threshold
        cfg = state.get("config", {})
        self.token_text = cfg.get("token_text", False)
        self.max_len = int(state["model"]["pos.weight"].shape[0])
        self.model = ob.TemporalPolicy(
            d=cfg.get("d", ob.D_MODEL),
            layers=cfg.get("layers", ob.N_LAYERS),
            heads=cfg.get("heads", ob.N_HEADS),
            aux=cfg.get("aux", False),
            token_text=self.token_text,
            max_len=self.max_len,
        ).to(self.device).eval()
        self.model.load_state_dict(state["model"])
        self.clip = CLIPModel.from_pretrained(clip_dir).to(self.device).eval()
        if self.device.type == "cuda":
            self.clip = self.clip.half()
        self.processor = CLIPProcessor.from_pretrained(clip_dir)
        self.to_pixel = ob.to_pixel_values
        self.feats = []
        self.txt_mask = None
        with torch.no_grad():
            if self.token_text:
                inputs = self.processor(
                    text=[instruction], return_tensors="pt", padding="max_length", truncation=True, max_length=77
                ).to(self.device)
                self.txt = self.clip.text_model(
                    input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]
                ).last_hidden_state.float()
                self.txt_mask = inputs["attention_mask"].bool()
            else:
                inputs = self.processor(
                    text=[instruction], return_tensors="pt", padding=True, truncation=True, max_length=77
                ).to(self.device)
                self.txt = self.clip.get_text_features(**inputs).float()

    def act(self, obs):
        torch = self.torch
        if self.is_sgpg:
            patch_np = self.encoder.encode_image_patches([obs["rgb"]], batch_size=1)[0].astype(self.np.float32)
            roll = float(obs.get("roll", 0.0))
            pitch = float(obs.get("pitch", 0.0))
            self.patches_hist.append(patch_np)
            self.imu_hist.append([roll, pitch])
            win = self.max_len
            pat_t = torch.from_numpy(self.np.stack(self.patches_hist[-win:])).unsqueeze(0).to(self.device)
            imu_t = torch.tensor(self.imu_hist[-win:], dtype=torch.float32, device=self.device).unsqueeze(0)
            prv_t = torch.tensor(self.prev_hist[-win:], dtype=torch.long, device=self.device).unsqueeze(0)
            with torch.no_grad():
                out = self.model(pat_t, self.txt, self.txt_mask, prv_t, imu_rp=imu_t)
                _, preds = self._compose(
                    out, coupled_stop=self.cfg.coupled_stop, stop_threshold=self.stop_threshold, min_progress=0.35
                )
                raw_stop_p = float(torch.sigmoid(out.stop_logit[0, -1]).item())
                prog_p = float(out.progress_pred[0, -1].item())
                motion_act = int(out.motion_logits[0, -1].argmax().item()) + (0 if self.cfg.coupled_stop else 1)
            self.last_stop_prob = raw_stop_p
            self.last_progress = prog_p
            self.last_raw_action = int(preds[0, -1].item())
            want_stop = (raw_stop_p >= self.stop_threshold) and (prog_p >= 0.35 or self.cfg.coupled_stop)
            self.stop_streak = (self.stop_streak + 1) if want_stop else 0
            chosen = 0 if self.stop_streak >= self.confirm_steps else motion_act
            self.prev_hist.append(chosen)
            return chosen

        with torch.no_grad():
            pixel = self.to_pixel([obs["rgb"]]).to(self.device)
            if self.device.type == "cuda":
                pixel = pixel.half()
            feat = self.clip.get_image_features(pixel_values=pixel).float().cpu()
        self.feats.append(feat)
        seq = torch.cat(self.feats[-(self.max_len - 1):], dim=0).unsqueeze(0).to(self.device)
        logits, stop = self.model(seq, self.txt, txt_mask=self.txt_mask)
        action = int(logits[0, -1].argmax().item())
        self.last_raw_action = action
        self.last_stop_prob = float(torch.sigmoid(stop[0, -1]).item())
        if self.stop_threshold is not None and self.last_stop_prob >= self.stop_threshold:
            action = 0
        return action


class GoalOraclePolicy:
    name = "oracle_diagnostic"

    def __init__(self, goal, stop_radius=1.5):
        self.goal = goal
        self.stop_radius = stop_radius

    def act(self, obs):
        dx = self.goal[0] - obs["position"][0]
        dy = self.goal[1] - obs["position"][1]
        if math.hypot(dx, dy) <= self.stop_radius:
            return 0
        target = math.atan2(dy, dx)
        diff = (target - obs["yaw"] + math.pi) % (2 * math.pi) - math.pi
        if abs(diff) > math.radians(10):
            return 3 if diff > 0 else 2
        return 1


def run_episode(episode, backend, policy, max_steps, save_rgb=None, save_frames=None,
                goal=None, partner_goal=None, step_log=None, instruction_mode=None):
    from PIL import Image

    obs = backend.reset(episode, max_steps=max_steps)
    if save_rgb is not None and obs.get("rgb") is not None:
        os.makedirs(save_rgb, exist_ok=True)
        Image.fromarray(obs["rgb"]).save(os.path.join(save_rgb, f"{episode['episode_id']}_t0.png"))
    frame_dir = None
    frame_idx = 0
    if save_frames is not None:
        frame_dir = os.path.join(save_frames, episode["episode_id"])
        os.makedirs(frame_dir, exist_ok=True)
        if obs.get("rgb") is not None:
            Image.fromarray(obs["rgb"]).save(os.path.join(frame_dir, f"step_{frame_idx:04d}.png"))
    while not backend.ended:
        action = policy.act(obs)
        if step_log is not None:
            pos = obs["position"]
            entry = {
                "episode_id": episode["episode_id"],
                "instruction_mode": instruction_mode,
                "step": backend.steps,
                "position": [float(v) for v in pos],
                "yaw": float(obs["yaw"]),
                "action": int(action),
                "raw_action": getattr(policy, "last_raw_action", None),
                "stop_prob": getattr(policy, "last_stop_prob", None),
            }
            if goal is not None:
                entry["expert_action"] = expert_action(pos, obs["yaw"], goal)
                entry["distance_to_goal_m"] = round(
                    math.hypot(float(goal[0]) - pos[0], float(goal[1]) - pos[1]), 4)
            if partner_goal is not None:
                entry["distance_to_partner_goal_m"] = round(
                    math.hypot(float(partner_goal[0]) - pos[0],
                               float(partner_goal[1]) - pos[1]), 4)
            step_log.append(entry)
        obs, done, info = backend.step(action)
        frame_idx += 1
        if frame_dir is not None and obs.get("rgb") is not None:
            Image.fromarray(obs["rgb"]).save(os.path.join(frame_dir, f"step_{frame_idx:04d}.png"))
    return {
        "episode_id": episode["episode_id"],
        "positions": backend.positions,
        "actions": backend.actions,
        "stopped": backend.stopped,
        "ended": backend.ended,
        "collision": backend.collision,
        "stable_termination": None if not backend.stopped else True,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["dry-run", "airsim"], default="dry-run")
    parser.add_argument("--data-root", default="/root/rivermind-data/scratch_audit/nextgen/variants")
    parser.add_argument("--dataset", default="AerialVLN-S")
    parser.add_argument("--split", choices=SPLITS, default="val_seen")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--scene", type=int, default=None,
                        help="only episodes from this scene_id; the loaded Unreal env must match it")
    parser.add_argument("--policy", choices=["replay", "random", "forward", "oracle", "model"],
                        default="replay")
    parser.add_argument("--ckpt", default="/root/rivermind-data/uav_rgb/alvln-offline-baseline/ckpt/best.pt")
    parser.add_argument("--clip-dir", default="/root/rivermind-data/uav_rgb/baselines/clip-vit-base-patch32/"
                                                   "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268")
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=41451)
    parser.add_argument("--vehicle", default="Drone_1")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--out", default=None)
    parser.add_argument("--save-rgb", default=None, help="directory for each episode's first RGB frame (PNG)")
    parser.add_argument("--save-frames", default=None,
                        help="directory for every step's RGB; use with --policy replay for frame-matched tests")
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--swap-instruction", action="store_true",
                        help="backward-compatible alias for --instruction-mode partner")
    parser.add_argument("--instruction-mode",
                        choices=["true", "partner", "opposite", "random", "empty"],
                        default="true", help="which instruction is fed to the policy")
    parser.add_argument("--require-control", choices=["none", "partner", "opposite", "both"],
                        default="none",
                        help="restrict to episodes that have the requested control instruction")
    parser.add_argument("--stop-threshold", type=float, default=None,
                        help="emit STOP when the independent STOP head exceeds this probability")
    parser.add_argument("--step-log", default=None,
                        help="JSONL with per-step pose, action, stop probability and expert action")
    args = parser.parse_args()
    if args.swap_instruction:
        args.instruction_mode = "partner"

    episodes = load_split(args.data_root, args.dataset, args.split)
    if args.scene is not None:
        episodes = [e for e in episodes if e["scene_id"] == args.scene]
    scene_episodes = list(episodes)
    if args.require_control in ("partner", "both"):
        episodes = [e for e in episodes
                    if instruction_mode_episode("partner", e, scene_episodes, random.Random(0))]
    if args.require_control in ("opposite", "both"):
        episodes = [e for e in episodes
                    if instruction_mode_episode("opposite", e, scene_episodes, random.Random(0))]
    partners = (counterfactual_partners(scene_episodes)
                if args.instruction_mode == "partner" else {})
    if args.instruction_mode == "partner":
        episodes = [e for e in episodes if e["episode_id"] in partners]
    episodes = episodes[: args.episodes]
    rng = random.Random(0)
    step_handle = open(args.step_log, "w") if args.step_log else None
    if args.backend == "airsim":
        try:
            backend = AirSimBackend(args.host, args.port, args.vehicle, args.timeout)
        except Exception as exc:
            print(f"cannot connect to AirSim: {exc}", file=sys.stderr)
            print("start the Unreal scene and confirm AirSim is listening on the requested port", file=sys.stderr)
            return 2
    else:
        backend = DryRunBackend()

    predictions = []
    rows = []
    try:
        for episode in episodes:
            chosen = instruction_mode_episode(args.instruction_mode, episode, scene_episodes, rng)
            if chosen is None and args.instruction_mode != "empty":
                continue
            instruction = ("" if args.instruction_mode == "empty"
                           else chosen["instruction"]["instruction_text"])
            partner = partners.get(episode["episode_id"])
            partner_goal = partner["goal"] if partner else None
            if args.policy == "replay":
                policy = ReplayPolicy(episode["actions"])
            elif args.policy == "random":
                policy = RandomPolicy(seed=0)
            elif args.policy == "forward":
                policy = ForwardPolicy()
            elif args.policy == "model":
                policy = ModelPolicy(args.ckpt, args.clip_dir, instruction,
                                     stop_threshold=args.stop_threshold)
            else:
                policy = GoalOraclePolicy(episode["goals"][0]["position"])
            step_entries = [] if step_handle is not None else None
            pred = run_episode(episode, backend, policy, args.max_steps, save_rgb=args.save_rgb,
                               save_frames=args.save_frames,
                               goal=episode["goals"][0]["position"],
                               partner_goal=partner_goal,
                               step_log=step_entries,
                               instruction_mode=args.instruction_mode)
            if step_handle is not None:
                for entry in step_entries:
                    step_handle.write(json.dumps(entry) + "\n")
                step_handle.flush()
            pred["instruction_used"] = instruction
            pred["instruction_mode"] = args.instruction_mode
            pred["swapped"] = chosen is not None and chosen["episode_id"] != episode["episode_id"]
            if chosen is not None and chosen["episode_id"] != episode["episode_id"]:
                pred["instruction_episode_id"] = chosen["episode_id"]
            if partner is not None:
                pred.update({
                    "partner_episode_id": partner["partner_episode_id"],
                    "partner_goal": partner["goal"],
                    "partner_goal_gap_m": partner["goal_gap_m"],
                    "partner_start_gap_m": partner["start_gap_m"],
                })
                if pred["positions"]:
                    pne = em.distance_2d(pred["positions"][-1], partner["goal"])
                    pred["partner_ne_m"] = round(pne, 6)
                    pred["partner_success_official"] = float(
                        bool(pred["ended"]) and pne <= em.SUCCESS_RADIUS_M)
            predictions.append(pred)
            if args.score:
                rows.append(em.episode_metrics(episode, pred))
    finally:
        backend.close()
        if step_handle is not None:
            step_handle.close()

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as handle:
            for row in predictions:
                handle.write(json.dumps(row) + "\n")
    summary = {
        "backend": backend.name,
        "split": args.split,
        "episodes": len(predictions),
        "policy": args.policy,
        "condition": args.instruction_mode,
        "stop_threshold": args.stop_threshold,
        "max_steps": args.max_steps,
        "warning": "dry-run is not a simulator result" if backend.name == "dry-run" else "AirSim result; confirm scene/settings",
    }
    if args.score:
        summary.update(em.aggregate(rows, [e["episode_id"] for e in episodes], set(), [], "official"))
        summary.pop("per_episode", None)
    print(json.dumps(summary, indent=2))
    return 0 if summary.get("missing", 0) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
