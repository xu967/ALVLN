#!/usr/bin/env python3
"""A mock closed-loop harness for the AerialVLN action/metric contract.

This is NOT an AerialVLN benchmark and NOT a model result. It exercises:
  reset -> policy -> 8-action step -> termination -> prediction record -> metrics

The mock environment uses the official 8-action names and step sizes, but a
flat 2D/3D point world, no Unreal rendering, no depth, no collision mesh. It is
a contract test for the evaluator and for future simulator adapters.

Policies:
  random: random non-STOP action; STOP only when max steps is reached
  forward: always MOVE_FORWARD; never STOPs
  oracle: diagnostic upper bound; turns toward the goal, forwards, stops <=1.5 m
          (uses privileged goal state, not a deployable policy)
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


class MockAerialVLNEnv:
    def __init__(self, goal, max_steps=40, bounds=100.0):
        self.goal = list(goal)
        self.max_steps = max_steps
        self.bounds = bounds
        self.reset()

    def reset(self):
        self.x, self.y, self.z = 0.0, 0.0, 0.0
        self.yaw = 0.0
        self.steps = 0
        self.stopped = False
        self.ended = False
        self.collision = False
        self.positions = [[self.x, self.y, self.z]]
        self.actions = []
        return self.obs()

    def obs(self):
        return {
            "rgb": None,
            "instruction": "mock instruction",
            "position": [self.x, self.y, self.z],
            "yaw": self.yaw,
            "steps": self.steps,
        }

    def _apply(self, action):
        if action == 0:
            self.stopped = True
            self.ended = True
            return
        if action == 1:
            self.x += FORWARD_M * math.cos(self.yaw)
            self.y += FORWARD_M * math.sin(self.yaw)
        elif action == 2:
            self.yaw -= TURN_RAD
        elif action == 3:
            self.yaw += TURN_RAD
        elif action == 4:
            self.z -= UP_DOWN_M
        elif action == 5:
            self.z += UP_DOWN_M
        elif action == 6:
            self.x += LATERAL_M * math.sin(self.yaw)
            self.y -= LATERAL_M * math.cos(self.yaw)
        elif action == 7:
            self.x -= LATERAL_M * math.sin(self.yaw)
            self.y += LATERAL_M * math.cos(self.yaw)
        else:
            raise ValueError(f"illegal action {action}")
        self.positions.append([self.x, self.y, self.z])
        if abs(self.x) > self.bounds or abs(self.y) > self.bounds or abs(self.z) > self.bounds:
            self.collision = True
            self.ended = True

    def step(self, action):
        if self.ended:
            raise RuntimeError("step after end")
        self.actions.append(action)
        self._apply(action)
        self.steps += 1
        if not self.ended and self.steps >= self.max_steps:
            self.ended = True
        return self.obs(), self.ended, {
            "stopped": self.stopped,
            "collision": self.collision,
            "steps": self.steps,
        }


class RandomPolicy:
    name = "random"

    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def act(self, obs):
        return self.rng.choice([1, 2, 3, 4, 5, 6, 7])


class ForwardPolicy:
    name = "forward"

    def act(self, obs):
        return 1


class OraclePolicy:
    name = "oracle_diagnostic"

    def __init__(self, stop_radius=1.5):
        self.stop_radius = stop_radius

    def act(self, obs):
        dx = obs["position"][0] - 0  # goal is injected by the runner
        raise NotImplementedError


def run_episode(policy, goal, max_steps=40, seed=0):
    env = MockAerialVLNEnv(goal, max_steps=max_steps)
    obs = env.reset()
    while not env.ended:
        if isinstance(policy, OraclePolicy):
            dx = goal[0] - env.x
            dy = goal[1] - env.y
            distance = math.hypot(dx, dy)
            if distance <= policy.stop_radius:
                action = 0
            else:
                target = math.atan2(dy, dx)
                diff = (target - env.yaw + math.pi) % (2 * math.pi) - math.pi
                if abs(diff) > math.radians(10):
                    action = 3 if diff > 0 else 2
                else:
                    action = 1
        else:
            action = policy.act(obs)
        obs, done, info = env.step(action)
    return {
        "episode_id": f"mock_{seed}",
        "positions": env.positions,
        "actions": env.actions,
        "stopped": env.stopped,
        "ended": env.ended,
        "collision": env.collision,
        "stable_termination": None if not env.stopped else True,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=40)
    parser.add_argument("--policy", choices=["random", "forward", "oracle"], default="random")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    if args.policy == "random":
        policy = RandomPolicy(args.seed)
    elif args.policy == "forward":
        policy = ForwardPolicy()
    else:
        policy = OraclePolicy()

    rows = []
    for i in range(args.episodes):
        angle = rng.uniform(-math.pi, math.pi)
        distance = rng.uniform(10.0, 60.0)
        goal = [distance * math.cos(angle), distance * math.sin(angle), 0.0]
        pred = run_episode(policy, goal, max_steps=args.max_steps, seed=i)
        gt = {
            "episode_id": pred["episode_id"],
            "goals": [{"position": goal}],
            "reference_path": [[0.0, 0.0, 0.0], goal],
        }
        metrics = em.episode_metrics(gt, pred, protocol="official")
        metrics["goal"] = goal
        rows.append(metrics)

    summary = {
        "mock_only": True,
        "warning": "not AerialVLN benchmark, no rendering, no learned model",
        "policy": policy.name,
        "episodes": args.episodes,
        "sr": round(sum(r["sr"] for r in rows) / len(rows), 6) if rows else None,
        "osr": round(sum(r["osr"] for r in rows) / len(rows), 6) if rows else None,
        "ne": round(sum(r["ne"] for r in rows if r["ne"] is not None) / max(1, sum(1 for r in rows if r["ne"] is not None)), 6),
        "collision_rate": round(sum(1 for r in rows if r["collision"]) / len(rows), 6) if rows else None,
        "rows": rows,
    }
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as handle:
            json.dump(summary, handle, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
