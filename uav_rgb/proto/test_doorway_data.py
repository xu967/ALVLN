"""训练只收验收通过的拟合示范。任何开发或来源损坏的回合都应在训练前报错。"""
from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import torch

from proto import doorway_data as data
from proto import doorway_training as training

door = import_module("sim.3dgs.doorway")
flight = import_module("sim.3dgs.test_doorway").flight


class TestDoorwayData(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / "episodes" / "F0-after"
        self.folder.mkdir(parents=True)
        self.actions, self.trace, self.coast = flight()
        text = door.INSTRUCTIONS["after"]
        params = import_module("sim.3dgs.dynamics").CfSitlParams.from_json(lib_version=31)
        dynamics = dict(params.manifest(), seed=421)
        self.man = dict(schema="navlab.episode.v1", split="train", split_policy=data.PRIMARY, teacher="doorway_rgb",
                        geometry_gid="c8e12ade08798e73", completed=True,
                        stopped_on_collision=False, truncated_on_collision=False,
                        camera=dict(width=640, height=640, fov_deg=60., level_horizon=False, mount=params.camera_mount),
                        dynamics_params=dynamics,
                        executed_by="doorway_rgb", dynamics_backend="cf_sitl", collision_model="v2",
                        seed=421, episode_id=0, stopped_by_agent=True, terminal_reason="agent_stop",
                        requested_steps=64, hold_s=.5, num_steps=2, stop_on_request=True, task_id="fit",
                        scene=dict(name=door.SCENE, ply_sha256=door.PLY_SHA256, spawn=door.SPAWN,
                                   scene_json_sha256="7daff296195651071ebd82113dce223e0de057d1827f96e1960329f1cf770f61"),
                        beta=0., dagger_round=0,
                        validity=dict(camera_verified=True, physics_verified=True, episode_executed=True),
                        vln=dict(text=text, supplied_text=text, manual_demo=False, blind_rgb=False))
        for i, a in enumerate(self.actions):
            image = np.full((640, 640, 3), i, dtype=np.uint8)
            t = i * 500_000_000
            a["pose_before"]["z"] = 1.2
            a["pose_gt"] = dict(zip("xyz", self.trace[(i + 1) * door.PER_STEP - 1]["pos"]))
            a.update(collision=False, yaw_before=90., frame=f"rgb_{i:05d}.png", rgb_ok=True,
                     rgb_sha256=sha256(image.tobytes()).hexdigest(),
                     timestamp_ns=t, pose_ts=t, rgb_ts=t, sim_dt=.5, action_expert=None, depth_file=None)
            Image.fromarray(image).save(self.folder / a["frame"])
        self.row = dict(role="fit", view="F0", task_id="fit", instruction=text, steps=2, spawn=door.SPAWN,
                        ready=dict(self.actions[0]["pose_before"]), ready_yaw=90., terminal_reason="agent_stop", stopped=True,
                        **door.evaluate("after", self.actions, self.trace, self.coast))
        self.record = dict(directory="episodes/F0-after", goal="after", pair=0)
        self.path = self.root / "fit.json"

    def write(self):
        (self.folder / "episode_manifest.json").write_text(json.dumps(self.man))
        for key in ("actions", "trace", "coast"):
            lines = [json.dumps(row) for row in getattr(self, key)]
            (self.folder / (key + ".jsonl")).write_text("\n".join(lines))
        hashes = {p.name: sha256(p.read_bytes()).hexdigest() for p in self.folder.glob("*.json*")}
        (self.root / "results.json").write_text(json.dumps([dict(self.row, hashes=hashes)]))
        doc = dict(schema="uavrgb.doorway-fit.v1", phrases=[list(door.INSTRUCTIONS.values())],
                   order=[[0]], episodes=[dict(self.record, hashes=hashes)])
        self.path.write_text(json.dumps(doc))

    def test_recheck_raw_inputs_and_previous_execution(self):
        self.write()
        demos, phrases, slots = data.read_fit(self.path)
        self.assertEqual(phrases, [list(door.INSTRUCTIONS.values())])
        self.assertEqual(slots.tolist(), [[0]])
        encoder = Mock()
        with patch.object(data, "pool_rgb", return_value=torch.zeros(1, 25, 768)):
            batch = data.encode_flights(demos, encoder)
        self.assertEqual(batch["previous"].tolist(), [[4, 1]])
        self.assertEqual(batch["actions"].tolist(), [[1, 0]])
        self.assertEqual(batch["stops"].tolist(), [[0., 1.]])
        self.assertEqual(batch["valid"].tolist(), [[True, True]])
        self.assertEqual(batch["features"].shape, (2, 25, 768))
        self.assertFalse(set(batch) & {"goal", "pose", "trace", "depth", "scene", "route"})
        (self.folder / "rgb_00000.png").write_bytes((self.folder / "rgb_00001.png").read_bytes())
        with self.assertRaisesRegex(ValueError, "RGB"):
            data.encode_flights(demos, encoder)

    def test_diagnostic_failed_or_privileged_input_never_enters_fit(self):
        for item, key, invalid in ((self.man, "split_policy", "diag-vln-eval"), (self.man, "split", "val"),
                                   (self.man, "planner", "astar"), (self.row, "role", "dev"),
                                   (self.row, "delayed_collision", True), (self.actions[0], "action_expert", 0),
                                   (self.actions[0], "rgb_ts", 1), (self.man, "seed", 422),
                                   (self.man["validity"], "physics_verified", False)):
            with self.subTest(key=key), patch.dict(item, {key: invalid}), self.assertRaises(ValueError):
                self.write()
                data.read_fit(self.path)

    def test_manifest_binds_telemetry_and_correct_task(self):
        self.write()
        (self.folder / "coast.jsonl").write_text("")
        with self.assertRaisesRegex(ValueError, "摘要"):
            data.read_fit(self.path)
        self.trace[-1]["pos"][0] = 4.1
        self.write()
        with self.assertRaisesRegex(ValueError, "验收"):
            data.read_fit(self.path)

    def test_reject_contradictory_records_even_with_updated_hashes(self):
        for item, key, invalid in ((self.row, "steps", 42), (self.row, "collision", True),
                                   (self.row, "source", data.SEARCH),
                                   (self.man, "student_ckpt_sha256", "0" * 64),
                                   (self.man, "stopped_on_goal", True),
                                   (self.actions[0], "action_intervention", "dagger_expert"),
                                   (self.actions[0], "intent", "before"),
                                   (self.actions[0], "action_proposed", 3),
                                   (self.actions[1], "previous", 2),
                                   (self.row, "error", "crash"), (self.row, "failed", ["inside"]),
                                   (self.row, "spawn", {}), (self.row, "stop_s", 100),
                                   (self.row, "ready", {}), (self.row, "ready_yaw", 0.),
                                   (self.row, "terminal_reason", "collision"), (self.row, "stopped", False),
                                   (self.man["camera"], "mount", {"pitch_deg": 85}),
                                   (self.man["dynamics_params"], "camera_mount", {}),
                                   (self.man["dynamics_params"], "seed", 0),
                                   (self.man["dynamics_params"], "params_sha256", "a" * 64),
                                   (self.man, "completed", False), (self.man, "schema", "other"),
                                   (self.man, "truncated_on_collision", True), (self.man, "geometry_gid", "dev"),
                                   (self.man, "n_expert_executed", 1), (self.man["camera"], "level_horizon", True),
                                   (self.actions[0], "stop_expert", True),
                                   (self.man["scene"], "scene_json_sha256", "other"),
                                   (self.man["scene"], "waypoint", {"x": 1}),
                                   (self.actions[1]["pose_before"], "x", 4.2),
                                   (self.actions[0]["pose_gt"], "y", 4.2),
                                   (self.actions[0], "demonstration", data.SEARCH)):
            with self.subTest(key=key), patch.dict(item, {key: invalid}), self.assertRaises(ValueError):
                self.write()
                data.read_fit(self.path)

    def test_check_rejects_missing_training_actions_before_loading_models(self):
        self.write()
        doc = json.loads(self.path.read_text())
        doc["phrases"].extend([["甲", "乙"], ["丙", "丁"], ["戊", "己"]])
        doc["order"] = [[i % 4] for i in range(48)]
        self.path.write_text(json.dumps(doc))
        with patch.dict(os.environ, UAVRGB_DOORWAY_FIT=str(self.path), UAVRGB_DOORWAY_LOSS="imitation",
                        UAVRGB_VLM_MODEL=str(self.root)), patch.object(training, "language_digest") as load:
            with self.assertRaisesRegex(ValueError, "四种动作"):
                training.train(None)
        load.assert_not_called()

    def test_duplicate_receipt_does_not_override_a_diagnostic_flight(self):
        self.write()
        path = self.root / "results.json"
        row, = json.loads(path.read_text())
        path.write_text(json.dumps([dict(row, role="dev"), row]))
        with self.assertRaisesRegex(ValueError, "重复"):
            data.read_fit(self.path)

    def test_invalid_schedule_is_rejected(self):
        self.write()
        doc = json.loads(self.path.read_text())
        for change in (dict(order=[[1]]), dict(order=[[0, 0]]), dict(order=[[0.9]]), dict(order=[[0], [False]]),
                       dict(phrases=[*doc["phrases"], ["甲", " 甲 "]], order=[[0], [1]]),
                       dict(phrases=[["甲", "甲"]]), dict(phrases=[["", "乙"]]), dict(episodes=[])):
            self.path.write_text(json.dumps(dict(doc, **change)))
            with self.subTest(change=change), self.assertRaises(ValueError):
                data.read_fit(self.path)

    def test_pairs_share_the_entire_history_up_to_the_first_different_action(self):
        a = data.Flight(self.folder, data.PRIMARY, 0, 0, ("a", "b", "c"), (2, 1, 0))
        b = data.Flight(self.folder, data.PRIMARY, 1, 0, ("a", "b", "z"), (2, 0, 0))
        single = data.Flight(self.folder, data.PRIMARY, 1, 1, ("z",), (0,))
        slots = torch.tensor([[1, 1, 2]])
        mate, fork = data.pair_indices([a, b, single], slots)
        self.assertEqual(mate.tolist(), [1, 0, -1])
        self.assertEqual(fork.tolist(), [1, 1, -1])
        for bad in (data.Flight(self.folder, data.PRIMARY, 1, 0, ("a", "x", "z"), (2, 0, 0)),
                    data.Flight(self.folder, data.PRIMARY, 1, 0, ("a", "b"), (2, 0)), a):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                data.pair_indices([a, bad], slots[:, :2])
        with self.assertRaises(ValueError):
            data.pair_indices([a, b], torch.tensor([[0, 1]]))
        with self.assertRaises(ValueError):
            data.pair_indices([a, b, b], slots)


if __name__ == "__main__":
    unittest.main()
