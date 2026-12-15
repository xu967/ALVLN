"""门洞四格回放须复核登记任务，不能从门侧、终态或原句猜答案。"""
import hashlib
import importlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

video = importlib.import_module("sim.3dgs.video")
run = importlib.import_module("sim.3dgs.run_doorway")
flight = importlib.import_module("sim.3dgs.test_doorway").flight
door = run.doorway


class TestDoorwayVideo(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.scene = dict(path="scene.json", name=door.SCENE, spawn=door.SPAWN)
        self.cam = SimpleNamespace(backend="gsplat", width=640, height=640, fov_deg=60.)
        self.occ = SimpleNamespace(collision_model="v2", raw=np.empty(0))
        self.initial = dict(pose=[4.2, .9, 1.2], velocity=[.01, .02, 0.], quat=[1., 0., 0., 0.])
        self.enterContext(patch.object(run, "load_apartment", return_value=(self.scene, {"scene_json_sha256": "sha"})))
        self.enterContext(patch.object(run.CfSitlParams, "from_json", return_value=SimpleNamespace(camera_mount={})))
        self.replay = self.enterContext(patch.object(door, "replay"))

    def record(self, goal="after", *, delayed=False, stop=True):
        self.folder = self.root / (goal or "manual")
        self.folder.mkdir(exist_ok=True)
        self.actions, self.trace, self.coast = flight([4.2] * 6 if goal == "before" else
                                                     [4.2, 4., 3.8, 3.7, 3.5, 3.2], stop=stop)
        for row in self.trace + self.coast:
            row["quat"] = self.initial["quat"]
        for i, act in enumerate(self.actions):
            frame = np.full((640, 640, 3), (40, 70 + i, 120), np.uint8)
            digest = hashlib.sha256(frame[:, :, ::-1].tobytes()).hexdigest()
            act["pose_before"]["z"] = 1.2
            ts = round(i * door.HOLD_S * 1e9)
            act.update(intent=goal or "after", collision=False, rgb_ts=ts, timestamp_ns=ts, pose_ts=ts, action_expert=None,
                       frame=f"rgb_{i:05d}.png", rgb_ok=True, rgb_sha256=digest, door_phase="test")
            self.assertTrue(cv2.imwrite(str(self.folder / act["frame"]), frame))
        text = door.INSTRUCTIONS[goal or "after"]
        request = dict(goal=goal, instruction=text, success=None)
        self.requests = dict(protocol=door.PROTOCOL, seed=door.SEED, n_requested=1, episodes=[request])
        reason = "agent_stop" if stop else "budget_exhausted"
        row = dict(request, dir=self.folder.name, steps=2, stopped=stop, intent=goal or "after",
                   terminal_reason=reason, collision=delayed, delayed_collision=delayed)
        if goal:
            row.update(door.evaluate(goal, self.actions, self.trace, self.coast, delayed_collision=delayed))
        self.report = dict(self.requests, episodes=[row], mesh_sha256=door.MESH_SHA256, scene_sha256="sha")
        self.man = dict(episode_id=0, seed=421, split_policy="diag-vln-eval", error=None, num_steps=2,
                        teacher="doorway_rgb", executed_by="doorway_rgb", beta=0., dagger_round=0, planner=None,
                        dynamics_backend="cf_sitl", collision_model="v2",
                        renderer=dict(backend="gsplat"), dynamics_params=dict(camera_mount={}),
                        requested_steps=door.STEPS, completed=True, stop_on_request=True,
                        stopped_on_collision=False, truncated_on_collision=False,
                        stopped_by_agent=stop, terminal_reason=reason, initial_body_quat_wxyz=self.initial["quat"],
                        validity=dict(camera_verified=True, physics_verified=True, episode_executed=True),
                        camera=dict(door.CAMERA, mount={}, level_horizon=False), hold_s=.5,
                        scene=dict(name=door.SCENE, spawn=door.SPAWN, scene_json_sha256="sha", ply_sha256=door.PLY_SHA256),
                        vln=dict(text=text, supplied_text=text, manual_demo=True, blind_rgb=False))
        self.replay.return_value = self.initial, list(self.coast), delayed
        self.save()

    def save(self):
        for name, report in (("requests.json", self.requests), ("vln_eval.json", self.report)):
            (self.root / name).write_text(json.dumps(report))
        run.collect._write_json_atomic(str(self.folder / "episode_manifest.json"), self.man)
        for name in ("actions", "trace", "coast"):
            run.collect._write_jsonl(self.folder / f"{name}.jsonl", getattr(self, name))

    def render(self):
        with (patch.object(video.vl, "VideoSink") as sink, patch.object(video, "HOLD_END_S", .1),
              patch.object(video, "_render", return_value=np.zeros((640, 640, 3), np.uint8)),
              patch.object(video, "_draw_body", return_value=None), patch.object(video.vl, "panel") as panel):
            self.sink = sink
            info = video.compose_views_video(str(self.folder), self.scene, self.cam, {}, self.occ,
                                             result="SUCCESS forged", quality="low")
        return info, [call.args for call in panel.call_args_list]

    def test_legacy_pair_uses_verified_score_and_coast_without_extra_decisions(self):
        for goal in ("after", "before"):
            self.record(goal)
            info, panels = self.render()
            self.assertEqual(info["frames"], 42)  # READY、40 个 10 Hz 样点、一帧结尾定格。
            self.assertEqual([p[8] for p in panels[:-1]], [i / 10 for i in range(41)])
            self.assertIn("SUCCESS", panels[-1][-1])
            self.assertIn(goal.upper(), panels[-1][-1])
            self.assertNotIn("forged", panels[-1][-1])
            self.assertEqual(len(panels[-1][7]), 2)
            self.assertIsNone(panels[-2][5])
            self.assertIn("OBSERVE", panels[-2][4][1])
            self.assertNotIn("STOP requested", str(panels[-2][6]))

    def test_same_words_typed_manually_stay_unscored(self):
        self.record(None)
        _, panels = self.render()
        self.assertIn("UNSCORED", panels[-1][-1])
        self.assertNotIn("SUCCESS", panels[-1][-1])

    def test_observation_time_is_not_the_time_spent_below_the_speed_limit(self):
        self.record()
        self.trace[-1]["vel"] = [.2, 0., 0.]
        self.coast[-4]["vel"] = [.015, .02, .09]
        self.report["episodes"][0].update(door.evaluate("after", self.actions, self.trace, self.coast))
        self.save()
        info, panels = self.render()
        self.assertIn("3.5s observed", info["result"])
        self.assertNotIn("3.5s hover", info["result"])
        self.assertIn("last 0.5s peak XY 0.02500 m/s | speed PASS", panels[-1][4][-1])

    def test_displayed_speed_uses_unrounded_peak_and_strict_threshold(self):
        for peak, expected in ((.0299585, "0.02996 m/s | speed PASS"), (.0299998, "0.03000 m/s | speed PASS"),
                               (.0300000, "0.03000 m/s | speed FAIL"), (.0300001, "0.03000 m/s | speed FAIL")):
            frames = [dict(vel=[peak, 0., 0.])] * door.PER_STEP
            lines = video.doorway_video.freeze_lines(["title", "time", "speed"], frames, True)
            self.assertIn(expected, lines[-1])

    def test_wrong_directory_duplicate_or_forged_scores_cannot_claim_success(self):
        changes = {
            "dir": lambda row: row.update(dir="before"),
            "seed": lambda row: self.requests.update(seed=422),
            "duplicate": lambda row: self.report["episodes"].append(row),
            "success": lambda row: row.update(success=False),
            "text": lambda row: self.man["vln"].update(supplied_text=door.INSTRUCTIONS["before"]),
            "validity": lambda row: self.man["validity"].update(physics_verified=False),
            "sha": lambda row: self.report.update(scene_sha256="wrong"),
            "legacy": lambda row: self.man["vln"].update(manual_demo=False),
            "mount": lambda row: self.man["dynamics_params"].update(camera_mount={"pitch_deg": 10}),
        }
        for name, change in changes.items():
            self.record()
            change(self.report["episodes"][0])
            self.save()
            with self.subTest(change=name), self.assertRaises(ValueError):
                self.render()

    def test_modern_recording_is_bound_to_request_and_all_four_files(self):
        self.record()
        task, row = self.man["vln"], self.report["episodes"][0]
        row["controller"] = "doorway_rgb"
        for action in self.actions:
            action.update(action_proposed=action["action_executed"],
                          door_phase="stop" if action["stop_requested"] else "approach")
        task.update(protocol=door.PROTOCOL, manual_demo=False)
        self.save()
        row["recording_sha256"] = run.recording_hashes(self.folder)
        self.save()
        self.assertIn("SUCCESS", self.render()[0]["result"])
        self.actions[0]["door_phase"] = "unexpected"
        self.save()
        with self.assertRaises(ValueError):
            self.render()
        task.pop("protocol")
        task["manual_demo"] = True
        self.save()
        with self.assertRaises(ValueError):
            self.render()
        row.pop("recording_sha256")
        task.update(protocol=door.PROTOCOL, manual_demo=False)
        self.save()
        with self.assertRaises(ValueError):
            self.render()

    def test_mock_or_missing_last_rgb_fails_before_opening_writer(self):
        self.record()
        with patch.object(self.cam, "backend", "mock"), self.assertRaises(ValueError):
            self.render()
        self.sink.assert_not_called()
        (self.folder / self.actions[-1]["frame"]).unlink()
        with self.assertRaisesRegex(ValueError, "RGB"):
            self.render()
        self.sink.assert_not_called()
        with patch.object(video.vl, "VideoSink") as sink, self.assertRaisesRegex(ValueError, "RGB"):
            video.compose_onboard_replay(self.folder, self.cam, self.scene, self.man,
                                          self.actions, self.trace + self.coast)
        sink.assert_not_called()

    def test_terminal_flags_must_describe_the_same_flight(self):
        for key, value in (("completed", False), ("stopped_on_collision", True),
                           ("truncated_on_collision", True), ("stop_on_request", False),
                           ("requested_steps", 2), ("completed", 1)):
            self.record()
            self.man[key] = value
            self.save()
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                self.render()
            self.sink.assert_not_called()

    def test_no_stop_cannot_end_before_the_registered_budget(self):
        self.record(stop=False)
        with self.assertRaisesRegex(ValueError, "预算"):
            self.render()
        self.sink.assert_not_called()

    def test_onboard_needs_the_complete_observation_before_opening_the_writer(self):
        self.record()
        for samples in (self.trace, self.trace + self.coast[:-1], self.trace + self.coast + [dict(self.coast[-1], t=4.1)]):
            with (self.subTest(n=len(samples)), patch.object(video.vl, "VideoSink") as sink,
                  patch.object(video, "_render"), self.assertRaisesRegex(ValueError, "观察")):
                video.compose_onboard_replay(self.folder, self.cam, self.scene, self.man, self.actions, samples)
            sink.assert_not_called()

    def test_telemetry_roundoff_does_not_replace_a_decision_image(self):
        self.record()
        self.trace[4]["t"] += 2e-9
        self.save()
        blank = np.zeros((640, 640, 3), np.uint8)
        with patch.object(video.vl, "VideoSink") as sink, patch.object(video, "_render", return_value=blank):
            info = video.compose_onboard_replay(self.folder, self.cam, self.scene, self.man,
                                                self.actions, self.trace + self.coast)
        self.assertEqual((info["frames"], info["decision_frames"], info["rendered_frames"]), (41, 2, 39))
        writes = sink.return_value.write.call_args_list
        self.assertEqual([i for i, call in enumerate(writes) if call.args[0].any()], [0, 5])
        with patch.object(video.vl, "paste") as paste:
            self.render()
        labels = [c.args[7] for c in paste.call_args_list if c.args[7].startswith("ONBOARD")]
        self.assertEqual([i for i, label in enumerate(labels) if "CAPTURED" in label], [0, 5])

    def test_unregistered_student_batch_is_viewable_but_never_scored(self):
        self.record()
        episode = self.root / "episodes" / "Df000-after"
        episode.parent.mkdir()
        self.folder.rename(episode)
        self.folder = episode
        self.man["vln"]["manual_demo"] = False
        self.man["scene"]["spawn"] = dict(door.SPAWN, x=4.12)
        self.man["terminal_reason"] = "SUCCESS forged"
        self.actions[0].pop("intent")
        self.save()
        with patch.object(self.cam, "backend", "mock"):
            info, panels = self.render()
        self.replay.assert_not_called()
        self.assertIn("UNSCORED", info["result"])
        self.assertIn("UNSCORED", panels[-1][-1])
        self.assertNotIn("SUCCESS", panels[-1][-1])

    def test_legacy_student_shows_executed_history_and_coast_without_guessing_a_goal(self):
        self.record()
        folder = self.root / "episodes" / "D001-after"
        folder.parent.mkdir()
        self.folder.rename(folder)
        self.folder = folder
        for action, prob in zip(self.actions, (.01, .91)):
            action.pop("door_phase")
            action.pop("intent")
            action.update(proposed=1, p_stop=prob)
        self.save()
        info, panels = self.render()
        self.assertIn("UNSCORED", info["result"])
        self.assertEqual(info["state_frames"], 41)
        self.assertEqual([p[5] for p in panels[:11]], [1] * 5 + [0] * 5 + [None])
        self.assertIn("stop 0.91", panels[5][4][-1])
        self.assertIn("FORWARD_SLOW -> SAFE_NEUTRAL", str(panels[5][6]))
        self.assertIn("OBSERVE | 3.5s", panels[-2][4][1])
        self.assertIn("FREEZE", panels[-1][4][1])

    def student(self):
        self.record()
        self.man.update(teacher="doorway_student", executed_by="doorway_student")
        self.man["vln"].update(protocol=door.PROTOCOL, manual_demo=False)
        self.report["episodes"][0].pop("intent")
        self.report["episodes"][0].update(controller="doorway_student", authorization="move")
        for action, prev, prob in zip(self.actions, (4, 1), (.03, .82)):
            action.pop("intent")
            action.pop("door_phase")
            action.update(previous=prev, action_proposed=1, stop_prob=prob, action_logits=[0., 1., -1., 0.])
        self.seal()

    def seal(self):
        self.save()
        self.report["episodes"][0]["recording_sha256"] = run.recording_hashes(self.folder)
        self.save()

    def test_registered_student_needs_no_intent_and_displays_the_stop_override(self):
        self.student()
        info, panels = self.render()
        self.assertIn("SUCCESS | AFTER", info["result"])
        self.assertEqual([p[5] for p in panels[:11]], [1] * 5 + [0] * 5 + [None])
        self.assertIn("stop 0.82", panels[5][4][-1])
        self.assertIn("FORWARD_SLOW -> SAFE_NEUTRAL", str(panels[5][6]))
        self.assertIn("STOP requested", str(panels[5][6]))
        self.assertNotIn("STOP requested", str(panels[10][6]))

    def test_flown_student_must_have_been_authorized_to_move(self):
        for change in (dict(authorization="stay"), dict(rejection="outside_scope"), dict(authorization=None),
                       dict(controller="doorway_rgb"), dict(intent="before")):
            self.student()
            self.report["episodes"][0].update(change)
            self.save()
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.render()
            self.sink.assert_not_called()

    def test_doorway_cannot_display_commands_from_another_controller(self):
        for change in (dict(intent="before", door_phase="stop"), dict(stop_source="dagger_expert"),
                       dict(action_intervention="arc")):
            self.student()
            self.actions[0].update(change)
            self.seal()
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.render()
            self.sink.assert_not_called()

    def test_modern_rule_log_requires_the_real_proposal_and_stop_phase(self):
        for change in (dict(action_proposed=True), dict(action_proposed=None), dict(door_phase="stop"),
                       dict(stop_source="expert")):
            self.record()
            self.man["vln"].update(protocol=door.PROTOCOL, manual_demo=False)
            self.report["episodes"][0].update(controller="doorway_rgb")
            self.actions[0].update(action_proposed=1, door_phase="approach")
            self.actions[1].update(action_proposed=0, door_phase="stop")
            self.actions[0].update(change)
            self.seal()
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.render()
            self.sink.assert_not_called()

    def test_student_rejects_logs_that_contradict_the_executed_history(self):
        for key, value in (("previous", 0), ("action_proposed", 4), ("stop_prob", 1.2), ("stop_prob", .49),
                           ("action_logits", [0., 1., 2., 0.]), ("action_logits", None),
                           ("action_logits", [0., True, 0., 0.])):
            self.student()
            self.actions[-1][key] = value
            self.seal()
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "学生"):
                self.render()
            self.sink.assert_not_called()

    def test_student_only_overrides_a_proposal_at_stop(self):
        for change in (dict(stop_prob=.5), dict(action_proposed=3, action_logits=[0., 0., 0., 1.])):
            self.student()
            self.actions[0].update(change)
            self.seal()
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "学生"):
                self.render()
        self.sink.assert_not_called()

    def test_student_cannot_downgrade_to_an_unhashed_legacy_recording(self):
        self.student()
        self.man["vln"].pop("protocol")
        self.man["vln"]["manual_demo"] = True
        self.report["episodes"][0].pop("recording_sha256")
        self.save()
        with self.assertRaisesRegex(ValueError, "协议"):
            self.render()
        self.sink.assert_not_called()

    def test_missing_registration_or_observation_cannot_downgrade_to_a_generic_video(self):
        for name in ("requests.json", "vln_eval.json", "after/coast.jsonl", "after/episode_manifest.json"):
            self.record()
            (self.root / name).unlink()
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "门洞"):
                self.render()
            self.sink.assert_not_called()

    def test_registration_still_requires_a_manifest_when_coast_is_missing(self):
        self.record()
        (self.folder / "episode_manifest.json").unlink()
        (self.folder / "coast.jsonl").unlink()
        with self.assertRaisesRegex(ValueError, "门洞"):
            self.render()
        self.sink.assert_not_called()

    def test_doorway_ignores_unverified_traces_from_other_policies(self):
        self.record()
        run.collect._write_jsonl(self.folder / "direct_dino_trace.jsonl",
                                 [dict(step=0, action_probs=[0., 0., 0., 1.], pred_subgoal_bin=3)])
        run.collect._write_jsonl(self.folder / "grounding_trace.jsonl",
                                 [dict(step=0, active_stage_index=1, stage_count=3, bearing_bin=2)])
        _, panels = self.render()
        self.assertNotIn("stage", panels[0][4][1])
        self.assertNotIn("P(S/F/L/R)", str(panels[0][6]))

    def test_registered_flight_cannot_claim_an_expert_as_its_controller(self):
        for change in (dict(teacher="plan_action"), dict(planner="astar_occ"), dict(beta=1.),
                       dict(dagger_round=1), dict(n_expert_executed=1)):
            self.student()
            self.man.update(change)
            self.seal()
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "门洞"):
                self.render()
            self.sink.assert_not_called()

    def test_no_teacher_labels_even_for_neutral_or_negative_stop(self):
        self.record()
        self.actions[0]["action_expert"] = 0
        self.save()
        with self.assertRaisesRegex(ValueError, "门洞"):
            self.render()
        self.sink.assert_not_called()
        self.student()
        self.actions[0]["stop_expert"] = False
        self.seal()
        with self.assertRaisesRegex(ValueError, "门洞"):
            self.render()
        self.sink.assert_not_called()

    def test_registered_controller_cannot_attribute_an_override_to_the_policy(self):
        self.record()
        self.actions[0]["action_proposed"] = 3
        self.save()
        with self.assertRaisesRegex(ValueError, "门洞"):
            self.render()
        self.sink.assert_not_called()

    def test_a_missing_vln_block_cannot_restore_waypoint_success(self):
        self.record()
        self.man.pop("vln")
        self.man["stopped_on_goal"] = True
        self.assertNotIn("SUCCESS", video.episode_result(self.man))
        self.save()
        with self.assertRaisesRegex(ValueError, "门洞"):
            self.render()
        self.sink.assert_not_called()

    @patch.object(door, "STEPS", 2)
    def test_no_stop_has_no_observation_or_success(self):
        self.record(stop=False)
        info, panels = self.render()
        self.assertEqual(info["state_frames"], 11)
        self.assertIn("no_stop", info["result"])
        self.assertNotIn("OBSERVE", str(panels))
        self.assertIn("END", panels[-1][4][1])

    def test_termination_must_match_the_executed_actions(self):
        self.record()
        self.man["terminal_reason"] = self.report["episodes"][0]["terminal_reason"] = "budget_exhausted"
        self.save()
        with self.assertRaisesRegex(ValueError, "终止"):
            self.render()

    def test_time_source_and_digest_are_required_for_every_decision(self):
        for change in ({"rgb_sha256": None}, {"rgb_ts": 0}, {"rgb_ok": False}, {"frame": "../rgb_00001.png"},
                       {"timestamp_ns": 0}, {"pose_ts": 0}, {"rgb_ts": 500000000.0}):
            self.record()
            self.actions[-1].update(change)
            self.save()
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "RGB"):
                self.render()
            self.sink.assert_not_called()

    def test_only_registered_goals_have_map_annotations(self):
        self.assertEqual(video.doorway_video.map_lines(None), {})
        for goal in ("after", "before"):
            lines = video.doorway_video.map_lines(goal)
            self.assertEqual(set(lines), {"129", "125"})
            self.assertEqual(lines["129"], door.DOORS["129"]["line_xy_m"])

    def test_stay_keeps_the_observation_but_has_no_score(self):
        self.record(None)
        text = "请保持原位，不要动。"
        self.man["vln"].update(text=text, supplied_text=text)
        self.man["num_steps"] = 1
        self.requests["episodes"][0]["instruction"] = text
        self.report["episodes"][0].update(intent="stay", instruction=text, steps=1)
        self.actions = [dict(self.actions[0], intent="stay", action_executed=0, stop_requested=True)]
        samples = [dict(r, pos=self.initial["pose"], action=0) for r in self.trace + self.coast]
        self.trace, self.coast = samples[:5], samples[5:35]
        self.replay.return_value = self.initial, self.coast, False
        self.save()
        info, panels = self.render()
        self.assertIn("UNSCORED", info["result"])
        self.assertIn("OBSERVE", panels[-2][4][1])

    def test_collision_in_final_command_never_gets_a_hover(self):
        self.record(stop=False)
        self.actions[-1]["collision"] = True
        row = self.report["episodes"][0]
        row.update(door.evaluate("after", self.actions, self.trace, self.coast))
        self.man.update(completed=False, stopped_on_collision=True)
        self.man["terminal_reason"] = row["terminal_reason"] = "collision"
        self.save()
        with patch.object(run, "first_contact", return_value=(8, [3.2, .9, 1.2])):
            info, panels = self.render()
        self.assertIn("COLLISION", info["result"])
        self.assertNotIn("COLLISION", str(panels[7][6]))
        self.assertIn("COLLISION", str(panels[8][6]))
        self.assertNotIn("OBSERVE", str(panels))

    def test_incomplete_or_mismatched_coast_is_not_evidence(self):
        for bad in ("missing", "order", "position"):
            self.record()
            if bad == "missing":
                self.coast.pop()
            if bad == "order":
                self.coast.reverse()
            if bad == "position":
                self.coast[0] = dict(self.coast[0], pos=[3.25, .95, 1.2])
            self.save()
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.render()

    def test_delayed_collision_overrides_stop(self):
        self.record(delayed=True)
        with patch.object(run, "first_contact", return_value=(12, [3.2, .9, 1.2])):
            _, panels = self.render()
        self.assertIn("COLLISION", panels[-1][-1])
        self.assertNotIn("SUCCESS", panels[-1][-1])
        self.assertNotIn("COLLISION", str(panels[10][6]))
        self.assertIn("COLLISION", str(panels[12][6]))

    def test_missing_or_swapped_rgb_cannot_be_replaced_silently(self):
        self.record()
        first = self.folder / self.actions[0]["frame"]
        second = self.folder / self.actions[1]["frame"]
        for content in (None, second.read_bytes()):
            first.unlink(missing_ok=True)
            if content is not None:
                first.write_bytes(content)
            with self.assertRaisesRegex(ValueError, "RGB"):
                self.render()
            with self.assertRaisesRegex(ValueError, "RGB"), patch.object(video.vl, "VideoSink"):
                video.compose_onboard_replay(self.folder, self.cam, self.scene, self.man,
                                              self.actions, self.trace + self.coast)


if __name__ == "__main__":
    unittest.main()
