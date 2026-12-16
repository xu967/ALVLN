#!/usr/bin/env python3
"""video.py 标题/结尾字的离线单测（不渲染、不需要 cv2）。FIXLIST D7：
标题策略名取 executed_by（以前只要 manifest 有 teacher 字段就写 teacher，学生 eval 集也被标成 teacher）；
没有 goal-stop 的集（深度教师 / forward / 学生）按 eval_3dgs 同口径：oracle 轨迹任一点到 waypoint <= reach_radius 就是 SUCCESS。
运行：$DATA_ROOT/uav_rgb/3dgs-venv/bin/python -m unittest sim.3dgs.test_video
"""
import importlib
import json
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
video = importlib.import_module("sim.3dgs.video")

WP = {"x": 10.0, "y": 0.0, "z": 2.0}


def _oracle(*xy):
    return [{"step": i, "pose_gt": {"x": x, "y": y, "z": 2.0, "yaw_deg": 0.0}} for i, (x, y) in enumerate(xy)]


class TestRgbVideo(unittest.TestCase):
    def test_reads_each_frame_once_and_skips_bad_frames(self):
        import cv2

        images = {"a": np.zeros((8, 12, 3), np.uint8), "b": None, "c": np.zeros((6, 12, 3), np.uint8),
                  "d": np.ones((8, 12, 3), np.uint8)}
        with mock.patch.object(video.glob, "glob", return_value=list(images)), \
                mock.patch.object(cv2, "imread", side_effect=images.get) as read, \
                mock.patch.object(cv2, "VideoWriter") as writer:
            self.assertEqual(video.compose_rgb_video(".", "out.webm"), 2)
        self.assertEqual(read.call_args_list, [mock.call(path) for path in images])
        self.assertEqual(writer.return_value.write.call_count, 2)
        writer.return_value.release.assert_called_once()


class TestVideoPolicyName(unittest.TestCase):
    def test_pose_replay_uses_every_sample_and_no_end_freeze(self):
        import cv2
        cam = SimpleNamespace(width=8, height=6, fov_deg=60)
        manifest = {"camera": {"mount": {}, "level_horizon": False},
                    "initial_body_quat_wxyz": [1., 0., 0., 0.]}
        action = {"pose_before": {"x": 0., "y": 0., "z": 1.2}, "frame": "rgb.png", "rgb_ts": 0}
        trace = [{"t": i / 10, "pos": [i, 0., 1.2], "quat": [1., 0., 0., 0.]} for i in range(1, 9)]
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(video.vl, "VideoSink") as sink, \
                mock.patch.object(video.scene_mod, "viewmat_from_quat", side_effect=lambda p, *a, **kw: p), \
                mock.patch.object(video, "_render", side_effect=lambda *a, view: np.full((6, 8, 3), view[0])):
            cv2.imwrite(os.path.join(folder, "rgb.png"), np.full((6, 8, 3), 77, dtype=np.uint8))
            info = video.compose_onboard_replay(folder, cam, {}, manifest, [action], trace)
            self.assertEqual(info["frames"], 9)
            self.assertEqual([call.args[0][0, 0, 0] for call in sink.return_value.write.call_args_list],
                             [77, 1, 2, 3, 4, 5, 6, 7, 8])
            sink.return_value.release.assert_called_once()
            with self.assertRaisesRegex(ValueError, "10 Hz"):
                video.compose_onboard_replay(folder, cam, {}, manifest, [action], trace[1:])

    def test_top_map_is_marked_as_oracle_diagnostic(self):
        self.assertIn("DIAGNOSTIC/ORACLE", video.TOP_LABEL)

    def test_executed_by_wins(self):
        self.assertEqual(video.video_policy({"teacher": "student", "executed_by": "student"}), "student")
        self.assertEqual(video.video_policy({"teacher": "plan_action", "executed_by": "teacher"}), "teacher")
        self.assertEqual(video.video_policy({"teacher": "plan_action", "executed_by": "student", "beta": 0.5}), "student")
        self.assertEqual(video.video_policy({"teacher": "forward", "executed_by": "forward"}), "forward")

    def test_old_manifest_without_executed_by(self):
        self.assertEqual(video.video_policy({"teacher": "direct_dino"}), "direct_dino")
        self.assertEqual(video.video_policy({"teacher": "direct_dino", "executed_by": "teacher"}), "direct_dino")
        self.assertEqual(video.video_policy({"teacher": "plan_action"}), "teacher")
        self.assertEqual(video.video_policy({"teacher": "expert_action"}), "teacher")
        self.assertEqual(video.video_policy({"teacher": "student"}), "student")     # 以前这种集被写成 teacher
        self.assertEqual(video.video_policy({"teacher": "forward"}), "forward")
        self.assertEqual(video.video_policy({}), "student")
        self.assertEqual(video.video_policy({"teacher": "reactive_bearing", "executed_by": "teacher"}),
                         "reactive")
        self.assertEqual(video.video_policy({"teacher": "reactive_goal"}), "reactive")


class TestEpisodeResult(unittest.TestCase):
    def test_manual_instruction_result_stays_unscored(self):
        man = {"vln": {"manual_demo": True}, "waypoint": None, "stopped_by_agent": True}
        actions = [{"pose_before": {"x": 0.0, "y": 0.0}, "collision": False}]
        self.assertEqual(video.episode_result(man, _oracle((10.0, 0.0)), 1.0, actions=actions),
                         "AGENT STOP | UNSCORED MANUAL DEMO")
        self.assertEqual(video.episode_result(man, _oracle((10.0, 0.0)), 1.0, collided=True, actions=actions),
                         "COLLISION | UNSCORED MANUAL DEMO")
        self.assertEqual(video.episode_result(dict(man, error="render failure")), "INVALID episode error")
        self.assertEqual(video.episode_result(dict(man, validity={"camera_verified": False})),
                         "INVALID observation")
        self.assertEqual(video.episode_result(man, [], 1.0), "INVALID trajectory")

    def test_vln_invalid_episode_cannot_show_success(self):
        man = {"vln": {"text": "go to chair"}, "waypoint": WP, "stopped_by_agent": True}
        actions = [{"pose_before": {"x": 0., "y": 0.}, "collision": False}]
        near = _oracle((10., 0.))
        for fields in ({"error": "render failed"}, {"validity": {"physics_verified": False}},
                       {"validity": {"camera_verified": False}}):
            with self.subTest(fields=fields):
                self.assertTrue(video.episode_result(dict(man, **fields), near, 1., actions=actions).startswith("INVALID"))
        self.assertEqual(video.episode_result(man, near, 1., actions=[]), "INVALID trajectory")
        # 历史录像没有validity字段时，仍可依靠完整轨迹和STOP判定。
        self.assertEqual(video.episode_result(man, near, 1., actions=actions), "SUCCESS stop 0.00 m")

    def test_vln_requires_stop_at_final_goal(self):
        man = {"vln": {"text": "go to chair"}, "waypoint": WP, "stopped_by_agent": False}
        actions = [{"pose_before": {"x": 0., "y": 0.}, "collision": False}]
        near = _oracle((10., 0.))
        self.assertEqual(video.episode_result(man, near, 1., actions=actions), "NO STOP 0.0 m")
        man["stopped_by_agent"] = True
        self.assertEqual(video.episode_result(man, near, 1., actions=actions), "SUCCESS stop 0.00 m")
        self.assertEqual(video.episode_result(man, _oracle((12., 0.)), 1., actions=actions), "WRONG STOP 2.0 m")
        actions[0]["collision"] = True
        self.assertEqual(video.episode_result(man, near, 1., actions=actions), "COLLISION")

    def test_goal_stop_and_collision_words_unchanged(self):
        self.assertEqual(video.episode_result({"stopped_on_goal": True}), "SUCCESS reached")
        self.assertEqual(video.episode_result({"stopped_on_collision": True}), "COLLISION")
        self.assertEqual(video.episode_result({"truncated_on_collision": True}), "COLLISION")
        self.assertEqual(video.episode_result({"num_steps": 5}, collided=True), "COLLISION")
        self.assertTrue(video.episode_result({"dynamics_anomaly": {"kind": "backward_under_forward"}}).startswith("ANOMALY"))
        self.assertEqual(video.episode_result({"num_steps": 7}), "NOT REACHED (7 steps)")

    def test_swap_uses_the_supplied_target_for_the_map_and_stop_score(self):
        supplied = {"x": 2., "y": 0.}
        task = {"counterfactual": "swap", "supplied_goal_object": "lamp",
                "supplied_goal_waypoint": supplied, "grounding": {"target": "lamp", "correct": False}}
        man = {"vln": task, "waypoint": WP, "stopped_by_agent": True}
        actions = [{"pose_before": {"x": 0., "y": 0.}, "collision": False}]
        self.assertEqual(video._video_waypoint(task, WP), supplied)
        self.assertEqual(video.episode_result(man, _oracle((2., 0.)), 1., actions=actions), "SUCCESS stop 0.00 m")
        self.assertEqual(video.episode_result(man, _oracle((10., 0.)), 1., actions=actions), "WRONG STOP 8.0 m")
        del task["supplied_goal_waypoint"]
        self.assertIsNone(video._video_waypoint(task, WP))
        self.assertEqual(video.episode_result(man, _oracle((10., 0.)), 1., actions=actions),
                         "UNSCORED | goal unavailable")

    def test_empty_instruction_hides_original_goal_even_when_agent_stops_there(self):
        actions = [{"pose_before": {"x": 0., "y": 0.}, "collision": False}]
        for task in ({"counterfactual": "zero"}, {"text": "go to chair", "supplied_text": ""}):
            with self.subTest(task=task):
                self.assertIsNone(video._video_waypoint(task, WP))
                self.assertEqual(video.instruction_banner(task), "[empty instruction]")
                man = {"vln": task, "waypoint": WP, "stopped_by_agent": True}
                self.assertEqual(video.episode_result(man, _oracle((10., 0.)), 1., actions=actions),
                                 "STOP | UNSCORED EMPTY INSTRUCTION")
                self.assertEqual(video.episode_result(man, _oracle((10., 0.)), 1.,
                                                      actions=[dict(actions[0], collision=True)]), "COLLISION")

    def test_swapped_multistage_replay_requires_ordered_partner_stages(self):
        partner = {"name": "other", "route_contract": "sage.multi_stage.v2", "instruction": "Go via the lamp.",
                   "stages": [{"waypoint": {"x": 0., "y": 4.}}, {"waypoint": WP}]}
        scene = {"name": "s", "multi_stage_routes": [partner]}
        task = {"counterfactual": "swap", "route_contract": "sage.multi_stage.v2",
                "supplied_goal_waypoint": WP, "supplied_instruction_key": "s/other/multi_stage"}
        man = {"vln": task, "waypoint": {"x": -5., "y": 0.}, "stopped_by_agent": True}
        actions = [{"pose_before": {"x": 0., "y": 0.}}, {"pose_before": {"x": 0., "y": 4.}}]
        for via, success in [((0., 4.), True), ((0., 0.), False)]:
            score = video.episode_result(man, _oracle(via, (10., 0.)), 1., actions=actions, scene=scene)
            self.assertEqual(score.startswith("SUCCESS"), success)
        self.assertEqual(video.episode_result(man, _oracle((0., 4.), (10., 0.)), 1., actions=actions),
                         "UNSCORED | supplied stages unavailable")

    def test_legacy_goal_stop_cannot_override_failure(self):
        man = {"stopped_on_goal": True}
        self.assertEqual(video.episode_result(man, collided=True), "COLLISION")
        self.assertEqual(video.episode_result(dict(man, stopped_on_collision=True)), "COLLISION")
        self.assertTrue(video.episode_result(dict(man, dynamics_anomaly={"kind": "backward_under_forward"})).startswith("ANOMALY"))

    def test_reach_by_oracle_min_distance_without_goal_stop(self):
        man = {"num_steps": 3, "waypoint": WP, "stopped_on_goal": False}
        near = _oracle((0.0, 0.0), (9.0, 0.5), (12.0, 0.0))        # 中途进过 1.5 m 圈（距 1.12 m）
        self.assertEqual(video.episode_result(man, near, 1.5), "SUCCESS reached (min 1.12 m)")
        far = _oracle((0.0, 0.0), (5.0, 0.0), (7.0, 2.0))
        self.assertEqual(video.episode_result(man, far, 1.5), "NOT REACHED (3 steps)")
        self.assertEqual(video.episode_result(man, near, 1.0), "NOT REACHED (3 steps)")        # 半径更小就没进圈
        # 撞了之后穿模飞到目标不算到达
        self.assertEqual(video.episode_result(man, near, 1.5, collided=True), "COLLISION")
        # 没有 oracle / 半径就退回老行为
        self.assertEqual(video.episode_result(man), "NOT REACHED (3 steps)")


class TestVideoTime(unittest.TestCase):
    def test_regular_trace_preserved(self):
        trace = [{"t": .1 * k} for k in range(1, 11)]
        self.assertEqual(video._video_trace(trace), trace)

    def test_partial_window_does_not_slow_playback(self):
        # SITL 的 .25 s 窗口各给 .1/.2/.25 三个状态，30 条应播放 2.5 s。
        trace = [{"t": .25 * k + dt} for k in range(10) for dt in (.1, .2, .25)]
        frames = video._video_trace(trace)
        self.assertEqual(len(frames), 25)
        self.assertIs(frames[-1], trace[-1])
        for i, row in enumerate(frames):
            self.assertLessEqual(abs(row["t"] - (i + 1) / video.VIEW_FPS), .05 + 1e-9)

    def test_subframe_window_and_terminal_state(self):
        trace = [{"t": .05 * k} for k in range(1, 12)]
        frames = video._video_trace(trace)
        self.assertEqual(len(frames), 6)
        self.assertIs(frames[-1], trace[-1])

    def test_invalid_times_rejected(self):
        for times in ([], [0.], [float("nan")], [.2, .1], [.1, .1]):
            with self.subTest(times=times), self.assertRaises(ValueError):
                video._video_trace([{"t": t} for t in times])


class TestFollowCamera(unittest.TestCase):
    @staticmethod
    def frame(degrees=0.):
        half = np.radians(degrees) / 2
        return dict(pos=[0., 0., 1.2], quat=[np.cos(half), 0., 0., np.sin(half)])

    def test_pull_in_before_a_wall_and_release_afterwards(self):
        limits = [1.1] * 30 + [.55, .3, .3, .55] + [1.1] * 30
        frames = [self.frame() for _ in limits]
        with mock.patch.object(video, "_follow_back_m", side_effect=limits):
            track = video._follow_track(SimpleNamespace(raw=np.empty(0)), frames)
        back = np.array([b for _, b, _ in track])
        self.assertTrue(np.all(back <= limits))
        self.assertLessEqual(np.abs(np.diff(back)).max(), .04 + 1e-10)
        self.assertEqual((back[0], back[-1]), (1.1, 1.1))
        self.assertAlmostEqual(back[30], .34)
        self.assertAlmostEqual(back[33], .34)
        np.testing.assert_allclose(back, back[::-1])

    def test_short_recordings_respect_either_endpoint(self):
        empty = SimpleNamespace(raw=np.empty(0))
        for limits, expected in (([.3], [.3]), ([1.1, .3], [.34, .3]), ([.3, 1.1], [.3, .34])):
            with mock.patch.object(video, "_follow_back_m", side_effect=limits):
                track = video._follow_track(empty, [self.frame() for _ in limits])
            np.testing.assert_allclose([back for _, back, _ in track], expected)

    def test_camera_takes_short_turn_without_changing_body_yaw(self):
        frames = [self.frame(179), self.frame(-179)]
        track = video._follow_track(SimpleNamespace(raw=np.empty(0)), frames)
        np.testing.assert_allclose([np.degrees(yaw) for yaw, _, _ in track], [179, -179])
        self.assertEqual([b for _, b, _ in track], [1.1, 1.1])
        self.assertAlmostEqual(track[0][2][3], 179.)
        self.assertTrue(179. < track[1][2][3] < 181.)
        self.assertEqual(frames, [self.frame(179), self.frame(-179)])

    def test_raised_camera_checks_actual_sightline_and_marks_fully_blocked_frame(self):
        grid = SimpleNamespace(raw=np.ones(1))
        grid.sweep = lambda a, b: (b[2] > 1.40, None)
        _, back, pose = video._follow_track(grid, [self.frame()])[0]
        self.assertEqual(back, .55)
        self.assertLessEqual(pose[2], 1.40)
        grid.sweep = lambda a, b: (True, None)
        self.assertIsNone(video._follow_track(grid, [self.frame()])[0][2])

    def test_occlusion_only_changes_follow_panel(self):
        scene = {"spawn": {"x": 0., "y": 0.}}
        camera = importlib.import_module("sim.3dgs.renderer").MockRenderer(scene)
        grid = SimpleNamespace(raw=np.zeros((1, 1, 1)), voxel=.1, sweep=mock.Mock())
        frame = dict(self.frame(), t=.1, step=0, vel=[0., 0., 0.])
        with (tempfile.TemporaryDirectory() as folder, mock.patch.object(video.vl, "VideoSink") as sink,
              mock.patch.object(video.vl, "paste", wraps=video.vl.paste) as paste,
              mock.patch.object(video, "HOLD_END_S", 0), mock.patch.object(video, "KEYFRAMES", 0)):
            with open(os.path.join(folder, "trace.jsonl"), "w") as file:
                file.write(json.dumps(frame))
            for blocked in (False, True):
                grid.sweep.return_value = (blocked, None)
                video.compose_views_video(folder, scene, camera, None, grid, quality="low")
        clear, blocked = [call.args[0] for call in sink.return_value.write.call_args_list]
        self.assertIn("FOLLOW | OCCLUDED", [call.args[7] for call in paste.call_args_list])
        self.assertFalse(np.array_equal(clear, blocked))
        np.testing.assert_array_equal(clear[video.vl.CH:], blocked[video.vl.CH:])
        np.testing.assert_array_equal(clear[:, video.vl.CW:], blocked[:, video.vl.CW:])


class TestPurposeOverlays(unittest.TestCase):
    """让人看得出「它想去哪」的几处：状态行的人话、顶视图的方向箭头、不进墙的跟拍机位。"""

    def test_stop_threshold_has_to_be_recorded(self):
        action = {"stop_prob": .47}
        self.assertEqual(video._told_line(action, {}, False), "DirectVLN: stop 0.47")
        line = video._told_line(action, {}, False, {"stop_threshold": .65})
        self.assertEqual(line, "DirectVLN: stop 0.47/0.65")

    def test_told_line_reads_in_plain_words(self):
        compass = {"bearing_bin": 7, "path_m": 3.72, "near_prob": 0.118, "goal_vec_m": [2.0, -1.5]}
        self.assertEqual(video._told_line({}, compass, True), "Compass: goal FRONT-RIGHT | 3.7 m to go | arrived p=0.12")
        located = {"source": "Locator", "bearing_bin": 0, "path_m": 1.25, "pose_est": [0.0, 0.0, 0.0]}
        self.assertEqual(video._told_line({}, located, False), "Locator: goal AHEAD | 1.2 m to go")
        self.assertEqual(video._told_line({}, dict(located, bearing_bin=8, path_m=None), False), "Locator: no goal to head for")
        self.assertEqual(video._told_line({"bearing_bin": 2}, {}, False), "Given bearing: goal LEFT")
        self.assertEqual(video._told_line({"bearing_bin": 8}, {}, False), "Given bearing: goal UNKNOWN")
        self.assertIsNone(video._told_line({}, {}, False))

    def test_follow_camera_moves_closer_instead_of_sitting_inside_a_wall(self):
        Occupancy = importlib.import_module("sim.3dgs.collision").Occupancy
        wall = np.array([(-0.7, y, 2.0) for y in np.linspace(-1.0, 1.0, 21)])      # 机体正后方 0.7 m 处一堵墙
        occ = Occupancy(wall, np.tile([0.01, 0.2, 0.3], (len(wall), 1)), None, np.full(len(wall), 0.95),
                        z_range=(1.65, 2.35), voxel_m=0.1)
        self.assertEqual(video._follow_back_m(occ, 0.0, 0.0, 2.0, 0.0), 0.55)       # 1.1 和 0.8 都在墙后，0.55 在墙前
        self.assertEqual(video._follow_back_m(occ, 0.0, 0.0, 2.0, np.pi), video.FOLLOW_BACK_M)    # 朝着墙飞，身后是空的
        self.assertEqual(video._follow_back_m(SimpleNamespace(raw=np.empty(0)), 0.0, 0.0, 2.0, 0.0), video.FOLLOW_BACK_M)

    def test_top_map_draws_the_told_direction_and_the_believed_goal(self):
        scene = {"spawn": {"x": 0., "y": 0.}, "waypoint": WP}
        top = video._TopMap(scene, SimpleNamespace(raw=np.empty(0)))
        told = lambda image: int((image == video.MAP_TOLD).all(axis=2).sum())      # noqa: E731
        plain = told(top.draw([(0.0, 0.0)], 0.0))
        arrow = told(top.draw([(0.0, 0.0)], 0.0, bearing_bin=2))
        both = told(top.draw([(0.0, 0.0)], 0.0, bearing_bin=2, goal_vec=(2.0, 1.0)))
        self.assertGreater(arrow, plain)
        self.assertGreater(both, arrow)
        self.assertEqual(told(top.draw([(0.0, 0.0)], 0.0, bearing_bin=8)), plain, "方位未知时不画箭头")
        self.assertGreater(told(top.draw([(0.0, 0.0)], 0.0, pose_est=[1.0, 1.0, 90.0])), plain, "定位器认为的位姿画成斜十字")

    def test_turning_during_a_step_does_not_rotate_the_decision_arrow(self):
        scene = {"spawn": {"x": 0., "y": 0.}, "waypoint": WP}
        top = video._TopMap(scene, SimpleNamespace(raw=np.empty(0)))
        frame = top.draw([(1., 1.)], np.pi, bearing_bin=0, pose_est=[0., 0., 90.])
        u, v = top.px(0., 1.)
        self.assertTupleEqual(tuple(frame[v, u]), video.MAP_TOLD)
        self.assertTrue(np.allclose(video._believed_goal([1., 1., 90.], [2., 1.]), [0., 3.]))

    def test_target_label_distinguishes_model_choice_and_evaluation(self):
        evidence = {"chosen_goal": "chair_4"}
        task = {"goal_object": "chair_1", "supplied_goal_object": "chair_3", "counterfactual": "swap"}
        self.assertEqual(video._target_label(evidence, task, True), "Selected chair_4\nGT chair_3")
        self.assertEqual(video._target_label(evidence, task, False), "Selected chair_4")
        self.assertEqual(video._target_label({}, task, True), "")

    def test_immediate_stop_displays_the_reason_and_the_executed_neutral_action(self):
        action = {"action_proposed": 1, "stop_requested": True,
                  "stop_source": "student_head", "action_intervention": "task_stop"}
        status = video._action_status(action, 0, {}, None)
        self.assertEqual(status[0][0], "Model FORWARD_SLOW -> SAFE_NEUTRAL | STOP student_head")


class TestVlnReplay(unittest.TestCase):
    def test_old_runs_read_stabilization_from_the_matching_report(self):
        with tempfile.TemporaryDirectory() as root:
            ep = os.path.join(root, "scene", "route_0")
            os.makedirs(ep)
            with open(os.path.join(root, "vln_eval.json"), "w") as f:
                json.dump({"level_horizon": True}, f)
            man = {"vln": {"text": "go"}}
            self.assertTrue(video._level_horizon(ep, man, {}))
            man["camera"] = {"level_horizon": False}
            self.assertFalse(video._level_horizon(ep, man, {}))

    def test_missing_rgb_uses_one_stabilized_decision_pose_per_step_and_decodes_to_end(self):
        import cv2

        scene = {"spawn": {"x": 0., "y": 0.}, "waypoint": WP}
        renderer = importlib.import_module("sim.3dgs.renderer").MockRenderer(scene)
        pose = {"vel": [0., 0., 0.], "quat": [1, 0, 0, 0]}
        trace = [dict(pose, step=i // 2, t=(i + 1) * .1, pos=[(i + 1) * .01, 0., 2.]) for i in range(4)]
        actions = [{"step": 0, "action_proposed": 2, "action_executed": 4,
                    "pose_before": {"x": 0., "y": 0., "z": 2.}, "action_intervention": "arc"},
                   {"step": 1, "action_executed": 5}]
        man = {"camera": {"level_horizon": True}, "initial_body_quat_wxyz": [1., 0., .05, 0.],
               "vln": {"manual_demo": True, "supplied_text": "飞到茶桌旁的高脚椅前停下"}}
        with (tempfile.TemporaryDirectory() as ep, mock.patch.object(video, "HOLD_END_S", .1),
              mock.patch.object(video.vl, "panel", wraps=video.vl.panel) as panel,
              mock.patch.object(video.scene_mod, "viewmat_from_quat", wraps=video.scene_mod.viewmat_from_quat) as view):
            with open(os.path.join(ep, "episode_manifest.json"), "w") as f:
                json.dump(man, f)
            for name, rows in (("actions.jsonl", actions), ("trace.jsonl", trace)):
                with open(os.path.join(ep, name), "w") as f:
                    f.writelines(json.dumps(row) + "\n" for row in rows)
            info = video.compose_views_video(ep, scene, renderer, None, SimpleNamespace(raw=np.empty(0)),
                                             out_path=os.path.join(ep, "views.webm"), quality="low")
            self.assertEqual([c.args[0][0] for c in view.call_args_list], [0., .02])
            self.assertTrue(all(c.kwargs["level_horizon"] for c in view.call_args_list))
            first = panel.call_args_list[0].args
            self.assertNotIn("GT goal", first[4][2])
            self.assertIn("Model YAW_LEFT -> ARC_LEFT | arc", first[6][0][0])
            self.assertEqual(first[7], [(0., .2, 4), (.2, .4, 5)])
            cap = cv2.VideoCapture(info["video"])
            try:
                self.assertEqual(info["frames"], 5)
                self.assertEqual([cap.read()[0] for _ in range(6)], [True] * 5 + [False])
            finally:
                cap.release()

    def test_sparse_grounding_trace_does_not_repeat_an_old_observation(self):
        import cv2

        scene = {"spawn": {"x": 0., "y": 0.}, "waypoint": WP}
        renderer = importlib.import_module("sim.3dgs.renderer").MockRenderer(scene)
        pose = {"pos": [0., 0., 2.], "vel": [0., 0., 0.], "quat": [1, 0, 0, 0]}
        files = {"trace.jsonl": [dict(pose, t=.1, step=0), dict(pose, t=.2, step=1)],
                 "actions.jsonl": [{"step": 0, "bearing_bin": 7}, {"step": 1, "bearing_bin": 1}],
                 "grounding_trace.jsonl": [{"step": 0, "trace_source": "fresh", "raw_bearing_bin": 7,
                                             "bearing_bin": 7, "goal_mode": "subgoal", "conf": .9,
                                             "reason": "走廊尽头右侧的蓝色圆形玻璃门",
                                             "active_stage_index": 0, "stage_count": 2}]}
        with (tempfile.TemporaryDirectory() as ep, mock.patch.object(video, "HOLD_END_S", 0),
              mock.patch.object(video.vl, "panel", wraps=video.vl.panel) as panel):
            for name, rows in files.items():
                with open(os.path.join(ep, name), "w", encoding="utf-8") as f:
                    f.writelines(json.dumps(row) + "\n" for row in rows)
            path = os.path.join(ep, "views.webm")
            video.compose_views_video(ep, scene, renderer, None, SimpleNamespace(raw=np.empty(0)),
                                      out_path=path, quality="low")
            cap = cv2.VideoCapture(path)
            try:
                for recorded in (True, False):
                    ok, frame = cap.read()
                    self.assertTrue(ok)
                    x, y = video.vl.CELL_BR
                    label = frame[y + 162:y + 212, x + 344:x + video.vl.CW]
                    self.assertEqual(label.max() > 120, recorded)
                    self.assertLess(label[:, -6:].max(), 60)
            finally:
                cap.release()
        self.assertIn("stage 1/2", panel.call_args_list[0].args[4][1])
        self.assertNotIn("stage", panel.call_args_list[1].args[4][1])
        first, second = [call.args[4][-1] for call in panel.call_args_list]
        self.assertIn("fresh | raw 7 / used 7", first)
        self.assertEqual(second, "VLM ? | unrecorded | raw - / used 1")
        legacy = dict(files["grounding_trace.jsonl"][0], trace_source="inherited")
        self.assertIn("inherited | raw - / used 7", video._grounding_line({}, legacy))
        self.assertIn("inferred", video._grounding_line({"bearing_bin": 0}, files["grounding_trace.jsonl"][0]))

    def test_composed_swap_video_shows_the_supplied_goal_on_map_and_hud(self):
        supplied = {"x": 2., "y": 0.}
        scene = {"spawn": {"x": 0., "y": 0.}, "waypoint": WP,
                 "vln": {"counterfactual": "swap", "text": "go to chair",
                         "supplied_text": "go to lamp", "supplied_goal_waypoint": supplied}}
        renderer = importlib.import_module("sim.3dgs.renderer").MockRenderer(scene)
        trace = {"step": 0, "t": .1, "pos": [2., 0., 2.], "vel": [0., 0., 0.], "quat": [1, 0, 0, 0]}
        with (tempfile.TemporaryDirectory() as ep,
              mock.patch.object(video, "_TopMap", wraps=video._TopMap) as top_map,
              mock.patch.object(video.vl, "panel", wraps=video.vl.panel) as panel,
              mock.patch.object(video, "_banner_mask", wraps=video._banner_mask) as banner):
            with open(os.path.join(ep, "trace.jsonl"), "w") as f:
                f.write(json.dumps(trace) + "\n")
            video.compose_views_video(ep, scene, renderer, None, SimpleNamespace(raw=np.empty(0)),
                                      out_path=os.path.join(ep, "views.webm"), result="SUCCESS stop 0.00 m",
                                      quality="low")
            self.assertEqual(top_map.call_args.args[0]["waypoint"], supplied)
            self.assertIn("GT goal 0.00m", panel.call_args.args[4][2])
            self.assertEqual(panel.call_args.args[-1], "SUCCESS stop 0.00 m")
            self.assertEqual(banner.call_args.args[0], '"go to lamp"')
            self.assertEqual(scene["waypoint"], WP)

    def test_instruction_banner_uses_supplied_text_including_empty(self):
        self.assertEqual(video.instruction_banner({"text": "original", "supplied_text": "swap"}), '"swap"')
        self.assertEqual(video.instruction_banner({"text": "original", "supplied_text": ""}), "[empty instruction]")
        self.assertEqual(video.instruction_banner({"text": "original"}), '"original"')
        self.assertEqual(video.instruction_banner({"text": "original", "counterfactual": "swap"}),
                         "[swapped instruction unavailable]")

    def test_decision_frame_rejects_path_escape_and_reads_saved_rgb(self):
        import cv2

        with tempfile.TemporaryDirectory() as ep:
            expected = np.full((12, 16, 3), (21, 86, 143), np.uint8)
            cv2.imwrite(os.path.join(ep, "rgb_00000.png"), expected)
            frame = video._decision_rgb(cv2, ep, {"frame": "rgb_00000.png"})
            self.assertTrue(np.array_equal(frame, expected))
            saved, label, _ = video._onboard_frame(cv2, ep, {"frame": "rgb_00000.png"}, None,
                                                   SimpleNamespace(fov_deg=60), None, None, False)
            self.assertEqual(label, "ONBOARD | CAPTURED RGB 16x12 HFOV 60deg")
            np.testing.assert_array_equal(saved, expected)
            self.assertIsNone(video._decision_rgb(cv2, ep, {"frame": "../outside.png"}))
            self.assertIsNone(video._decision_rgb(cv2, ep, {"frame": "rgb_00000.png", "rgb_ok": False}))

    def test_cli_keeps_supplied_instruction_and_stop_requirement(self):
        with tempfile.TemporaryDirectory() as ep:
            scene_path = os.path.join(ep, "scene.json")
            scene = {"dir": ep, "waypoint": WP, "reach_radius_m": 1.}
            man = {"vln": {"text": "go to chair", "goal_object": "sofa"}, "waypoint": WP,
                   "stopped_by_agent": False, "scene": {}, "dynamics_params": {}, "seed": 0}
            with open(scene_path, "w") as f:
                json.dump(scene, f)
            for name, rows in (("oracle.jsonl", _oracle((10., 0.))),
                               ("actions.jsonl", [{"pose_before": {"x": 0., "y": 0.}, "collision": False}])):
                with open(os.path.join(ep, name), "w") as f:
                    f.writelines(json.dumps(row) + "\n" for row in rows)
            renderer = importlib.import_module("sim.3dgs.renderer")
            collision = importlib.import_module("sim.3dgs.collision")
            with (mock.patch.object(sys, "argv", ["video", "--scene", scene_path, "--ep", ep]),
                  mock.patch.object(video.scene_mod, "load_scene", return_value=scene),
                  mock.patch.object(renderer, "make_renderer"),
                  mock.patch.object(collision, "from_scene"),
                  mock.patch.object(video, "compose_views_video", return_value={}) as compose,
                  mock.patch("builtins.print")):
                cases = [({}, '"go to chair"', "NO STOP 0.0 m"),
                         ({"counterfactual": "swap", "supplied_text": "go to the window",
                           "supplied_goal_waypoint": {"x": 4., "y": 0.}}, '"go to the window"', "NO STOP 6.0 m"),
                         ({"supplied_text": ""}, "[empty instruction]", "NO STOP | UNSCORED EMPTY INSTRUCTION")]
                for fields, banner, result in cases:
                    with self.subTest(fields=fields):
                        with open(os.path.join(ep, "episode_manifest.json"), "w") as f:
                            json.dump(dict(man, vln=dict(man["vln"], **fields)), f)
                        video.main()
                        self.assertEqual(compose.call_args.kwargs["instruction"], banner)
                        self.assertEqual(compose.call_args.kwargs["result"], result)


if __name__ == "__main__":
    unittest.main()
