#!/usr/bin/env python3
"""3DGS 线喂给 prev-action 学生的「上一步动作」必须是真正执行的动作（审核 C2 = G1 = F1）。"""
import importlib
import json
import os
import random
import sys
import tempfile
import types
import unittest

import numpy as np

R = os.environ.get("UAV_RGB_ROOT_UNDER_TEST") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, R)
sys.path.insert(0, os.path.join(R, "sim", "tools"))
c3 = importlib.import_module("sim.3dgs.collect_3dgs")
scene_mod = importlib.import_module("sim.3dgs.scene")
planner = importlib.import_module("sim.3dgs.planner")
from student import StudentPolicy  # noqa: E402

YAW_RIGHT = 3
_DATA_TMP = os.path.join(os.environ.get("DATA_ROOT", "/root/rivermind-data"), "uav_rgb", "tmp")
if "TMPDIR" not in os.environ and os.path.isdir(_DATA_TMP):
    tempfile.tempdir = _DATA_TMP
    os.environ["TMPDIR"] = _DATA_TMP


def fake_infer_source(prev_dim, action):
    return ('#!/usr/bin/env python3\n'
            'import json, sys\n'
            'print(json.dumps({"in_h": 2, "in_w": 2, "in_c": 3, "num_classes": 4, "text_dim": 0, "prev_action_dim": %d}), flush=True)\n'
            'while sys.stdin.buffer.read(%d):\n'
            '    print(json.dumps({"action": %d, "probs": [0.25] * 4, "infer_ms": 0.1}), flush=True)\n'
            % (prev_dim, 12 + (1 if prev_dim else 0), action))


FAKE = fake_infer_source(4, 1)


class PrevActionIsExecuted(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR"))
        fake = os.path.join(self._td.name, "fake.py")
        with open(fake, "w") as f:
            f.write(FAKE)
        os.chmod(fake, 0o700)
        self.pol = StudentPolicy(fake, fake)
        self.sent = []
        real = self.pol._exchange
        self.pol._exchange = lambda payload, stage: (self.sent.append(payload[-1]), real(payload, stage))[1]
        self.rgb = np.zeros((4, 4, 3), np.uint8)
        self.state = types.SimpleNamespace(x=0.0, y=0.0, yaw=0.0)

    def tearDown(self):
        self.pol.close()
        self._td.cleanup()

    def _drive(self, policy, steps=3):
        executed = [policy(self.rgb, None, self.state)[0] for _ in range(steps)]
        warm = len(self.sent) - steps
        return executed, list(self.sent[warm + 1:])

    def test_dagger_beta_feeds_executed_action(self):
        teacher = lambda rgb, depth, state: (3, None)  # noqa: E731
        d = c3.DaggerPolicy.__new__(c3.DaggerPolicy)
        d.student, d.expert, d.beta, d.rng = c3.StudentAdapter(self.pol), teacher, 1.0, random.Random(0)
        d.last_expert, d.n_expert_exec = None, 0
        executed, prev_seen = self._drive(d)
        self.assertEqual(executed, [3, 3, 3])
        self.assertEqual(prev_seen, executed[:-1])


class FakeExpert:
    planner_name, stop_radius, n_plan_fail = "astar_occ", 0.5, 0

    def __init__(self, action):
        self.action = action

    def __call__(self, rgb, depth, state):
        return self.action, None


class FakeInferCase(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR"))
        self.addCleanup(self._td.cleanup)
        self._n = 0

    def student(self, prev_dim, action):
        self._n += 1
        path = os.path.join(self._td.name, f"fake{self._n}.py")
        with open(path, "w") as f:
            f.write(fake_infer_source(prev_dim, action))
        os.chmod(path, 0o700)
        pol = StudentPolicy(path, path)
        self.addCleanup(pol.close)
        sent = []
        real = pol._exchange
        pol._exchange = lambda payload, stage: (sent.append(bytes(payload)), real(payload, stage))[1]
        return pol, sent


FRAMES = [np.full((4, 4, 3), 30 * k, np.uint8) for k in range(3)]
STATE = types.SimpleNamespace(x=0.0, y=0.0, yaw=0.0)


def drive(policy, frames=FRAMES):
    return [policy(f, None, STATE)[0] for f in frames]


class PrevActionComposition(FakeInferCase):
    def test_beta_zero_prev_is_students_own_output(self):
        pol, sent = self.student(prev_dim=4, action=1)
        dagger = c3.DaggerPolicy(pol, FakeExpert(3), 0.0, random.Random(0))
        dagger.reset()
        self.assertEqual(drive(dagger), [1, 1, 1])
        self.assertEqual([p[-1] for p in sent], [0, 1, 1])

    def test_dagger_reuse_clears_executed_action_at_episode_boundary(self):
        pol, sent = self.student(prev_dim=4, action=1)
        dagger = c3.DaggerPolicy(pol, FakeExpert(YAW_RIGHT), 1.0, random.Random(0))
        drive(dagger, FRAMES[:2])
        dagger.reset()
        drive(dagger, FRAMES[:2])
        self.assertEqual([p[-1] for p in sent], [0, YAW_RIGHT, 0, YAW_RIGHT])


class StrictPureImageStudent:
    def __init__(self, action=1):
        self.action, self.calls = action, 0

    def reset(self):
        pass

    def act(self, msg):
        self.calls += 1
        return self.action, 1.0, [0.0] * 4


class KwargSpyStudent:
    prev_dim = 4

    def __init__(self, action=1):
        self.action, self.kw = action, []

    def reset(self):
        pass

    def act(self, msg, **kw):
        self.kw.append(kw)
        return self.action, 1.0, [0.0] * 4


class PureImageUnchanged(FakeInferCase):
    def test_act_is_called_with_msg_only(self):
        s = StrictPureImageStudent(action=1)
        self.assertEqual(drive(c3.StudentAdapter(s)), [1, 1, 1])
        d = c3.DaggerPolicy(s, FakeExpert(3), 1.0, random.Random(0))
        self.assertEqual(drive(d), [3, 3, 3])
        self.assertEqual(s.calls, 6)

    def test_student_without_prev_dim_has_no_condition(self):
        for s in (StrictPureImageStudent(), types.SimpleNamespace(prev_dim=0, reset=lambda: None)):
            self.assertIsNone(getattr(c3.StudentAdapter(s), "student_cond", None))
            d = c3.DaggerPolicy(s, FakeExpert(3), 0.5, random.Random(0))
            self.assertIsNone(getattr(d, "student_cond", None))

    def test_prev_action_student_gets_prev_action_keyword(self):
        s = KwargSpyStudent(action=1)
        d = c3.DaggerPolicy(s, FakeExpert(3), 1.0, random.Random(0))
        d.reset()
        drive(d)
        self.assertEqual(s.kw, [{"prev_action": 0}, {"prev_action": 3}, {"prev_action": 3}])
        self.assertEqual(getattr(d, "student_cond", None), "prev-action")

    def test_byte_stream_to_infer_process_is_the_same_with_or_without_rewrites(self):
        pol_b, sent_b = self.student(prev_dim=0, action=1)
        pol_d, sent_d = self.student(prev_dim=0, action=1)
        self.assertEqual(drive(c3.StudentAdapter(pol_b)), [1, 1, 1])
        self.assertEqual(drive(c3.DaggerPolicy(pol_d, FakeExpert(3), 1.0, random.Random(0))), [3, 3, 3])
        self.assertEqual([len(p) for p in sent_b], [12, 12, 12])
        self.assertEqual(sent_b, sent_d)


def _rows(ep_dir):
    with open(os.path.join(ep_dir, "actions.jsonl"), encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


class PrevActionEndToEnd(FakeInferCase):
    def setUp(self):
        super().setUp()
        self.tmp = self._td.name
        scene_dir = os.path.join(self.tmp, "scene")
        scene_mod.make_corridor(scene_dir, seed=2, length=12.0)
        self.scene = scene_mod.load_scene(os.path.join(scene_dir, "scene.json"))
        self.renderer = importlib.import_module("sim.3dgs.renderer").make_renderer(self.scene, True)
        self.occ = importlib.import_module("sim.3dgs.collision").from_scene(self.scene)
        self.params = importlib.import_module("sim.3dgs.dynamics").CfBlackboxParams.from_json(None)
        self.scene["waypoint"] = {"x": 10.0, "y": 0.0, "z": 2.0}
        self.identity = c3.scene_identity(self.scene)

    def episode(self, name, policy, steps, dagger=None):
        m, err = c3.run_episode(self.scene, os.path.join(self.tmp, name), self.renderer, self.occ, self.params,
                                policy, steps, 0.5, dagger=dagger, split=self.identity["split"], identity=self.identity)
        self.assertIsNone(err)
        return m, _rows(os.path.join(self.tmp, name))

    def test_dagger_prev_byte_is_previous_action_executed(self):
        pol, sent = self.student(prev_dim=4, action=0)
        expert = planner.OccAstarTeacher(planner.OccPlanner(self.occ), self.scene["waypoint"])
        policy = c3.DaggerPolicy(pol, expert, 0.5, random.Random(0))
        dagger = {"executed_by": "student", "dagger_round": 1, "beta": 0.5}
        for ep in range(2):
            del sent[:]
            m, rows = self.episode(f"d{ep}", policy, 8, dagger)
            executed = [r["action_executed"] for r in rows]
            self.assertTrue(any(a != 0 for a in executed))
            self.assertEqual([p[-1] for p in sent], [0] + executed[:-1])
            self.assertEqual(m.get("student_cond"), "prev-action")

    def test_manifest_keys_only_grow_for_prev_action_students(self):
        base, _ = self.episode("fwd", c3.ForwardPolicy(), 2)
        keys = set(base)
        self.assertNotIn("student_cond", keys)
        pure, sent = self.student(prev_dim=0, action=1)
        pure_dagger, _ = self.student(prev_dim=0, action=1)
        prev, _ = self.student(prev_dim=4, action=1)
        for name, policy in (
            ("pure_adapter", c3.StudentAdapter(pure)),
            ("pure_dagger", c3.DaggerPolicy(pure_dagger, FakeExpert(1), 0.5, random.Random(0))),
            ("teacher", c3.DepthTeacher()),
        ):
            m, _ = self.episode(name, policy, 2)
            self.assertEqual(set(m), keys, name)
        self.assertTrue(all(len(p) == 12 for p in sent))
        m, _ = self.episode("prev", c3.StudentAdapter(prev), 2)
        self.assertEqual(set(m), keys | {"student_cond"})
        self.assertEqual(m["student_cond"], "prev-action")


if __name__ == "__main__":
    unittest.main(verbosity=2)
