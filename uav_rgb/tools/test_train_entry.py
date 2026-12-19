#!/usr/bin/env python3
"""train.py 的配置检查、预检和收尾标记（不启动任何阶段，不碰 GPU）。"""
import contextlib
from hashlib import sha256
import importlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
import train  # noqa: E402

GPU = "GPU-test"


def write_collection(directory, scenes, policy):
    rows = []
    for index, scene in enumerate(scenes):
        episode = directory / scene / f"episode_{index:03d}"
        (episode / "depth").mkdir(parents=True)
        (episode / "episode_manifest.json").write_text("{}\n")
        (episode / "depth/depth_00000.npy").write_bytes(b"depth")
        rows.append({"scene": scene, "dir": f"{scene}/{episode.name}"})
    (directory / "episodes.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    report = {"policy": policy, "collect": True, "teacher_clearance": "braking", "split_filter": ["train"],
              "overall": {"n_requested": len(rows)}, "failures": []}
    (directory / "vln_eval.json").write_text(json.dumps(report) + "\n")


def make_inputs(root):
    """一套最小的假依赖：各模式用到的场景、一次教师采集、各个二进制与解释器。返回 (_paths 的替身, 采集目录)。"""
    data = root / "data"
    for name in {*train.TRAIN_SCENES, train.VAL_SCENE, *train.COMPASS_TRAIN_SCENES, *train.COMPASS_UNSEEN_SCENES,
                 "wanderland_1MlUucug"}:
        directory = data / "3dgs-scenes" / name
        directory.mkdir(parents=True)
        (directory / "scene.ply").write_bytes(b"gaussians")
        (directory / "collision_mesh.ply").write_bytes(b"collision")
        scene = {"ply": "scene.ply", "collision": {"source": "mesh", "geometry": "collision_mesh.ply"}}
        (directory / "scene.json").write_text(json.dumps(scene) + "\n")
    collection = root / "collection"
    write_collection(collection / "collect_train", train.TRAIN_SCENES, "teacher")
    write_collection(collection / "collect_val", (train.VAL_SCENE,), "teacher")
    paths = {"data": data, "gsplat_ext": root / "ext", "cache_root": root / "cache"}
    for name in ("train_bin", "infer_bin", "cf_sitl_proc", "soc100_json", "py_tools", "py_3dgs", "py_vlm"):
        paths[name] = root / name
        paths[name].write_bytes(name.encode())
    (root / "student.bin").write_bytes(b"student")
    return paths, collection


class EnvironmentTests(unittest.TestCase):
    def test_source_filters_appimage_paths_under_pipefail(self):
        bundle = "/tmp/appimage_extracted_" + "a" * 32
        old = "/opt/cockpit-tools/app/squashfs-root"
        keep = f"/opt/my libs:{bundle}.bak/usr/lib:/data{bundle}/usr/lib:{old}-copy/lib"
        cuda = "/usr/local/cuda-12.8"
        script = r'''
            source ./env.sh
            source ./env.sh
            printf '%s\n' "${PYTHONHOME-unset}" "${PYTHONPATH-}" "$LD_LIBRARY_PATH" "$PATH"
        '''
        for paths, expected in [(old, ""), (f"{bundle}/usr/lib/:{bundle}/lib64/", ""),
                                (f"{old}/lib:{keep}:{bundle}/usr/share/pyshared/:", keep)]:
            with self.subTest(paths=paths):
                env = dict(PATH="/usr/bin:/bin", PYTHONHOME=bundle,
                           PYTHONPATH=paths, LD_LIBRARY_PATH=paths)
                run = subprocess.run(["bash", "-euo", "pipefail", "-c", script], cwd=REPO_ROOT,
                                     env=env, capture_output=True, text=True)
                self.assertEqual(run.returncode, 0, run.stderr)
                libs = f"{cuda}/lib64" + (f":{expected}" if expected else "")
                self.assertEqual(run.stdout.splitlines(), ["unset", expected, libs, f"{cuda}/bin:/usr/bin:/bin"])


class TrainEntryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.paths, collection = make_inputs(self.root / "inputs")
        self.env = {
            "UAVRGB_OUT_ROOT": str(self.root / "runs"),
            "UAVRGB_NAME": "unit",
            "UAVRGB_GPU": GPU,
            "UAVRGB_GPU_TRAIN": "0",
            "UAVRGB_COMPASS_DATA": str(self.root / "compass-data"),
            "UAVRGB_PAIRS_DATA": str(self.root / "pairs-data"),
            "UAVRGB_STUDENT_CKPT": str(self.root / "inputs/student.bin"),
            "UAVRGB_EXISTING_S1_COLLECT": str(collection),
            "UAVRGB_S1_DEMO_LIMIT": "1",
            "UAVRGB_S1_VAL_LIMIT": "1",
        }
        for patch in (mock.patch.dict(os.environ, self.env, clear=True),
                      mock.patch.object(train, "_paths", return_value=self.paths),
                      mock.patch.object(train, "_visible_gpus", return_value={"0", GPU})):
            patch.start()
            self.addCleanup(patch.stop)

    def main(self, *argv):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            rc = train.main(list(argv))
        return rc, output.getvalue()

    def test_check_passes_and_creates_nothing(self):
        rc, output = self.main("--check")
        self.assertEqual(rc, 0)
        self.assertIn("--check 通过", output)
        self.assertIn("预计", output)
        self.assertFalse((self.root / "runs/unit").exists())

    def test_unknown_env_is_rejected_with_the_likely_name(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith("UAVRGB_")}
        env.update(UAVRGB_S1_BATCh="16", PYTHONDONTWRITEBYTECODE="1")
        result = subprocess.run([sys.executable, str(REPO_ROOT / "train.py"), "--check"],
                                env=env, capture_output=True, text=True, check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("UAVRGB_S1_BATCh", result.stderr)
        self.assertIn("UAVRGB_S1_BATCH", result.stderr)

    def test_mode_comes_from_the_argument_and_names_the_run(self):
        del os.environ["UAVRGB_NAME"]
        for mode in train.MODES:
            with self.subTest(mode=mode), mock.patch.dict(os.environ):
                _, chosen, run_dir = train._load_config([mode, "--check"])
                self.assertEqual(chosen, mode)
                self.assertTrue(run_dir.name.startswith(f"exp-{mode.replace('_', '-')}-"))
        with self.assertRaisesRegex(SystemExit, "未知模式"):
            train._load_config(["openfly_eval"])

    def test_doorway_requires_a_fit_list_and_no_flying_executable(self):
        with self.assertRaisesRegex(SystemExit, "UAVRGB_DOORWAY_FIT"):
            self.main("doorway", "--check")
        fit = self.root / "fit.json"
        fit.write_text("{}")
        os.environ.update(UAVRGB_DOORWAY_FIT=str(fit), UAVRGB_VLM_MODEL=str(self.root), UAVRGB_SEED="421")
        for key in ("infer_bin", "cf_sitl_proc", "py_3dgs"):
            self.paths[key].unlink()
        with mock.patch.object(train, "_run_cmd") as check:
            self.assertEqual(self.main("doorway", "--check")[0], 0)
        command, env = check.call_args.args
        self.assertEqual(command, [self.paths["py_vlm"], "-m", "proto.doorway_training", "--check"])
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")
        self.assertEqual(env["UAVRGB_DOORWAY_LOSS"], "paired")
        with mock.patch.dict(os.environ, UAVRGB_DOORWAY_LOSS="imitation"), mock.patch.object(train, "_run_cmd"):
            self.assertEqual(self.main("doorway", "--check")[0], 0)
        self.assertFalse((self.root / "runs/unit").exists())
        with mock.patch.dict(os.environ, UAVRGB_DOORWAY_LOSS="hardcoded"), self.assertRaisesRegex(SystemExit, "LOSS"):
            self.main("doorway", "--check")
        os.environ["UAVRGB_SEED"] = "0"
        with self.assertRaisesRegex(SystemExit, "421"):
            self.main("doorway", "--check")

    def test_doorway_trains_in_the_model_environment_and_returns_its_receipt(self):
        os.environ.update(UAVRGB_DOORWAY_FIT=str(self.root / "fit.json"), UAVRGB_SEED="421",
                          UAVRGB_VLM_MODEL=str(self.root))
        (self.root / "fit.json").write_text("{}")
        out = self.root / "runs/unit"

        def train_student(cmd, env):
            if "--verify" in cmd:
                self.assertEqual(list(cmd)[-2:], ["--verify", out])
                self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")
                return
            self.assertEqual(list(map(str, cmd)), [str(self.paths["py_vlm"]), "-m", "proto.doorway_training", str(out)])
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "0")
            self.assertEqual(env["UAVRGB_DOORWAY_FIT"], str(self.root / "fit.json"))
            checkpoint = out / "student.pt"
            checkpoint.write_bytes(b"student")
            receipt = dict(updates=432, seed=421, loss="paired", checkpoint=str(checkpoint),
                           model_sha256=sha256(b"student").hexdigest(),
                           fit_sha256=sha256(b"{}").hexdigest())
            (out / "fit.json").write_text(json.dumps(receipt))

        with mock.patch.object(train, "_run_cmd", side_effect=train_student) as call:
            self.assertEqual(self.main("doorway")[0], 0)
        self.assertEqual(call.call_count, 2)
        self.assertEqual(json.loads((out / "summary.json").read_text())["doorway"]["updates"], 432)

    def test_same_fit_list_cannot_hide_a_different_training_run(self):
        checkpoint = self.root / "student.pt"
        checkpoint.write_bytes(b"student")
        fit = self.root / "examples.json"
        fit.write_text("{}")
        env = dict(UAVRGB_GPU_TRAIN="0", UAVRGB_DOORWAY_FIT=str(fit), UAVRGB_DOORWAY_LOSS="paired",
                   UAVRGB_SEED="421")
        receipt = dict(updates=432, seed=421, loss="paired", checkpoint=str(checkpoint),
                       model_sha256=sha256(b"student").hexdigest(), fit_sha256=sha256(b"{}").hexdigest())
        for change in (dict(loss="imitation"), dict(seed=0), dict(updates=0), dict(updates=True), dict(updates=None)):
            (self.root / "fit.json").write_text(json.dumps(dict(receipt, **change)))
            with self.subTest(change=change), mock.patch.object(train, "_run_cmd"), self.assertRaisesRegex(ValueError, "回执"):
                train.run_stage_doorway(self.root, env)

    def test_incomplete_doorway_receipt_does_not_mark_training_successful(self):
        fit = self.root / "fit.json"
        fit.write_text("{}")
        os.environ.update(UAVRGB_DOORWAY_FIT=str(fit), UAVRGB_SEED="421", UAVRGB_VLM_MODEL=str(self.root))
        out = self.root / "runs/unit"

        def missing_checkpoint(cmd, env):
            (out / "fit.json").write_text('{"updates":432}')

        with mock.patch.object(train, "_run_cmd", side_effect=missing_checkpoint), self.assertRaisesRegex(ValueError, "回执"):
            self.main("doorway")
        self.assertIn("rc=1", (out / "DONE").read_text())
        self.assertFalse((out / "summary.json").exists())

    def prepare_offline(self):
        data = self.root / "offline-data"
        for rel in ("doorway-decision-20261217-0835/inputs/manifest.json",
                    "doorway-decision-20261217-0835/inputs/features.pt",
                    "doorway-joint-reward-20261217-1256/run/batches.jsonl",
                    "doorway-parallel-20261219-0831/inputs/manifest.json",
                    "doorway-parallel-20261219-0831/inputs/features_240.pt",
                    "doorway-parallel-20261219-0831/eval/BC_240.npy"):
            path = data / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"{}")
        (data / "doorway-decision-20261217-0835/inputs/rgb").mkdir(parents=True, exist_ok=True)
        model = self.root / "model"
        model.mkdir(exist_ok=True)
        os.environ.update(UAVRGB_OFFLINE_DATA=str(data), UAVRGB_VLM_MODEL=str(model), UAVRGB_SEED="421")
        return data

    def offline_metrics(self, arms=("A", "B", "C")):
        out = {}
        for arm in arms:
            out[arm] = {"main_five": 21, "main_five_total": 72, "before_double": 21,
                        "before_double_total": 72, "flip_correct": 54, "flip_total": 72,
                        "reverse_flip": 0, "before_stay_wrong_forward": 33, "before_stay_total": 72,
                        "before_exit_early_stop": 18, "before_exit_total": 72, "far_early_stop": 0,
                        "far_total": 48, "passed_continue_forward": 0, "passed_exit_total": 24,
                        "passed_stay_stop": 24, "passed_stay_forward": 0, "passed_stay_total": 24,
                        "unique_solvable_correct": 165, "unique_solvable_total": 216}
        return out

    def offline_receipt(self, out):
        for arm in ("A", "B", "C"):
            (out / f"{arm}.pt").write_bytes(f"weights-{arm}".encode())
            (out / f"scores_{arm}.npy").write_bytes(b"score")
        metrics = self.offline_metrics()
        arms = {}
        for arm in ("A", "B", "C"):
            arms[arm] = {"checkpoint": str(out / f"{arm}.pt"),
                         "model_sha256": sha256((out / f"{arm}.pt").read_bytes()).hexdigest(),
                         "initial_digest": "init-common", "final_digest": f"final-{arm}", "updates": 192}
        arms["A"]["final_digest"] = "6167e50e4ce552e5df562aba6e756525e74844721dbea1b6f35eec0591e39afa"
        for name in ("weights.json", "batches.jsonl", "joint_cache.pt", "joint_cache_index.json",
                     "request_results.json", "report.md"):
            (out / name).write_bytes(b"x")
        (out / "metrics.json").write_text(json.dumps({"models": metrics}))
        return {"schema": "uavrgb.doorway_offline.receipt.v1", "task": "H2612190851",
                "seed": 421, "episode": 0, "batch": 96, "steps": 192, "lr": 0.0003, "updates": 192,
                "valid_pairs_total_c": 17696,
                "expected_a_final": "6167e50e4ce552e5df562aba6e756525e74844721dbea1b6f35eec0591e39afa",
                "a_matches_expected": True, "arms": arms,
                "A_reference_check": {"actions_exact": True, "action_mismatches": 0},
                "sources": {}, "metrics": metrics, "paired_changes": {}}

    def offline_training_metrics(self, arms):
        out = {}
        for arm in arms:
            before = 0 if arm == "B" else 24
            last = 0 if arm == "B" else 599
            out[arm] = {"train_before_pairs_correct": before, "train_before_pairs_total": 24,
                        "train_far_pairs_correct": 24, "train_far_pairs_total": 24,
                        "train_passed_exit_correct": 24, "train_passed_exit_total": 24,
                        "train_distribution_resolved": before == 24,
                        "last32_before_exit_greedy_correct": last,
                        "last32_before_exit_greedy_total": 599}
        return out

    def offline_contrast_receipt(self, out):
        arms_order = ("A", "B", "D", "E")
        for arm in arms_order:
            (out / f"{arm}.pt").write_bytes(f"weights-{arm}".encode())
            (out / f"scores_{arm}.npy").write_bytes(b"score")
        metrics = self.offline_metrics(arms_order)
        arms = {}
        for arm in arms_order:
            arms[arm] = {"checkpoint": str(out / f"{arm}.pt"),
                         "model_sha256": sha256((out / f"{arm}.pt").read_bytes()).hexdigest(),
                         "initial_digest": "init-common", "final_digest": f"final-{arm}", "updates": 192}
        arms["A"]["final_digest"] = "6167e50e4ce552e5df562aba6e756525e74844721dbea1b6f35eec0591e39afa"
        arms["B"]["final_digest"] = "c9e66dde17b2672f15c6e5f1e6d26c6aaf4fb84c5ccaf4c0c36f158ae3c8ce41"
        training = self.offline_training_metrics(arms_order)
        for name in ("weights.json", "batches.jsonl", "request_results.json", "report.md"):
            (out / name).write_bytes(b"x")
        (out / "joint_cache.pt").write_bytes(b"cache")
        (out / "joint_cache_index.json").write_bytes(b"index")
        (out / "metrics.json").write_text(json.dumps({"models": metrics, "training_metrics": training}))
        sources = {"frozen_cache": str(out / "joint_cache.pt"),
                   "frozen_cache_sha256": sha256(b"cache").hexdigest()}
        return {"schema": "uavrgb.doorway_offline.receipt.v1", "task": "H2612191124",
                "variant": "contrast", "seed": 421, "episode": 0, "batch": 96, "steps": 192,
                "lr": 0.0003, "updates": 192, "contrast_weight": 1.0,
                "valid_pairs_total_d": 12, "valid_pairs_total_e": 13,
                "expected_a_final": "6167e50e4ce552e5df562aba6e756525e74844721dbea1b6f35eec0591e39afa",
                "a_matches_expected": True,
                "expected_b_final": "c9e66dde17b2672f15c6e5f1e6d26c6aaf4fb84c5ccaf4c0c36f158ae3c8ce41",
                "b_matches_expected": True, "arms": arms,
                "A_reference_check": {"actions_exact": True, "action_mismatches": 0},
                "sources": sources, "metrics": metrics, "training_metrics": training, "paired_changes": {}}

    def test_offline_check_isolated_from_flight_binaries(self):
        self.prepare_offline()
        for key in ("infer_bin", "cf_sitl_proc", "py_3dgs", "train_bin"):
            self.paths[key].unlink()
        with mock.patch.object(train, "_run_cmd") as check:
            rc, output = self.main("doorway_offline", "--check")
        self.assertEqual(rc, 0)
        self.assertIn("--check 通过", output)
        self.assertIn("doorway_offline 1.5", output)
        command, env = check.call_args.args
        self.assertEqual(command, [self.paths["py_vlm"], "-m", "proto.doorway_offline", "--check"])
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")
        self.assertFalse((self.root / "runs/unit").exists())
        os.environ["UAVRGB_SEED"] = "0"
        with self.assertRaisesRegex(SystemExit, "UAVRGB_SEED=421"):
            self.main("doorway_offline", "--check")

    def test_offline_stage_checks_receipt_and_never_uses_gallery(self):
        self.prepare_offline()
        out = self.root / "runs/unit"

        def run_offline(cmd, env):
            self.assertEqual(list(map(str, cmd)), [str(self.paths["py_vlm"]), "-m", "proto.doorway_offline", str(out)])
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "0")
            receipt = self.offline_receipt(out)
            (out / "offline.json").write_text(json.dumps(receipt))

        with mock.patch.object(train, "_run_cmd", side_effect=run_offline), \
                mock.patch.object(train, "build_video_gallery") as gallery:
            self.assertEqual(self.main("doorway_offline")[0], 0)
        gallery.assert_not_called()
        summary = json.loads((out / "summary.json").read_text())
        self.assertNotIn("video_gallery", summary)
        self.assertEqual(summary["doorway_offline"]["seed"], 421)
        self.assertIn("rc=0", (out / "DONE").read_text())

    def test_offline_contrast_check_and_receipt_arm_validation(self):
        data = self.prepare_offline()
        patch = mock.patch.object(train, "OFFLINE_CACHE_SHA256", sha256(b"cache").hexdigest())
        patch.start()
        self.addCleanup(patch.stop)
        cache = data / "doorway-wording-20261219-0851/joint_cache.pt"
        index = cache.with_name("joint_cache_index.json")
        with mock.patch.dict(os.environ, {"UAVRGB_OFFLINE_VARIANT": "contrast"}),                 self.assertRaisesRegex(SystemExit, "joint_cache"):
            self.main("doorway_offline", "--check")
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(b"cache")
        with mock.patch.dict(os.environ, {"UAVRGB_OFFLINE_VARIANT": "contrast"}),                 self.assertRaisesRegex(SystemExit, "joint_cache_index"):
            self.main("doorway_offline", "--check")
        index.write_bytes(b"index")
        with mock.patch.dict(os.environ, {"UAVRGB_OFFLINE_VARIANT": "contrast"}):
            with mock.patch.object(train, "_run_cmd") as check:
                rc, output = self.main("doorway_offline", "--check")
            self.assertEqual(rc, 0)
            self.assertEqual(check.call_args.args[1]["UAVRGB_OFFLINE_VARIANT"], "contrast")
            self.assertIn("--check 通过", output)
        out = self.root / "offline-contrast"
        out.mkdir()
        base = self.offline_contrast_receipt(out)
        (out / "offline.json").write_text(json.dumps(base))
        env = {"UAVRGB_GPU_TRAIN": "0", "UAVRGB_OFFLINE_VARIANT": "contrast"}
        with mock.patch.object(train, "_run_cmd"):
            self.assertEqual(train.run_stage_doorway_offline(out, env), base)
        for change in ("missing_d", "bad_b", "bad_weight", "missing_training"):
            bad = json.loads(json.dumps(base))
            if change == "missing_d":
                bad["arms"].pop("D")
            elif change == "bad_b":
                bad["b_matches_expected"] = False
            elif change == "bad_weight":
                bad["contrast_weight"] = 0.5
            else:
                (out / "metrics.json").write_text(json.dumps({
                    "models": self.offline_metrics(("A", "B", "D", "E"))}))
            (out / "offline.json").write_text(json.dumps(bad))
            with self.subTest(change=change), mock.patch.object(train, "_run_cmd"),                     self.assertRaisesRegex(ValueError, "回执"):
                train.run_stage_doorway_offline(out, env)
        (out / "metrics.json").write_text(json.dumps({"models": self.offline_metrics(("A", "B", "D", "E")),
                                                       "training_metrics": base["training_metrics"]}))
        (out / "offline.json").write_text(json.dumps(base))
        with mock.patch.object(train, "_run_cmd"), self.assertRaisesRegex(ValueError, "回执"):
            train.run_stage_doorway_offline(out, {"UAVRGB_GPU_TRAIN": "0"})

    def test_offline_contrast_rejects_bad_training_metrics_and_cache(self):
        self.prepare_offline()
        out = self.root / "offline-contrast-bad"
        out.mkdir()
        base = self.offline_contrast_receipt(out)
        env = {"UAVRGB_GPU_TRAIN": "0", "UAVRGB_OFFLINE_VARIANT": "contrast"}
        patch = mock.patch.object(train, "OFFLINE_CACHE_SHA256", sha256(b"cache").hexdigest())
        patch.start()
        self.addCleanup(patch.stop)

        def reset():
            (out / "offline.json").write_text(json.dumps(base))
            (out / "metrics.json").write_text(json.dumps({
                "models": base["metrics"], "training_metrics": base["training_metrics"]}))

        def assert_rejected(receipt=None, metrics=None):
            reset()
            if receipt is not None:
                (out / "offline.json").write_text(json.dumps(receipt))
            if metrics is not None:
                (out / "metrics.json").write_text(json.dumps(metrics))
            with mock.patch.object(train, "_run_cmd"), self.assertRaisesRegex(ValueError, "回执"):
                train.run_stage_doorway_offline(out, env)

        reset()
        with mock.patch.object(train, "_run_cmd"):
            self.assertEqual(train.run_stage_doorway_offline(out, env), base)
        for arm in ("A", "B", "D", "E"):
            for field, value in (("train_before_pairs_total", 23), ("train_far_pairs_total", 25),
                                 ("train_passed_exit_total", 0),
                                 ("last32_before_exit_greedy_total", 0),
                                 ("last32_before_exit_greedy_total", 598),
                                 ("train_before_pairs_correct", -1),
                                 ("train_before_pairs_correct", 25),
                                 ("train_before_pairs_correct", "24"),
                                 ("train_before_pairs_correct", True),
                                 ("last32_before_exit_greedy_correct", 600),
                                 ("last32_before_exit_greedy_correct", False),
                                 ("train_distribution_resolved", "false")):
                bad = json.loads(json.dumps(base))
                bad["training_metrics"][arm][field] = value
                with self.subTest(arm=arm, field=field, value=value):
                    assert_rejected(bad)
        bad = json.loads(json.dumps(base))
        bad["training_metrics"]["A"]["train_distribution_resolved"] = False
        assert_rejected(bad)
        bad = json.loads(json.dumps(base))
        bad["training_metrics"]["B"]["train_before_pairs_correct"] = 24
        assert_rejected(bad)
        bad = json.loads(json.dumps(base))
        bad.pop("training_metrics")
        assert_rejected(bad)
        bad = json.loads(json.dumps(base))
        bad["training_metrics"].pop("E")
        assert_rejected(bad)
        assert_rejected(None, {"models": base["metrics"]})
        changed_metrics = json.loads(json.dumps(base["training_metrics"]))
        changed_metrics["A"]["last32_before_exit_greedy_correct"] = 598
        assert_rejected(None, {"models": base["metrics"], "training_metrics": changed_metrics})
        bad_tm = json.loads(json.dumps(base["training_metrics"]))
        bad_tm["D"]["train_far_pairs_total"] = 23
        assert_rejected(None, {"models": base["metrics"], "training_metrics": bad_tm})
        for mutate in (lambda b: b["sources"].update(frozen_cache_sha256="0" * 64),
                       lambda b: b["sources"].pop("frozen_cache_sha256"),
                       lambda b: b["sources"].pop("frozen_cache"),
                       lambda b: b["sources"].update(frozen_cache=""),
                       lambda b: b.update(sources=[])):
            bad = json.loads(json.dumps(base))
            mutate(bad)
            assert_rejected(bad)
        other = out / "other-cache.pt"
        other.write_bytes(b"other")
        bad = json.loads(json.dumps(base))
        bad["sources"]["frozen_cache"] = str(other)
        assert_rejected(bad)
        reset()
        saved = (out / "joint_cache.pt").read_bytes()
        (out / "joint_cache.pt").write_bytes(b"tampered")
        with mock.patch.object(train, "_run_cmd"), self.assertRaisesRegex(ValueError, "回执"):
            train.run_stage_doorway_offline(out, env)
        (out / "joint_cache.pt").write_bytes(saved)

    def test_offline_rejects_bad_receipts(self):
        self.prepare_offline()
        out = self.root / "offline-bad"
        out.mkdir()
        base = self.offline_receipt(out)
        env = dict(UAVRGB_GPU_TRAIN="0")
        for change in ({"schema": "bad"}, {"seed": 0}, {"seed": 421.0}, {"episode": 1},
                       {"updates": 0}, {"steps": 191}):
            (out / "offline.json").write_text(json.dumps(dict(base, **change)))
            with self.subTest(change=change), mock.patch.object(train, "_run_cmd"), \
                    self.assertRaisesRegex(ValueError, "回执"):
                train.run_stage_doorway_offline(out, env)
        for arm in ("A", "B", "C"):
            for change in ({"updates": 191}, {"final_digest": None}, {"checkpoint": str(out / "x.pt")},
                           {"model_sha256": "0" * 64}):
                bad = json.loads(json.dumps(base))
                bad["arms"][arm].update(change)
                (out / "offline.json").write_text(json.dumps(bad))
                with self.subTest(arm=arm, change=change), mock.patch.object(train, "_run_cmd"), \
                        self.assertRaisesRegex(ValueError, "回执"):
                    train.run_stage_doorway_offline(out, env)
        for change in ({"a_matches_expected": False}, {"expected_a_final": "bad"},
                       {"A_reference_check": {"actions_exact": False}}):
            (out / "offline.json").write_text(json.dumps(dict(base, **change)))
            with self.subTest(change=change), mock.patch.object(train, "_run_cmd"), \
                    self.assertRaisesRegex(ValueError, "回执"):
                train.run_stage_doorway_offline(out, env)
        bad = json.loads(json.dumps(base))
        bad["arms"]["B"]["initial_digest"] = "other"
        (out / "offline.json").write_text(json.dumps(bad))
        with mock.patch.object(train, "_run_cmd"), self.assertRaisesRegex(ValueError, "回执"):
            train.run_stage_doorway_offline(out, env)
        bad = json.loads(json.dumps(base))
        bad["metrics"] = {}
        (out / "offline.json").write_text(json.dumps(bad))
        with mock.patch.object(train, "_run_cmd"), self.assertRaisesRegex(ValueError, "回执"):
            train.run_stage_doorway_offline(out, env)
        bad = json.loads(json.dumps(base))
        bad["metrics"]["A"]["main_five_total"] = 71
        (out / "offline.json").write_text(json.dumps(bad))
        with mock.patch.object(train, "_run_cmd"), self.assertRaisesRegex(ValueError, "回执"):
            train.run_stage_doorway_offline(out, env)
        (out / "offline.json").write_text(json.dumps(base))
        saved = (out / "scores_A.npy").read_bytes()
        (out / "scores_A.npy").unlink()
        with mock.patch.object(train, "_run_cmd"), self.assertRaisesRegex(ValueError, "回执"):
            train.run_stage_doorway_offline(out, env)
        (out / "scores_A.npy").write_bytes(saved)
        saved = (out / "metrics.json").read_bytes()
        (out / "metrics.json").unlink()
        with mock.patch.object(train, "_run_cmd"), self.assertRaisesRegex(ValueError, "回执"):
            train.run_stage_doorway_offline(out, env)
        (out / "metrics.json").write_bytes(saved)

    def prepare_transfer(self):
        os.environ.update(UAVRGB_DOOR_ROOT=str(self.root), UAVRGB_SEED="421", UAVRGB_VLM_MODEL=str(self.root))
        for name in ("student-design/fit.json", "imported/sage3d_840865/scene.json"):
            path = self.root / name
            path.parent.mkdir(parents=True)
            path.write_text("{}")

    def test_transfer_check_hides_gpu_and_defaults_to_no_updates(self):
        self.prepare_transfer()
        for key in ("infer_bin", "py_3dgs", "train_bin"):
            self.paths[key].unlink()
        with mock.patch.object(train, "_run_cmd") as check:
            self.assertIn("transfer_probe 1.5", self.main("doorway_transfer", "--check")[1])
        command, env = check.call_args.args
        self.assertEqual(command, [self.paths["py_vlm"], "-m", "proto.doorway_transfer", "--check"])
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")
        self.assertEqual(env["UAVRGB_TRANSFER"], "probe")
        self.assertFalse((self.root / "runs/unit").exists())

    def test_transfer_requires_registered_inputs_and_fixed_seed(self):
        self.prepare_transfer()
        for key, value in (("UAVRGB_DOOR_ROOT", "."), ("UAVRGB_SEED", "1"), ("UAVRGB_TRANSFER", "other"),
                           ("UAVRGB_VLM_MODEL", "")):
            with mock.patch.dict(os.environ, {key: value}), self.assertRaisesRegex(SystemExit, key):
                self.main("doorway_transfer", "--check")
        (self.root / "student-design/fit.json").unlink()
        (self.root / "imported/sage3d_840865/scene.json").unlink()
        self.paths["py_vlm"].unlink()
        self.paths["cf_sitl_proc"].unlink()
        with self.assertRaises(SystemExit) as error:
            self.main("doorway_transfer", "--check")
        for name in ("fit.json", "scene.json", "py_vlm", "cf_sitl_proc"):
            self.assertIn(name, str(error.exception))

    def test_transfer_uses_the_training_gpu_and_records_the_receipt_without_video(self):
        self.prepare_transfer()
        os.environ["UAVRGB_TRANSFER"] = "pilot"
        out = self.root / "runs/unit"
        receipt = dict(mode="pilot", seed=421, batches=2)

        def pilot(cmd, env):
            self.assertEqual(cmd, [self.paths["py_vlm"], "-m", "proto.doorway_transfer", out])
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "0")
            self.assertEqual(env["CF_SITL_PROC"], str(self.paths["cf_sitl_proc"]))
            self.assertEqual(env["UAVRGB_DOOR_ROOT"], str(self.root))
            (out / "transfer.json").write_text(json.dumps(receipt))

        with mock.patch.object(train, "_run_cmd", side_effect=pilot), \
                mock.patch.object(train, "build_video_gallery") as gallery:
            self.assertIn("transfer_pilot 22", self.main("doorway_transfer")[1])
        gallery.assert_not_called()
        self.assertEqual(json.loads((out / "summary.json").read_text())["doorway_transfer"], receipt)

    def test_transfer_rejects_wrong_or_incomplete_receipts(self):
        env = dict(UAVRGB_GPU_TRAIN="0", UAVRGB_TRANSFER="probe")
        valid = dict(mode="probe", seed=421, batches=0)
        (self.root / "transfer.json").write_text(json.dumps(valid))
        with mock.patch.object(train, "_run_cmd"):
            self.assertEqual(train.run_stage_doorway_transfer(self.root, env), valid)
        for change in (dict(mode="pilot"), dict(seed=0), dict(seed=421.), dict(batches=1), dict(batches=False),
                       dict(batches=None)):
            (self.root / "transfer.json").write_text(json.dumps(dict(valid, **change)))
            with mock.patch.object(train, "_run_cmd"), self.assertRaisesRegex(ValueError, "回执"):
                train.run_stage_doorway_transfer(self.root, env)
        (self.root / "transfer.json").write_text(json.dumps(dict(valid, mode="pilot")))
        with mock.patch.object(train, "_run_cmd"), self.assertRaisesRegex(ValueError, "回执"):
            train.run_stage_doorway_transfer(self.root, dict(env, UAVRGB_TRANSFER="pilot"))

    def test_run_dir_with_artifacts_is_refused(self):
        run_dir = self.root / "runs/unit"
        run_dir.mkdir(parents=True)
        (run_dir / "run.log").touch()
        self.assertEqual(self.main("--check")[0], 0)
        (run_dir / "summary.json").touch()
        with self.assertRaisesRegex(SystemExit, "已有产物"):
            train.main(["--check"])

    def test_output_on_rivermind_fs_is_refused(self):
        os.environ["UAVRGB_OUT_ROOT"] = "/root/rivermind-fs/tmp"
        with self.assertRaisesRegex(SystemExit, "rivermind-fs"):
            train.main(["--check"])

    def test_gpu_must_exist_and_children_are_pinned_to_it(self):
        self.assertEqual(train._base_env()["CUDA_VISIBLE_DEVICES"], GPU)
        with mock.patch.dict(os.environ, {"CUDA_HOME": "/usr/local/cuda"}):
            self.assertEqual(train._base_env()["CUDA_HOME"], "/usr/local/cuda-12.8", "编译命令里的 CUDA 路径不随调用者的环境变")
        for name in ("UAVRGB_GPU", "UAVRGB_GPU_TRAIN"):
            with self.subTest(name=name), mock.patch.dict(os.environ, {name: "7"}), \
                    self.assertRaisesRegex(SystemExit, f"{name}='7' 不在本机"):
                train.main(["--check"])

    def write_library_scene(self, scene, n_poses, band_cells=4000):
        """一个做完的场地图像库。band_cells 是可撒点的格子数；4000 格的小场地按规则要 24000 个位姿。"""
        directory = self.root / "compass-data" / scene
        directory.mkdir(parents=True)
        (directory / "meta.json").write_text(json.dumps({"n_poses": n_poses, "band_cells": band_cells}))

    def test_library_made_with_another_pose_count_is_refused(self):
        scene = train.COMPASS_TRAIN_SCENES[0]
        self.write_library_scene(scene, 8000)
        with self.assertRaisesRegex(SystemExit, f"{scene}: 已有 8000 个位姿，本次要 24000 个"):
            train.main(["--check"])
        os.environ.update(UAVRGB_COMPASS_POSES="8000", UAVRGB_COMPASS_POSES_PER_CELL="2")
        self.assertEqual(self.main("--check")[0], 0)

    def test_a_large_site_needs_more_poses_than_the_minimum(self):
        scene = train.COMPASS_TRAIN_SCENES[1]
        self.write_library_scene(scene, 24000, band_cells=25961)         # 840139 的旧库：每格 0.92 个
        with self.assertRaisesRegex(SystemExit, f"{scene}: 已有 24000 个位姿，本次要 78000 个"):
            train.main(["--check"])

    def test_pose_count_rule_is_the_same_here_and_in_the_library_tool(self):
        tool = importlib.import_module("tools.make_compass_data")
        self.main("--check")                                             # 把配置区的默认值放进环境
        for band_cells, poses in ((4237, 24000), (7939, 24000), (11134, 33000), (11422, 34000), (25961, 78000)):
            self.assertEqual(train._poses_wanted(band_cells), poses)     # 7 个场地里的 5 个，数取自各自的 meta.json
            self.assertEqual(tool.pose_count(band_cells), poses)

    def test_a_flight_that_dies_without_a_report_fails_the_run_and_names_its_log(self):
        for scene in (*train.COMPASS_TRAIN_SCENES, *train.COMPASS_UNSEEN_SCENES):
            self.write_library_scene(scene, 24000)

        def fake_run(cmd, env, allow_rc1=False, log=None):
            cmd = [str(part) for part in cmd]
            if "proto.locator" in cmd:
                Path(cmd[cmd.index("--out") + 1]).write_text('{"mean": {}}')
            out = Path(cmd[cmd.index("--out") + 1]) if "sim.3dgs.run_vln" in cmd else None
            if out is not None and (out.parent.name, out.name) != ("locator", "unseen"):     # 这一个显存不够，崩了
                out.mkdir(parents=True)
                (out / "vln_eval.json").write_text('{"overall": {}}')

        with mock.patch.object(train, "_run_cmd", side_effect=fake_run), \
                self.assertRaisesRegex(RuntimeError, r"locator/unseen 没写出报告.*locator/unseen\.log"), \
                contextlib.redirect_stdout(io.StringIO()):
            train.main([])
        self.assertIn("rc=1 ", (self.root / "runs/unit/DONE").read_text())

    def run_locator(self):
        """默认模式（locator）跑一遍，命令都不真执行，只记下来：[(命令, 显卡, 日志)]。前 4 个场景的库当作已经建好。"""
        for scene in train.COMPASS_TRAIN_SCENES:
            self.write_library_scene(scene, 24000)
        commands = []

        def fake_run(cmd, env, allow_rc1=False, log=None):
            cmd = [str(part) for part in cmd]
            commands.append((cmd, env["CUDA_VISIBLE_DEVICES"], log))
            if "proto.locator" in cmd:
                Path(cmd[cmd.index("--out") + 1]).write_text('{"mean": {"position_median_m": 0.35}}')
            if "sim.3dgs.run_vln" in cmd:
                out = Path(cmd[cmd.index("--out") + 1])
                out.mkdir(parents=True)
                (out / "vln_eval.json").write_text(json.dumps({"overall": {"sr": 0.5, "arm": out.parent.name}}))

        with mock.patch.object(train, "_run_cmd", side_effect=fake_run):
            self.assertEqual(self.main()[0], 0)
        return commands

    def test_naming_groups_flies_only_those_and_skips_the_pair_summary(self):
        os.environ["UAVRGB_EVAL_GROUPS"] = "holdout"
        commands = self.run_locator()
        run_dir = self.root / "runs/unit"
        flown = [Path(cmd[cmd.index("--out") + 1]).relative_to(run_dir).as_posix() for cmd, _, _ in commands if "sim.3dgs.run_vln" in cmd]
        self.assertEqual(sorted(flown), sorted(f"{arm}/holdout" for arm in train._closed_loop_plan()[1]))
        self.assertFalse(any(cmd[1:3] == ["tools/make_same_start_pairs.py", "score"] for cmd, _, _ in commands),
                         "没飞任务对那一组，就没有可以按对汇总的东西")
        self.assertNotIn("pairs_score", json.loads((run_dir / "summary.json").read_text())["locator"])

    def test_group_names_are_checked_and_the_estimate_follows_the_groups(self):
        whole = self.main("--check")[1]
        default_groups = ["fresh", "seen_test", "unseen", "pairs"]
        groups, arms = train._closed_loop_plan()
        self.assertEqual(list(groups), default_groups,
                         "默认不飞 final：正式报数组只能点名飞，不然手滑就把证据烧了")
        self.assertIn(f"closed_loop {train._closed_loop_minutes():g}", whole)
        self.assertEqual(train._closed_loop_minutes(), 20.4)  # 116 集 × 6 臂
        os.environ["UAVRGB_EVAL_ARMS"] = "locator_near09,locator_hold2,locator_abstain"
        _, arms = train._closed_loop_plan()
        for arm, flag, value in (
                ("locator_near09", "--locator-near-radius", "0.9"),
                ("locator_hold2", "--locator-near-hold", "2"),
                ("locator_abstain", "--locator-abstain-margin", "0.25")):
            self.assertIn(arm, arms)
            self.assertIn(flag, arms[arm])
            self.assertEqual(arms[arm][arms[arm].index(flag) + 1], value)
        os.environ["UAVRGB_EVAL_ARMS"] = ""
        os.environ["UAVRGB_EVAL_GROUPS"] = "final"
        self.assertEqual(list(train._closed_loop_plan()[0]), ["final"], "点名才飞 final")
        self.assertIn(f"closed_loop {train._closed_loop_minutes():g}", self.main("--check")[1])
        os.environ["UAVRGB_EVAL_GROUPS"] = " holdout , unseen"
        self.assertEqual(list(train._closed_loop_plan()[0]), ["holdout", "unseen"])
        self.assertIn(f"closed_loop {train._closed_loop_minutes():g}", self.main("--check")[1])
        os.environ["UAVRGB_EVAL_GROUPS"] = "holdout,houldout"
        with self.assertRaisesRegex(SystemExit, "houldout"):
            train.main(["--check"])

    def test_arm_names_are_checked_and_the_estimate_follows_the_arms(self):
        os.environ["UAVRGB_EVAL_ARMS"] = "locator,teacher"
        output = self.main("--check")[1]
        groups, arms = train._closed_loop_plan()
        self.assertEqual(list(arms), ["teacher", "locator"])
        self.assertEqual(train._closed_loop_minutes(), 6.8)
        self.assertIn("closed_loop 6.8", output)
        os.environ["UAVRGB_EVAL_ARMS"] = "locator,lcoator"
        with self.assertRaisesRegex(SystemExit, "lcoator"):
            train.main(["--check"])

    def test_workers_must_be_a_small_positive_integer(self):
        for bad in ("0", "-1", "9", "x", ""):
            with self.subTest(bad=bad), mock.patch.dict(os.environ, {"UAVRGB_EVAL_WORKERS": bad}), \
                    self.assertRaisesRegex(SystemExit, "UAVRGB_EVAL_WORKERS"):
                train.main(["--check"])

    def test_locator_mode_builds_the_library_then_flies_every_arm_on_every_group(self):
        commands = self.run_locator()        # 默认模式就是 locator
        run_dir = self.root / "runs/unit"
        made = [cmd for cmd, _, _ in commands if "tools/make_compass_data.py" in cmd]
        self.assertEqual(len(made), len(train.COMPASS_UNSEEN_SCENES), "前 4 个场景已有库，只补后 3 个")
        self.assertTrue(all((cmd[cmd.index("--poses") + 1], cmd[cmd.index("--per-cell") + 1]) == ("24000", "3") for cmd in made),
                        "撒多少位姿交给建库工具按场地大小定，入口只传规则的两个数")
        pairs_made = [cmd for cmd, _, _ in commands if cmd[1:3] == ["tools/make_same_start_pairs.py", "make"]]
        self.assertEqual(len(pairs_made), len(train.COMPASS_TRAIN_SCENES))
        self.assertTrue(all(cmd[cmd.index("--skip") + 1] == "25" for cmd in pairs_made), "任务对的起点避开学生练过的航线")

        flights = [(cmd, gpu, log) for cmd, gpu, log in commands if "sim.3dgs.run_vln" in cmd]
        arms = ("teacher", "gt_bearing", "no_bearing", "locator", "locator_x3c", "locator_true_goal")
        self.assertEqual(sorted(Path(cmd[cmd.index("--out") + 1]).relative_to(run_dir).as_posix() for cmd, _, _ in flights),
                         sorted(f"{arm}/{group}" for arm in arms
                                for group in ("fresh", "seen_test", "unseen", "pairs")))
        self.assertEqual({gpu for _, gpu, _ in flights}, {GPU, "0"}, "两张卡都用上")
        for cmd, _, log in flights:
            self.assertEqual(cmd[cmd.index("--seed") + 1], "0")
            self.assertEqual(log, cmd[cmd.index("--out") + 1] + ".log")
            self.assertEqual(cmd[0], str(self.paths["py_vlm"]), "定位器要 transformers，各臂统一用 vlm-venv")
        located = [cmd for cmd, _, _ in flights if "locator" in cmd]
        self.assertEqual(len(located), 12)
        fresh = [cmd for cmd, _, _ in flights if cmd[cmd.index("--out") + 1].endswith("/fresh")]
        self.assertTrue(all(cmd[cmd.index("--skip") + 1] == "25" and cmd[cmd.index("--limit") + 1] == "15"
                            for cmd in fresh))
        offline, = [cmd for cmd, _, _ in commands if "proto.locator" in cmd]
        self.assertEqual(offline[offline.index("--scenes") + 1].split(","), list(train.COMPASS_TRAIN_SCENES))
        self.assertTrue(all(cmd[cmd.index("--locator-data") + 1] == os.environ["UAVRGB_COMPASS_DATA"] for cmd in located))

        score, _, score_log = commands[-1]
        self.assertEqual(score[1:3], ["tools/make_same_start_pairs.py", "score"])
        self.assertEqual(score[3:], [str(run_dir / arm / "pairs") for arm in arms])
        self.assertEqual(score_log, run_dir / "pairs_score.txt")
        summary = json.loads((run_dir / "summary.json").read_text())["locator"]
        self.assertEqual(summary["offline_eval"], {"position_median_m": 0.35})
        self.assertEqual(summary["closed_loop"]["locator_true_goal"]["unseen"], {"sr": 0.5, "arm": "locator_true_goal"})

    def test_single_gpu_defaults_follow_uuid_but_multiple_cards_need_a_choice(self):
        os.environ.pop("UAVRGB_GPU")
        os.environ.pop("UAVRGB_GPU_TRAIN")
        with mock.patch.object(train, "_visible_gpus", return_value={"0", GPU, "1", "GPU-second"}):
            with self.assertRaisesRegex(SystemExit, "UAVRGB_GPU"):
                self.main("--check")
        self.main("--check")
        self.assertEqual([os.environ[k] for k in ("UAVRGB_GPU", "UAVRGB_GPU_TRAIN")], [GPU, GPU])

    def test_x3_protocol_and_independent_seeds(self):
        os.environ.update(UAVRGB_EVAL_ARMS="locator,locator_x3c,locator_x3d", UAVRGB_EVAL_GROUPS="fresh",
                          UAVRGB_EVAL_SEED="8", UAVRGB_INSTRUCTION_SEED="2",
                          UAVRGB_VLM_MODEL=str(self.root / "nonexistent"))
        with self.assertRaisesRegex(SystemExit, "UAVRGB_VLM_MODEL"):
            self.main("--check")
        os.environ["UAVRGB_VLM_MODEL"] = str(self.root)
        commands = self.run_locator()
        self.assertFalse(any("tools/make_same_start_pairs.py" in cmd for cmd, _, _ in commands))
        flights = {Path(cmd[-1]).parent.name: cmd for cmd, _, _ in commands if "sim.3dgs.run_vln" in cmd}
        self.assertEqual(set(flights), {"locator", "locator_x3c", "locator_x3d"})
        for arm, cmd in flights.items():
            self.assertEqual(cmd[cmd.index("--collision-model") + 1], "v2")
            self.assertIn("--level-horizon", cmd)
            self.assertNotIn("--arc-turn", cmd)
            self.assertEqual(cmd[cmd.index("--seed") + 1], "8")
            self.assertEqual(cmd[cmd.index("--instruction-seed") + 1], "2")
            self.assertEqual("--locator-goal-llm" in cmd, arm == "locator_x3d")
            self.assertEqual("--locator-text-match" in cmd, arm == "locator_x3c")

    def test_pair_cache_must_match_protocol(self):
        site = self.root / "pairs-data" / train.COMPASS_TRAIN_SCENES[0]
        site.mkdir(parents=True)
        (site / "scene.json").write_text("{}")
        with self.assertRaisesRegex(SystemExit, "same_start.v3"):
            self.main("--check")

    def test_compass_checkpoint_adds_the_implicit_compass_arms(self):
        self.main("--check")
        self.assertNotIn("compass", train._closed_loop_plan()[1])
        os.environ["UAVRGB_COMPASS_CKPT"] = str(self.root / "missing.pt")
        with self.assertRaisesRegex(SystemExit, "missing.pt"):
            train.main(["--check"])
        arms = train._closed_loop_plan()[1]
        self.assertEqual(list(arms)[-2:], ["compass", "compass_zero"])
        self.assertIn(os.environ["UAVRGB_COMPASS_CKPT"], arms["compass"])

    def test_compass_mode_makes_missing_scenes_then_trains_and_evaluates(self):
        self.write_library_scene(train.COMPASS_TRAIN_SCENES[0], 24000)
        commands = []

        def fake_run(cmd, env, allow_rc1=False, log=None):
            cmd = [str(part) for part in cmd]
            commands.append((cmd, env["CUDA_VISIBLE_DEVICES"]))
            if "eval" in cmd:
                Path(cmd[cmd.index("--out") + 1]).parent.mkdir(parents=True)
                Path(cmd[cmd.index("--out") + 1]).write_text('{"summary": {"起点未见": {"lcr_mean_recall": 0.7}}}')

        with mock.patch.object(train, "_run_cmd", side_effect=fake_run):
            self.assertEqual(self.main("compass")[0], 0)
        made = [cmd[cmd.index("--scene") + 1] for cmd, gpu in commands if "tools/make_compass_data.py" in cmd]
        self.assertEqual(len(made), 6, "7 个场景里已有 1 个做完，只补另外 6 个")
        self.assertNotIn(train.COMPASS_TRAIN_SCENES[0], " ".join(made))
        learned = [(cmd[3], gpu) for cmd, gpu in commands if "proto.compass" in cmd]
        self.assertEqual(learned, [("features", "0"), ("train", "0"), ("eval", "0")], "罗盘的三步都在训练卡上")
        self.assertTrue(all(gpu == GPU for cmd, gpu in commands if "tools/make_compass_data.py" in cmd))
        summary = json.loads((self.root / "runs/unit/summary.json").read_text())
        self.assertEqual(summary["compass"]["offline_eval"]["起点未见"]["lcr_mean_recall"], 0.7)

    def test_modes_that_fly_the_student_need_its_checkpoint(self):
        for ckpt in ("", str(self.root / "missing.bin")):
            for mode in ("locator", "g3_vlm"):
                with self.subTest(mode=mode, ckpt=ckpt), mock.patch.dict(os.environ, {"UAVRGB_STUDENT_CKPT": ckpt}), \
                        self.assertRaisesRegex(SystemExit, f"{mode} 需要 UAVRGB_STUDENT_CKPT"):
                    train.main([mode, "--check"])

    def test_preflight_lists_a_missing_scene_asset(self):
        train._preflight("s1_direct")
        (self.paths["data"] / "3dgs-scenes" / train.TRAIN_SCENES[0] / "collision_mesh.ply").unlink()
        with self.assertRaisesRegex(SystemExit, "collision_mesh.ply"):
            train._preflight("s1_direct")

    def test_reused_collection_must_match_the_requested_size(self):
        os.environ["UAVRGB_S1_DEMO_LIMIT"] = "2"
        with self.assertRaisesRegex(SystemExit, "无法复用采集"):
            train._preflight("s1_subgoal")

    def test_demos_may_not_reach_into_the_routes_kept_for_evaluation(self):
        os.environ["UAVRGB_S1_DEMO_LIMIT"] = str(int(train.STUDENT_ROUTES) + 1)
        with self.assertRaisesRegex(SystemExit, "STUDENT_ROUTES"):
            train._preflight("s1_subgoal")

    def test_done_marker_records_success_and_failure(self):
        with mock.patch.object(train, "run_stage_s1", return_value={"ckpt_best": "student.bin"}) as stage:
            self.assertEqual(self.main("s1_subgoal")[0], 0)
        stage.assert_called_once()
        self.assertEqual(stage.call_args.kwargs["g0_mode"], "subgoal")
        run_dir = self.root / "runs/unit"
        self.assertTrue((run_dir / "DONE").read_text().startswith("rc=0 "))
        self.assertEqual(json.loads((run_dir / "summary.json").read_text())["mode"], "s1_subgoal")
        self.assertEqual(int((run_dir / "run.pid").read_text()), os.getpid())

        os.environ["UAVRGB_NAME"] = "failing"
        with mock.patch.object(train, "run_stage_s1", side_effect=RuntimeError("命令失败 rc=2")), \
                self.assertRaises(RuntimeError), contextlib.redirect_stdout(io.StringIO()):
            train.main(["s1_subgoal"])
        self.assertIn("rc=1 ", (self.root / "runs/failing/DONE").read_text())

    def test_video_gallery_links_videos_and_tolerates_missing_spl(self):
        arm = self.root / "run/s1/eval"
        arm.mkdir(parents=True)
        (arm / "vln_eval.json").touch()
        (arm / "clip.mp4").touch()
        row = {"scene": "s1", "route_name": "r1", "instruction_index": 0, "video": "clip.mp4",
               "ne_m": 4.0, "spl": None, "collision": True}
        (arm / "episodes.jsonl").write_text(json.dumps(row) + "\n")
        self.assertEqual(train.build_video_gallery(self.root / "run")["total_videos"], 1)
        page = (self.root / "run/index.html").read_text()
        self.assertIn("SPL=N/A", page)
        self.assertIn("COLLISION", page)
        self.assertTrue((self.root / "run/videos/s1__eval__s1__r1_0.mp4").is_symlink())

    def test_direct_vln_mode_runs_parallel_ablation_and_closed_loop(self):
        commands = []

        def fake_run(cmd, env, allow_rc1=False, log=None):
            cmd = [str(part) for part in cmd]
            commands.append((cmd, env["CUDA_VISIBLE_DEVICES"]))
            if "tools/eval_direct_vln_suite.py" in cmd:
                out = Path(cmd[cmd.index("--out") + 1])
                out.mkdir(parents=True, exist_ok=True)
                (out / "closed_loop_summary.json").write_text('{"results": {"E8c": {"val_unseen_apt": {"overall": {"sr": 0.333}}}}}')

        with mock.patch.object(train, "_run_cmd", side_effect=fake_run):
            self.assertEqual(self.main("direct_vln")[0], 0)
        self.assertEqual(len(commands), 6)
        self.assertTrue(all("tools/make_same_start_pairs.py" in cmd for cmd, _ in commands[:-2]))
        self.assertIn("proto/train_direct_vln.py", commands[-2][0])
        self.assertIn("tools/eval_direct_vln_suite.py", commands[-1][0])
        self.assertNotIn("pairs_20", os.environ["UAVRGB_DIRECT_BENCHMARKS"])
        summary = json.loads((self.root / "runs/unit/summary.json").read_text())
        self.assertEqual(summary["direct_vln"]["results"]["E8c"]["val_unseen_apt"]["overall"]["sr"], 0.333)

    def test_direct_vln_online_dagger_r2_collects_before_parallel_ablation(self):
        ckpt = self.root / "e8c_best.pt"
        ckpt.write_bytes(b"e8c")
        r2_dir = self.root / "dagger_r2"
        os.environ["UAVRGB_DIRECT_BENCHMARKS"] = "val_unseen_apt"
        os.environ["UAVRGB_DIRECT_DAGGER_CKPT"] = str(ckpt)
        os.environ["UAVRGB_DIRECT_DAGGER_R2"] = str(r2_dir)
        commands = []

        def fake_run(cmd, env, allow_rc1=False, log=None):
            cmd = [str(part) for part in cmd]
            commands.append(cmd)
            if "sim.3dgs.run_vln" in cmd and "--collect" in cmd:
                out_sub = Path(cmd[cmd.index("--out") + 1])
                limit = int(cmd[cmd.index("--limit") + 1])
                for idx in range(limit):
                    ep = out_sub / "scene" / f"ep_{idx:02d}"
                    ep.mkdir(parents=True, exist_ok=True)
                    (ep / "episode_manifest.json").write_text("{}\n")
                (out_sub / "vln_eval.json").write_text("{}\n")
            if "tools/eval_direct_vln_suite.py" in cmd:
                out = Path(cmd[cmd.index("--out") + 1])
                out.mkdir(parents=True, exist_ok=True)
                (out / "closed_loop_summary.json").write_text('{"results": {"E9c": {"val_unseen_apt": {"overall": {"sr": 0.400}}}}}')

        with mock.patch.object(train, "_run_cmd", side_effect=fake_run):
            self.assertEqual(self.main("direct_vln")[0], 0)
        self.assertEqual(len(commands), 8)
        self.assertTrue((r2_dir / "DONE").is_file())
        self.assertIn("--init-ckpt", commands[6])


if __name__ == "__main__":
    unittest.main()
