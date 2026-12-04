import builtins
import contextlib
import importlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
run = importlib.import_module('sim.3dgs.run_vln')
fixtures = importlib.import_module('sim.3dgs.test_teacher_clearance')
from direct_policy import DirectPolicy
from proto import direct_dino_route
from proto.test_direct_dino_route import SingleRouteFixtureTests


class TestDirectIntegration(unittest.TestCase):
    def test_direct_vlm_always_fail_closed(self):
        route_keys = (
            (),
            ('--route-key', 'sage3d_839992/route:30'),
            ('--route-key', 'sage3d_839992/route:0'),
            ('--route-key', 'sage3d_839992/protected'),
            ('--route-key', 'holdout/route:30'),
            ('--route-key', 'final/route:30'),
            ('--route-key', 'sage3d_999999/holdout:1'),
            ('--route-key', 'sage3d_999999/final:1'),
            ('--route-key', 'another/route:99'),
            ('--route-key', 'a/route:1', '--route-key', 'b/route:2'),
        )
        for extra in route_keys:
            argv = ['--policy', 'direct_vlm', '--scene', '/nonexistent', '--out', '/nonexistent',
                    '--split', 'train', *extra]
            err = io.StringIO()
            with self.subTest(extra=extra), contextlib.redirect_stderr(err), \
                    patch.object(run.scene_mod, 'load_scene') as load, self.assertRaises(SystemExit) as cm:
                run.main(argv)
            self.assertEqual(cm.exception.code, 2)
            self.assertEqual(load.call_count, 0)
            text = err.getvalue()
            self.assertIn('DINO adapter is not integrated', text)
            self.assertIn('isolated development route', text)
            self.assertNotIn('fresh', text.lower())
            self.assertNotIn('allowlist', text.lower())
            self.assertNotIn('confirmed', text.lower())

    def test_direct_dino_bad_proofs_fail_before_model_client_or_gpu_init(self):
        case = SingleRouteFixtureTests()
        case.setUp()
        try:
            fixture_path = case.dev_root / "direct-dino-fixtures" / "cli-negative.json"
            direct_dino_route.build_single_route_fixture(case.scene_path, case.episode_dir, fixture_path)
            original_fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
            checkpoint = "/root/rivermind-data/uav_rgb/exp-direct-dino-v1-20261204-025625/best.pt"
            attempted_heavy_imports = []
            original_import = builtins.__import__

            def block_model_gpu_imports(name, *args, **kwargs):
                if name in {"torch", "proto.direct_vln", "proto.direct_dino_adapter"}:
                    attempted_heavy_imports.append(name)
                    raise AssertionError(f"unexpected pre-gate import: {name}")
                return original_import(name, *args, **kwargs)

            mutations = {
                "source_scene_sha256": ("0" * 64, "source scene hash verification failed"),
                "route_count": (2, "exactly one"),
                "runtime_oracle_used": (True, "runtime_oracle_used=false"),
                "manifest_split": ("holdout", "split is protected"),
            }
            for field, (value, expected_error) in mutations.items():
                fixture = json.loads(json.dumps(original_fixture))
                fixture["direct_dino_isolation"][field] = value
                fixture_path.write_text(json.dumps(fixture), encoding="utf-8")
                output_path = case.root / f"must-not-be-created-{field}"
                argv = ["--policy", "direct_dino", "--scene", str(fixture_path), "--route-key",
                        "sage3d_839992/tr_1/1", "--ckpt", checkpoint, "--out", str(output_path)]
                err = io.StringIO()
                with self.subTest(field=field), contextlib.redirect_stderr(err), \
                        patch.object(run.os.path, "isfile", side_effect=lambda path: path == checkpoint), \
                        patch("builtins.__import__", side_effect=block_model_gpu_imports), \
                        patch.object(run.scene_mod, "load_scene") as load_scene, \
                        patch.object(run.CfSitlParams, "from_json") as load_dynamics, \
                        self.assertRaises(SystemExit) as cm:
                    run.main(argv)
                self.assertEqual(cm.exception.code, 2)
                self.assertIn(expected_error, err.getvalue())
                self.assertEqual(attempted_heavy_imports, [])
                load_scene.assert_not_called()
                load_dynamics.assert_not_called()
                self.assertFalse(output_path.exists())
        finally:
            case.tearDown()

    def test_route_key_help_does_not_claim_fresh_key(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as cm:
            run.main(['--help'])
        self.assertEqual(cm.exception.code, 0)
        text = out.getvalue().lower()
        for stale in ('fresh', 'confirmed', 'allowlist'):
            self.assertNotIn(stale, text)
        self.assertIn('dino', text)

    def test_steps_and_invalid(self):
        for last in ('task_stop', 'invalid', 'timeout'):
            with self.subTest(last=last), tempfile.TemporaryDirectory() as tmp:
                scene, renderer, occ, params, identity = fixtures._mock_env(tmp)
                tokens = ('SAFE_NEUTRAL', 'FORWARD_SLOW', 'YAW_LEFT', 'YAW_RIGHT')
                replies = iter([dict(kind='action', action=x) for x in tokens] + [dict(kind=last)])
                def client(request, *, timeout_s):
                    self.assertEqual(request['instruction'], 'test instruction')
                    reply = next(replies)
                    if reply['kind'] == 'timeout':
                        raise TimeoutError
                    return json.dumps(reply)
                adapter = run.DirectEpisodePolicy(DirectPolicy(client), 'test instruction')
                output = Path(tmp) / 'episode'
                def episode():
                    return run.collect_3dgs.run_episode(scene, str(output), renderer, occ, params, adapter, 12, .5, split=identity['split'], identity=identity, stop_on_request=True)
                if last == 'task_stop':
                    man, error = episode()
                    self.assertTrue(man['stopped_by_agent'])
                    self.assertIsNone(error)
                else:
                    with self.assertRaisesRegex(RuntimeError, 'timeout' if last == 'timeout' else 'invalid_output'):
                        episode()
                acts = [json.loads(x)['action_executed'] for x in (output / 'actions.jsonl').read_text().splitlines()]
                self.assertEqual(acts, [0, 1, 2, 3] + ([0] if last == 'task_stop' else []))
                self.assertEqual(adapter.stop_requested, last == 'task_stop')
                self.assertEqual(len(adapter.trace), 5)


if __name__ == "__main__":
    unittest.main()
