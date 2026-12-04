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
