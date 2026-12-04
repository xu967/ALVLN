import base64
import io
import json
import os
import sys
import tempfile
import time
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from direct_policy import Decision, DirectPolicy


class TestDirectPolicy(unittest.TestCase):
    def setUp(self):
        self.client = Mock(return_value='{"kind":"task_stop"}')
        self.policy = DirectPolicy(self.client, actions=["YAW_LEFT"], timeout_s=5)
        self.frames = [np.full((8, 8, 3), i * 32, np.uint8) for i in range(6)]

    def step(self):
        return self.policy.step("inspect", self.frames, t=4)

    def test_action_and_causal_history(self):
        self.client.return_value = '{"kind":"action","action":"YAW_LEFT"}'
        self.assertEqual(self.step(), Decision("action", action="YAW_LEFT"))
        request = self.client.call_args.args[0]
        self.assertEqual(self.client.call_args.kwargs, {"timeout_s": 5})
        self.assertEqual(set(request), {"request_id", "instruction", "frames_b64"})
        self.assertEqual(request["instruction"], "inspect")
        values = []
        for encoded in request["frames_b64"]:
            with Image.open(io.BytesIO(base64.b64decode(encoded))) as im:
                values.append(im.getpixel((0, 0))[0])
        self.assertEqual(values, [32, 64, 96, 128])

    def test_stop_proposal(self):
        self.assertEqual(self.step(), Decision("task_stop"))

    def test_strict_output(self):
        for raw in (
            "not JSON",
            '{"kind":"action","action":"other"}',
            '{"kind":"action","action":1}',
            '{"kind":"task_stop","goal_xyz":[0,0,0]}',
            '{"kind":"action","action":"YAW_LEFT","success":true}',
            '{"kind":"action","kind":"task_stop"}',
            '{"kind":"task_stop"} trailing',
            {"kind": "task_stop"},
        ):
            with self.subTest(raw=raw):
                self.client.return_value = raw
                self.assertEqual(self.step(), Decision("invalid", reason="invalid_output"))

    def test_missing_input_never_calls_client(self):
        for text, frames, t in (
            (" ", self.frames, 0),
            ("go", [], 0),
            ("go", self.frames, -1),
            ("go", self.frames, 6),
            ("go", [None], 0),
        ):
            with self.subTest(text=text, t=t):
                self.assertEqual(self.policy.step(text, frames, t=t).kind, "invalid")
        self.client.assert_not_called()

    def test_transport_failure(self):
        for error, reason in [(TimeoutError(), "timeout"), (OSError(), "client_error")]:
            with self.subTest(reason=reason):
                self.client.side_effect = error
                self.assertEqual(self.step(), Decision("invalid", reason=reason))

    def test_late_stop_is_invalid(self):
        with patch("direct_policy.time.monotonic", side_effect=[10, 15]):
            self.assertEqual(self.step(), Decision("invalid", reason="timeout"))


class TestWorker(unittest.TestCase):
    def setUp(self):
        buf = io.BytesIO()
        Image.new('L', (8, 8)).save(buf, 'PNG')
        self.req = dict(request_id='r', instruction='inspect', frames_b64=[base64.b64encode(buf.getvalue()).decode()])
        # 子进程是 `python -c "from direct_action_worker import serve"`；check.sh 从仓库根启动，
        # cwd 不是本目录，-c 的 sys.path 只有 cwd。把测试目录写进子进程 PYTHONPATH，
        # 否则只有 cwd=sim/3dgs 手跑才找得到 direct_action_worker。
        here = os.path.dirname(os.path.abspath(__file__))
        pythonpath = os.pathsep.join(filter(None, (here, os.environ.get('PYTHONPATH'))))
        self.enterContext(patch.dict(os.environ, {'PYTHONPATH': pythonpath}))

    def test_worker_contract(self):
        from direct_action_worker import handle, ACTIONS
        for decision in [{'kind':'action', 'action':a} for a in ACTIONS] + [{'kind':'task_stop'}]:
            generate = Mock(return_value=json.dumps(decision))
            self.assertEqual(handle(json.dumps(self.req), generate), {'request_id':'r', 'decision':decision})
            messages, size = generate.call_args.args
            self.assertEqual([m['role'] for m in messages], ['system', 'user'])
            image, text = messages[1]['content']
            self.assertEqual((image['image'].size, image['image'].mode, text['text']), (size, 'RGB', 'inspect'))
        generate = Mock()
        for change in ({'system':'override'}, {'frames_b64':['x'] * 5}, {'frames_b64':['?']}, {'request_id':1}):
            self.assertEqual(handle(json.dumps({**self.req, **change}), generate)['decision'], {'kind':'invalid'})
        generate.assert_not_called()
        for bad in ('["C","F",1,"door"]', 'bad', '{"kind":"task_stop","kind":"task_stop"}'):
            self.assertEqual(handle(json.dumps(self.req), Mock(return_value=bad))['decision'], {'kind':'invalid'})

    def child(self, code, timeout=2):
        from direct_policy import DirectActionClient
        return DirectActionClient([sys.executable, '-c', code])(self.req, timeout_s=timeout)

    def test_transport_protocol(self):
        reply = json.dumps(dict(request_id='r', decision={'kind':'task_stop'}))
        ok = f'print({reply!r})'
        self.assertEqual(self.child(ok), Decision('task_stop'))
        for code in (ok + '; raise SystemExit(1)', 'print(123)', "print('oops')", ok.replace('request_id', 'stale')):
            self.assertEqual(self.child(code).kind, 'invalid')

    def test_hard_timeout(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'pid'
            code = f'import os,time,pathlib; pathlib.Path({str(path)!r}).write_text(str(os.getpid())); time.sleep(15)'
            start = time.monotonic()
            self.assertEqual(self.child(code, 0.5), Decision('invalid', reason='timeout'))
            self.assertLess(time.monotonic() - start, 5)
            with self.assertRaises(ProcessLookupError):
                os.kill(int(path.read_text()), 0)

    def test_resident_worker_and_close(self):
        from direct_policy import DirectActionClient
        code = '''from direct_action_worker import serve
import os
answers = iter(['{"kind":"task_stop"}', '{"kind":"action","action":"YAW_LEFT"}'])
def generate(*_):
    os.write(1, b'native diagnostic')
    print('python diagnostic', flush=True)
    return next(answers)
serve(generate)'''
        client = DirectActionClient([sys.executable, '-c', code])
        self.addCleanup(client.close)
        self.assertIsNone(client._proc)
        self.assertEqual(client(self.req, timeout_s=3), Decision('task_stop'))
        proc = client._proc
        self.assertEqual(client(dict(self.req, request_id='next'), timeout_s=3), Decision('action', 'YAW_LEFT'))
        self.assertIs(client._proc, proc)
        client.close()
        self.assertEqual(proc.returncode, 0)
        self.assertEqual(client(self.req, timeout_s=1).kind, 'invalid')

    def test_eof_or_stale_id_is_not_stop(self):
        for code in ('pass', 'raise SystemExit(1)',
                     '''print('{"request_id":"previous","decision":{"kind":"task_stop"}}')'''):
            self.assertEqual(self.child(code).kind, 'invalid')

    def test_blocked_write_timeout(self):
        self.req['frames_b64'] = ['x' * 2_000_000]
        self.test_hard_timeout()


if __name__ == "__main__":
    unittest.main()
