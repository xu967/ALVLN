"""Opt-in direct policy contract. No actuator or success evaluator."""

import json
import math
import os
import select
import subprocess
import sys
import time
import uuid
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

import numpy as np

from direct_action_worker import ACTIONS, unique_object, validate_request
from grounder import VisualLanguageGrounder


@dataclass(frozen=True)
class Decision:
    kind: str
    action: Optional[str] = None
    reason: Optional[str] = None


def _remaining(deadline):
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError
    return left


class DirectActionClient:
    """One sequential caller per episode. End the episode with close()."""

    def __init__(self, command=None):
        self.command = command or [sys.executable, str(Path(__file__).with_name("direct_action_worker.py"))]
        self._proc = None
        self._closed = False

    def _discard(self):
        proc, self._proc = self._proc, None
        if proc is not None:
            proc.kill()
            proc.wait()
            proc.stdin.close()
            proc.stdout.close()

    def close(self):
        self._closed = True
        if self._proc is None:
            return
        self._proc.stdin.close()
        try:
            self._proc.wait(timeout=1)
        except subprocess.TimeoutExpired:
            pass
        self._discard()

    def __call__(self, request, *, timeout_s):
        try:
            validate_request(request)
            if self._closed or not math.isfinite(timeout_s) or timeout_s <= 0:
                raise ValueError("closed client or invalid timeout")
            deadline = time.monotonic() + timeout_s
            data = memoryview((json.dumps(request) + "\n").encode())
            if self._proc is None:
                self._proc = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                              bufsize=0)
                os.set_blocking(self._proc.stdin.fileno(), False)
            proc = self._proc
            while data:
                if not select.select([], [proc.stdin], [], _remaining(deadline))[1]:
                    raise TimeoutError
                data = data[os.write(proc.stdin.fileno(), data):]
            buf = bytearray()
            # A stop is committed by a matching receipt, or clean EOF for old one-shot workers.
            stop = False
            while True:
                if b"\n" not in buf:
                    if not select.select([proc.stdout], [], [], _remaining(deadline))[0]:
                        raise TimeoutError
                    chunk = os.read(proc.stdout.fileno(), 4096)
                    if not chunk:
                        if stop and not buf and proc.wait(timeout=_remaining(deadline)) == 0:
                            self._discard()
                            return Decision("task_stop")
                        raise ValueError("unexpected EOF")
                    buf.extend(chunk)
                    if len(buf) > 65536:
                        raise ValueError("oversized reply")
                    continue
                line, _, buf = buf.partition(b"\n")
                reply = json.loads(line, object_pairs_hook=unique_object)
                _remaining(deadline)
                if stop:
                    if reply != {"stop_receipt": request["request_id"]} or buf:
                        raise ValueError("invalid stop receipt")
                    return Decision("task_stop")
                if not isinstance(reply, dict) or reply.keys() != {"request_id", "decision"}:
                    raise ValueError("invalid envelope")
                if reply["request_id"] != request["request_id"]:
                    raise ValueError("wrong request_id")
                decision = _parse(json.dumps(reply["decision"]), ACTIONS)
                stop = decision.kind == "task_stop"
                if not stop:
                    if buf:
                        raise ValueError("unexpected trailing reply")
                    return decision
        except (TimeoutError, subprocess.TimeoutExpired):
            self._discard()
            return Decision("invalid", reason="timeout")
        except (ValueError, RecursionError, OSError):
            self._discard()
            return Decision("invalid", reason="client_error")


def _parse(raw, actions):
    invalid = Decision("invalid", reason="invalid_output")
    if not isinstance(raw, str):
        return invalid
    try:
        obj = json.loads(raw, object_pairs_hook=unique_object)
    except (ValueError, RecursionError):
        return invalid
    if obj == {"kind": "task_stop"}:
        return Decision("task_stop")
    if not isinstance(obj, dict) or obj.keys() != {"kind", "action"}:
        return invalid
    if obj["kind"] != "action" or obj["action"] not in actions:
        return invalid
    return Decision("action", action=obj["action"])


class DirectPolicy:
    """client(request, timeout_s=...) returns a Decision (raw JSON allowed for mock clients).

    actions is an explicit vocabulary of abstract tokens, not controller IDs.
    task_stop is a proposal only; invalid has no fallback action.
    """

    def __init__(self, client, *, actions=ACTIONS, timeout_s=30.0):
        if not isinstance(actions, (tuple, list)) or not actions:
            raise ValueError("expected a nonempty sequence of abstract action names")
        if not all(a in ACTIONS for a in actions):
            raise ValueError("invalid action name")
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("expected a finite positive timeout")
        self.client = client
        self.actions = tuple(actions)
        self.timeout_s = timeout_s

    def step(self, instruction, rgb_history, *, t):
        """t is the inclusive zero-based index in this episode's RGB sequence."""
        if not isinstance(instruction, str) or not instruction.strip():
            return Decision("invalid", reason="missing_instruction")
        if not isinstance(rgb_history, (list, tuple)) or type(t) is not int:
            return Decision("invalid", reason="invalid_history")
        if not 0 <= t < len(rgb_history):
            return Decision("invalid", reason="missing_frame")
        frames = rgb_history[max(0, t - 3) : t + 1]
        for frame in frames:
            if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8:
                return Decision("invalid", reason="invalid_frame")
            if frame.ndim != 3 or frame.shape[2] != 3 or not frame.size:
                return Decision("invalid", reason="invalid_frame")
        try:
            images = VisualLanguageGrounder._encode_frames_b64(frames)
        except Exception:
            return Decision("invalid", reason="encoding_error")
        request = {
            "instruction": instruction.strip(),
            "frames_b64": images,
            "request_id": uuid.uuid4().hex,
        }
        start = time.monotonic()
        try:
            raw = self.client(request, timeout_s=self.timeout_s)
        except TimeoutError:
            return Decision("invalid", reason="timeout")
        except Exception:
            return Decision("invalid", reason="client_error")
        if time.monotonic() - start >= self.timeout_s:
            return Decision("invalid", reason="timeout")
        if isinstance(raw, Decision):
            if raw.kind == "invalid":
                return raw
            obj = {"kind": raw.kind}
            if raw.action is not None:
                obj["action"] = raw.action
            raw = json.dumps(obj)
        return _parse(raw, self.actions)

