"""CPU-testable direct-VLN adapter contract; simulator wiring is intentionally separate."""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
from dataclasses import dataclass

ACTION_NAMES = ("SAFE_NEUTRAL", "FORWARD_SLOW", "YAW_LEFT", "YAW_RIGHT")
ACTION_TO_CODE = {name: index for index, name in enumerate(ACTION_NAMES)}
ACTION_INDEX_TO_NAME = {index: name for index, name in enumerate(ACTION_NAMES)}
_TOKEN_RE = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class DirectDinoResult:
    kind: str
    action_name: str | None = None
    action_code: int | None = None
    stop_requested: bool = False
    stop_prob: float | None = None
    latency_ms: float = 0.0
    reason: str | None = None


class DirectDinoAdapter:
    """One-frame causal inference; never accepts depth, pose, goal, or labels."""

    def __init__(self, model, *, timeout_s=30.0, clock=time.monotonic, trace_enabled=False,
                 allow_empty_instruction=False):
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be finite and positive")
        if not model.vocab or model.vocab[:2] != ["<pad>", "<unk>"]:
            raise ValueError("model must expose the checkpoint vocabulary")
        self.model = model
        self.timeout_s = float(timeout_s)
        self.clock = clock
        self.trace_enabled = bool(trace_enabled)
        self.allow_empty_instruction = bool(allow_empty_instruction)
        self.vocab = {word: i for i, word in enumerate(model.vocab)}
        if len(self.vocab) != len(model.vocab):
            raise ValueError("checkpoint vocabulary contains duplicates")
        self.reset()

    def reset(self):
        self.hidden = None
        self.trace = [] if self.trace_enabled else None
        self._trace_step = 0
        self._step_index = 0
        self._stop_streak = 0

    def _tokens(self, instruction):
        if not isinstance(instruction, str):
            raise ValueError("missing instruction")
        if not instruction.strip() and not self.allow_empty_instruction:
            raise ValueError("missing instruction")
        encoder_fn = getattr(self.model, "encode_instruction_ids", None)
        if callable(encoder_fn):
            return encoder_fn(instruction)
        max_len = int(self.model.config.max_instruction_len)
        words = _TOKEN_RE.findall(instruction.lower())[:max_len]
        ids = [self.vocab.get(word, 1) for word in words]
        return ids + [0] * (max_len - len(ids))

    def _token_mask(self, token_ids):
        mask_fn = getattr(self.model, "token_mask_list", None)
        if callable(mask_fn):
            return mask_fn(token_ids)
        return [token_id != 0 for token_id in token_ids]

    def step(self, rgb, instruction):
        if not isinstance(instruction, str):
            return DirectDinoResult("invalid", reason="missing_instruction")
        if not instruction.strip() and not self.allow_empty_instruction:
            return DirectDinoResult("invalid", reason="missing_instruction")
        shape = getattr(rgb, "shape", ())
        if len(shape) != 3 or shape[2] != 3 or shape[0] != shape[1]:
            return DirectDinoResult("invalid", reason="invalid_rgb")
        if str(getattr(rgb, "dtype", "")) != "uint8":
            return DirectDinoResult("invalid", reason="invalid_rgb_dtype")
        expected = int(self.model.config.image_size)
        if tuple(shape[:2]) != (expected, expected):
            return DirectDinoResult("invalid", reason="invalid_rgb_size")

        token_ids = self._tokens(instruction)
        hidden_in = self.hidden
        start = self.clock()
        try:
            out = self.model.act(rgb, token_ids, hidden_in)
            stop_prob = float(_scalar(out["stop_prob"]))
        except Exception:
            return DirectDinoResult("invalid", reason="inference_error",
                                    latency_ms=(self.clock() - start) * 1000)
        elapsed = self.clock() - start
        latency_ms = elapsed * 1000
        timed_out = elapsed >= self.timeout_s
        if self.trace_enabled:
            self._record_trace(rgb, token_ids, hidden_in, out, timed_out)
        if timed_out:
            return DirectDinoResult("invalid", reason="timeout", stop_prob=stop_prob,
                                    latency_ms=latency_ms)

        self.hidden = out["hidden"]
        raw_stop = bool(_scalar(out["stop"]))
        min_steps = int(getattr(self.model.config, "min_stop_steps", 0))
        need_streak = max(1, int(getattr(self.model.config, "stop_confirm_streak", 1)))
        eligible = raw_stop and (self._step_index >= min_steps)
        self._stop_streak = (self._stop_streak + 1) if eligible else 0
        self._step_index += 1
        if self._stop_streak >= need_streak:
            return DirectDinoResult("task_stop", action_name="SAFE_NEUTRAL",
                                    action_code=ACTION_TO_CODE["SAFE_NEUTRAL"],
                                    stop_requested=True, stop_prob=stop_prob,
                                    latency_ms=latency_ms)
        action_name = out["action_name"][0]
        if action_name not in ACTION_TO_CODE:
            return DirectDinoResult("invalid", reason="invalid_action", stop_prob=stop_prob,
                                    latency_ms=latency_ms)
        return DirectDinoResult("action", action_name=action_name,
                                action_code=ACTION_TO_CODE[action_name], stop_prob=stop_prob,
                                latency_ms=latency_ms)

    def _record_trace(self, rgb, token_ids, hidden_in, out, timed_out):
        action_logits = _row(out["action_logits"])
        argmax_index = int(_scalar(_first(out["action"])))
        hidden_in_stats = _hidden_stats(hidden_in)
        hidden_out_stats = _hidden_stats(out["hidden"])
        expected = int(self.model.config.image_size)
        self.trace.append({
            "step": self._trace_step,
            "raw_action_logits": [float(value) for value in action_logits],
            "raw_stop_logit": float(_scalar(out["stop_logit"])),
            "raw_stop_prob": float(_scalar(out["stop_prob"])),
            "argmax_index": argmax_index,
            "argmax_action": ACTION_INDEX_TO_NAME.get(argmax_index),
            "action_index_to_name": {str(index): name for index, name in ACTION_INDEX_TO_NAME.items()},
            "token_ids_sha256": _digest(token_ids),
            "token_mask": self._token_mask(token_ids),
            "input_rgb_shape": [int(value) for value in rgb.shape],
            "input_rgb_dtype": str(rgb.dtype),
            "input_rgb_min": _image_stat(rgb, "min"),
            "input_rgb_max": _image_stat(rgb, "max"),
            "input_rgb_mean": _image_stat(rgb, "mean"),
            "processor_size": {"height": expected, "width": expected},
            "hidden_in_passed": hidden_in is not None,
            "hidden_in_norm": hidden_in_stats["norm"],
            "hidden_in_sha256": hidden_in_stats["sha256"],
            "hidden_out_present": out["hidden"] is not None,
            "hidden_out_norm": hidden_out_stats["norm"],
            "hidden_out_sha256": hidden_out_stats["sha256"],
            "timed_out": bool(timed_out),
        })
        self._trace_step += 1


def _first(value):
    value = _plain(value)
    return value[0] if isinstance(value, list) and value else value


def _row(value):
    value = _plain(value)
    return value[0] if isinstance(value, list) and value and isinstance(value[0], list) else value


def _plain(value):
    detach = getattr(value, "detach", None)
    if callable(detach):
        value = detach()
    cpu = getattr(value, "cpu", None)
    if callable(cpu):
        value = cpu()
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return tolist()
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    item = getattr(value, "item", None)
    if callable(item):
        return item()
    return value


def _digest(value):
    encoded = json.dumps(_plain(value), separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _hidden_stats(hidden):
    if hidden is None:
        return {"norm": None, "sha256": None}
    values = _plain(hidden)
    flattened = list(_flatten(values))
    norm = math.sqrt(sum(float(value) ** 2 for value in flattened))
    return {"norm": norm, "sha256": _digest(values)}


def _flatten(value):
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from _flatten(item)
        return
    yield float(value)


def _image_stat(rgb, name):
    stat = getattr(rgb, name, None)
    if callable(stat):
        return float(_scalar(stat()))
    return float({"min": min, "max": max, "mean": lambda values: sum(values) / len(values)}[name](
        list(_flatten(_plain(rgb)))))


def _scalar(value):
    if isinstance(value, (list, tuple)):
        if len(value) != 1:
            raise ValueError("expected one model output")
        value = value[0]
    item = getattr(value, "item", None)
    return item() if item is not None else value
