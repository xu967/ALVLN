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
_NOMINAL_TURN_RAD = math.radians(15.0)


@dataclass(frozen=True)
class DirectDinoResult:
    kind: str
    action_name: str | None = None
    action_code: int | None = None
    stop_requested: bool = False
    stop_prob: float | None = None
    latency_ms: float = 0.0
    reason: str | None = None


def _rotate_vec2(cx: float, sy: float, rad: float) -> tuple[float, float]:
    c_r, s_r = math.cos(rad), math.sin(rad)
    return (cx * c_r - sy * s_r), (cx * s_r + sy * c_r)


def _circular_bin_from_probs(probs_8: list[float], prev_ema: tuple[float, float] | None,
                             last_act: int, step_idx: int,
                             turn_scale: float = 1.0) -> tuple[int, tuple[float, float]]:
    cur_c = sum(float(p) * math.cos(k * math.pi / 4.0) for k, p in enumerate(probs_8[:8]))
    cur_s = sum(float(p) * math.sin(k * math.pi / 4.0) for k, p in enumerate(probs_8[:8]))
    if prev_ema is None:
        ema = (cur_c, cur_s)
    else:
        step_rad = _NOMINAL_TURN_RAD * float(turn_scale)
        rot = -step_rad if last_act == 2 else (step_rad if last_act == 3 else 0.0)
        rc, rs = _rotate_vec2(prev_ema[0], prev_ema[1], rot)
        ema = (0.65 * cur_c + 0.35 * rc, 0.65 * cur_s + 0.35 * rs)
    mag = math.hypot(ema[0], ema[1])
    if mag < 0.13 and step_idx < 6:
        return 8, ema
    ang = math.atan2(ema[1], ema[0])
    return int(round(ang / (math.pi / 4.0))) % 8, ema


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
        self._last_executed = 0
        self._last_turn_scale = 1.0
        self._max_progress = 0.0
        self._subgoal_ema: tuple[float, float] | None = None
        self._anchor_rem_m: float | None = None
        self._recent_actions: list[int] = []
        self._commit_steps = 0
        self._commit_action = 2
        self.last_subgoal_bin = 8
        self.last_near_goal = 0
        self.last_progress_prob: float | None = None
        self.last_sector_dists: tuple[float, float, float] | None = None
        set_prev = getattr(self.model, "set_prev_action", None)
        if callable(set_prev):
            set_prev(None)

    def note_executed(self, action_code: int) -> None:
        code = int(action_code)
        is_arc = code in (4, 5)
        mapped = 2 if code == 4 else (3 if code == 5 else code)
        if 0 <= mapped < len(ACTION_NAMES):
            self._last_executed = mapped
            self._last_turn_scale = 0.6 if is_arc else 1.0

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

    def _update_dual_stream_belief(self, out: dict, has_text: bool) -> None:
        if "subgoal_probs" in out and out["subgoal_probs"] is not None:
            probs_8 = [float(v) for v in _row(out["subgoal_probs"])]
            bb, self._subgoal_ema = _circular_bin_from_probs(
                probs_8, self._subgoal_ema, self._last_executed, self._step_index, self._last_turn_scale)
            self.last_subgoal_bin = bb if has_text else 8
        if "sector_dists" in out and out["sector_dists"] is not None:
            sec = [float(v) for v in _row(out["sector_dists"])]
            if len(sec) == 3:
                self.last_sector_dists = (sec[0], sec[1], sec[2])
        if "progress_prob" not in out or out["progress_prob"] is None:
            return
        prog = float(_scalar(out["progress_prob"])) if has_text else 0.0
        self.last_progress_prob = prog
        self._max_progress = max(self._max_progress, prog)
        if self._anchor_rem_m is not None and self._last_executed == 1:
            self._anchor_rem_m = max(0.0, self._anchor_rem_m - 0.16)
        if has_text and prog >= 0.76 and self.last_subgoal_bin in (0, 1, 7):
            est = max(0.45, 0.85 - 1.50 * math.log(min(0.99, max(prog, 1e-3))))
            self._anchor_rem_m = est if self._anchor_rem_m is None else min(self._anchor_rem_m, est)

    def _check_stop_eligible(self, raw_stop: bool, min_steps: int, has_text: bool) -> bool:
        if not bool(getattr(self.model.config, "dual_stream", False)):
            return raw_stop and (self._step_index >= min_steps)
        if not has_text or self._step_index < min_steps:
            return False
        min_prog = float(getattr(self.model.config, "min_stop_progress", 0.0))
        prog_ok = (min_prog <= 0.0) or (self._max_progress >= min_prog)
        anchor_hit = (self._anchor_rem_m is not None
                      and self._anchor_rem_m <= 0.76
                      and self._step_index >= max(6, min_steps))
        return prog_ok and (raw_stop or anchor_hit)

    def _apply_yaw_hysteresis(self, proposed_code: int, probs: list[float] | None,
                              hyst: float, d_center: float, clear_gate: float) -> int | None:
        if hyst <= 0.0 or probs is None or {proposed_code, self._last_executed} != {2, 3}:
            return None
        if abs(probs[2] - probs[3]) >= hyst:
            return None
        if probs[1] >= 0.28 and d_center >= max(0.88, clear_gate + 0.18):
            return 1
        return self._last_executed

    def _stabilize_dual_action(self, proposed_code: int, out: dict) -> int:
        cfg = self.model.config
        if not bool(getattr(cfg, "dual_stream", False)):
            return proposed_code
        d_left, d_center, d_right = self.last_sector_dists or (2.0, 2.0, 2.0)
        clear_gate = float(getattr(cfg, "clear_gate_m", 0.0))
        if self._commit_steps > 0:
            self._commit_steps -= 1
            if self._commit_action != 1 or d_center >= max(0.65, clear_gate):
                return self._commit_action
        if proposed_code == 1 and clear_gate > 0.0 and d_center < clear_gate:
            return 2 if d_left >= d_right else 3

        hyst = float(getattr(cfg, "yaw_hysteresis", 0.0))
        probs = [float(v) for v in _row(out["action_prob"])] if "action_prob" in out else None
        held = self._apply_yaw_hysteresis(proposed_code, probs, hyst, d_center, clear_gate)
        if held is not None:
            return held

        recent = self._recent_actions[-6:]
        flips = sum(a != b for a, b in zip(recent, recent[1:]))
        if len(recent) == 6 and all(a in (2, 3) for a in recent) and flips >= 3:
            escape = 1 if (self.last_subgoal_bin == 0 and d_center >= 0.90) else (
                2 if self.last_subgoal_bin in (1, 2, 3, 4) else 3)
            self._commit_action = escape
            self._commit_steps = 1
            return escape
        return proposed_code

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
        if bool(getattr(self.model.config, "dual_stream", False)):
            set_prev = getattr(self.model, "set_prev_action", None)
            if callable(set_prev):
                set_prev(self._last_executed)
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
        has_text = bool(instruction.strip())
        self._update_dual_stream_belief(out, has_text)
        if self.trace_enabled:
            self._record_trace(rgb, token_ids, hidden_in, out, timed_out)
        if timed_out:
            return DirectDinoResult("invalid", reason="timeout", stop_prob=stop_prob,
                                    latency_ms=latency_ms)

        self.hidden = out["hidden"]
        raw_stop = bool(_scalar(out["stop"]))
        min_steps = int(getattr(self.model.config, "min_stop_steps", 0))
        need_streak = max(1, int(getattr(self.model.config, "stop_confirm_streak", 1)))
        eligible = self._check_stop_eligible(raw_stop, min_steps, has_text)
        self._stop_streak = (self._stop_streak + 1) if eligible else 0
        self._step_index += 1
        self.last_near_goal = int(self._stop_streak >= need_streak)
        if self._stop_streak >= need_streak:
            self._last_executed = ACTION_TO_CODE["SAFE_NEUTRAL"]
            self._recent_actions.append(self._last_executed)
            return DirectDinoResult("task_stop", action_name="SAFE_NEUTRAL",
                                    action_code=ACTION_TO_CODE["SAFE_NEUTRAL"],
                                    stop_requested=True, stop_prob=stop_prob,
                                    latency_ms=latency_ms)
        action_name = out["action_name"][0]
        if action_name not in ACTION_TO_CODE:
            return DirectDinoResult("invalid", reason="invalid_action", stop_prob=stop_prob,
                                    latency_ms=latency_ms)
        final_code = self._stabilize_dual_action(ACTION_TO_CODE[action_name], out)
        final_name = ACTION_INDEX_TO_NAME[final_code]
        self._last_executed = final_code
        self._recent_actions.append(final_code)
        return DirectDinoResult("action", action_name=final_name,
                                action_code=final_code, stop_prob=stop_prob,
                                latency_ms=latency_ms)

    def _record_trace(self, rgb, token_ids, hidden_in, out, timed_out):
        action_logits = _row(out["action_logits"])
        argmax_index = int(_scalar(_first(out["action"])))
        hidden_in_stats = _hidden_stats(hidden_in)
        hidden_out_stats = _hidden_stats(out["hidden"])
        expected = int(self.model.config.image_size)
        entry = {
            "step": self._trace_step,
            "raw_action_logits": [float(value) for value in action_logits],
            "raw_stop_logit": float(_scalar(out["stop_logit"])),
            "raw_stop_prob": float(_scalar(out["stop_prob"])),
            "stop_threshold": float(getattr(self.model.config, "stop_threshold", 0.5)),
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
        }
        if "action_prob" in out and out["action_prob"] is not None:
            entry["action_probs"] = [round(float(v), 4) for v in _row(out["action_prob"])]
        if "affinity_map" in out and out["affinity_map"] is not None:
            entry["affinity_grid"] = [round(float(v), 3) for v in _row(out["affinity_map"])]
        if bool(getattr(self.model.config, "dual_stream", False)):
            entry["pred_subgoal_bin"] = int(self.last_subgoal_bin)
            if self.last_progress_prob is not None:
                entry["pred_progress"] = round(float(self.last_progress_prob), 4)
            if self.last_sector_dists is not None:
                entry["pred_clear_sectors_m"] = [round(float(v), 3) for v in self.last_sector_dists]
        self.trace.append(entry)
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
    if callable(item):
        return item()
    return value
