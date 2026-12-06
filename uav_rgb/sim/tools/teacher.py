#!/usr/bin/env python3
"""深度反应式避障专家与基础动作常量（旧 Gazebo 柱阵规划已下线）。"""
import math

SAFE_NEUTRAL, FORWARD_SLOW, YAW_LEFT, YAW_RIGHT = 0, 1, 2, 3
ACTIONS = ("SAFE_NEUTRAL", "FORWARD_SLOW", "YAW_LEFT", "YAW_RIGHT")
TEACHER_VERSION = "uavrgb.teacher.v7"
BAND_LO, BAND_HI = 0.4, 0.6


def _strip_min(depth, w, y0, y1, x0, x1):
    best = math.inf
    n_valid = 0
    for y in range(y0, y1):
        row = depth[y * w + x0 : y * w + x1]
        valid = [d for d in row if math.isfinite(d) and d > 0.0]
        if valid:
            n_valid += len(valid)
            best = min(best, min(valid))
    return best, n_valid


def expert_action(depth, w, h, turn_dist=1.5, emergency=0.8, prev_action=None, switch_margin=0.75):
    """三竖带深度反应式避障：带转向滞回抑制临界左右摆振。"""
    if w < 3 or h < 5 or len(depth) < w * h:
        raise ValueError(f"invalid depth buffer: {w}x{h} len={len(depth)}")
    y0, y1 = int(h * BAND_LO), int(h * BAND_HI)
    xl, xr = w // 3, w * 2 // 3
    left, left_n = _strip_min(depth, w, y0, y1, 0, xl)
    center, center_n = _strip_min(depth, w, y0, y1, xl, xr)
    right, right_n = _strip_min(depth, w, y0, y1, xr, w)
    if center_n == 0:
        return SAFE_NEUTRAL
    if center >= turn_dist:
        return FORWARD_SLOW
    left = 0.0 if left_n == 0 else left
    right = 0.0 if right_n == 0 else right
    if center < emergency and left < emergency and right < emergency:
        return SAFE_NEUTRAL
    if left >= emergency and right >= emergency:
        if prev_action == YAW_LEFT:
            return YAW_RIGHT if right > left + switch_margin else YAW_LEFT
        if prev_action == YAW_RIGHT:
            return YAW_LEFT if left > right + switch_margin else YAW_RIGHT
        return YAW_LEFT if left >= right else YAW_RIGHT
    if left >= emergency:
        return YAW_LEFT
    return YAW_RIGHT if right >= emergency else SAFE_NEUTRAL
