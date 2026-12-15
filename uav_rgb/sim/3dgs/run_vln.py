#!/usr/bin/env python3
"""3DGS 上的视觉语言导航评测：SAGE-3D 指令或单条自由输入指令，由智能体决定停止。

从仓库根、用 3dgs-venv 跑：
  python -m sim.3dgs.run_vln --policy teacher --out $D/exp-vln/teacher --videos 3 \
      --scene $D/3dgs-scenes/sage3d_839992/scene.json [--scene ...]
  python -m sim.3dgs.run_vln --policy direct_dino --ckpt <best.pt> --scene <scene.json> \
      --instruction '飞出卧室，在门外的走廊里悬停' --collision-model v2 --videos 1 --out <new-run-dir>
每条航线缺省只取一句指令（句式按航线轮换），--all-instructions 取全部。

策略：
  teacher  占据 A* 教师，直接拿航线终点当目标：等于已经听懂了指令（特权），是上界，也是以后蒸馏的老师
  reactive  目标条件局部控制，只看当前深度、位姿和目标方向，不在线查询全局占据图或调用 A*
  forward  一直前进、从不喊停，不看指令：下界
数据集评测里的 teacher/reactive 使用 scene waypoint 验证控制层，不能作为语言成绩。
自由输入支持无图 DirectVLN，也可指定旧的 VLM 或 locator 对照。自由指令没有标注目标，不评分。
student 模式只接受 prev_dim=15 的 VLN_NAV 权重，确保它实际接收 VLM 方位条件。

``--grounder lexical --catalog <JSON>`` 用独立地标目录验证指令换目标，仍不等同端到端语言学生。
自由输入结果只记录轨迹、碰撞和停止，不把 scene waypoint 当作真值目标，也不计算 SR / SPL。

产物：<out>/<场景>/<航线>_<指令序号>/（run_episode 的逐步记录；前 --videos 集另有 views.mp4）、
<out>/episodes.jsonl（每集一行）、<out>/vln_eval.json（总表，另按句式 / SAGE split / 场景分组）。
相机：--width/--height 显式指定新主线原生正方形分辨率（如 640x640），原样用于渲染/采集、不缩放；
缺省沿用 scene.camera（旧基线 320x240）。每集行与总表都记 width/height/fx/fy/cx/cy/fov_deg，
fov_deg 是水平 FOV。
"""
import argparse
import importlib
import json
import math
import os
import sys
import time
from dataclasses import replace

from proto.route_split import DEV_END, train_routes

from . import collect_3dgs
from . import collision as collision_mod
from . import planner as planner_mod
from . import renderer as renderer_mod
from . import reactive
from . import scene as scene_mod
from . import video as video_mod
from . import vln
from . import grounder as grounder_mod
from .dynamics import CfSitlParams
from .eval_3dgs import reach_radius_of, route_shortest_path_m

METRIC_VERSION = "3dgs.vln.v3"
STEPS_HOLD_S = 0.5      # 航线 max_steps 是导入时按 hold 0.5 估的（scene_import_sage3d），别的 hold 按时长换算
DEFAULT_ONBOARD_STUDENT_CKPT = (
    "/root/rivermind-data/uav_rgb/exp-s1-dagger-r2-cleanaug-20261123/train_r2_subgoal/model/ckpt_best.bin"
)


def _crop_square_to_4_3(rgb):
    """将 640x640 (HFOV=60°) 正方形帧按等焦距针孔中心裁剪为 480x640 (4:3)，消除喂给 160x120 局控器时的纵向压缩畸变。"""
    h = int(rgb.shape[0])
    pad = h // 8
    return rgb[pad:h - pad, :]


def camera_intrinsics(width, height, fov_deg, require_square=False):
    """纯函数：水平 FOV -> 像素内参（方形像素 fy=fx，主点在像素中心）。

    fx = fy = (W/2) / tan(hfov/2)，cx = W/2，cy = H/2。
    H != W 时 cy != cx：垂直 FOV = 2*atan((H/2)/fx)（320x240/60° 约 46.8°），像素仍是正方形；
    只有正方形相机（W=H，如原生 640x640）才成立 cx = cy = W/2。
    fov_deg 是水平 FOV，与 scene.intrinsics / renderer --fov 同口径。
    require_square=True 供新主线入口使用：非正方形直接拒绝。
    """
    for name, value in (("width", width), ("height", height)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} 必须是正整数，得到 {value!r}")
    if (isinstance(fov_deg, bool) or not isinstance(fov_deg, (int, float))
            or not math.isfinite(float(fov_deg)) or not 0.0 < float(fov_deg) < 180.0):
        raise ValueError(f"fov_deg 必须是 (0, 180) 内的有限数，得到 {fov_deg!r}")
    if require_square and width != height:
        raise ValueError(f"新主线原生相机必须是正方形（cx=cy=W/2），得到 {width}x{height}")
    fx = (width / 2.0) / math.tan(math.radians(float(fov_deg)) / 2.0)
    return {"width": width, "height": height, "fx": fx, "fy": fx,
            "cx": width / 2.0, "cy": height / 2.0, "fov_deg": float(fov_deg)}


def episode_camera(scene, width=None, height=None):
    """本集实际相机内参：显式 width/height 优先，否则沿用 scene.camera（旧基线 320x240 / 60°）。

    显式分辨率属于新主线原生正方形入口；scene.camera 的旧值（含 4:3）原样记录，不改变旧基线行为。
    """
    cam = (scene or {}).get("camera") or {}
    w = int(width) if width is not None else int(cam.get("width", 320))
    h = int(height) if height is not None else int(cam.get("height", 240))
    return camera_intrinsics(w, h, float(cam.get("fov_deg", 60.0)),
                             require_square=width is not None or height is not None)


def _maybe_upgrade_arc_turn(action_code, stop_requested, subgoal_bin, sectors, arc_turn):
    """开阔走廊前向微调时升级为协调弧线转弯 CF_EXEC_ARC_LEFT(4)/ARC_RIGHT(5)，消除急停点头并保持视觉基线。"""
    if not arc_turn or stop_requested or action_code not in (2, 3) or sectors is None:
        return action_code
    d_left, d_center, d_right = (float(sectors[0]), float(sectors[1]), float(sectors[2]))
    if d_center < 1.15:
        return action_code
    if subgoal_bin is not None and subgoal_bin not in (0, 1, 7):
        return action_code
    if action_code == 2 and d_left >= 0.75:
        return 4
    if action_code == 3 and d_right >= 0.75:
        return 5
    return action_code


class DirectDinoEpisodePolicy:
    name = "direct_dino"

    def __init__(self, adapter, instruction, *, rgb_transform=None, arc_turn=False):
        self.adapter = adapter
        self.adapter.reset()
        self.instruction = instruction
        self.rgb_transform = rgb_transform
        self.arc_turn = bool(arc_turn)
        self.stop_requested = False
        self.stop_prob = None
        self.last_decision = {}

    @property
    def last_bearing_bin(self):
        model = getattr(self.adapter, "model", None)
        if not bool(getattr(getattr(model, "config", None), "dual_stream", False)):
            return None
        return getattr(self.adapter, "last_subgoal_bin", None)

    @property
    def last_near_goal(self):
        model = getattr(self.adapter, "model", None)
        if not bool(getattr(getattr(model, "config", None), "dual_stream", False)):
            return None
        return getattr(self.adapter, "last_near_goal", None)

    def note_executed(self, action):
        note_fn = getattr(self.adapter, "note_executed", None)
        if callable(note_fn):
            note_fn(action)

    def __call__(self, rgb, _depth, _state):
        rgb_in = self.rgb_transform(rgb) if self.rgb_transform is not None else rgb
        result = self.adapter.step(rgb_in, self.instruction)
        if result.kind == "invalid":
            raise RuntimeError("direct_dino policy failure: " + str(result.reason))
        self.stop_requested = result.stop_requested
        self.stop_prob = result.stop_prob
        decision = {"stop_prob": result.stop_prob}
        sectors = getattr(self.adapter, "last_sector_dists", None)
        if sectors is not None:
            decision["depth_sectors_pred"] = [round(float(v), 3) for v in sectors]
        final_code = _maybe_upgrade_arc_turn(
            result.action_code, self.stop_requested, self.last_bearing_bin, sectors, self.arc_turn)
        self.last_decision = decision
        return final_code, result.latency_ms


class DirectDinoOnboardStudentPolicy:
    """全机载零特权双层闭环策略（路线 A）：高层 DirectVLN-v2 看 640x640 图出绕墙子目标方位与软进度停机，底层 46K 双帧深度控制器执行避障脉冲。"""

    name = "direct_dino"

    def __init__(self, adapter, student_proc, instruction, *, rgb_transform=None, arc_turn=False):
        self.adapter = adapter
        self.adapter.reset()
        self.instruction = instruction
        self.rgb_transform = rgb_transform
        self.arc_turn = bool(arc_turn)
        self._cur_bb = 8
        self._cur_ng = 0
        self.student_adapter = collect_3dgs.StudentAdapter(
            student_proc,
            goal_fn=lambda _rgb_in, _st: (self._cur_bb, self._cur_ng),
            allow_student_stop=False,
        )
        self.stop_requested = False
        self.stop_prob = None
        self.last_decision = {}

    def reset(self):
        self.adapter.reset()
        self.student_adapter.reset()
        self._cur_bb = 8
        self._cur_ng = 0
        self.stop_requested = False
        self.stop_prob = None
        self.last_decision = {}

    @property
    def last_bearing_bin(self):
        return self._cur_bb

    @property
    def last_near_goal(self):
        return self._cur_ng

    def note_executed(self, action):
        note_fn = getattr(self.adapter, "note_executed", None)
        if callable(note_fn):
            note_fn(action)
        self.student_adapter.note_executed(action)

    def __call__(self, rgb, _depth, _state):
        rgb_in = self.rgb_transform(rgb) if self.rgb_transform is not None else rgb
        result = self.adapter.step(rgb_in, self.instruction)
        if result.kind == "invalid":
            raise RuntimeError("direct_dino policy failure: " + str(result.reason))
        self.stop_prob = result.stop_prob
        self._cur_bb = int(getattr(self.adapter, "last_subgoal_bin", 8))
        self._cur_ng = 1 if result.stop_requested else int(getattr(self.adapter, "last_near_goal", 0))
        rgb_4_3 = _crop_square_to_4_3(rgb_in)
        # 显式传入 depth=None, state=None，从构造上杜绝任何仿真器特权信号进入机载局控层
        stu_act, stu_ms = self.student_adapter(rgb_4_3, None, None)
        if result.stop_requested:
            final_act = 0
            self.stop_requested = True
        else:
            final_act = int(stu_act)
            # 停机权完全归属知晓语言目标的高层 DirectVLN，禁止无语言底层控制器提前误停
            self.stop_requested = False
            vln_sec = getattr(self.adapter, "last_sector_dists", None)
            if final_act == 1 and vln_sec is not None and float(vln_sec[1]) < 0.58:
                final_act = 2 if float(vln_sec[0]) >= float(vln_sec[2]) else 3
            stu_sec = getattr(self.student_adapter.student, "last_depth_sectors", None) or vln_sec
            final_act = _maybe_upgrade_arc_turn(
                final_act, self.stop_requested, self._cur_bb, stu_sec, self.arc_turn)
        self.last_decision = {
            **self.student_adapter.last_decision,
            "stop_prob": result.stop_prob,
        }
        return final_act, float(result.latency_ms) + float(stu_ms)


class DirectDinoDaggerPolicy(collect_3dgs.DaggerPolicy):
    """DirectVLN 在线闭环恢复 DAgger：策略自主探索走廊状态，A* 刹停教师标注转向并在擦墙/误停临界步接管续飞。"""

    name = "plan_action"
    _BRAKE_RESCUE_BRANCHES = frozenset(("turn_blocked", "brake_before_turn", "turn_swept", "wait_swept"))

    def __init__(self, direct_policy, expert, beta, rng, occ=None):
        self.direct_policy = direct_policy
        self.adapter = direct_policy.adapter
        self.student_cond = None
        self.expert = expert
        self.occ = occ
        self.beta = float(beta)
        self.rng = rng
        self.planner_name = expert.planner_name
        self.version = getattr(expert, "version", None)
        self.tol = getattr(expert, "tol", None)
        self.clearance = getattr(expert, "clearance", None)
        self.stop_radius = expert.stop_radius
        self.last_expert = None
        self.last_stop_expert = False
        self.n_expert_exec = 0
        self.stop_requested = False
        self._last_decision = {}
        self._turn_hist: list[int] = []
        self._osc_streak = 0

    def reset(self):
        self.direct_policy.adapter.reset()
        self.direct_policy.stop_requested = False
        if hasattr(self.expert, "reset"):
            self.expert.reset()
        self.last_expert = None
        self.last_stop_expert = False
        self.stop_requested = False
        self._last_decision = {}
        self._turn_hist = []
        self._osc_streak = 0

    @property
    def last_bearing_bin(self):
        return getattr(self.expert, "last_bearing_bin", None)

    @property
    def last_near_goal(self):
        return getattr(self.expert, "last_near_goal", None)

    @property
    def last_decision(self):
        return self._last_decision

    def note_executed(self, action):
        note_inner = getattr(self.direct_policy, "note_executed", None)
        if callable(note_inner):
            note_inner(action)
        if action in (2, 3):
            self._turn_hist.append(int(action))
            recent = self._turn_hist[-6:]
            flips = sum(a != b for a, b in zip(recent, recent[1:]))
            self._osc_streak = flips if (len(recent) >= 4 and len(set(recent)) == 2) else 0
            return
        self._turn_hist = []
        self._osc_streak = 0

    def _pose_clearance(self, state) -> float:
        if self.occ is None:
            return 9.0
        return float(self.occ.clearance(float(state.x), float(state.y), float(getattr(state, "z", 1.2))))

    def _choose_execution(self, student_act: int, student_stop: bool, state) -> tuple[int, bool, str | None]:
        if self.last_stop_expert:
            inter = None if student_stop else "dagger_goal_stop"
            return 0, True, inter
        if student_stop:
            if hasattr(self.adapter, "_stop_streak"):
                self.adapter._stop_streak = 0
            return self.last_expert, False, "dagger_veto_premature_stop"
        branch = getattr(self.expert, "last_branch", None)
        clear_m = self._pose_clearance(state)
        if (student_act == 1 and branch in self._BRAKE_RESCUE_BRANCHES) or (clear_m < 0.28 and student_act != self.last_expert):
            return self.last_expert, False, "dagger_corner_rescue"
        if self._osc_streak >= 3 and student_act in (2, 3) and student_act != self.last_expert:
            return self.last_expert, False, "dagger_unstall"
        if self.beta > 0.0 and self.rng.random() < self.beta:
            inter = "dagger_expert" if self.last_expert != student_act else None
            return self.last_expert, False, inter
        return student_act, False, None

    def __call__(self, rgb, depth, state):
        self.last_expert, _ = self.expert(rgb, depth, state)
        self.last_stop_expert = bool(getattr(self.expert, "stop_requested", False))
        student_act, infer_ms = self.direct_policy(rgb, None, None)
        student_stop = bool(self.direct_policy.stop_requested)
        exec_act, exec_stop, intervention = self._choose_execution(student_act, student_stop, state)
        self.stop_requested = exec_stop
        self.n_expert_exec += int(intervention is not None)
        stop_src = ("dagger_expert" if (exec_stop and not student_stop)
                    else ("direct_head" if exec_stop else None))
        self._last_decision = {
            "action_proposed": student_act,
            "action_intervention": intervention,
            "model_stop_requested": student_stop,
            "stop_prob": self.direct_policy.stop_prob,
            "stop_source": stop_src,
            "expert_branch": getattr(self.expert, "last_branch", None),
        }
        return exec_act, infer_ms


collect_3dgs.DAGGER_POLICIES.add(DirectDinoDaggerPolicy)


def make_policy(name, occ_planner, waypoint, hold, stop_radius=1.0, clearance="ray"):
    if name == "teacher":
        return planner_mod.OccAstarTeacher(
            occ_planner, waypoint, stop_radius=stop_radius, hold_s=hold, clearance=clearance)
    if name == "reactive":
        return reactive.ReactiveGoalPolicy(waypoint, stop_radius=stop_radius)
    return collect_3dgs.ForwardPolicy()


class VlmBeliefTracker:
    """维护可见路标方位。任务 STOP 需要连续两次新鲜的同一近景目标证据。"""

    _ACT_SHORT = {0: "SAFE", 1: "FWD", 2: "LEFT", 3: "RIGHT"}
    _MAX_INHERITED_STEPS = 1

    def __init__(self, vlm_grounder, instruction, update_every=2, stage_instructions=None, history_frames=1):
        if type(history_frames) is not int or history_frames not in (1, 4):
            raise ValueError("history_frames 必须是 1 或 4")
        self.vlm_grounder = vlm_grounder
        self.instruction = str(instruction or "")
        self.stage_instructions = [str(text).strip() for text in (stage_instructions or []) if str(text).strip()]
        self.stage_index = 0
        self.task_complete = False
        self.update_every = max(1, int(update_every))
        self.history_frames = history_frames
        self.history = []
        self.trace = []
        self.last_seen_step = None
        self.miss_streak = 0
        self.last_near_target = None
        self.confirmed_target = False
        if vlm_grounder is not None and hasattr(vlm_grounder, "reset_episode"):
            vlm_grounder.reset_episode()
        self.last_vg = self._search("init")

    @staticmethod
    def _search(reason):
        return grounder_mod.VisualGrounding(grounder_mod.BEARING_SEARCH, 0, 0.0, reason, goal_mode="search")

    @property
    def last_trace(self):
        return self.trace[-1] if self.trace else None

    @property
    def action_evidence(self):
        row = self.last_trace
        if row is None:
            return {}
        return {"grounding_trace_source": row["trace_source"], "grounding_conf": row["conf"],
                "grounding_evidence_age_steps": row["evidence_age_steps"],
                "grounding_rgb_history_len": row["rgb_history_len"],
                "grounding_raw_bearing_bin": row["raw_bearing_bin"]}

    def note_step(self, action_executed: int):
        if self.vlm_grounder is not None and hasattr(self.vlm_grounder, "note_action"):
            self.vlm_grounder.note_action(self._ACT_SHORT.get(int(action_executed), "ACT"))

    def _confirm(self, observation, active_instruction):
        near = observation.bearing_bin == 0 and observation.goal_mode == "final" and observation.near_goal == 1
        target_id = (observation.reason.strip().casefold() if near and
                     grounder_mod.instruction_target_matches(active_instruction, observation.reason) else None)
        confirmed = bool(target_id and target_id == self.last_near_target)
        self.last_near_target = target_id
        return confirmed

    def __call__(self, rgb, _state):
        step = len(self.trace)
        self.history = (self.history + [rgb])[-self.history_frames:]
        stage = self.stage_index
        active = self.stage_instructions[stage] if self.stage_instructions else self.instruction
        raw = None
        source = "search"
        self.confirmed_target = False
        stage_confirmed = False
        if not self.instruction.strip() or self.vlm_grounder is None:
            effective = self._search("empty_instruction" if not self.instruction.strip() else "no_grounder")
        elif step % self.update_every == 0:
            prompt = self.instruction
            if self.stage_instructions:
                prompt = ("Treat the current stage as the active FINAL destination until confirmed reached.\n"
                          f"Overall instruction: {self.instruction}\n"
                          f"Current stage {stage + 1}/{len(self.stage_instructions)}: {active}")
            raw = self.vlm_grounder.ground_step(self.history, prompt)
            seen = raw.bearing_bin != grounder_mod.BEARING_SEARCH
            self.last_seen_step = step if seen else None
            self.miss_streak = 0 if seen else self.miss_streak + 1
            source = "fresh" if seen else "search"
            confirmed = self._confirm(raw, active)
            stage_confirmed = bool(self.stage_instructions and confirmed)
            if stage_confirmed:
                self.task_complete = stage + 1 == len(self.stage_instructions)
                if not self.task_complete:
                    self.stage_index += 1
            self.confirmed_target = confirmed and (not self.stage_instructions or self.task_complete)
            effective = replace(raw, near_goal=int(self.confirmed_target))
        elif self.last_seen_step is None:
            effective = self._search("no_current_evidence")
        elif step - self.last_seen_step <= self._MAX_INHERITED_STEPS:
            source = "inherited"
            effective = replace(self.last_vg, near_goal=0, latency_ms=0.0)
        else:
            source = "expired"
            self.last_near_target = None
            effective = self._search("stale_evidence")

        self.last_vg = effective
        self.trace.append({
            "step": step,
            "vlm_called": raw is not None,
            "raw_bearing_bin": raw.bearing_bin if raw is not None else None,
            "raw_near_goal": raw.near_goal if raw is not None else None,
            "bearing_bin": effective.bearing_bin,
            "goal_mode": effective.goal_mode,
            "near_goal": effective.near_goal,
            "confirmed_target": self.confirmed_target,
            "instruction": self.instruction,
            "active_instruction": active,
            "active_stage_index": stage if self.stage_instructions else None,
            "stage_count": len(self.stage_instructions),
            "stage_index": self.stage_index,
            "stage_confirmed": stage_confirmed,
            "stage_confirmed_index": stage if stage_confirmed else None,
            "task_complete": self.task_complete,
            "miss_streak": self.miss_streak,
            "conf": effective.conf if raw is not None or source == "inherited" else None,
            "reason": effective.reason,
            "latency_ms": raw.latency_ms if raw is not None else None,
            "trace_source": source,
            "evidence_age_steps": step - self.last_seen_step if self.last_seen_step is not None else None,
            "rgb_history_len": len(self.history),
            "rgb_frames_submitted": len(self.history) if raw is not None else 0,
        })
        if self.stage_index != stage:
            self.last_seen_step = None
            self.last_near_target = None
            self.history = []
            if hasattr(self.vlm_grounder, "reset_episode"):
                self.vlm_grounder.reset_episode()
        return effective.bearing_bin, effective.near_goal


class CompassGoal:
    """把训练好的罗盘接成 goal_fn：每步只把机载图像交给它，位姿不看。逐步输出记进 trace。"""

    def __init__(self, compass, instruction, near_prob):
        compass.set_instruction(instruction)
        self.compass = compass
        self.near_prob = near_prob      # 到达概率过这个门限才告诉学生「到了」；学生一收到就会停
        self.trace = []

    def __call__(self, rgb, _state):
        out = self.compass(rgb)
        near_goal = int(out["near_prob"] >= self.near_prob)
        self.trace.append({"step": len(self.trace), "bearing_bin": out["bin"], "near_goal": near_goal,
                           "near_prob": round(out["near_prob"], 3), "path_m": round(out["path_m"], 2),
                           "goal_vec_m": [round(v, 2) for v in out["goal_vec"]]})
        return out["bin"], near_goal


class LocatorGoal:
    """把场地定位罗盘（proto.locator）接成 goal_fn。它拿到的只有机载图像和已经执行的动作，真值位姿不看。"""

    def __init__(self, locator, scene_name, planner, instruction, goal_xy=None, *, near_hold=1):
        """goal_xy：消融用，跳过选目标，直接把真目标坐标交给定位器。"""
        locator.start(scene_name, planner, instruction, goal_xy)
        self.locator = locator
        self.selection = {"goal_source": locator.goal_source, "goal_candidates": locator.goal_candidates,
                          "goal_margin": locator.goal_margin, "abstained": locator.goal is None}
        self.near_hold, self.near_streak = near_hold, 0
        self.trace = []

    def note_step(self, action):
        self.locator.note_action(action)

    def __call__(self, rgb, _state):
        out = self.locator(rgb)
        near_goal = out["near"]
        if self.near_hold > 1:
            self.near_streak = self.near_streak + 1 if near_goal else 0
            near_goal = int(self.near_streak >= self.near_hold)
        round_all = lambda values, digits: None if values is None else [round(v, digits) for v in values]   # noqa: E731
        self.trace.append({"step": len(self.trace), "source": "Locator", "bearing_bin": out["bin"],
                           "near_goal": near_goal, "path_m": out["path_m"] and round(out["path_m"], 2),
                           "goal_vec_m": round_all(out["goal_vec"], 2), "pose_est": round_all(out["pose"], 3),
                           "chosen_goal": out["goal"]})
        if len(self.trace) == 1:
            self.trace[0].update(self.selection)
        return out["bin"], near_goal


def _start_locator(locator, name, planner, text, evaluation_goal, args):
    given = (evaluation_goal["x"], evaluation_goal["y"]) if args.locator_goal == "true" else None
    try:
        goal = LocatorGoal(locator, name, planner, text, given, near_hold=args.locator_near_hold)
    except Exception as exc:  # 每个请求都要入账，包括起飞前的模型错误
        return None, {"failure_kind": "goal_selection", "error": f"{type(exc).__name__}: {exc}"}
    if evaluation_goal is None and goal.selection["abstained"]:
        return None, {**goal.selection, "failure_kind": "ambiguous_goal",
                      "error": "目标不明确，未起飞。请补充附近的地标或相对位置。"}
    return goal, None


def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_grounding_trace(ep_dir, trace, actions):
    by_step = {action["step"]: action for action in actions}
    fields = ("timestamp_ns", "rgb_ts", "frame", "action_proposed", "action_executed",
              "action_intervention", "stop_requested", "stop_source")
    rows = []
    for entry in trace:
        action = by_step.get(entry["step"], {})
        rows.append({**entry, **{key: action.get(key) for key in fields}})
    collect_3dgs._write_jsonl(os.path.join(ep_dir, "grounding_trace.jsonl"), rows)


def resolve_grounding(selector, catalog, instruction):
    """把指令落到外部目录中的目标坐标；拒绝时返回结果和 ``None``。"""
    result = selector.ground(instruction, list(catalog or ()))
    if not result.accepted:
        return result, None
    return result, dict(catalog[result.target])


def _require_external_catalog(catalog_path, scene_path):
    """拒绝把 scene.json 自己当作语言地标目录，避免 waypoint 走后门。"""
    try:
        same = os.path.samefile(catalog_path, scene_path)
    except (FileNotFoundError, OSError):
        same = os.path.realpath(catalog_path) == os.path.realpath(scene_path)
    if same:
        raise ValueError("地标目录必须是独立文件，不能复用 scene.json")


def _grounding_summary(rows, failures):
    """报告指令落地覆盖、接受率和准确率；仿真失败仍保留已完成的落地结果。"""
    requested = len(rows) + len(failures)
    records = [item["grounding"] for item in [*rows, *failures]
               if isinstance(item.get("grounding"), dict)]
    accepted = [item for item in records if item.get("accepted")]
    correct = sum(bool(item.get("correct")) for item in records)
    return {
        "n_requested": requested,
        "n_grounded": len(records),
        "n_missing": requested - len(records),
        "n_accepted": len(accepted),
        "n_rejected": len(records) - len(accepted),
        "n_correct": correct,
        "coverage": len(accepted) / requested if requested else None,
        "accuracy_including_rejects": correct / requested if requested else None,
        "accuracy_among_accepted": correct / len(accepted) if accepted else None,
    }


def _manual_demo_metrics(actions, oracle, manifest):
    """汇报自由指令的飞行过程，不用 scene waypoint 计算成功率。"""
    points = vln.trajectory(actions, oracle)
    path_m = sum(math.dist(start, end) for start, end in zip(points, points[1:]))
    return {
        "success": None,
        "oracle_success": None,
        "ne_m": None,
        "spl": None,
        "ndtw": None,
        "sdtw": None,
        "path_m": path_m,
        "shortest_m": None,
        "stopped": bool(manifest.get("stopped_by_agent")),
        "collision": any(bool(action.get("collision")) for action in actions),
        "steps": len(actions),
        **vln._action_diagnostics(actions, path_m),
    }


def _spawn_within_scene_bounds(occ, spawn):
    """只接受落在已构建碰撞代理覆盖范围内的自由演示起点。"""
    raw = getattr(occ, "raw", None)
    if raw is None or raw.size == 0:
        return False
    low = occ.origin[:2]
    high = (low[0] + (occ.shape[0] - 1) * occ.voxel,
            low[1] + (occ.shape[1] - 1) * occ.voxel)
    xy = (float(spawn["x"]), float(spawn["y"]))
    return all(float(low[i]) <= xy[i] <= float(high[i]) for i in range(2))


def _manual_spawn_is_safe(occ, spawn):
    x, y, z = (float(spawn[key]) for key in ("x", "y", "z"))
    if getattr(occ, "collision_model", None) == "v2" and hasattr(occ, "spawn_ok"):
        return bool(occ.spawn_ok(x, y, z))
    if occ.collides(x, y, z):
        return False
    clearance = getattr(occ, "clearance", None)
    if clearance is None:
        return True
    required = float(getattr(occ, "body_radius", 0.0)) + float(
        getattr(occ, "spawn_drift_margin", 0.0))
    return float(clearance(x, y, z)) >= required


def _episode_goal_waypoint(scene, episode):
    if episode is None or episode.get("manual_demo"):
        return None
    if episode.get("route_contract") == "sage.multi_stage.v2":
        routes = scene.get("multi_stage_routes") or []
        route_index = episode.get("multi_stage_index")
    else:
        routes = scene.get("routes") or []
        route_index = episode.get("route_index")
    if not routes:
        return dict(scene["waypoint"]) if route_index in (None, 0) and scene.get("waypoint") else None
    if not isinstance(route_index, int) or not 0 <= route_index < len(routes):
        return None
    waypoint = routes[route_index].get("waypoint")
    return dict(waypoint) if isinstance(waypoint, dict) else None


def _active_bearing_source(args):
    if args.policy == "direct_dino":
        return "direct_dino"
    learned = {"vlm": "vlm_grounder", "compass": "compass", "locator": "locator", "blind_unknown": "blind_unknown"}
    return learned.get(args.grounder, f"g0_{args.g0_mode}")


def _instruction_seed(args):
    seed = getattr(args, "instruction_seed", None)
    return args.seed if seed is None else seed


def _request_manifest(scene, episodes, args):
    """保存实际请求，不能从成功落盘的集或场景的全部航线反推分母。"""
    paired = scene.get("pair_protocol") == "same_start.v3"
    requests = []
    scene_sha = collect_3dgs._sha256(scene["path"]) if scene.get("path") else None
    for n, ep in enumerate(episodes):
        offset = n
        if paired and not ep.get("manual_demo"):
            offset = int(ep["route_name"].split("_")[0][1:])
        route = scene
        if ep.get("route_contract"):
            route = scene["multi_stage_routes"][ep["multi_stage_index"]]
        elif not ep.get("manual_demo"):
            route = scene["routes"][ep["route_index"]]
        budget = route.get("max_steps", scene.get("max_steps"))
        requests.append({"scene": scene["name"], "scene_sha256": scene_sha,
                         "key": ep["key"], "route_name": ep["route_name"],
                         "source_route": route.get("source_route", ep["route_name"]),
                         "instruction_index": ep["instruction_index"], "seed": args.seed + offset,
                         "source_instruction_index": route.get("source_instruction_index", ep["instruction_index"]),
                         "start_pose": route.get("spawn"),
                         "step_budget": math.ceil(int(budget) * STEPS_HOLD_S / args.hold) if budget else None})
    return requests


def _scene_requests(path, args):
    """先固定本次运行的指令、种子顺序和交换目标，再加载模型及场景几何。"""
    scene = scene_mod.load_scene(path)
    manual_instruction = getattr(args, "instruction", None)
    if manual_instruction is not None:
        if getattr(args, "policy", None) == "direct_dino" and (scene.get("camera") or {}).get("level_horizon"):
            raise ValueError("单目自由飞行不能用仿真姿态稳像，请关闭 scene.camera.level_horizon")
        manual_spawn = getattr(args, "spawn", None)
        spawn = dict(scene["spawn"])
        if manual_spawn is not None:
            spawn.update(dict(zip(("x", "y", "z"), manual_spawn)))
        if getattr(args, "spawn_yaw_deg", None) is not None:
            spawn["yaw_deg"] = float(args.spawn_yaw_deg)
        scene["spawn"] = spawn
        scene["waypoint"] = None
        scene["route"] = None
        if getattr(args, "manual_steps", None) is not None:
            scene["max_steps"] = int(args.manual_steps)
        eps = [{"key": f"{scene['name']}/manual", "route_index": None, "route_name": "manual",
                "instruction_index": 0, "route_key": "manual", "split": scene.get("split"),
                "type": "Manual instruction", "text": manual_instruction,
                "start_object": None, "goal_object": None, "manual_demo": True}]
        return scene, eps, {}, 0
    candidates = vln.episodes(scene, splits=args.split)
    eps = vln.select_requests(candidates, all_instructions=args.all_instructions,
                              limit=args.limit, seed=_instruction_seed(args), skip=getattr(args, "skip", 0))
    partners = {}
    if getattr(args, "counterfactual", "correct") == "swap":
        # 表内的两侧已按同一规则选过。普通场景不能为凑对从后面的封存航线借句。
        sealed = set(train_routes(scene)[DEV_END:]) if not scene.get("pair_protocol") else set()
        candidates = [ep for ep in candidates if ep["split"] != "train" or ep["route_name"] not in sealed]
        partners = vln.swap_partners(scene, eps, candidates)
    return scene, eps, partners, len(candidates)


def run_scene(path, args, params, lexical_grounder=None, catalog=None, catalog_path=None,
              vlm_grounder=None, student_proc=None, prepared=None, compass=None, locator=None,
              direct_dino_adapter=None, requests=None):
    import numpy as np
    import random
    scene, eps, partners, _ = prepared or _scene_requests(path, args)
    cf_mode = getattr(args, "counterfactual", "correct")
    manual_instruction = getattr(args, "instruction", None)
    if not eps:
        print(f"{path}: 没有带指令的航线（不是 SAGE-3D 导入的场景，或 --split 过滤光了）", file=sys.stderr)
        return [], []
    grounder_kind = getattr(args, "grounder", "none")
    collect_mode = bool(getattr(args, "collect", False))
    rows, failures = [], []
    runnable = []
    planned = _request_manifest(scene, eps, args)
    if requests is not None:
        requests.extend(planned)
    for n, ep in enumerate(eps):
        instruction_ep = partners.get(ep["key"]) if cf_mode == "swap" else ep
        ep = dict(ep, seed=planned[n]["seed"])
        if instruction_ep is None:
            failures.append({**ep, "scene": scene["name"], "failure_kind": "invalid_counterfactual_pair",
                             "error": "ValueError: swap 缺少同 split、同句式/阶段数/预算、同起点的异目标指令"})
            continue
        if cf_mode == "swap":
            ep["supplied_instruction_key"] = instruction_ep["key"]
        if (ep.get("route_contract") == "sage.multi_stage.v2"
                and (grounder_kind != "vlm" or args.policy not in ("reactive", "student") or collect_mode)):
            ep_dir = os.path.join(args.out, scene["name"], f"{ep['route_name']}_{ep['instruction_index']}")
            failures.append({**ep, "scene": scene["name"], "dir": ep_dir,
                             "error": "ValueError: 多阶段任务需要 --grounder vlm、reactive/student 策略且不能使用 --collect"})
            continue
        runnable.append((n, ep, instruction_ep))
    if not runnable:
        return rows, failures
    identity = collect_3dgs.scene_identity(scene)
    if bool(getattr(args, "level_horizon", False)):
        scene["camera"] = {**(scene.get("camera") or {}), "level_horizon": True}
    gaussians = (scene_mod.read_gaussian_ply(scene["ply_path"])
                 if scene.get("collision", {}).get("source", "gaussians") == "gaussians" else None)
    coll_model = getattr(args, "collision_model", "v1")
    occ = (collision_mod.from_scene(scene, gaussians=gaussians)
           if coll_model == "v1"
           else collision_mod.from_scene(scene, gaussians=gaussians, collision_model=coll_model))
    del gaussians
    if manual_instruction is not None:
        spawn = scene["spawn"]
        within_bounds = _spawn_within_scene_bounds(occ, spawn)
        is_safe = within_bounds and _manual_spawn_is_safe(occ, spawn)
        if not is_safe:
            return [], [{"key": f"{scene['name']}/manual", "scene": scene["name"],
                         "route_name": "manual", "type": "Manual instruction",
                         "text": manual_instruction,
                         "error": "ValueError: 起飞点不在碰撞代理范围内或与占据代理冲突（或起飞净空不足）"}]
    req_w, req_h = getattr(args, "width", None), getattr(args, "height", None)
    renderer = renderer_mod.make_renderer(scene, width=req_w, height=req_h)
    camera = episode_camera(scene, req_w, req_h)
    if req_w is not None and (renderer.width, renderer.height) != (req_w, req_h):
        raise RuntimeError(f"相机分辨率未按请求生效：请求 {req_w}x{req_h}，"
                           f"renderer 是 {renderer.width}x{renderer.height}")
    # 自由飞行没有参考终点。碰撞代理属于仿真环境，DirectVLN 不需要规划器。
    manual_direct = manual_instruction is not None and args.policy == "direct_dino"
    occ_planner = None if manual_direct else planner_mod.OccPlanner(occ)
    radius = reach_radius_of(scene)
    ref_paths = {} if manual_instruction is not None else vln.sage_ref_paths(scene)
    clearance = getattr(args, "teacher_clearance", "ray")
    blind_rgb = bool(getattr(args, "blind_rgb", False))
    rng = random.Random(args.seed)
    scene_steps = scene.get("max_steps")
    for n, ep, instruction_ep in runnable:
        ep_dir = os.path.join(args.out, scene["name"], f"{ep['route_name']}_{ep['instruction_index']}")
        is_multi_stage = ep.get("route_contract") == "sage.multi_stage.v2"
        if is_multi_stage:
            route = (scene.get("multi_stage_routes") or [])[ep["multi_stage_index"]]
            scene.update({"spawn": dict(route["spawn"]), "waypoint": dict(route["waypoint"]),
                          "max_steps": int(route["max_steps"]),
                          "route": {"index": ep["route_index"], "name": route["name"],
                                    "contract": ep["route_contract"]}})
        elif not ep.get("manual_demo"):
            if scene_steps is not None:
                scene["max_steps"] = scene_steps
            scene_mod.apply_route(scene, ep["route_index"])
        steps = math.ceil(int(scene["max_steps"]) * STEPS_HOLD_S / args.hold)
        ep.update(start_pose=dict(scene["spawn"]), step_budget=steps)
        identity = collect_3dgs.scene_identity(scene, ply_sha256=identity["ply_sha256"])
        evaluation_goal = None if ep.get("manual_demo") else dict(scene["waypoint"])
        supplied_goal_waypoint = (None if cf_mode == "zero" else
                                  _episode_goal_waypoint(scene, instruction_ep))
        supplied_goal_object = instruction_ep.get("goal_object") if supplied_goal_waypoint else None
        if (supplied_goal_waypoint and instruction_ep.get("route_contract") == "sage.multi_stage.v2"
                and instruction_ep.get("stage_waypoints")):
            supplied_goal_object = instruction_ep["stage_waypoints"][-1].get("goal_object")
        supplied_goal_record = {"supplied_goal_object": supplied_goal_object,
                                "supplied_goal_waypoint": supplied_goal_waypoint}
        supplied_text = "" if cf_mode == "zero" else instruction_ep["text"]
        supplied_key = None if cf_mode == "zero" else instruction_ep["key"]

        grounding = None
        policy_goal = evaluation_goal
        if lexical_grounder is not None and not is_multi_stage:
            try:
                result, policy_goal = resolve_grounding(lexical_grounder, catalog, supplied_text)
            except Exception as e:  # noqa: BLE001 - 单集输入错误要保留在请求分母
                failures.append({**ep, **supplied_goal_record, "scene": scene["name"], "dir": ep_dir,
                                 "error": f"{type(e).__name__}: {e}"})
                continue
            grounding = {"target": result.target, "score": result.score, "margin": result.margin,
                         "accepted": result.accepted, "reason": result.reason}
            if not result.accepted:
                failures.append({**ep, **supplied_goal_record, "scene": scene["name"], "dir": ep_dir,
                                 "grounding": grounding, "error": f"ValueError: grounder 拒绝指令: {result.reason}"})
                continue
        if grounding is not None:
            grounding.update({
                "correct": grounding["target"] == supplied_goal_object,
                "policy_goal": policy_goal,
                "catalog_sha256": collect_3dgs._sha256(catalog_path) if catalog_path else None,
                "scene_json_sha256": collect_3dgs._sha256(scene.get("path")) if scene.get("path") else None,
                "geometry_gid": identity["geometry_gid"],
                "ply_sha256": identity["ply_sha256"],
            })
        # 始终保留真实评估目标作为 scene["waypoint"]，防止 grounder 落错地标时把 manifest 与视频伪装成到达真目标。
        if evaluation_goal is not None:
            scene["waypoint"] = dict(evaluation_goal)
        scene["vln"] = {**ep, **supplied_goal_record,
                        "supplied_text": supplied_text, "supplied_instruction_key": supplied_key,
                        "counterfactual": cf_mode, "blind_rgb": blind_rgb,
                        **({"grounding": grounding} if grounding is not None else {})}
        vlm_tracker = None
        if args.policy == "direct_dino":
            goal_fn = None
        elif grounder_kind == "vlm":
            stage_instructions = [stage.get("instruction") or "" for stage in instruction_ep.get("stage_waypoints", [])]
            vlm_tracker = VlmBeliefTracker(vlm_grounder, supplied_text,
                                           update_every=getattr(args, "vlm_every", 2),
                                           history_frames=getattr(args, "vlm_history_frames", 1),
                                           stage_instructions=stage_instructions if supplied_text else None)
            goal_fn = vlm_tracker
        elif grounder_kind == "compass":
            goal_fn = CompassGoal(compass, supplied_text, args.compass_near_prob)
        elif grounder_kind == "locator":
            goal_fn, failure = _start_locator(locator, scene["name"], occ_planner, supplied_text, evaluation_goal, args)
            if failure:
                failures.append({**ep, "scene": scene["name"], "dir": ep_dir, **failure})
                continue
        elif grounder_kind == "blind_unknown":
            goal_fn = lambda _rgb, _st: (grounder_mod.BEARING_SEARCH, 0)
        elif is_multi_stage:
            goal_fn = lambda _rgb, _st: (grounder_mod.BEARING_SEARCH, 0)
        else:
            gx, gy = float(policy_goal["x"]), float(policy_goal["y"])
            g0_mode = getattr(args, "g0_mode", "subgoal")
            if g0_mode == "direct":
                def _g0_direct(_rgb, st, _gx=gx, _gy=gy, _r=radius):
                    px, py = float(st.x), float(st.y)
                    ng = int(math.hypot(px - _gx, py - _gy) <= _r)
                    return vln.bearing_bin(float(st.yaw), (px, py), (_gx, _gy)), ng

                goal_fn = _g0_direct
            else:
                def _g0_subgoal(_rgb, st, _gx=gx, _gy=gy, _r=radius, _pl=occ_planner):
                    px, py = float(st.x), float(st.y)
                    speed = math.hypot(float(getattr(st, "vx", 0.0)), float(getattr(st, "vy", 0.0)))
                    return vln.subgoal_bearing_bin(
                        _pl, float(st.yaw), (px, py), (_gx, _gy), speed, _r)

                goal_fn = _g0_subgoal
            goal_fn.uses_oracle_pose = True  # 只有旧 G0 对照使用真值位姿计算方位。

        rgb_tf = (lambda img: np.zeros_like(img)) if blind_rgb else None
        use_arc = bool(getattr(args, "arc_turn", False)) and not collect_mode
        dagger_meta = None
        if args.policy == "direct_dino":
            if collect_mode:
                direct_ep = DirectDinoEpisodePolicy(direct_dino_adapter, supplied_text, rgb_transform=rgb_tf)
                expert = planner_mod.OccAstarTeacher(
                    occ_planner, policy_goal, stop_radius=radius, hold_s=args.hold, clearance=clearance)
                beta = float(getattr(args, "dagger_beta", 0.25))
                policy = DirectDinoDaggerPolicy(direct_ep, expert, beta=beta, rng=rng, occ=occ)
                dagger_meta = {
                    "executed_by": "direct_dino",
                    "dagger_round": int(getattr(args, "dagger_round", 2)),
                    "beta": beta,
                    "student_ckpt": os.path.abspath(args.ckpt),
                    "student_ckpt_sha256": collect_3dgs._sha256(args.ckpt),
                }
            elif student_proc is not None:
                policy = DirectDinoOnboardStudentPolicy(
                    direct_dino_adapter, student_proc, supplied_text,
                    rgb_transform=rgb_tf, arc_turn=use_arc)
            else:
                policy = DirectDinoEpisodePolicy(
                    direct_dino_adapter, supplied_text,
                    rgb_transform=rgb_tf, arc_turn=use_arc)
        elif args.policy == "student":
            if collect_mode:
                expert = planner_mod.OccAstarTeacher(
                    occ_planner, policy_goal, stop_radius=radius, hold_s=args.hold, clearance=clearance)
                beta = float(getattr(args, "dagger_beta", 0.5))
                policy = collect_3dgs.DaggerPolicy(student_proc, expert, beta=beta, rng=rng, goal_fn=goal_fn)
                dagger_meta = {
                    "executed_by": "student",
                    "dagger_round": int(getattr(args, "dagger_round", 1)),
                    "beta": beta,
                    "student_ckpt": os.path.abspath(args.ckpt),
                    "student_ckpt_sha256": collect_3dgs._sha256(args.ckpt),
                }
            else:
                policy = collect_3dgs.StudentAdapter(student_proc, goal_fn=goal_fn, rgb_transform=rgb_tf)
        elif args.policy == "reactive" and grounder_kind in ("vlm", "compass", "locator", "blind_unknown"):
            policy = reactive.ReactiveBearingPolicy(goal_fn)
        elif is_multi_stage:
            policy = collect_3dgs.StudentAdapter(student_proc, goal_fn=goal_fn, rgb_transform=rgb_tf)
        else:
            try:
                policy = make_policy(args.policy, occ_planner, policy_goal, args.hold,
                                     stop_radius=radius, clearance=clearance)
            except TypeError:
                policy = make_policy(args.policy, occ_planner, policy_goal, args.hold, stop_radius=radius)
        try:
            man, err = collect_3dgs.run_episode(
                scene, ep_dir, renderer, occ, params, policy, steps, args.hold,
                split=identity["split"], seed=ep["seed"], episode_id=n,
                stop_on_collision=not collect_mode,
                truncate_on_collision=collect_mode,
                identity=identity,
                split_policy=None if collect_mode else "diag-vln-eval",
                dynamics="cf_sitl",
                dynamics_path=getattr(args, "dynamics_params", None),
                save_depth=bool(getattr(args, "save_depth", False)),
                save_rgb=(collect_mode or n < args.videos),
                dagger=dagger_meta,
                stop_on_request=args.stop_mode == "explicit",
                stop_after_safe=vln.STOP_STREAK if args.stop_mode == "legacy-safe" else None)
            episode_error = err or man.get("error")
            validity = man.get("validity", {})
            if not episode_error and not (validity.get("physics_verified") and validity.get("camera_verified")):
                episode_error = f"无效仿真观测: validity={validity}, dynamics_anomaly={man.get('dynamics_anomaly')}"
            action_path = os.path.join(ep_dir, "actions.jsonl")
            actions = _read_jsonl(action_path) if not episode_error or os.path.isfile(action_path) else []
            if getattr(policy, "adapter", None) is not None and policy.adapter.trace is not None:
                collect_3dgs._write_jsonl(os.path.join(ep_dir, "direct_dino_trace.jsonl"),
                                           policy.adapter.trace)
            if getattr(goal_fn, "trace", None):
                _write_grounding_trace(ep_dir, goal_fn.trace, actions)
            if episode_error:
                raise RuntimeError(episode_error)
            oracle = _read_jsonl(os.path.join(ep_dir, "oracle.jsonl"))
            if not actions or len(actions) != len(oracle):
                raise ValueError("动作与位姿记录必须非空、长度一致")
            # p 包含第一步运动，l 也必须从同一个动作前位姿开始。
            if ep.get("manual_demo"):
                m = _manual_demo_metrics(actions, oracle, man)
            else:
                start = {**actions[0]["pose_before"], "yaw_deg": actions[0].get("yaw_before", 0.0)}
                route_scene = dict(scene, waypoint=evaluation_goal)
                # 多阶段示范长度不等于依次进入目标圈的最短距离。
                shortest = (None if is_multi_stage else
                            route_shortest_path_m(occ_planner, [{"pose_gt": start}] + oracle, route_scene))
                m = vln.episode_metrics(actions, oracle, evaluation_goal, radius, man["stopped_by_agent"],
                                        shortest, ref_path=(ep.get("ref_path") or ref_paths.get(ep["route_index"])),
                                        stage_goals=([stage["waypoint"] for stage in ep["stage_waypoints"]]
                                                     if is_multi_stage else None))
            if is_multi_stage:
                m["stage_reached"] = m["stage_reached_count"]
                m["stage_ordered_complete"] = m["stage_reached_count"] == m["stage_count"]
                m["stage_names"] = [stage.get("goal_object") for stage in ep["stage_waypoints"]]
            supplied_metrics = None
            if supplied_goal_waypoint is not None:
                supplied_scene = dict(scene, waypoint=supplied_goal_waypoint)
                supplied_stages = instruction_ep.get("stage_waypoints") if is_multi_stage else None
                supplied_shortest = (None if is_multi_stage else
                                     route_shortest_path_m(occ_planner, [{"pose_gt": start}] + oracle,
                                                           supplied_scene))
                supplied_metrics = vln.episode_metrics(
                    actions, oracle, supplied_goal_waypoint, radius, man["stopped_by_agent"],
                    supplied_shortest,
                    ref_path=(instruction_ep.get("ref_path") or
                              ref_paths.get(instruction_ep["route_index"])),
                    stage_goals=([stage["waypoint"] for stage in supplied_stages]
                                 if supplied_stages else None))
            target_metrics = None
            if grounding is not None:
                target_scene = dict(scene, waypoint=policy_goal)
                target_shortest = route_shortest_path_m(
                    occ_planner, [{"pose_gt": start}] + oracle, target_scene)
                target_metrics = vln.episode_metrics(
                    actions, oracle, policy_goal, radius, man["stopped_by_agent"], target_shortest)
        except Exception as e:  # noqa: BLE001 - 一集崩了记下来接着跑，报告里单列
            failures.append({**ep, **supplied_goal_record, "scene": scene["name"], "dir": ep_dir,
                             **({"grounding": grounding} if grounding is not None else {}),
                             "error": f"{type(e).__name__}: {e}"})
            continue
        row = {**ep, "supplied_text": supplied_text,
               "supplied_instruction_key": supplied_key, "counterfactual": cf_mode,
               "camera": camera, "reach_radius_m": radius,
               **supplied_goal_record,
               "scene": scene["name"], **m, "error": err, "dir": ep_dir,
               "terminal_reason": man.get("terminal_reason")}
        if grounder_kind == "locator":
            row.update(goal_fn.selection)
            row["chosen_goal"] = "/".join(locator.goal["objects"]) if locator.goal else None
        if supplied_metrics is not None:
            row.update({f"supplied_goal_{key}": value for key, value in supplied_metrics.items()})
            if cf_mode == "swap" and not is_multi_stage:
                # 两套单阶段评分都使用同一场景的水平成功半径；双目标实际成功可读两套 success。
                separation = math.hypot(evaluation_goal["x"] - supplied_goal_waypoint["x"],
                                        evaluation_goal["y"] - supplied_goal_waypoint["y"])
                row["swap_goal_separation_m"] = separation
                row["swap_goal_disks_overlap"] = separation <= 2 * radius
        if vlm_tracker is not None:
            lats = [entry["latency_ms"] for entry in vlm_tracker.trace if entry["vlm_called"]]
            row["vlm_calls"] = len(lats)
            row["vlm_latency_ms_p50"] = collect_3dgs._percentile(lats, 50)
            row["vlm_latency_ms_p95"] = collect_3dgs._percentile(lats, 95)
        if grounding is not None:
            row["grounding"] = grounding
            row.update({f"target_{key}": value for key, value in target_metrics.items()})
        rows.append(row)
        wrong_goal = grounding is not None and grounding.get("correct") is False
        result_metrics = supplied_metrics if cf_mode == "swap" and supplied_metrics is not None else m
        if ep.get("manual_demo"):
            badge = ("COLLISION | unscored manual demo" if m["collision"] else
                     "AGENT STOP | unscored manual demo" if m["stopped"] else
                     "NO STOP | unscored manual demo")
        else:
            badge = video_mod.navigation_result(result_metrics, empty=video_mod.empty_instruction(scene["vln"]),
                                                wrong_goal=wrong_goal)
        print(f"[{scene['name']} {n + 1}/{len(eps)}] {badge:24s} {ep['type']:22s} {supplied_text}", file=sys.stderr)
        if n < args.videos:
            try:
                source = "mapless RGB" if args.policy == "direct_dino" and not collect_mode else grounder_kind
                video = video_mod.compose_views_video(
                    ep_dir, scene, renderer, params.camera_mount, occ,
                    title=f"{args.policy} | {source} | {scene['name']} | {ep['type']}", result=badge,
                    instruction=f"\"{supplied_text}\"",
                    pred_goal=policy_goal if grounding is not None else None,
                    goal_visible=not ep.get("manual_demo", False),
                    log=lambda msg: print(msg, file=sys.stderr))
                row["video"] = os.path.relpath(video["video"], args.out)
                row["video_metadata"] = {key: value for key, value in video.items() if key != "video"}
            except Exception as e:  # noqa: BLE001 - 录像是诊断产物，失败不能丢掉已完成的评测
                row["video_error"] = f"{type(e).__name__}: {e}"
                print(f"[{scene['name']} {n + 1}/{len(eps)}] 录像失败: {row['video_error']}", file=sys.stderr)
    return rows, failures


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scene", action="append", required=True, help="SAGE-3D / Wanderland 导入的 scene.json，可给多个")
    p.add_argument("--direct-dino-trace", action="store_true",
                   help="开启 direct_dino 逐步诊断日志（仅存 token 哈希，不写原始指令文本）")
    p.add_argument("--policy", choices=("teacher", "reactive", "forward", "student", "direct_dino"), required=True,
                   help="teacher/reactive/forward/student 或端到端 direct_dino 策略")
    p.add_argument("--ckpt", default=None, help="student 或 direct_dino 权重文件")
    p.add_argument("--onboard-student-ckpt", default=None,
                   help="direct_dino 双层机载模式（路线 A）底层 46K 双帧深度局控权重；缺省按模型 config.use_onboard_student 自动启用")
    p.add_argument("--infer-bin", default=None, help="uavrgb_infer 二进制路径（缺省读 build/check/uavrgb_infer）")
    p.add_argument("--collect", action="store_true", help="采集正式训练/DAgger 数据集（split_policy=None，撞后截断不拒收）")
    p.add_argument("--save-depth", action="store_true", help="采集时落盘渲染深度图供 --depth-aux 训练")
    p.add_argument("--dagger-beta", type=float, default=0.5, help="--policy student --collect 时的教师接管概率 β")
    p.add_argument("--dagger-round", type=int, default=1, help="DAgger 轮次编号")
    p.add_argument("--grounder", choices=("none", "lexical", "phrase", "vlm", "compass", "locator", "blind_unknown"),
                   default="none",
                   help="lexical/phrase：目录检索；vlm：零样本视觉语言模型（1 Hz）；compass：训练好的罗盘（每步）；"
                        "locator：在场地图像库里定位再查测地场（每步）；blind_unknown：方位恒置 UNKNOWN(8) 消融")
    p.add_argument("--locator-data", default=None,
                   help="--grounder locator 的图像库：tools/make_compass_data.py 的数据集目录（已跑过 proto.compass features）")
    p.add_argument("--locator-goal", choices=("instruction", "true"), default="instruction",
                   help="定位器飞向哪个目标：instruction = 按指令选；true = 消融，直接给真目标坐标，只量定位这一半")
    p.add_argument("--locator-no-odometry", action="store_true",
                   help="消融：定位器不做航位推算，每帧只信检索到的最像的那一张")
    p.add_argument("--locator-near-radius", type=float, default=0.7,
                   help="定位器判断到达的半径（米，默认 0.7）")
    p.add_argument("--locator-near-hold", type=int, default=1,
                   help="定位器连续多少步判为到达后才告诉学生（默认 1）")
    p.add_argument("--locator-abstain-margin", type=float, default=0.0,
                   help="选目标时前两名的概率差小于此值，则本集不给方位和到达信号（默认 0，关闭）")
    p.add_argument("--locator-text-match", action="store_true",
                   help="选目标加入终点短语与目标物体名匹配（proto/goal_phrase.py，X3-C）；只读指令与目标表")
    p.add_argument("--locator-goal-llm", default=None,
                   help="选目标改用本地语言模型（proto/goal_llm.py，X3-D），给模型目录，如 "
                        "/root/rivermind-fs/data/Drone-PUR/models/UAV-PUR-4B；每集起飞时调一次，常驻约 8.3 GiB 显存；"
                        "与 --locator-text-match 互斥；缺省不用")
    p.add_argument("--locator-pose-net", default=None,
                   help="定位改用 proto/pose_net.py 训出的小网络（机上跑得动的路线），不查图像库。"
                        "填权重路径，{scene} 处换成场景名，如 <目录>/{scene}/pose_net_w16.pt")
    p.add_argument("--compass-ckpt", default=None,
                   help="--grounder compass 的权重（proto.compass train 的产物）；要用带 transformers 的 vlm-venv 解释器跑")
    p.add_argument("--compass-near-prob", type=float, default=0.9,
                   help="罗盘的到达概率过这个门限才算到了。0.5 时报到达的帧只有三成真在 1 m 内（eval.json 的 near_precision_at_0.5），"
                        "0.9 时过半")
    p.add_argument("--g0-mode", choices=("subgoal", "direct"), default="subgoal",
                   help="G0 特权方位来源：subgoal=占据 A* 局部绕障子目标；direct=纯直线欧氏终点方位（S1-PureDirect 剥离机载视觉绕障）")
    p.add_argument("--vlm-model", default=None, help="--grounder vlm 的模型路径（默认 UAV-PUR-4B）")
    p.add_argument("--vlm-every", type=int, default=2, help="VLM 更新步间隔（hold=0.5s 时 2 步 = 1 Hz）")
    p.add_argument("--vlm-history-frames", type=int, choices=(1, 4), default=1,
                   help="每次视觉定位输入的连续决策帧数；4 用于与默认单帧做配对对照")
    p.add_argument("--counterfactual", choices=("correct", "swap", "zero"), default="correct",
                   help="语言反事实模式：correct=原指令，swap=从同场景完整候选池换为同条件异目标指令，zero=空指令")
    p.add_argument("--blind-rgb", action="store_true", help="将喂给策略的图像全置黑（排除复读机/纯条件捷径）")
    p.add_argument("--level-horizon", action="store_true",
                   help="启用基于机载 IMU 姿态的双轴电子云台消抖（消除加减速急停点头与横滚视觉抖动）")
    p.add_argument("--arc-turn", action="store_true",
                   help="开阔走廊轻度转向时下发 CF_EXEC_ARC_LEFT/RIGHT 协调弧线平滑转弯指令")
    p.add_argument("--collision-model", choices=collision_mod.COLLISION_MODELS, default="v1",
                   help="碰撞代理口径：v1=兼容旧平面栅格缺省；v2=圆柱机体包络+cf_sitl逐段折线扫掠精确碰撞")
    p.add_argument("--catalog", action="append", default=None,
                   help="--grounder lexical/phrase 时必填，每场景一个 uavrgb.vln_landmark_catalog.v1 JSON；可重复")
    p.add_argument("--teacher-clearance", choices=planner_mod.CLEARANCE_MODES, default="ray",
                   help="teacher 净空与防抖模式：ray（默认基线）/ swept（hold=1.0）/ braking（速度感知刹停+转向滞回 v5）")
    p.add_argument("--dynamics-params", default=None,
                   help="动力学参数 JSON（默认 sim/dynamics/e1_mini.json；>30m 长航线传满电 e1_mini_soc100.json）")
    p.add_argument("--out", required=True)
    p.add_argument("--hold", type=float, default=0.5, help="每步动作窗口（秒）")
    p.add_argument("--stop-mode", choices=("explicit", "legacy-safe"), default="explicit",
                   help="explicit：独立 STOP 意图，执行一个 SAFE 窗口后判分；legacy-safe：仅复现 v2 连续三步 SAFE")
    p.add_argument("--split", action="append", default=None,
                   help="只取这些 SAGE split（train / test_Instruction_Unseen / test_Trajectory_Unseen / test_Scene_Unseen）")
    p.add_argument("--all-instructions", action="store_true", help="每条航线的每句指令都跑（缺省每条航线一句）")
    p.add_argument("--limit", type=int, default=0, help="每个场景最多跑几集（0 = 不限）；截断全部指令时按航线轮取")
    p.add_argument("--skip", type=int, default=0,
                   help="每个场景先跳过前几条航线再取 --limit 集；用来避开学生练过的航线。不能和 --all-instructions 同用")
    p.add_argument("--videos", type=int, default=0, help="每个场景前几集合成带指令横幅的四格视频")
    p.add_argument("--width", type=int, default=None,
                   help="显式相机宽度（与 --height 同给且必须相等；新主线原生正方形，如 640；缺省沿用 scene.camera.width）")
    p.add_argument("--height", type=int, default=None,
                   help="显式相机高度（与 --width 同给且必须相等；缺省沿用 scene.camera.height）")
    p.add_argument("--seed", type=int, default=0, help="仿真噪声种子，v3 同起点任务的两侧共用")
    p.add_argument("--instruction-seed", type=int, help="独立控制句式轮换，省略时兼容旧命令，跟随 --seed")
    p.add_argument("--instruction", default=None,
                   help="自由输入一句指令。无图使用 direct_dino，旧对照使用 vlm/locator 配合 reactive/student")
    p.add_argument("--spawn", type=float, nargs=3, metavar=("X", "Y", "Z"),
                   help="自由指令模式的起飞位置，使用 scene nav 坐标；缺省使用 scene 顶层 spawn")
    p.add_argument("--spawn-yaw-deg", type=float,
                   help="自由指令模式的机头朝向（nav 坐标系角度，+x 为 0°，逆时针为正）")
    p.add_argument("--manual-steps", type=int, default=None,
                   help="自由指令模式的飞行步数上限，缺省使用场景设置")
    args = p.parse_args(argv)
    if (args.width is None) != (args.height is None):
        p.error("--width 与 --height 必须同时给出（或都不给，沿用 scene.camera）")
    if args.width is not None:
        if args.width <= 0 or args.height <= 0:
            p.error(f"--width/--height 必须是正整数，得到 {args.width}x{args.height}")
        if args.width != args.height:
            p.error(f"显式相机是新主线原生正方形入口（fx=fy、cx=cy），必须是正方形，"
                    f"得到 {args.width}x{args.height}；旧 4:3 基线不要传这两个开关")
    if args.direct_dino_trace and args.policy != "direct_dino":
        p.error("--direct-dino-trace only applies to --policy direct_dino")
    if args.policy == "direct_dino":
        if not (math.isfinite(args.hold) and args.hold > 0):
            p.error("direct_dino requires a finite positive --hold")
        if not args.ckpt or not os.path.isfile(args.ckpt):
            p.error("--policy direct_dino 必须提供存在的 --ckpt")
        if args.grounder != "none":
            p.error("direct_dino requires grounder=none")
        if args.collect and args.counterfactual != "correct":
            p.error("direct_dino --collect requires --counterfactual correct")
        if args.stop_mode != "explicit":
            p.error("direct_dino requires --stop-mode explicit")
        args.width = args.width or 640
        args.height = args.height or 640
        if args.width != args.height:
            p.error("direct_dino requires square RGB camera resolution")
    use_grounder = args.grounder in ("lexical", "phrase")
    if args.policy == "student" and (not args.ckpt or not os.path.isfile(args.ckpt)):
        p.error("--policy student 必须提供存在的 --ckpt")
    if use_grounder and not args.catalog:
        p.error(f"--grounder {args.grounder} 必须同时提供 --catalog")
    if args.grounder != "none" and args.policy == "forward":
        p.error(f"forward 不消费目标，不能与 --grounder {args.grounder} 一起使用")
    if args.grounder in ("vlm", "compass", "locator", "blind_unknown") and args.policy == "teacher":
        p.error(f"teacher 读取全局特权坐标，不能与零特权 --grounder {args.grounder} 混用")
    if args.grounder == "compass" and not (args.compass_ckpt and os.path.isfile(args.compass_ckpt)):
        p.error("--grounder compass 必须提供存在的 --compass-ckpt")
    if args.grounder == "locator" and not (args.locator_data and os.path.isdir(args.locator_data)):
        p.error("--grounder locator 必须提供存在的 --locator-data")
    if not (math.isfinite(args.locator_near_radius) and args.locator_near_radius >= 0):
        p.error("--locator-near-radius 必须是有限非负数")
    if args.locator_near_hold < 1:
        p.error("--locator-near-hold 必须至少为 1")
    if not (0 <= args.locator_abstain_margin <= 1):
        p.error("--locator-abstain-margin 必须在 [0, 1] 内")
    if args.locator_pose_net and args.grounder != "locator":
        p.error("--locator-pose-net 只用于 --grounder locator")
    if args.locator_goal_llm and not (args.grounder == "locator" and os.path.isdir(args.locator_goal_llm)):
        p.error("--locator-goal-llm 只用于 --grounder locator，且必须是存在的模型目录")
    if args.locator_text_match and args.grounder != "locator":
        p.error("--locator-text-match 只用于 --grounder locator")
    if args.locator_text_match and args.locator_goal_llm:
        p.error("--locator-text-match 和 --locator-goal-llm 不能同时开启")
    if args.locator_goal == "true" and (args.locator_goal_llm or args.locator_text_match):
        p.error("--locator-goal true 会绕过语言打分，不能与 X3-C/D 组合")
    if args.locator_goal == "true" and args.counterfactual != "correct":
        p.error("--locator-goal true 是「真目标坐标只量定位」的消融，只能配 --counterfactual correct；"
                "和 swap/zero 组合会把原航线的真目标喂给换了指令的臂，指标会反过来")

    if args.teacher_clearance != "ray" and args.policy != "teacher" and not (
            args.policy in ("student", "direct_dino") and args.collect):
        p.error(f"--teacher-clearance {args.teacher_clearance} 仅适用于 --policy teacher 或 student/direct_dino --collect")
    if not (math.isfinite(args.hold) and args.hold > 0):
        p.error("--hold 必须是正数")
    if args.limit < 0 or args.videos < 0 or args.skip < 0:
        p.error("--limit / --videos / --skip 不能为负数")
    if args.skip and args.all_instructions:
        p.error("--skip 按航线跳过，不能和 --all-instructions 同用")
    if args.instruction is not None:
        if not args.instruction.strip():
            p.error("--instruction 不能为空")
        if len(args.scene) != 1:
            p.error("--instruction 自由演示模式只接受一个 --scene")
        if args.policy == "direct_dino" and (args.level_horizon or args.arc_turn):
            p.error("单目自由飞行只使用原始 RGB 和四种动作，请关闭 --level-horizon 和 --arc-turn")
        grounded = args.grounder in ("vlm", "locator") and args.policy in ("reactive", "student")
        if args.policy != "direct_dino" and not grounded:
            p.error("--instruction 需要 direct_dino，或 vlm/locator 配合 reactive/student")
        if args.locator_goal == "true":
            p.error("--instruction 没有标注终点，不能传 --locator-goal true")
        if args.counterfactual != "correct" or args.collect or args.stop_mode != "explicit":
            p.error("--instruction 需要 correct 指令、评测模式和 --stop-mode explicit")
        if args.split or args.all_instructions or args.limit or args.skip or args.instruction_seed is not None:
            p.error("--instruction 与数据集筛选或句式轮换参数不兼容")
        if args.spawn is not None and not all(math.isfinite(value) for value in args.spawn):
            p.error("--spawn 的 X/Y/Z 必须是有限数")
        if args.spawn_yaw_deg is not None and not math.isfinite(args.spawn_yaw_deg):
            p.error("--spawn-yaw-deg 必须是有限数")
        if args.manual_steps is not None and args.manual_steps < 1:
            p.error("--manual-steps 必须大于 0")
    elif args.spawn is not None:
        p.error("--spawn 只能与 --instruction 一起使用")
    elif args.manual_steps is not None:
        p.error("--manual-steps 只能与 --instruction 一起使用")
    elif args.spawn_yaw_deg is not None:
        p.error("--spawn-yaw-deg 只能与 --instruction 一起使用")
    if os.path.isdir(args.out) and os.listdir(args.out):
        p.error(f"--out {args.out} 不是空目录")
    os.makedirs(args.out, exist_ok=True)
    params = CfSitlParams.from_json(args.dynamics_params)
    started = time.monotonic()
    rows, failures = [], []
    lexical_grounder = None
    if args.grounder == "lexical":
        lexical_grounder = grounder_mod.LexicalGrounder()
    elif args.grounder == "phrase":
        lexical_grounder = grounder_mod.RelationPhraseGrounder()
    catalogs = {}
    if lexical_grounder is not None:
        for catalog_path in args.catalog:
            with open(catalog_path, encoding="utf-8") as f:
                catalog_doc = json.load(f)
            scene_name = catalog_doc.get("scene") if isinstance(catalog_doc, dict) else None
            if not isinstance(scene_name, str) or not scene_name.strip():
                p.error(f"{catalog_path}: 地标目录缺少 scene")
            if scene_name in catalogs:
                p.error(f"重复的场景地标目录: {scene_name}")
            catalogs[scene_name] = catalog_path
        requested_names = {scene_mod.load_scene(path)["name"] for path in args.scene}
        unused = sorted(set(catalogs) - requested_names)
        if unused:
            p.error("未被 --scene 使用的 --catalog: " + ", ".join(unused))
    vlm_grounder = None
    compass = None
    locator = None
    student_proc = None
    ckpt_sha256 = None
    plans = {}
    requests = []
    preflight = {}
    if args.counterfactual == "swap":
        for path in args.scene:
            plans[path] = _scene_requests(path, args)
            scene, requested, partners, pool_size = plans[path]
            rejected = [{"key": ep["key"], "reason": "no_compatible_swap_partner"}
                        for ep in requested if ep["key"] not in partners]
            preflight[scene["name"]] = {"n_candidates": pool_size, "n_requested": len(requested),
                                        "n_pairable": len(partners), "n_rejected": len(rejected),
                                        "pairs": {key: ep["key"] for key, ep in partners.items()},
                                        "rejected": rejected}
    needs_policy = args.counterfactual != "swap" or any(s["n_pairable"] for s in preflight.values())
    direct_dino_adapter = None
    try:
        if needs_policy and args.policy == "direct_dino":
            import torch
            if not torch.cuda.is_available():
                p.error("direct_dino requires CUDA; CPU fallback is disabled")
            free_bytes, _total_bytes = torch.cuda.mem_get_info()
            if free_bytes < 2 * 1024 ** 3:
                p.error(f"direct_dino requires 2 GiB free VRAM before model load; found {free_bytes // 1024 ** 2} MiB")
            from proto.direct_vln import load_policy_from_checkpoint
            from proto.direct_dino_adapter import DirectDinoAdapter
            ckpt_sha256 = collect_3dgs._sha256(args.ckpt)
            direct_model, _checkpoint = load_policy_from_checkpoint(args.ckpt, device="cuda", map_location="cpu")
            direct_dino_adapter = DirectDinoAdapter(
                direct_model,
                trace_enabled=args.direct_dino_trace,
                allow_empty_instruction=(args.counterfactual == "zero"),
            )
            want_onboard = bool(args.onboard_student_ckpt) or (
                bool(getattr(direct_model.config, "use_onboard_student", False)) and not args.collect
            )
            if want_onboard:
                stu_ckpt = args.onboard_student_ckpt or DEFAULT_ONBOARD_STUDENT_CKPT
                if not os.path.isfile(stu_ckpt):
                    p.error(f"机载底层局控权重不存在: {stu_ckpt}")
                sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
                import student as student_mod
                import nav_cond
                student_proc = student_mod.StudentPolicy(stu_ckpt, infer_bin=args.infer_bin)
                if student_proc.prev_dim != nav_cond.VLN_NAV_DIM:
                    p.error(f"onboard student 需要 prev_dim=15 的 VLN_NAV 权重，收到 prev_dim={student_proc.prev_dim}")
        if needs_policy and args.policy == "student":
            sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
            import student as student_mod
            import nav_cond
            ckpt_sha256 = collect_3dgs._sha256(args.ckpt)
            student_proc = student_mod.StudentPolicy(args.ckpt, infer_bin=args.infer_bin)
            if args.grounder in ("vlm", "compass", "locator") and student_proc.prev_dim != nav_cond.VLN_NAV_DIM:
                p.error(f"--grounder {args.grounder} 给学生的是方位条件，需要 prev_dim=15 的 VLN_NAV checkpoint")
        if needs_policy and args.grounder == "vlm" and args.counterfactual != "zero":
            vlm_grounder = grounder_mod.VisualLanguageGrounder(model_path=args.vlm_model)
        # 罗盘和定位器是 PyTorch 原型，只在用到时导入；主线其余部分不依赖 proto/。
        if needs_policy and args.grounder == "compass":
            compass = importlib.import_module("proto.compass").Compass(args.compass_ckpt)
        if needs_policy and args.grounder == "locator":
            locator = importlib.import_module("proto.locator").Locator(
                args.locator_data, odometry=not args.locator_no_odometry, pose_net_path=args.locator_pose_net,
                hold_s=args.hold, near_radius_m=args.locator_near_radius, abstain_margin=args.locator_abstain_margin,
                goal_text_match=args.locator_text_match, goal_llm_dir=args.locator_goal_llm,
                manual=args.instruction is not None)
        for path in args.scene:
            scene_catalog, catalog_path = None, None
            if lexical_grounder is not None:
                scene_name = scene_mod.load_scene(path)["name"]
                catalog_path = catalogs.get(scene_name)
                if catalog_path is None:
                    p.error(f"场景 {scene_name} 缺少对应 --catalog 文件")
                _require_external_catalog(catalog_path, path)
                scene_catalog = grounder_mod.load_catalog(catalog_path, scene_name=scene_name, scene_path=path)
            r, f = run_scene(path, args, params, lexical_grounder=lexical_grounder,
                             catalog=scene_catalog, catalog_path=catalog_path,
                             vlm_grounder=vlm_grounder, student_proc=student_proc, prepared=plans.get(path),
                             compass=compass, locator=locator, direct_dino_adapter=direct_dino_adapter, requests=requests)
            rows += r
            failures += f
    finally:
        if student_proc is not None:
            student_proc.close()
        if vlm_grounder is not None:
            vlm_grounder.close()
    if not rows and not failures:
        p.error("没有选中任何 VLN 集，请检查场景、--split 和指令数据")
    with open(os.path.join(args.out, "episodes.jsonl"), "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    vlm_lats = [r["vlm_latency_ms_p50"] for r in rows if r.get("vlm_latency_ms_p50") is not None]
    manual_demo = args.instruction is not None
    score_fields = ("success", "oracle_success", "spl", "ndtw", "sdtw", "ne_m", "collision", "stopped")
    supplied_rows = [{key: r["supplied_goal_" + key] for key in score_fields}
                     for r in rows if "supplied_goal_success" in r]
    paired_supplied = None
    if args.counterfactual == "swap":
        matched_failures = [f for f in failures if f["key"] in preflight[f["scene"]]["pairs"]]
        paired_supplied = vln.summarize(supplied_rows, matched_failures)
    cameras = []
    for row in rows:
        camera = row.get("camera")
        if camera is not None and camera not in cameras:
            cameras.append(camera)
    base_mver = METRIC_VERSION if args.stop_mode == "explicit" else "3dgs.vln.v2"
    full_mver = base_mver + "+coll.v2" if args.collision_model == "v2" else base_mver
    report = {"metric_version": full_mver,
              "collision_model": args.collision_model,
              "level_horizon": bool(args.level_horizon),
              "arc_turn": bool(args.arc_turn),
              "stage_metric_version": "sage.multi_stage.v1",
              "policy": args.policy, "ckpt": args.ckpt,
              "ckpt_sha256": ckpt_sha256,
              "seed": args.seed, "instruction_seed": None if manual_demo else _instruction_seed(args),
              "requests": requests, "collect": bool(args.collect),
              "teacher_clearance": args.teacher_clearance,
              "counterfactual": args.counterfactual, "blind_rgb": bool(args.blind_rgb),
              "hold_s": args.hold, "stop_mode": args.stop_mode,
              "stop_streak": vln.STOP_STREAK if args.stop_mode == "legacy-safe" else None,
              "dynamics": "cf_sitl", "dynamics_profile": params.profile(),
              # 与 episode 行同源；单场景同分辨率写一个 dict，多场景不同分辨率写 list。
              "camera": (cameras[0] if len(cameras) == 1 else (cameras or None)),
              "scenes": args.scene, "split_filter": args.split, "all_instructions": args.all_instructions,
              "routes_skipped": args.skip,
              "grounder": args.grounder, "g0_mode": None if args.policy == "direct_dino" else args.g0_mode,
              "locator_data": args.locator_data,
              "locator_maps": {name: site.map_source for name, site in locator.sites.items()} if locator else None,
              "locator_protocol": "train25.v1" if args.grounder == "locator" else None,
              "locator_near_radius": args.locator_near_radius if args.grounder == "locator" else None,
              "locator_near_hold": args.locator_near_hold if args.grounder == "locator" else None,
              "locator_abstain_margin": args.locator_abstain_margin if args.grounder == "locator" else None,
              "locator_goal": args.locator_goal if args.grounder == "locator" else None,
              "locator_odometry": not args.locator_no_odometry if args.grounder == "locator" else None,
              "locator_text_match": bool(args.locator_text_match) if args.grounder == "locator" else None,
              "locator_goal_llm": args.locator_goal_llm if args.grounder == "locator" else None,
              "locator_pose_net": args.locator_pose_net,
              "compass_ckpt": args.compass_ckpt,
              "compass_near_prob": args.compass_near_prob if args.grounder == "compass" else None,
              "compass_ckpt_sha256": collect_3dgs._sha256(args.compass_ckpt) if args.compass_ckpt else None,
              "vlm_history_frames": args.vlm_history_frames if args.grounder == "vlm" else None,
              "vlm_every": args.vlm_every if args.grounder == "vlm" else None,
              "active_bearing_source": _active_bearing_source(args),
              "catalog": args.catalog,
              "vlm_latency_ms": ({"p50_median": collect_3dgs._percentile(vlm_lats, 50),
                                  "p50_max": max(vlm_lats)} if vlm_lats else None),
              "manual_demo": manual_demo,
              "overall_metric_scope": ("manual_unscored" if manual_demo else
                                       "route_waypoint_proxy" if use_grounder else "scene_route_waypoint"),
              "overall_goal_scope": "original_episode_goal",
              "overall": None if manual_demo else vln.summarize(rows, failures),
              "stage_metrics": None if manual_demo else vln.summarize_stages(rows, failures),
              "by_type": {} if manual_demo else vln.summarize_by(rows, "type", failures),
              "by_split": {} if manual_demo else vln.summarize_by(rows, "split", failures),
              "by_scene": {} if manual_demo else vln.summarize_by(rows, "scene", failures),
              "swap_pair_preflight": preflight if args.counterfactual == "swap" else None,
              "grounding": (_grounding_summary(rows, failures) if use_grounder and not manual_demo else None),
              "supplied_goal_metric_scope": "instruction_episode_waypoint",
              "supplied_goal_metrics": (None if manual_demo or args.counterfactual == "zero"
                                        else vln.summarize(supplied_rows, failures)),
              "paired_supplied_goal_metrics": paired_supplied,
              "target_goal_metrics": (vln.summarize([
                  {"success": r["target_success"], "oracle_success": r["target_oracle_success"],
                   "spl": r["target_spl"], "ne_m": r["target_ne_m"],
                   "collision": r["collision"], "stopped": r["stopped"]} for r in rows
                  if "target_success" in r], failures) if use_grounder and not manual_demo else None),
              "failures": failures, "wall_s": round(time.monotonic() - started, 1)}
    with open(os.path.join(args.out, "vln_eval.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps((rows or failures)[0] if manual_demo else report["overall"], ensure_ascii=False))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
