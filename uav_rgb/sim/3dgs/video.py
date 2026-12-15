#!/usr/bin/env python3
"""3DGS 回合帧 -> 视频：compose_rgb_video 只拼 onboard RGB；compose_views_video 给 cf_sitl
采集集（trace.jsonl）渲染 跟随 | 顶视 / 机载 | 状态面板 的 1280×720 四格画面，版式与 Gazebo
录像（sim/tools/record_views.py）同一份：sim/tools/view_layout.py。不依赖 Gazebo。

三视角 CLI（从仓库根，3dgs-venv）：
  python -m sim.3dgs.video --scene <scene.json> --ep <ep_dir> [<ep_dir> ...]   # 每集写 <ep_dir>/views.mp4 + views_key_*.png
  python -m sim.3dgs.video --scene ... --ep ... --out-name views_v2.mp4 --video-quality high   # 重合成旧集：不覆盖采集时的产物
画质档（--video-quality / 环境变量 UAVRGB_VIDEO_QUALITY）见 sim/tools/view_layout.VIDEO_QUALITY；.mp4 由 ffmpeg libx264
编码（imageio-ffmpeg 自带，见 tools/requirements.txt），没有 ffmpeg 回退 cv2 mp4v 并打日志；.webm 仍走 cv2 VP8。
"""
import glob
import hashlib
import importlib
import json
import math
import os
import sys

import numpy as np

# 既能 `python -m sim.3dgs.video` 也能 `python sim/3dgs/video.py` 跑自检（包名含 3dgs，只能 importlib）。
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
_TOOLS = os.path.join(_ROOT, "sim", "tools")
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)
scene_mod = importlib.import_module("sim.3dgs.scene")
planner_mod = importlib.import_module("sim.3dgs.planner")
doorway_video = importlib.import_module("sim.3dgs.doorway_video")
import e1_body  # noqa: E402 - E1 机体部件表 + 着色投影 / 顶视图标，与 Gazebo 顶视同一份
import view_layout as vl  # noqa: E402 - 与 record_views 共用的 1280×720 版式

# ---------------------------------------------------------------- 三视角视频配置（改这里）
VIEW_FPS = 10.0        # 按 trace 时间采样，hold 不是 0.1 s 的整数倍时也保持播放速度
FOLLOW_BACK_M = 1.1    # 跟随机位：机体后方 1.1 m、上方 0.3 m，俯角 atan(0.3/1.1)=15°，机体在画面中心偏下。
FOLLOW_UP_M = 0.3      #   §6.1 要求原生 640 宽跟随格里机体 ≥ 80 px：60° HFOV 下 f = 320/tan30° ≈ 554 px，
#                          0.172 m 宽的机体在 1.5 m 处只有 63 px（brief 建议值不够），1.1 m 处 ≈ 90 px（后保护罩斜距 1.06 m）。
#                          Callinstrasse 是行人高度拍的重建，机位高于约 2.6 m 就被天空壳/漂浮高斯糊住，所以只抬 0.3 m
FOLLOW_BACK_STEPS_M = (FOLLOW_BACK_M, 0.8, 0.55, 0.3)   # 机位与机体之间隔着墙时依次拉近；室内贴墙飞时 1.1 m 外常在墙里，整格灰白
FOLLOW_ZOOM_MPS = 0.4  # 只限制机位相对机体的收放速度。
FOLLOW_YAW_TAU_S = 0.6  # 跟随机位偏航的一阶低通：原地转向（34°/s 起停）时镜头慢半拍跟上，背景不再一顿一顿地甩；
#                          机位始终在机体正后方（按平滑后的偏航），机体仍在画面中心；只改 FOLLOW 格。
TOP_MARGIN_M = 3.0     # 顶视用占据代理 2D 地图（3DGS 从上往下渲染全是漂浮物，4–20 m 高都试过）：
#                          地图窗口 = spawn–waypoint 包围盒各向外扩 3 m，到达半径 2 m 圈和两侧建筑都在图里
HOLD_END_S = 1.5       # 结尾定格秒数（写 SUCCESS/COLLISION 大字），与 record_views.compose 默认一致，短片里结果停得住
KEYFRAMES = 4          # 关键帧 PNG：首、1/3、2/3、末（末 = 定格帧，带结果字），预览用
# 跟随格按实际姿态投影 e1_body.PARTS 的 23 件部件，保留横滚和俯仰。
# 顶视地图配色：中灰底 + 深灰占据，白字黑边标签在上面读得出；轨迹黄与 Gazebo 顶视 trail 同色。
MAP_BG, MAP_GRID, MAP_OCC = (150, 150, 150), (168, 168, 168), (55, 55, 55)
MAP_TRAIL, MAP_GOAL, MAP_PRED_GOAL, MAP_SPAWN = (0, 255, 255), (0, 0, 220), (0, 140, 255), (0, 160, 0)
MAP_SHORTEST, MAP_TOLD = (120, 210, 120), (255, 0, 255)    # 起点到目标的最短路；这一步被告知的方向和它认为的目标位置
TOP_LABEL = "TOP MAP [DIAGNOSTIC/ORACLE] XY occupancy projection"
# 方位桶 0..7 从正前开始逆时针，8 是「不知道」。写进状态面板和顶视图，让人看得出它被告知往哪去。
BEARING_WORDS = ("AHEAD", "FRONT-LEFT", "LEFT", "BACK-LEFT", "BEHIND", "BACK-RIGHT", "RIGHT", "FRONT-RIGHT", "UNKNOWN")


def compose_rgb_video(frames_dir, out_path, fps=10.0):
    """把 frames_dir/rgb_*.png 按文件名顺序合成视频；返回实际写入的帧数。

    out_path 以 .webm 结尾用 VP8（浏览器可直接播放），否则用 mp4v（浏览器放不了）。
    本机 .venv-tools / 3dgs-venv 的 cv2 都没有 H.264 编码器。
    读不出或尺寸与首帧不同的帧会跳过，所以返回值可能小于 PNG 数。
    """
    import cv2

    paths = sorted(glob.glob(os.path.join(frames_dir, "rgb_*.png")))
    if not paths:
        raise RuntimeError(f"{frames_dir} 没有 rgb_*.png")
    first = cv2.imread(paths[0])
    if first is None:
        raise RuntimeError(f"无法读取 {paths[0]}")
    h, w = first.shape[:2]
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fourcc = "VP80" if str(out_path).lower().endswith(".webm") else "mp4v"
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*fourcc),
                             float(fps), (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"无法创建 {out_path}（fourcc={fourcc}）")
    written = 0
    try:
        for path in paths:
            img = cv2.imread(path)
            if img is None or img.shape[:2] != (h, w):
                continue
            writer.write(img)
            written += 1
    finally:
        writer.release()
    return written


def _banner_mask(text, width, s, max_lines=5, fallback="[See episode_manifest.json for the original instruction]"):
    """指令每集栅格化一次，按像素宽度折行，支持没有空格的指令。"""
    from PIL import Image, ImageDraw, ImageFont

    font_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    if os.path.isfile(font_path):
        font = ImageFont.truetype(font_path, 16 * s, index=2)
    else:
        font = ImageFont.truetype("DejaVuSans.ttf", 16 * s)
        if not text.isascii():
            text = fallback
    max_width = width - 24 * s
    lines, cur = [], ""
    for char in "\n".join(" ".join(line.split()) for line in text.splitlines()):
        if char == "\n":
            lines.append(cur)
            cur = ""
            continue
        if not cur or font.getlength(cur + char) <= max_width:
            cur += char
            continue
        head, space, tail = cur.rpartition(" ")
        lines.append(head if space else cur)
        cur = (tail + char if space else char).lstrip()
    lines.append(cur)
    if len(lines) > max_lines:
        # 保留末尾的目标条件；完整指令仍在 episode manifest。
        head = max(1, max_lines // 2)
        tail = max_lines - head - 1
        lines = lines[:head] + ["[...]"] + (lines[-tail:] if tail else [])
    image = Image.new("L", (width, (20 * len(lines) + 10) * s))
    draw = ImageDraw.Draw(image)
    for i, line in enumerate(lines):
        draw.text((12 * s, (20 * i + 5) * s), line, font=font, fill=255, anchor="lt")
    return np.asarray(image)[:, :, None]


def _banner(cv2, canvas, text, x, y, w, s=1, max_lines=4):
    """旧测试和调用方的兼容入口；内部用支持 Unicode 的位图字形。"""
    banner = _banner_mask(text, w, s, max_lines)
    y0 = y + 32 * s
    roi = canvas[y0:y0 + len(banner), x:x + w]
    roi[:] = np.maximum((roi * 0.35).astype(np.uint8), banner)


def _draw_body(img, pos, quat, cam_view, fov_deg, n2w=None):
    """把 E1 机体（e1_body.PARTS 着色投影 + 红机头线）画到跟随格；返回像素包围盒或 None。

    pos/quat 是 nav 系机体位姿，cam_view 是跟随相机的 world->camera 4x4（含 nav_to_world），
    与渲染用的同一矩阵，所以机体与 3DGS 画面严格同一投影（内参按 img 实际尺寸算）。
    机体在相机后方/过近时不画（e1_body.draw_shaded 跳过 z<=0.05 的面）。
    """
    k = scene_mod.intrinsics(img.shape[1], img.shape[0], fov_deg)
    r_nb = scene_mod._quat_rotmat(quat)
    m = np.eye(4) if n2w is None else np.asarray(n2w, np.float64)
    body_to_nav = np.eye(4)
    body_to_nav[:3, :3], body_to_nav[:3, 3] = r_nb, np.asarray(pos, np.float64)
    import cv2
    return e1_body.draw_shaded(cv2, img, np.asarray(cam_view, np.float64) @ m @ body_to_nav, k)


def _render(renderer, width, height, view=None, pose=None, ssaa=None):
    """渲染一格（任意分辨率，renderer 按宽度算内参、HFOV 不变）并转 BGR。
    ssaa 临时覆盖 renderer.supersample（画质档的 3DGS 超采样）；MockRenderer 没有这个属性就忽略。"""
    import cv2
    old = getattr(renderer, "supersample", None)
    if ssaa is not None and old is not None:
        renderer.supersample = int(ssaa)
    try:
        rgb = (renderer.render_view(view, width, height) if view is not None
               else renderer.render_pose(*pose, width=width, height=height))[0]
    finally:
        if ssaa is not None and old is not None:
            renderer.supersample = old
    return cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR)


def _believed_goal(pose, vector):
    x, y, yaw_deg = pose
    ahead, left = vector
    yaw = math.radians(yaw_deg)
    return (x + ahead * math.cos(yaw) - left * math.sin(yaw),
            y + ahead * math.sin(yaw) + left * math.cos(yaw))


class _TopMap:
    """固定顶视：占据代理（collision.Occupancy.raw 沿 z 投影）的 2D 地图，640×360 一格。

    朝向与 Gazebo 顶视相机（record_views.project_top）一致：图右 = +x、图上 = +y，两域短片
    拼在一起时轨迹读法相同；路线大多沿 +x，也正好用满 16:9 的宽。
    """

    def __init__(self, scene, occ, extra_xy=(), s=1, pred_goal=None, goal_visible=True, shortest=None, doors=None):
        """extra_xy：也要落在图里的点（整条轨迹）；多路线的 A* 绕行会跑出 spawn–waypoint 包围盒。
        pred_goal：grounder 预测的目标点（与真值 waypoint 不同时以橙色圈标出，防止错目标伪装成到达真目标）。
        shortest：起点到目标的最短路 [(x, y), ...]，画成浅绿细线，轨迹偏没偏一眼能看出来。
        s：画布倍数（high 档 2）：地图按 CW·s × CH·s 原生画，字号/线宽随之放大，不靠 paste 放大。"""
        import cv2
        font = cv2.FONT_HERSHEY_SIMPLEX
        self.s, self.w, self.h = s, vl.CW * s, vl.CH * s
        sp, wp = scene["spawn"], scene.get("waypoint") or {}
        pts = [(sp["x"], sp["y"])] + [(float(x), float(y)) for x, y in extra_xy]
        for line in (doors or {}).values():
            pts.extend(line)
        goal_visible = goal_visible and "x" in wp and "y" in wp
        if goal_visible:
            pts.append((wp["x"], wp["y"]))
        show_pred = (isinstance(pred_goal, dict) and "x" in pred_goal and "y" in pred_goal
                     and goal_visible
                     and math.hypot(float(pred_goal["x"]) - float(wp["x"]),
                                    float(pred_goal["y"]) - float(wp["y"])) > 1e-3)
        if show_pred:
            pts.append((float(pred_goal["x"]), float(pred_goal["y"])))
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        span_x, span_y = max(xs) - min(xs) + 2 * TOP_MARGIN_M, max(ys) - min(ys) + 2 * TOP_MARGIN_M
        self.scale = max(span_x / self.w, span_y / self.h)           # m/px，x 映射到图宽
        self.cx, self.cy = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))
        self.base = np.full((self.h, self.w, 3), MAP_BG, np.uint8)
        # 1 m 格线：地图窗口随路线变（8–20 m），格线让图上任何位置都读得出距离，比例尺只标一处。
        half_w, half_h = 0.5 * self.w * self.scale, 0.5 * self.h * self.scale
        for gx in range(math.ceil(self.cx - half_w), math.floor(self.cx + half_w) + 1):
            u = self.px(gx, self.cy)[0]
            cv2.line(self.base, (u, 0), (u, self.h - 1), MAP_GRID, s)
        for gy in range(math.ceil(self.cy - half_h), math.floor(self.cy + half_h) + 1):
            v = self.px(self.cx, gy)[1]
            cv2.line(self.base, (0, v), (self.w - 1, v), MAP_GRID, s)
        if occ.raw.size:
            ii, jj = np.nonzero(occ.raw.any(axis=2))
            half = max(1, int(round(0.5 * occ.voxel / self.scale)))
            for i, j in zip(ii, jj):
                px, py = self.px(occ.origin[0] + (i + 0.5) * occ.voxel, occ.origin[1] + (j + 0.5) * occ.voxel)
                if -half <= px < self.w + half and -half <= py < self.h + half:
                    cv2.rectangle(self.base, (px - half, py - half), (px + half, py + half), MAP_OCC, -1)
        reach = float(scene.get("reach_radius_m", 1.5))
        if shortest and goal_visible:
            cv2.polylines(self.base, [np.array([self.px(x, y) for x, y in shortest], np.int32)], False, MAP_SHORTEST, s)
        if show_pred:
            cv2.circle(self.base, self.px(pred_goal["x"], pred_goal["y"]),
                       int(round(reach / self.scale)), MAP_PRED_GOAL, 2 * s)
            cv2.circle(self.base, self.px(pred_goal["x"], pred_goal["y"]), 5 * s, MAP_PRED_GOAL, -1)
        if goal_visible:
            cv2.circle(self.base, self.px(wp["x"], wp["y"]), int(round(reach / self.scale)), MAP_GOAL, 2 * s)
            cv2.circle(self.base, self.px(wp["x"], wp["y"]), 5 * s, MAP_GOAL, -1)
        cv2.circle(self.base, self.px(sp["x"], sp["y"]), 5 * s, MAP_SPAWN, -1)                              # spawn
        # 图例放左上、TOP 标签（paste 写在 y=22）之下，与 Gazebo 顶视图例同位置（record_views.LEGEND_TOP）。
        legend = [("trail", MAP_TRAIL)]
        if doors is None:
            legend.append(("told direction / believed goal", MAP_TOLD))
        if doors:
            self._draw_doors(cv2, doors)
            legend += [("#129 corridor exit", MAP_GOAL), ("#125 bathroom", MAP_TOLD)]
        if goal_visible:
            legend.append(("GT goal r=%gm" % reach, MAP_GOAL))
        if shortest and goal_visible:
            legend.append(("shortest path", MAP_SHORTEST))
        if show_pred:
            legend.append(("predicted goal", MAP_PRED_GOAL))
        legend += [("spawn", MAP_SPAWN), ("DIAGNOSTIC/ORACLE occupancy", MAP_OCC)]
        for i, (label, color) in enumerate(legend):
            cv2.putText(self.base, label, (8 * s, (44 + 15 * i) * s), font, 0.4 * s, color, s)
        # 比例尺 + 朝向：没有比例尺看不出 2 m 到达圈有多大；箭头朝右 = +x。放在 paste 的时间角标（y=CH-8）之上。
        bar = int(round(1.0 / self.scale))
        x0, y0 = 8 * s, self.h - 36 * s
        cv2.line(self.base, (x0, y0), (x0 + bar, y0), (0, 0, 0), 2 * s)
        cv2.putText(self.base, "1 m", (x0 + bar + 4 * s, y0 + 4 * s), font, 0.4 * s, (0, 0, 0), s, cv2.LINE_AA)
        cv2.arrowedLine(self.base, (self.w - 40 * s, self.h - 14 * s), (self.w - 12 * s, self.h - 14 * s),
                        (0, 0, 0), s, tipLength=0.3)
        cv2.putText(self.base, "+x", (self.w - 62 * s, self.h - 10 * s), font, 0.4 * s, (0, 0, 0), s, cv2.LINE_AA)

    def px(self, x, y):
        return (int(round(self.w / 2 + (x - self.cx) / self.scale)),
                int(round(self.h / 2 - (y - self.cy) / self.scale)))

    def _draw_doors(self, cv2, doors):
        for key, (start, end) in doors.items():
            color = MAP_GOAL if key == "129" else MAP_TOLD
            x, y = self.px(*end)
            cv2.line(self.base, self.px(*start), (x, y), color, 3 * self.s, cv2.LINE_AA)
            offset = -48 if key == "129" else 6
            at = (x + offset * self.s, y - 3 * self.s)
            cv2.putText(self.base, "#" + key, at, cv2.FONT_HERSHEY_SIMPLEX, .47 * self.s, color, self.s, cv2.LINE_AA)

    def draw(self, path_xy, yaw, bearing_bin=None, goal_vec=None, pose_est=None, decision_pose=None):
        """轨迹 + 当前位置的四旋翼图标（e1_body.draw_top_icon，按比例、最小 18·s px；图右 = +x、图上 = +y）。

        bearing_bin：相对于决策时航向的方位桶（0..7），窗口内箭头不跟机体转。
        goal_vec：它认为的目标相对自己的位置（前、左，米），画成一个空心圈。
        pose_est：定位器认为自己在哪 [x, y, yaw°]，画成一个斜十字；给了它，目标圈就从这个位姿算起。
        """
        import cv2
        img = self.base.copy()
        pts = np.array([self.px(x, y) for x, y in path_xy], np.int32)
        if len(pts) >= 2:
            cv2.polylines(img, [pts], False, MAP_TRAIL, 2 * self.s)
        x, y = path_xy[-1]
        origin = pose_est or decision_pose or (x, y, math.degrees(yaw))
        ox, oy, heading = origin
        if bearing_bin is not None and 0 <= bearing_bin < 8:
            told = math.radians(heading) + bearing_bin * math.pi / 4
            cv2.arrowedLine(img, self.px(ox, oy), self.px(ox + math.cos(told), oy + math.sin(told)),
                            MAP_TOLD, 2 * self.s, tipLength=0.3)
        if pose_est is not None:
            cv2.drawMarker(img, self.px(ox, oy), MAP_TOLD, cv2.MARKER_TILTED_CROSS, 12 * self.s, 2 * self.s)
        if goal_vec is not None:
            cv2.circle(img, self.px(*_believed_goal(origin, goal_vec)), 7 * self.s, MAP_TOLD, 2 * self.s)
        e1_body.draw_top_icon(cv2, img, self.px(x, y), yaw, 1.0 / self.scale, min_px=18 * self.s)
        return img


def _video_trace(trace):
    """按 10 Hz 选最近的实测状态；末尾不足一帧时保留终态，不插值机体姿态。"""
    times = np.asarray([row["t"] for row in trace], dtype=float)
    if (not len(times) or not np.isfinite(times).all() or times[0] <= 0
            or np.any(np.diff(times) <= 0)):
        raise ValueError("trace 时间必须有限、为正且严格递增")
    count = max(1, math.ceil(times[-1] * VIEW_FPS - 1e-9))
    targets = np.minimum(np.arange(1, count + 1) / VIEW_FPS, times[-1])
    right = np.minimum(np.searchsorted(times, targets), len(times) - 1)
    left = np.maximum(right - 1, 0)
    indices = np.where(targets - times[left] <= times[right] - targets, left, right)
    return [trace[int(i)] for i in indices]


def empty_instruction(task):
    return bool(task) and (task.get("counterfactual") == "zero" or task.get("supplied_text") == "")


def instruction_banner(vln):
    """优先显示实际输入；空指令也是一次实验干预。"""
    if not vln:
        return ""
    if empty_instruction(vln):
        return "[empty instruction]"
    if "supplied_text" in vln:
        supplied = vln["supplied_text"]
        return f'"{supplied}"' if supplied else "[empty instruction]"
    if vln.get("counterfactual") == "swap":
        return "[swapped instruction unavailable]"
    original = vln.get("text")
    return f'"{original}"' if original else ""


def _video_waypoint(task, original):
    if empty_instruction(task):
        return None
    if (task or {}).get("counterfactual") != "swap":
        return original
    point = task.get("supplied_goal_waypoint")
    if isinstance(point, dict) and all(type(point.get(k)) in (int, float)
                                       and math.isfinite(point[k]) for k in ("x", "y")):
        return point
    return None


def _decision_rgb(cv2, ep_dir, action):
    frame = action.get("frame")
    if not isinstance(frame, str) or os.path.basename(frame) != frame or not action.get("rgb_ok", True):
        return None
    path = os.path.join(ep_dir, frame)
    return cv2.imread(path) if os.path.isfile(path) else None


def _level_horizon(ep_dir, manifest, scene):
    camera = manifest.get("camera") or {}
    if "level_horizon" in camera:
        return bool(camera["level_horizon"])
    # 旧 VLN 只在批次报告记录命令行覆盖，复制的 scene.json 不含这次覆盖。
    report = os.path.join(ep_dir, "..", "..", "vln_eval.json")
    if manifest.get("vln") and os.path.isfile(report):
        with open(report, encoding="utf-8") as f:
            run = json.load(f)
        if "level_horizon" in run:
            return bool(run["level_horizon"])
    return bool((scene.get("camera") or {}).get("level_horizon"))


def _decision_windows(trace, steps, initial_quat):
    """trace 第一条记录已经执行了 0.1 s。决策用上个窗口的终态，首步用起飞后的初始姿态。"""
    ends = {row["step"]: row for row in trace}
    states, segments = {}, []
    previous = None
    for step, end in ends.items():
        # 旧档第一步可能没有初始姿态，用第一条可用记录，并标明实际重渲染时刻。
        states[step] = previous or trace[0]
        code = steps.get(step, {}).get("action_executed", end.get("action"))
        segments.append((previous["t"] if previous else 0.0, end["t"], code))
        previous = end
    start = steps.get(0, {}).get("pose_before")
    if initial_quat and start and "z" in start:
        states[0] = {"pos": [start[k] for k in ("x", "y", "z")], "quat": initial_quat, "t": 0.0}
    return states, segments


def _captured_frame(raw, ts, renderer):
    h, w = raw.shape[:2]
    note = f"decision RGB {ts / 1e9:.2f}s" if ts is not None else "decision RGB"
    label = f"ONBOARD | CAPTURED RGB {w}x{h} HFOV {renderer.fov_deg:.0f}deg"
    return raw, label, note


def _onboard_frame(cv2, ep_dir, action, state, renderer, mount, n2w, level):
    raw = _decision_rgb(cv2, ep_dir, action)
    if raw is not None:
        return _captured_frame(raw, action.get("rgb_ts"), renderer)
    view = scene_mod.viewmat_from_quat(state["pos"], state["quat"], mount, n2w, level_horizon=level)
    image = _render(renderer, renderer.width, renderer.height, view=view)
    return image, "ONBOARD | RE-RENDERED", f"replay pose {state['t']:.2f}s"


def _captures(cv2, folder, renderer, manifest, actions):
    # 编码器会覆盖旧片。全部决策图核验通过后才打开，回放直接用已核验的像素。
    strict = doorway_video.applies(manifest)
    captures = {}
    for i, action in enumerate(actions):
        raw = _decision_rgb(cv2, folder, action)
        if strict:
            doorway_video.check_capture(i, action, raw)
        if raw is not None:
            captures[action["rgb_ts"]] = _captured_frame(raw, action["rgb_ts"], renderer)
    return captures


def compose_onboard_replay(folder, renderer, scene, manifest, actions, trace):
    """按 10 Hz 姿态重放机载视角，含 READY 和实测末帧。每个决策时刻优先放原始 RGB。"""
    import cv2
    if not trace or any(not math.isclose(row["t"], i / VIEW_FPS, abs_tol=1e-8)
                        for i, row in enumerate(trace, 1)):
        raise ValueError("需要从 READY 后 0.1 s 开始的连续 10 Hz 遥测")
    if doorway_video.applies(manifest):
        doorway_video.check_renderer(manifest, renderer)
        split = len(actions) * doorway_video.doorway.PER_STEP
        doorway_video.check_flight(manifest, actions, trace[:split], trace[split:])
    camera = manifest["camera"]
    start = {"pos": [actions[0]["pose_before"][k] for k in "xyz"],
             "quat": manifest["initial_body_quat_wxyz"], "t": 0.}
    captured = _captures(cv2, folder, renderer, manifest, actions)
    if captured and max(captured) > round(trace[-1]["t"] * 1e9):
        raise ValueError("决策 RGB 超出回放时段")
    path = os.path.join(folder, "onboard_replay.mp4")
    writer = vl.VideoSink(cv2, path, VIEW_FPS, (renderer.width, renderer.height), crf=18)
    try:
        # 10 Hz 已经校验。按样点取原图，避免遥测的纳秒级浮点误差把决策帧换成重渲染。
        for index, sample in enumerate([start, *trace]):
            original = captured.get(round(index * 1e9 / VIEW_FPS))
            frame, _, _ = original or _onboard_frame(cv2, folder, {}, sample, renderer, camera["mount"],
                                                     scene.get("_nav_to_world"), camera["level_horizon"])
            writer.write(frame)
    finally:
        writer.release()
    return {"video": os.path.basename(path), "frames": len(trace) + 1, "fps": VIEW_FPS, "backend": writer.backend,
            "decision_frames": len(captured), "rendered_frames": len(trace) + 1 - len(captured)}


def _target_label(evidence, task, show_gt):
    chosen = evidence.get("chosen_goal")
    if chosen:
        expected = task.get("supplied_goal_object")
        if "supplied_goal_object" not in task and task.get("counterfactual") != "swap":
            expected = task.get("goal_object")
        reference = f"\nGT {expected}" if show_gt and expected else ""
        return f"Selected {chosen}{reference}"
    source = evidence.get("trace_source")
    if source not in ("fresh", "inherited") or evidence.get("goal_mode") not in ("final", "subgoal"):
        return ""
    if not evidence.get("reason") or evidence.get("raw_bearing_bin") == 8:
        return ""
    prefix = "Reported" if source == "fresh" else "Last reported"
    return f"{prefix}: {evidence['reason']}"


def _grounding_line(action, evidence):
    mode = evidence.get("goal_mode") or action.get("grounding_mode") or "?"
    source = evidence.get("trace_source") or action.get("grounding_trace_source") or "unrecorded"
    raw = evidence.get("raw_bearing_bin", action.get("grounding_raw_bearing_bin"))
    bearing = action.get("bearing_bin", evidence.get("bearing_bin"))
    age = evidence.get("evidence_age_steps", action.get("grounding_evidence_age_steps"))
    conf = evidence.get("conf", action.get("grounding_conf"))
    # 旧档在无调用的步中重复上一次 raw，部分 fresh 步还会将漏检改成中心。
    if source in ("inherited", "expired", "stabilized"):
        raw = None
    if source == "fresh" and raw is not None and raw != bearing:
        source = "inferred"
    age_text = f" +{age}" if age else ""
    conf_text = f" | conf {conf:.2f}" if conf is not None and source != "unrecorded" else ""
    return (f"VLM {mode} | {source}{age_text} | raw {raw if raw is not None else '-'}"
            f" / used {bearing if bearing is not None else '?'}{conf_text}")


def _told_line(action, evidence, vlm_episode, direct_entry=None):
    """状态面板的一行：这一步被告知目标在哪个方向。罗盘、定位器、DirectVLN 与真值方位统一可读化输出。"""
    if action.get("door_phase") and action.get("intent"):
        return f"Intent {action['intent']} | {action['door_phase']}"
    prob = action.get("stop_prob", action.get("p_stop"))
    if isinstance(prob, (int, float)) and ("p_stop" in action or "previous" in action):
        return f"Student | stop {prob:.2f}"
    if direct_entry or action.get("stop_prob") is not None:
        d_ent = direct_entry or {}
        sp = action.get("stop_prob", d_ent.get("raw_stop_prob"))
        tau = d_ent.get("stop_threshold")
        parts = []
        if isinstance(sp, (int, float)):
            threshold = f"/{tau:.2f}" if isinstance(tau, (int, float)) else ""
            parts.append(f"stop {sp:.2f}{threshold}")
        prog = d_ent.get("pred_progress")
        if isinstance(prog, (int, float)):
            parts.append(f"prog {float(prog):.2f}")
        bb = d_ent.get("pred_subgoal_bin", action.get("bearing_bin"))
        if isinstance(bb, int) and 0 <= bb <= 8:
            parts.append(f"subgoal {BEARING_WORDS[bb]}")
        sec = action.get("depth_sectors_pred") or d_ent.get("pred_clear_sectors_m")
        if isinstance(sec, (list, tuple)) and len(sec) == 3:
            parts.append(f"clr [{sec[0]:.1f},{sec[1]:.1f},{sec[2]:.1f}]m")
        if parts:
            return "DirectVLN: " + " | ".join(parts)
    if evidence.get("path_m") is not None:
        arrived = f" | arrived p={evidence['near_prob']:.2f}" if "near_prob" in evidence else ""
        return (f"{evidence.get('source', 'Compass')}: goal {BEARING_WORDS[evidence['bearing_bin']]}"
                f" | {evidence['path_m']:.1f} m to go{arrived}")
    if "path_m" in evidence:
        return f"{evidence.get('source', 'Compass')}: no goal to head for"
    if vlm_episode:
        return _grounding_line(action, evidence)
    bearing = action.get("bearing_bin")
    if not isinstance(bearing, int) or not 0 <= bearing <= 8:
        return None
    return f"Given bearing: goal {BEARING_WORDS[bearing]}"


def _direct_prob_line(direct_entry) -> str:
    probs = (direct_entry or {}).get("action_probs")
    if not isinstance(probs, list) or len(probs) != 4:
        return ""
    return f"P(S/F/L/R)={probs[0]:.2f}/{probs[1]:.2f}/{probs[2]:.2f}/{probs[3]:.2f}"


def _action_status(action, executed, direct, hit):
    fields = []
    proposed = action.get("action_proposed", action.get("proposed"))
    if proposed is not None:
        fields.append(f"Model {vl.action_style(proposed)[0]} -> {vl.action_style(executed)[0]}")
    if action.get("stop_requested") or action.get("stop_source"):
        fields.append(f"STOP {action.get('stop_source') or 'requested'}")
    elif action.get("action_intervention"):
        fields.append(action["action_intervention"])
    if hit:
        fields.append(f"COLLISION @ step {hit['step'] + 1}")
    elif direct:
        fields.append(_direct_prob_line(direct))
    status = " | ".join(filter(None, fields))
    return [(status, (0, 0, 255) if hit else vl.WHITE)] if status else []


def _follow_pose(occ, pos, cam_yaw, back):
    x, y, z = pos
    cx, cy = x - back * math.cos(cam_yaw), y - back * math.sin(cam_yaw)
    cz = z + FOLLOW_UP_M * back / FOLLOW_BACK_M
    # 部分场景只建了飞行高度附近的占据层。保留水平检查，同时检查抬高后的真实视线。
    if occ.raw.size and (occ.sweep(pos, (cx, cy, z))[0] or occ.sweep(pos, (cx, cy, cz))[0]):
        return None
    return cx, cy, cz, math.degrees(cam_yaw), -math.degrees(math.atan2(FOLLOW_UP_M, FOLLOW_BACK_M))


def _follow_back_m(occ, x, y, z, cam_yaw):
    for back in FOLLOW_BACK_STEPS_M:
        if _follow_pose(occ, (x, y, z), cam_yaw, back) is not None:
            return back
    return FOLLOW_BACK_STEPS_M[-1]


def _follow_track(occ, frames):
    """离线预排跟拍距离。机体原始偏航单独留给顶视和状态面板。"""
    alpha = 1.0 - math.exp(-1.0 / (VIEW_FPS * FOLLOW_YAW_TAU_S))
    headings, back = [], []
    for row in frames:
        w, x, y, z = row["quat"]
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        previous = headings[-1][1] if headings else yaw
        delta = yaw - previous
        cam_yaw = previous + alpha * math.atan2(math.sin(delta), math.cos(delta))
        headings.append((yaw, cam_yaw))
        back.append(_follow_back_m(occ, *row["pos"], cam_yaw))

    # 正向限制远离，反向提前收近。两遍都只缩短距离，不突破当前帧的视线上限。
    step = FOLLOW_ZOOM_MPS / VIEW_FPS
    for i in range(1, len(back)):
        back[i] = min(back[i], back[i - 1] + step)
    for i in range(len(back) - 2, -1, -1):
        back[i] = min(back[i], back[i + 1] + step)
    return [(yaw, distance, _follow_pose(occ, row["pos"], cam_yaw, distance))
            for row, (yaw, cam_yaw), distance in zip(frames, headings, back)]


def _shortest_path(occ, scene):
    """起点到目标的最短路，给顶视图当参照；没有占据或没有目标时为 None。"""
    goal = scene.get("waypoint") or {}
    if not occ.raw.size or "x" not in goal:
        return None
    spawn = scene["spawn"]
    return planner_mod.OccPlanner(occ).plan((spawn["x"], spawn["y"]), (goal["x"], goal["y"]))


def compose_views_video(ep_dir, scene, renderer, mount, occ, out_path=None, png_dir=None,
                        title="", result="", quality=None, log=print, instruction="", pred_goal=None,
                        goal_visible=True):
    """cf_sitl 采集集（trace.jsonl + actions.jsonl）-> 四格视频（.mp4 / .webm）+ 关键帧 PNG。

    instruction：VLN 集实际收到的指令，非空时作为横幅贴在 FOLLOW 格顶部。

    左上 FOLLOW：同一 3DGS，只跟位置与偏航，机体后方 FOLLOW_BACK_M、上方 FOLLOW_UP_M，格子原生分辨率
    渲染，叠 E1 机体着色投影；右上 TOP：占据代理的 XY 投影、轨迹和机体图标。
    左下 ONBOARD：门洞任务在决策时刻核验原图，其余时刻重渲染。其他任务在动作窗保持决策帧。
    右下：状态面板（路线/步数、位置、速度/姿态、模型建议、执行动作、动作时间线和结局）。
    quality：view_layout.VIDEO_QUALITY 档名（None = 默认 / 环境变量）：high 档画布 2560×1440，FOLLOW / TOP 按
    2× 原生渲染，ONBOARD 仍从原始相机帧放大，3DGS 超采样取档位的 ssaa。
    按 trace 时间重采样 10 Hz，播放时长误差小于一帧；决策仍只在窗口起点。关键帧 PNG 名字跟 out_path 的主干走
    （views.mp4 -> views_key_00.png，views_v2.mp4 -> views_v2_key_00.png），重合成不盖旧图。
    返回 {"video", "frames", "fps", "keyframes", "quality", "backend", "body_px"}（body_px：FOLLOW 格里机体
    像素宽的中位数，§6.1 要求原生 640 宽下 ≥ 80）。
    """
    import cv2
    q = vl.quality(quality)
    s, ssaa = q["scale"], q["ssaa"]
    W, H, CW, CH, tl, tr, bl, br = vl.grid(s)
    trace = _read_jsonl(os.path.join(ep_dir, "trace.jsonl"))
    if not trace:
        raise RuntimeError(f"{ep_dir} 没有 trace.jsonl（只有 --dynamics cf_sitl 的采集集才有）")
    actions = _read_jsonl(os.path.join(ep_dir, "actions.jsonl"))
    steps = {a["step"]: a for a in actions}
    manifest_path = os.path.join(ep_dir, "episode_manifest.json")
    manifest = {}
    if os.path.isfile(manifest_path):
        with open(manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)
    vln = manifest.get("vln") or scene.get("vln")
    is_doorway = doorway_video.applies(manifest)
    doors, captured, contact = None, {}, None
    grounding_steps, direct_steps = {}, {}
    if is_doorway:
        goal_visible = False
        mount = manifest["camera"]["mount"]
        captured = _captures(cv2, ep_dir, renderer, manifest, actions)
        if doorway_video.requires_verification(ep_dir, manifest):
            doorway_video.check_renderer(manifest, renderer)
            frames, contact, result, goal = doorway_video.verified_frames(ep_dir, scene, occ, manifest, actions, trace)
            doors = doorway_video.map_lines(goal)
        else:
            coast = _read_jsonl(os.path.join(ep_dir, "coast.jsonl"))
            frames, contact = doorway_video.preview_frames(occ, manifest, actions, trace, coast)
            result, doors = "UNSCORED | UNVERIFIED DOORWAY", {}
    else:
        if doorway_video.has_recording(ep_dir):
            raise ValueError("门洞录像缺少有效的回合清单")
        grounding_steps = {a["step"]: a for a in _read_jsonl(os.path.join(ep_dir, "grounding_trace.jsonl"))}
        direct_steps = {a["step"]: a for a in _read_jsonl(os.path.join(ep_dir, "direct_dino_trace.jsonl"))}
        frames = _video_trace(trace)
    scene = dict(scene, waypoint=_video_waypoint(vln, scene.get("waypoint")))
    goal_visible = goal_visible and not (vln or {}).get("manual_demo") and not empty_instruction(vln)
    level = _level_horizon(ep_dir, manifest, scene)
    instruction = instruction_banner(vln) if vln else instruction
    banner = _banner_mask(instruction, CW, s, max_lines=4) if instruction else None
    blind_rgb = bool((vln or {}).get("blind_rgb"))
    n2w = scene.get("_nav_to_world")
    out_path = out_path or os.path.join(ep_dir, "views.mp4")
    png_dir = png_dir or ep_dir
    stem = os.path.splitext(os.path.basename(out_path))[0]
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    os.makedirs(png_dir, exist_ok=True)
    hold_frames = int(HOLD_END_S * VIEW_FPS)
    total = len(frames) + hold_frames
    terminal_reason = None if is_doorway else manifest.get("terminal_reason")
    hold_result = f"{result} | {terminal_reason}" if result and terminal_reason else (result or terminal_reason or "")
    key_idx = sorted({int(round(k * (total - 1) / max(1, KEYFRAMES - 1))) for k in range(KEYFRAMES)})
    keyframes, body_px = [], []
    follow_track = _follow_track(occ, frames)
    if pred_goal is None:
        pred_goal = ((vln or {}).get("grounding") or {}).get("policy_goal")
    selected = [_believed_goal(e["pose_est"], e["goal_vec_m"]) for e in grounding_steps.values()
                if e.get("pose_est") and e.get("goal_vec_m")]
    topmap = _TopMap(scene, occ, extra_xy=[row["pos"][:2] for row in frames] + selected, s=s, doors=doors,
                     pred_goal=pred_goal, goal_visible=goal_visible,
                     shortest=_shortest_path(occ, scene) if goal_visible else None)
    route = scene.get("route") or {}
    route_tag = f"route {route['index']} {route['name']}  " if route else ""
    span = float(frames[-1]["t"])
    observed = is_doorway and actions[-1]["stop_requested"] and not actions[-1]["collision"]
    states, segments = _decision_windows(trace, steps, manifest.get("initial_body_quat_wxyz"))
    # 3DGS 的 collision 是占据代理沿位移扫掠的判定，没有 Gazebo 那种 contact / stuck 之分，只有一种标记。
    hit = None if is_doorway else next((a for a in actions if a.get("collision")), None)
    label_width = CW - 344 * s

    def views():
        path_xy = []
        last_rgb_step = None
        for index, row in enumerate(frames):
            x, y, z = (float(v) for v in row["pos"])
            w_, qx, qy, qz = (float(v) for v in row["quat"])
            yaw, follow_back, follow_pose = follow_track[index]
            roll = math.degrees(math.atan2(2 * (w_ * qx + qy * qz), 1 - 2 * (qx * qx + qy * qy)))
            pitch = math.degrees(math.asin(max(-1.0, min(1.0, 2 * (w_ * qy - qz * qx)))))
            t = float(row["t"])
            step = int(row["step"])
            step_row = steps.get(step, {})
            evidence = grounding_steps.get(step, {})
            direct_entry = direct_steps.get(step, {})
            note = f"sim {t:.2f}s"
            path_xy.append((x, y))
            if is_doorway or last_rgb_step != step:
                original = captured.get(round(index * 1e9 / VIEW_FPS))
                pose = row if is_doorway else states[step]
                onboard, label, onboard_note = original or _onboard_frame(
                    cv2, ep_dir, {} if is_doorway else step_row, pose, renderer, mount, n2w, level)
                onboard_note += " | student RGB blanked" if blind_rgb else ""
                last_rgb_step = step
                target = _target_label(evidence, vln or {}, goal_visible)
                landmark_label = (_banner_mask(target, label_width, s, max_lines=2,
                                               fallback="[See grounding_trace.jsonl]") if target else None)
                px, py = pose["pos"][:2]
                decision_pose = (px, py, step_row.get("yaw_before", math.degrees(yaw)))
            follow, box = None, None
            follow_label = "FOLLOW | OCCLUDED"
            if follow_pose is not None:
                follow = _render(renderer, CW, CH, pose=follow_pose, ssaa=ssaa)
                box = _draw_body(follow, (x, y, z), row["quat"], scene_mod.viewmat_from_pose(*follow_pose, n2w),
                                 renderer.fov_deg, n2w)
                follow_label = f"FOLLOW back {follow_back:.2f}m | sim {t:.2f}s"
            if box is not None:
                body_px.append((box[2] - box[0]) / s)      # 折算到原生 640 宽
            used_bb = step_row.get("bearing_bin", evidence.get("bearing_bin", direct_entry.get("pred_subgoal_bin")))
            top = topmap.draw(path_xy, yaw, used_bb, evidence.get("goal_vec_m"), evidence.get("pose_est"), decision_pose)
            canvas = np.zeros((H, W, 3), np.uint8)
            vl.paste(cv2, canvas, follow, *tl, CW, CH, follow_label, s=s)
            if banner is not None:
                y0 = tl[1] + 32 * s
                roi = canvas[y0:y0 + len(banner), tl[0]:tl[0] + CW]
                roi[:] = np.maximum((roi * 0.35).astype(np.uint8), banner)
            vl.paste(cv2, canvas, top, *tr, CW, CH, TOP_LABEL, note, s=s)
            vl.paste(cv2, canvas, onboard, *bl, CW, CH, label, onboard_note, s=s)
            act = step_row.get("action_executed", None if is_doorway else row.get("action"))
            speed = f"{math.hypot(*row['vel']):4.2f}" if row["vel"] is not None else "--"
            wp = scene.get("waypoint") or {}
            goal_tag = ""
            if goal_visible and "x" in wp and "y" in wp:
                gd = math.hypot(float(wp["x"]) - x, float(wp["y"]) - y)
                gbrg = (math.degrees(math.atan2(float(wp["y"]) - y, float(wp["x"]) - x) - yaw) + 180.0) % 360.0 - 180.0
                goal_tag = f"  GT goal {gd:4.2f}m {gbrg:+4.0f}deg"
            grounded = bool(grounding_steps or step_row.get("grounding_mode"))
            stage = evidence.get("active_stage_index")
            stage_tag = f" | stage {stage + 1}/{evidence['stage_count']}" if stage is not None and evidence.get("stage_count") else ""
            lines = [title or str(scene.get("name", "")),
                     f"{route_tag}step {step + 1}/{len(actions)}{stage_tag}",
                     f"GT pos ({x:5.2f},{y:5.2f},{z:4.2f})m{goal_tag}",
                     f"speed 3D {speed} m/s  yaw {math.degrees(yaw):6.1f} roll {roll:5.1f} pitch {pitch:5.1f} deg",
                     _told_line(step_row, evidence, grounded, direct_entry) or f"sim t = {t:.2f}s"]
            flags = _action_status(step_row, act, direct_entry, hit if hit and step >= hit["step"] else None)
            if is_doorway and act is None:
                elapsed = t - segments[-1][0]
                lines[1] = f"OBSERVE | {elapsed:.1f}s since STOP" if observed else "END"
            if contact is not None and index >= contact:
                flags = [("COLLISION | simulated state after contact", (0, 0, 255))]
            vl.panel(cv2, canvas, *br, lines, act, flags, segments, t, span, "", s=s)
            if landmark_label is not None:
                lx, ly = br[0] + CW - label_width, br[1] + 162 * s
                canvas[ly:ly + len(landmark_label), lx:lx + label_width] = landmark_label
            yield canvas
        if hold_frames:
            # 定格只更新结果一次，不能在最后一个动作之后继续移动跟拍相机。
            if is_doorway:
                canvas[br[1]:br[1] + CH, br[0]:br[0] + CW] = 0
                lines = doorway_video.freeze_lines(lines, frames, observed and contact is None)
            vl.panel(cv2, canvas, *br, lines, act, flags, segments, t, span, hold_result, s=s)
            for _ in range(hold_frames):
                yield canvas

    def encode():
        for i, canvas in enumerate(views()):
            writer.write(canvas)
            if i not in key_idx:
                continue
            path = os.path.join(png_dir, f"{stem}_key_{len(keyframes):02d}.png")
            if not cv2.imwrite(path, canvas):
                raise RuntimeError(f"无法写出关键帧 {path}")
            keyframes.append(path)

    writer = vl.VideoSink(cv2, out_path, VIEW_FPS, (W, H), q["crf"], log=log)
    if not writer.isOpened():
        raise RuntimeError(f"无法创建 {out_path}（{writer.backend}）")
    try:
        encode()
    finally:
        backend = writer.release()
    return {"video": out_path, "frames": total, "fps": VIEW_FPS, "keyframes": keyframes,
            "state_frames": len(frames), "freeze_frames": hold_frames, "result": result,
            "quality": q["name"], "backend": backend,
            "body_px": (round(float(np.median(body_px)), 1) if body_px else None)}


def _selftest():
    import tempfile

    import cv2

    with tempfile.TemporaryDirectory() as d:
        for i in range(3):
            img = np.zeros((24, 32, 3), np.uint8)
            img[:, :, 0] = i * 80
            cv2.imwrite(os.path.join(d, f"rgb_{i:05d}.png"), img)
        # 尺寸不同的帧被跳过：返回值必须是实际写入数，不是文件数
        cv2.imwrite(os.path.join(d, "rgb_00003.png"), np.zeros((12, 16, 3), np.uint8))
        out = os.path.join(d, "v.webm")
        n = compose_rgb_video(d, out, fps=2.0)
        cap = cv2.VideoCapture(out)
        frames = 0
        while cap.read()[0]:
            frames += 1
        cap.release()
        assert n == 3 and frames == 3, (n, frames)
        # 三视角：mock 渲染器 + 2 步 × 5 个 trace 样本 -> 10 帧 + 定格 15 帧、4 张关键帧
        MockRenderer = importlib.import_module("sim.3dgs.renderer").MockRenderer
        ep = os.path.join(d, "ep")
        os.makedirs(ep)
        with open(os.path.join(ep, "trace.jsonl"), "w") as f:
            for k in range(10):
                f.write(json.dumps({"step": k // 5, "t": 0.1 * (k + 1), "pos": [0.1 * k, 0, 2.0],
                                    "quat": [1, 0, 0, 0], "vel": [0.3, 0, 0], "action": 1,
                                    "exec_state": 3}) + "\n")
        with open(os.path.join(ep, "actions.jsonl"), "w") as f:
            f.write(json.dumps({"step": 0, "action_executed": 1, "collision": False,
                                "frame": "rgb_00000.png", "rgb_ts": 0}) + "\n")
            f.write(json.dumps({"step": 1, "action_executed": 2, "collision": True}) + "\n")
        decision = np.full((240, 320, 3), (29, 89, 167), np.uint8)
        cv2.imwrite(os.path.join(ep, "rgb_00000.png"), decision)
        scene = {"_nav_to_world": np.eye(4), "camera": {"width": 320, "height": 240, "fov_deg": 60},
                 "spawn": {"x": 0.0, "y": 0.0, "z": 2.0}, "waypoint": {"x": 8.0, "y": 0.0, "z": 2.0},
                 "reach_radius_m": 1.5, "route": {"index": 0, "name": "r0_test"}}
        Occupancy = importlib.import_module("sim.3dgs.collision").Occupancy
        occ = Occupancy(np.array([[4.0, 1.0, 2.0], [4.0, -1.0, 2.0]]), np.tile([0.1, 0.3, 0.3], (2, 1)),
                        None, np.array([0.9, 0.9]), z_range=(1.65, 2.35), voxel_m=0.1)
        logs = []
        r = compose_views_video(ep, scene, MockRenderer(scene), {"xyz": [0.045, 0, 0.015], "pitch_deg": 0}, occ,
                                out_path=os.path.join(ep, "views_1280.webm"), title="selftest", result="COLLISION",
                                quality="medium", log=logs.append)
        cap = cv2.VideoCapture(r["video"])
        back = 0
        while cap.read()[0]:
            back += 1
        cap.release()
        n_hold = int(HOLD_END_S * VIEW_FPS)
        assert (r["frames"], back, len(r["keyframes"])) == (10 + n_hold, 10 + n_hold, 4), (r, back)
        assert [os.path.basename(k) for k in r["keyframes"]] == ["views_1280_key_%02d.png" % k for k in range(4)], r
        assert r["quality"] == "medium" and r["backend"].startswith("cv2 VP80") and not logs, r
        key0 = cv2.imread(r["keyframes"][0])
        assert key0.shape == (vl.H, vl.W, 3), key0.shape
        # 与 Gazebo 同一版式：机载 320x240 放大到 480x360 居中在左下格（两侧 80 px 黑边），右下是面板（黑底白字）
        onboard = key0[vl.CH:, :vl.CW]
        mid = onboard[40:-24]            # 去掉标签行（顶部）和 sim 时间角标（底部）
        assert (mid[:, 80:560].any(axis=2).all() and not mid[:, :80].any()
                and not mid[:, 560:].any()), "机载格应居中 480x360"
        assert np.all(mid[:, 80:560] == decision[0, 0]), "首幅机载画面应来自保存的决策帧"
        last_onboard = cv2.imread(r["keyframes"][-1])[vl.CH:, :vl.CW]
        assert not np.all(last_onboard[40:-24, 80:560] == decision[0, 0]), "缺帧时不能复用上一步的决策图"
        panel_bgr = key0[vl.CH:, vl.CW:]
        assert (panel_bgr == 235).all(axis=2).any(), "右下应是状态面板文字（白 235）"
        # 顶视：图右 = +x。spawn (0,0) 在 waypoint (8,0) 左侧；绿点列号 < 红点列号；机体图标（白桨盘 200 灰）在轨迹末端
        topmap = _TopMap(scene, occ)
        assert topmap.px(0.0, 0.0)[0] < topmap.px(8.0, 0.0)[0] and topmap.px(0.0, 1.0)[1] < topmap.px(0.0, 0.0)[1]
        top = key0[:vl.CH, vl.CW:]
        ys, xs = np.nonzero((top[30:-24] == 200).all(axis=2))   # 排除顶部标题栏与底部时间角标的抗锯齿灰像素
        assert len(xs) >= 30 and abs(xs.mean() - topmap.px(0.0, 0.0)[0]) < 12, ("顶视图标应画在当前位置", len(xs))
        # 跟随格（左上 640x360）机体着色投影：水平机体、相机后方 1.1 m / 上 0.3 m，§6.1 要求机体 ≥ 80 px、
        # 画面水平居中；红机头线在机体上半（远端）
        assert r["body_px"] is not None and r["body_px"] >= 80, ("跟随格机体宽应 ≥ 80 px", r["body_px"])
        follow = key0[:vl.CH, :vl.CW]
        red_mask = (follow[:, :, 2] > 200) & (follow[:, :, 1] < 60) & (follow[:, :, 0] < 60)
        ys, xs = np.nonzero(red_mask)
        assert len(xs) >= 20 and abs(xs.mean() - vl.CW / 2) < 8, ("机头红线应在格子水平中央", len(xs))
        grey = (abs(follow[:, :, 0].astype(int) - follow[:, :, 2].astype(int)) < 12) & (follow[:, :, 1] > 120)
        gys, gxs = np.nonzero(grey[40:-24])          # 保护罩（浅灰着色）像素
        assert gxs.max() - gxs.min() >= 80, ("保护罩像素跨度应 ≥ 80", gxs.min(), gxs.max())
        # 末帧是定格帧：结果大字 COLLISION（红）出现在面板里；首帧没有
        last = cv2.imread(r["keyframes"][-1])[vl.CH:, vl.CW:]
        red = lambda im: int(((im[:, :, 2] == 255) & (im[:, :, 1] == 0) & (im[:, :, 0] == 0)).sum())   # noqa: E731
        assert red(last) > red(panel_bgr) + 200, ("定格帧应多出红色结果大字", red(last), red(panel_bgr))
        # 机体在相机后方时不画（draw_shaded 返回 None 不崩）
        blank = np.zeros((vl.CH, vl.CW, 3), np.uint8)
        assert _draw_body(blank, (-5.0, 0.0, 2.0), [1, 0, 0, 0],
                          scene_mod.viewmat_from_pose(0.0, 0.0, 2.0, 0.0, 0.0), 60.0) is None
        assert not blank.any(), "相机后方的机体不该画"
        # high 档：2560x1440 画布、机载标题注明 display 2x、.mp4 走 ffmpeg（有）或回退 cv2（无，打日志）
        logs = []
        r2 = compose_views_video(ep, scene, MockRenderer(scene), {"xyz": [0.045, 0, 0.015], "pitch_deg": 0}, occ,
                                 out_path=os.path.join(ep, "views_v2.mp4"), title="selftest", result="COLLISION",
                                 quality="high", log=logs.append)
        k2 = cv2.imread(r2["keyframes"][0])
        assert k2.shape == (2 * vl.H, 2 * vl.W, 3) and r2["quality"] == "high", (k2.shape, r2)
        assert r2["body_px"] is not None and abs(r2["body_px"] - r["body_px"]) <= 2, (r2["body_px"], r["body_px"])
        if vl.find_ffmpeg():
            assert r2["backend"].startswith("ffmpeg libx264 crf 18") and not logs, (r2, logs)
        else:
            assert "回退" in logs[0], logs
        cap = cv2.VideoCapture(r2["video"])
        assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == 2 * vl.W and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 10 + n_hold
        cap.release()
        print(json.dumps({"3dgs_video": "PASS", "frames": frames, "files": 4, "views_frames": back,
                          "body_px": r["body_px"], "high_backend": r2["backend"]}))


def _sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def video_policy(man):
    """标题里的策略名 = 谁执行了动作（manifest executed_by：teacher / student / forward）。
    旧 manifest 没有 executed_by 时按 teacher 字段（= 策略名）推断；以前只要有 teacher 字段就写 teacher，
    学生 eval 集（teacher=student）也被标成 teacher（FIXLIST D7）。"""
    # 旧直飞评测误写成 teacher，DAgger 的 teacher 字段是 plan_action。
    if man.get("teacher") == "direct_dino" and man.get("executed_by") in (None, "teacher"):
        return "direct_dino"
    if man.get("executed_by"):
        if (man["executed_by"] == "teacher"
                and man.get("teacher") in ("reactive_bearing", "reactive_goal")):
            return "reactive"
        return str(man["executed_by"])
    name = man.get("teacher") or man.get("policy") or "student"
    if name in ("student", "forward", "reactive_bearing", "reactive_goal"):
        return "reactive" if name.startswith("reactive_") else name
    return "teacher"


def navigation_result(metrics, *, empty=False, wrong_goal=False):
    if metrics.get("collision"):
        return "COLLISION"
    if empty:
        return ("STOP" if metrics["stopped"] else "NO STOP") + " | UNSCORED EMPTY INSTRUCTION"
    if wrong_goal:
        return "WRONG GOAL %.1f m" % metrics["ne_m"]
    if metrics.get("success"):
        return "SUCCESS stop %.2f m" % metrics["ne_m"]
    return ("WRONG STOP %.1f m" if metrics["stopped"] else "NO STOP %.1f m") % metrics["ne_m"]


def episode_result(man, oracle=None, reach_radius_m=None, collided=False, actions=None, scene=None):
    """结尾大字：与 Gazebo eval_closed_loop._write_video 同一套词（SUCCESS / COLLISION / …）。

    VLN 集复用 vln.episode_metrics，必须主动停在目标旁；旧避障集给 oracle 与 reach_radius_m 时按 eval_3dgs 同口径：
    轨迹任一点到 waypoint 的欧氏距离 <= reach_radius_m 就是 SUCCESS。碰撞（即停 / 截断 / 任一行 collision）优先于到达：
    撞后穿模飞到目标不算到。
    """
    if doorway_video.applies(man):
        # 单份 manifest 不足以判分，四格入口另行核验登记、原图、冷复演和观察段。
        return "UNSCORED | UNVERIFIED DOORWAY"
    if man.get("vln") is not None:
        if man.get("error"):
            return "INVALID episode error"
        validity = man.get("validity") or {}
        if any(key in validity and not validity[key] for key in ("physics_verified", "camera_verified")):
            return "INVALID observation"
        if (man.get("vln") or {}).get("manual_demo"):
            if not actions or not oracle or len(actions) != len(oracle):
                return "INVALID trajectory"
            if man.get("stopped_on_collision") or man.get("truncated_on_collision") or collided:
                return "COLLISION | UNSCORED MANUAL DEMO"
            if man.get("dynamics_anomaly"):
                return "ANOMALY | UNSCORED MANUAL DEMO"
            return ("AGENT STOP | UNSCORED MANUAL DEMO" if man.get("stopped_by_agent")
                    else "NO STOP | UNSCORED MANUAL DEMO")
        if man.get("stopped_on_collision") or man.get("truncated_on_collision") or collided:
            return "COLLISION"
        if man.get("dynamics_anomaly"):
            return "ANOMALY %s" % man["dynamics_anomaly"]
        if not actions or not oracle or len(actions) != len(oracle) or reach_radius_m is None:
            return "INVALID trajectory"
        task = man["vln"]
        if empty_instruction(task):
            return navigation_result({"collision": any(a.get("collision") for a in actions),
                                      "stopped": man.get("stopped_by_agent", False)}, empty=True)
        waypoint = _video_waypoint(task, man.get("waypoint"))
        if waypoint is None:
            return "UNSCORED | goal unavailable"
        vln = importlib.import_module("sim.3dgs.vln")
        stages = task.get("stage_waypoints") or []
        swapped = task.get("counterfactual") == "swap"
        if swapped and task.get("route_contract") == "sage.multi_stage.v2":
            partner = next((ep for ep in vln.episodes(scene or {})
                            if ep["key"] == task.get("supplied_instruction_key")), {})
            stages = partner.get("stage_waypoints") or []
            if not stages or any(stages[-1]["waypoint"][k] != waypoint[k] for k in ("x", "y")):
                return "UNSCORED | supplied stages unavailable"
        m = vln.episode_metrics(actions, oracle, waypoint, reach_radius_m, man.get("stopped_by_agent", False),
                                stage_goals=[s["waypoint"] for s in stages])
        grounding = task.get("grounding") or {}
        correct = grounding.get("correct")
        if swapped and grounding and task.get("supplied_goal_object"):
            correct = grounding.get("target") == task["supplied_goal_object"]
        return navigation_result(m, wrong_goal=correct is False)
    if man.get("stopped_on_collision") or man.get("truncated_on_collision") or collided:
        return "COLLISION"
    if man.get("dynamics_anomaly"):
        return "ANOMALY %s" % (man["dynamics_anomaly"].get("kind") if isinstance(man["dynamics_anomaly"], dict)
                               else man["dynamics_anomaly"])
    if man.get("stopped_on_goal"):
        return "SUCCESS reached"
    wp = man.get("waypoint") or {}
    if oracle and reach_radius_m is not None and "x" in wp and "y" in wp:
        dmin = min(math.hypot(float(o["pose_gt"]["x"]) - float(wp["x"]), float(o["pose_gt"]["y"]) - float(wp["y"]))
                   for o in oracle if isinstance(o.get("pose_gt"), dict))
        if dmin <= float(reach_radius_m):
            return "SUCCESS reached (min %.2f m)" % dmin
    return "NOT REACHED (%s steps)" % man.get("num_steps")


def _read_jsonl(path):
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    import argparse
    renderer_mod = importlib.import_module("sim.3dgs.renderer")
    p = argparse.ArgumentParser(description="cf_sitl 采集集 -> 三视角四格视频（.mp4 libx264 / .webm VP8）+ 关键帧 PNG")
    p.add_argument("--scene", required=True)
    p.add_argument("--ep", nargs="+", required=True, help="episode 目录（含 trace.jsonl）")
    p.add_argument("--out-name", default="views.mp4",
                   help="每集输出文件名（写在 ep 目录；关键帧 <主干>_key_NN.png）。重合成旧集用别的名字（如 views_v2.mp4），不覆盖采集时的产物")
    p.add_argument("--video-quality", default=None, choices=sorted(vl.VIDEO_QUALITY),
                   help=f"画质档（sim/tools/view_layout.VIDEO_QUALITY；默认 {vl.DEFAULT_QUALITY}，环境变量 {vl.QUALITY_ENV} 覆盖）")
    p.add_argument("--allow-scene-mismatch", action="store_true",
                   help="manifest 的 scene_json_sha256 与 --scene 不一致时仍渲染（scene 的 nav_to_world/FOV 变过，画面会对不上采集时的轨迹）")
    p.add_argument("--mock-renderer", action="store_true")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    scene = scene_mod.load_scene(args.scene)
    scene_sha = _sha256(args.scene)
    renderer = renderer_mod.make_renderer(scene, args.mock_renderer, device=args.device)
    collision = importlib.import_module("sim.3dgs.collision")
    occupancy = {}
    scene_short = scene.get("name") or os.path.basename(scene["dir"])
    for ep in args.ep:
        with open(os.path.join(ep, "episode_manifest.json"), encoding="utf-8") as f:
            man = json.load(f)
        want = (man.get("scene") or {}).get("scene_json_sha256")
        if want and want != scene_sha and not args.allow_scene_mismatch:
            sys.exit(f"{ep}: 采集时 scene.json sha256 {want[:12]} != 当前 {scene_sha[:12]}；"
                     f"换回采集时的 scene.json，或确认过差异无关后加 --allow-scene-mismatch")
        mount = man["dynamics_params"].get("camera_mount")
        model = "v2" if doorway_video.applies(man) else collision.DEFAULT_COLLISION_MODEL
        if model not in occupancy:
            occupancy[model] = collision.from_scene(scene, collision_model=model)
        occ = occupancy[model]
        # 顶视的 spawn/waypoint/路线名取本集 manifest 里的（--route 选的路线），不是 scene.json 顶层那条。
        scene_info = man.get("scene") or {}
        ep_scene = dict(scene)
        if "spawn" in scene_info:
            ep_scene["spawn"] = scene_info["spawn"]
        if "waypoint" in scene_info:
            ep_scene["waypoint"] = scene_info["waypoint"]
        if isinstance(man.get("route"), dict):
            ep_scene["route"] = man["route"]
        dyn = man.get("dynamics_backend") or man["dynamics_params"].get("dynamics", "?")
        oracle = _read_jsonl(os.path.join(ep, "oracle.jsonl"))
        actions = _read_jsonl(os.path.join(ep, "actions.jsonl"))
        collided = any(a.get("collision") for a in actions)
        result = episode_result(man, oracle, float(ep_scene.get("reach_radius_m", 1.5)), collided, actions,
                                scene=ep_scene if want == scene_sha else None)
        manual_demo = bool((man.get("vln") or {}).get("manual_demo"))
        r = compose_views_video(ep, ep_scene, renderer, mount, occ, out_path=os.path.join(ep, args.out_name),
                                title=f"{video_policy(man)} | {dyn} | {scene_short} | seed {man.get('seed')}",   # 与 Gazebo 标题同格式
                                result=result, quality=args.video_quality, instruction=instruction_banner(man.get("vln")),
                                goal_visible=not manual_demo,
                                log=lambda m: print(m, file=sys.stderr, flush=True))
        print(json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        main()
    else:
        _selftest()
