"""固定镜头的单目穿门原型。决策只使用指令、RGB 和上一窗实际执行的动作。"""
import hashlib
import math
import time

import cv2
import numpy as np

SAFE, FORWARD, LEFT, RIGHT = range(4)
FOCAL_PX = 320. / math.tan(math.radians(30.))
PANEL_SCORE = HALL_SCORE = .60
MAX_TURNS = 25
ENTER_GAP_PX, TRACK_GAP_PX = 74, 46
ALIGN_DEG, TRACK_DEG = 10., 16.
# 连转 2 至 5 窗后反转一窗，仿真标定的偏航幅度为 10.51 至 10.70 度，向上取整。
REVERSE_DEG = 10.8
# 按单目模型的 float32 精度比较，避免恰好等于阈值时被舍入到前进侧。
CLEAR_M = float(np.float32(.80))
EDGE_TURN_M, REBOUND_TURN_M = .50, .40
MIN_PANEL_RANGE_M = float(np.float32(.30))
# 当前镜头下，连续两次前进前的白门竖边仍窄，单目距离却可能已经触底。
EARLY_EDGE_PX, LATE_EDGE_PX, NEAR_EDGE_PX = 80, 95, 160
FRAME_BORDER_PX = 4
NO_EDGES = ((0, 0), (0, 0))
REBOUND_M = .62
MIN_TRAVEL_M = 1.10
MAX_MOTION_PX = 4.
# 0.5 s 动作窗的仿真标定。刚起步时不能用等步长投影。
STARTUP_M = (.034, .156, .191, .175, .154)
CRUISE_M = .15


def _bearing(x):
    return math.degrees(math.atan((x - 320.) / FOCAL_PX))


def vanishing_angle(gray):
    """在图像中线附近估计走廊方向。水平边和门柱不参与投票。"""
    lines = cv2.createLineSegmentDetector().detect(gray)[0]
    if lines is None:
        return None
    votes = []
    for x, y, u, v in lines.reshape(-1, 4):
        if abs(x - u) < 12 or abs(y - v) < 5 or math.hypot(x - u, y - v) < 30:
            continue
        crossing = x + (u - x) * (320 - y) / (v - y)
        if 0 < crossing < 640:
            votes.append(float(crossing))
    if len(votes) < 3:
        return None
    center = float(np.median(votes))
    return _bearing(center) if sum(abs(x - center) < 15 for x in votes) >= 3 else None


def _panel_edge(gray):
    # 只在已确认的白色门扇上使用相对亮度。深色竖边变宽是接近门板的第二个证据。
    line = np.median(gray[120:450], axis=0)
    return line < .55 * np.percentile(line, 75)


def _panel_stripe(rgb, gray):
    """本公寓白门的深灰竖边。棕色的卫生间门框也很暗，须另查通道色差。"""
    spans = _runs(_panel_edge(gray))
    left, right = _longest_run(spans)
    if right - left < 10:
        return left, right, False, False
    color = np.median(rgb[120:450, left:right], axis=(0, 1))
    neutral = np.ptp(color) <= .25 * max(float(color.max()), 1.)
    unique = np.count_nonzero(spans[:, 1] - spans[:, 0] >= 10) == 1
    return left, right, neutral, unique


def _runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def _longest_run(spans):
    return max(spans, key=lambda span: span[1] - span[0], default=(0, 0))


def _growing_edge(first, last):
    return 10 < first <= EARLY_EDGE_PX and first < last <= LATE_EDGE_PX


def _projected_step(history, current):
    """连续、同侧的门边刚滑出画面时，检查前两帧是否支持再走一窗。"""
    spans = (*history, current)
    if current[0] == 0:
        # 镜像后只检查右边界。前后两次都要向外移动，且相邻条纹仍重叠。
        spans = tuple((640 - r, 640 - l) for l, r in spans)
    (l0, r0), (l1, r1), (l2, r2) = spans
    if not (r2 == 640 and 320 <= l0 < l1 < r0 < r1 and l1 < l2 < r1):
        return False
    # 针孔模型下宽度与距离成反比。各留 1 px 误差，当前裁边不参与估距。
    width = r0 - l0
    growth = r1 - l1 - width
    if growth <= 2:
        return False
    low = CRUISE_M * ((width - 1) / (growth + 2) - 1)
    high = CRUISE_M * ((width + 1) / (growth - 2) - 1)
    return low > REBOUND_TURN_M and high <= .85


def _passage(depth):
    """单目预测值有尺度偏差。用相对峰值找有纵深的连续开口，另测正前方的近障碍。"""
    line = np.median(depth[235:405], axis=0)
    clear = float(np.quantile(line[192:448], .2))
    far = line > max(6., .65 * float(line.max()))
    left, right = _longest_run(_runs(far))
    return clear, int(right - left), _bearing((left + right) / 2) if right > left else None


def pixel_motion(previous, gray):
    """相邻决策图中可跟踪角点的位移中位数。没有证据时不能宣称已经稳定。"""
    points = cv2.goodFeaturesToTrack(previous, 120, .01, 8)
    if points is None or len(points) <= 10:
        return None
    tracked, valid, _ = cv2.calcOpticalFlowPyrLK(previous, gray, points, None)
    if tracked is None or valid is None or valid.sum() <= 10:
        return None
    motion = np.linalg.norm(tracked - points, axis=2)
    return float(np.median(motion[valid.astype(bool)]))


class DoorwayPolicy:
    name = "doorway_rgb"

    def __init__(self, vision, instruction):
        if not instruction.strip():
            raise ValueError("指令不能为空")
        self.vision = vision
        self.intent, self.intent_scores = vision.instruction(instruction)
        if self.intent not in ("after", "before", "stay", "other"):
            raise ValueError("不支持的穿门意图")
        self.phase = "find"
        self.previous = None
        self.action = SAFE
        self.turns = self.moves = self.braking = 0
        self.travel_m = 0.
        self.ranges = []
        self.executed_edges = self.pending_edges = NO_EDGES
        self.forward_steps = 0
        self.turn_run = self.center_turns = 0
        self.pending_turn = SAFE
        self.corrected = False
        self.remaining = math.inf
        self.stop_requested = False
        self.last_decision = {}

    def note_executed(self, action):
        # 标定看连续执行的同向转动，图像证据只认对准唯一门边且未被覆盖的动作。
        if action in (LEFT, RIGHT):
            self.turn_run = self.turn_run + 1 if action == self.action else 1
        else:
            self.turn_run = 0
        if self.turn_run and action == self.pending_turn:
            self.center_turns = self.center_turns + 1 if action == self.action else 1
        else:
            self.center_turns = 0
        self.pending_turn = SAFE
        self.action = action
        self.forward_steps = self.forward_steps + 1 if action == FORWARD else 0
        self.executed_edges = self.pending_edges if action == FORWARD else NO_EDGES
        self.pending_edges = NO_EDGES
        if action in (LEFT, RIGHT):
            self.turns += 1
        elif action == FORWARD:
            # 走到门边后还要寻找侧面的开口。转向预算只限制同一次原地搜索。
            self.turns = 0
        if self.phase == "cross" and action == FORWARD:
            self.travel_m += STARTUP_M[self.moves] if self.moves < len(STARTUP_M) else CRUISE_M
            self.moves += 1
        if self.phase == "brake" and action == SAFE:
            self.braking += 1

    def __call__(self, rgb, depth, state):
        if depth is not None or state is not None:
            raise ValueError("穿门策略只接受单目 RGB")
        if rgb.shape != (640, 640, 3) or rgb.dtype != np.uint8:
            raise ValueError("需要 640×640 RGB uint8 图像")
        start = time.perf_counter()
        self.stop_requested = False
        first = not self.last_decision
        self.last_decision = {"rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest()}
        if first:
            self.last_decision["intent_scores"] = self.intent_scores
        action, label = self._step(rgb)
        self.last_decision.update(intent=self.intent, door_phase=label, action_proposed=action)
        return action, (time.perf_counter() - start) * 1000.

    def _step(self, rgb):
        if self.intent == "stay":
            self.stop_requested = True
            return SAFE, "stay"
        if self.intent == "other" or self.phase == "hold" or self.turns >= MAX_TURNS:
            return SAFE, "hold"
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        if np.ptp(rgb) < 5 or np.array_equal(gray, self.previous):
            self.phase = "hold"
            return SAFE, "stale"
        depth = self.vision.distance(rgb)
        if depth.shape != gray.shape or not np.isfinite(depth).all() or depth.min() <= 0:
            self.phase = "hold"
            return SAFE, "invalid_depth"
        clear, width, angle = _passage(depth)
        self.last_decision.update(clear_m=clear, gap_px=width, bearing_deg=angle)
        old, self.previous = self.previous, gray

        # 进入后只跟踪当前通道，不能因近景开口短暂变窄而重新找门。
        if self.phase == "brake":
            shift = pixel_motion(old, gray)
            self.last_decision["motion_px"] = shift
            if self.braking < 2 or shift is None or not shift <= MAX_MOTION_PX:
                return SAFE, "settle"
            if width >= TRACK_GAP_PX and clear > CLEAR_M and self._hall(rgb):
                self.stop_requested = True
                return SAFE, "stop"
            return SAFE, "uncertain"
        if self.phase == "cross":
            self.last_decision["travel_m"] = self.travel_m
            if width < TRACK_GAP_PX or clear <= CLEAR_M or abs(angle) > TRACK_DEG:
                self.phase = "hold"
                return SAFE, "lost"
            if self.travel_m >= MIN_TRAVEL_M:
                self.phase = "brake"
                return SAFE, "brake"
            return FORWARD, "cross"
        if width >= ENTER_GAP_PX:
            if abs(angle) > ALIGN_DEG:
                # 左扫中遇到非目标房间的纵深，贸然右转会在同一扇门前反复掉头。
                if self.phase == "find" and angle > 0 and not self._hall(rgb):
                    return LEFT, "seek"
                return (LEFT if angle < 0 else RIGHT), "align"
            # 已对准开口但前方净空不足，不能退回接近门板的前进逻辑。
            if self.phase == "approach" and clear <= CLEAR_M:
                return SAFE, "blocked"
            if clear > CLEAR_M and self._hall(rgb):
                if self.intent == "before":
                    self.phase = "brake"
                    return SAFE, "near_side"
                self.phase = "cross"
                return FORWARD, "enter"
            if self.phase == "find":
                return LEFT, "seek"
        if self.phase == "find":
            return self._find_panel(rgb, gray, clear)
        if self.phase == "approach":
            return self._approach(_panel_stripe(rgb, gray), clear)
        return LEFT, "search"

    def _hall(self, rgb):
        score = self.vision.hall_score(rgb)
        self.last_decision["hall_score"] = score
        return score > HALL_SCORE

    def _find_panel(self, rgb, gray, clear):
        score = self.vision.panel_score(rgb)
        self.last_decision["panel_score"] = score
        if score < PANEL_SCORE or clear < .75 or np.std(gray) < 8:
            return LEFT, "find_door"
        stripe = _panel_stripe(rgb, gray)
        left, right, valid, unique = stripe
        angle = _bearing((left + right) / 2) if valid else None
        self.last_decision["stripe_deg"] = angle
        if angle is None:
            return LEFT, "find_axis"
        turn = LEFT if angle < 0 else RIGHT
        if abs(angle) > ALIGN_DEG:
            self.pending_turn = turn if unique else SAFE
            return turn, "center_stripe"
        # 连转后门边越过中线。只有反转一窗能缩小偏差时才纠正，同一次找门最多一次。
        if (unique and not self.corrected and self.center_turns >= 2 and self.turn_run <= 5
                and turn != self.action and 2 * abs(angle) > REVERSE_DEG):
            self.corrected = True
            return turn, "correct_stripe"
        # 转向后以竖边为准，避免两个方向估计先后触发相反的离散动作。
        if self.action not in (LEFT, RIGHT):
            heading = vanishing_angle(gray)
            self.last_decision["vanishing_deg"] = heading
            if heading is not None and abs(heading) > 8:
                return (LEFT if heading < 0 else RIGHT), "center"
        self.phase = "approach"
        return self._approach(stripe, clear)

    def _approach(self, stripe, clear):
        # 近处门板占满画面时，单目测距会突然跳远。连续前进中限制反弹，转向后清空旧观测。
        if self.action == FORWARD:
            self.ranges = [r - CRUISE_M for r in self.ranges[-2:]]
        else:
            self.ranges = []
            self.remaining = math.inf
        self.ranges.append(clear)
        estimate = float(np.median(self.ranges))
        if self.remaining < .90:
            estimate = min(estimate, self.remaining - .10)
        self.remaining = estimate
        left, right, valid, _ = stripe
        edge = int(right - left)
        history = self.executed_edges
        first, last = (r - l for l, r in history)
        self.executed_edges = self.pending_edges = NO_EDGES
        self.last_decision.update(remaining_m=estimate, edge_px=edge, previous_edges=[first, last])
        close_edge = estimate <= EDGE_TURN_M and edge >= NEAR_EDGE_PX
        complete = valid and min(left, 640 - right) >= FRAME_BORDER_PX
        growing = _growing_edge(first, last)
        # 暗图测距可能提前反弹。仅在已有两帧证据且当前完整窄边继续变宽时推迟复核。
        rebound = estimate <= REBOUND_TURN_M and clear >= REBOUND_M
        if growing and complete and _growing_edge(last, edge):
            rebound = False
        if min(estimate, clear) > MIN_PANEL_RANGE_M and not (close_edge or rebound):
            if complete:
                self.pending_edges = (history[-1], (int(left), int(right)))
            return FORWARD, "approach"
        # 已转入搜索，最多补这一窗。当前边可能已被裁切，单帧近障仍能否决。
        self.phase = "search"
        if growing and valid and clear > MIN_PANEL_RANGE_M and edge < NEAR_EDGE_PX:
            return FORWARD, "check_edge"
        if (rebound and estimate > MIN_PANEL_RANGE_M and valid and edge < last and not close_edge
                and self.forward_steps >= len(STARTUP_M) + 2 and _projected_step(history, (left, right))):
            return FORWARD, "check_projection"
        return LEFT, "search"
