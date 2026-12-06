"""相机射线几何、IMU 重力对齐编码、软到达终止监督与机体系 Pure-Pursuit DAgger 教师。

AirSim / AerialVLN 坐标系约定（NED）：
  x 向前（北），y 向右（东），z 向下（高度上升则 z 减小）；
  偏航角 yaw 从 +x 向 +y 顺时针为正：bearing > 0 为目标在右侧（RIGHT=3），bearing < 0 为左侧（LEFT=2）；
  目标高于机体（goal_z < pos_z，即 dz < 0）对应上升（UP=4），反之为下降（DOWN=5）。
"""
from __future__ import annotations

import math

import numpy as np
import torch

OFFICIAL_ACTION_NAMES = {
    0: "STOP",
    1: "FORWARD",
    2: "LEFT",
    3: "RIGHT",
    4: "UP",
    5: "DOWN",
    6: "MOVE_LEFT",
    7: "MOVE_RIGHT",
}
# 运动头只预测 7 个非终止动作（内部下标 0..6 对应官方动作 1..7），彻底解除 STOP 与运动分类的耦合竞争
MOTION_ACTION_IDS = (1, 2, 3, 4, 5, 6, 7)
MOTION_NAMES = tuple(OFFICIAL_ACTION_NAMES[i] for i in MOTION_ACTION_IDS)


def pose_rpy_ned(poses: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """从 [x, y, z, qx, qy, qz, qw] 提取机体 (roll, pitch, yaw) 弧度。"""
    qx = poses[:, 3].astype(np.float64)
    qy = poses[:, 4].astype(np.float64)
    qz = poses[:, 5].astype(np.float64)
    qw = poses[:, 6].astype(np.float64)
    roll = np.arctan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
    sin_p = np.clip(2.0 * (qw * qy - qz * qx), -1.0, 1.0)
    pitch = np.arcsin(sin_p)
    yaw = np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    return roll.astype(np.float32), pitch.astype(np.float32), yaw.astype(np.float32)


def imu_roll_pitch_from_poses(poses: np.ndarray) -> np.ndarray:
    """提取机载 IMU 可测的横滚与俯仰角 [T, 2]（绝不泄露世界坐标 x,y,z 或全局航向 yaw）。"""
    if len(poses) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    roll, pitch, _ = pose_rpy_ned(poses)
    return np.stack([roll, pitch], axis=-1)


def build_PatchRayGrid(grid_h: int = 7, grid_w: int = 7, fov_deg: float = 90.0) -> torch.Tensor:
    """生成机体系相机归一化射线网格 [N_p, 3]，顺序为 (前向 +x, 右向 +y, 下向 +z)。"""
    half_tan = math.tan(math.radians(fov_deg) * 0.5)
    us = (torch.arange(grid_w, dtype=torch.float32) + 0.5) / grid_w * 2.0 - 1.0
    vs = (torch.arange(grid_h, dtype=torch.float32) + 0.5) / grid_h * 2.0 - 1.0
    vy, ux = torch.meshgrid(vs, us, indexing="ij")
    dirs = torch.stack([torch.ones_like(ux), ux * half_tan, vy * half_tan], dim=-1)
    dirs = dirs / torch.linalg.norm(dirs, dim=-1, keepdim=True).clamp_min(1e-6)
    return dirs.reshape(grid_h * grid_w, 3)


def gravity_aligned_ray_features(base_rays: torch.Tensor, imu_rp: torch.Tensor) -> torch.Tensor:
    """用机载 IMU (roll, pitch) 把相机补丁射线旋转到水平重力对齐系，输出 [B, T, N_p, 6]。

    6 维几何特征：(rx, ry, rz, sin_az, cos_az, sin_el)。
    水平镜像翻转图像时 ry 与 sin_az 严格反号，从数学上打破全局池化的左右置换不变性。
    """
    roll = imu_rp[..., 0]
    pitch = imu_rp[..., 1]
    cr, sr = torch.cos(roll), torch.sin(roll)
    cp, sp = torch.cos(pitch), torch.sin(pitch)
    # R_y(pitch) * R_x(roll) 把机体射线旋回水平系（保留相对机头的水平方位角，消除俯仰/横滚引起的地平线漂移）
    rx0, ry0, rz0 = base_rays[:, 0], base_rays[:, 1], base_rays[:, 2]
    ry1 = cr.unsqueeze(-1) * ry0 - sr.unsqueeze(-1) * rz0
    rz1 = sr.unsqueeze(-1) * ry0 + cr.unsqueeze(-1) * rz0
    rx2 = cp.unsqueeze(-1) * rx0 + sp.unsqueeze(-1) * rz1
    rz2 = -sp.unsqueeze(-1) * rx0 + cp.unsqueeze(-1) * rz1
    az = torch.atan2(ry1, rx2.clamp_min(1e-6))
    sin_el = (-rz2).clamp(-1.0, 1.0)
    return torch.stack([rx2, ry1, rz2, torch.sin(az), torch.cos(az), sin_el], dim=-1)


def supervision_targets(
    poses: np.ndarray,
    actions: np.ndarray,
    goal_xyz: list[float] | np.ndarray,
    soft_radius_m: float = 15.0,
    soft_sigma_m: float = 8.0,
) -> dict[str, np.ndarray]:
    """从专家轨迹构造解耦训练标签（仅用于训练损失，推理阶段绝不读取位姿或终点）。

    返回：
      motion_labels: [T] int64，取值 0..6（对应官方 1..7）；原标签为 STOP(0) 或无效帧处置 -100。
      stop_targets:  [T] float32，软到达监督：专家显式 STOP 步为 1.0；末段（进度 >= 0.82 且进入 15m 圈）
                     按高斯距离核平滑升温，消除「圈内 15.3% 帧被硬标为 0、最后 1 帧突变为 1」的梯度冲突。
      bearing_sc:    [T, 2] float32，目标相对机头的 (sin β, cos β)。
      log_dist:      [T] float32，log1p(2D 终点距离)。
      progress:      [T] float32，沿专家轨迹的累计弧长比例 [0, 1]。
    """
    n = len(actions)
    if n == 0:
        return {
            "motion_labels": np.zeros((0,), dtype=np.int64),
            "stop_targets": np.zeros((0,), dtype=np.float32),
            "bearing_sc": np.zeros((0, 2), dtype=np.float32),
            "log_dist": np.zeros((0,), dtype=np.float32),
            "progress": np.zeros((0,), dtype=np.float32),
        }
    _, _, yaw = pose_rpy_ned(poses[:n])
    dx = float(goal_xyz[0]) - poses[:n, 0]
    dy = float(goal_xyz[1]) - poses[:n, 1]
    bearing = (np.arctan2(dy, dx) - yaw + np.pi) % (2.0 * np.pi) - np.pi
    dist_xy = np.hypot(dx, dy).astype(np.float32)

    step_ds = np.linalg.norm(np.diff(poses[:n, :3], axis=0), axis=1) if n > 1 else np.zeros((0,), dtype=np.float32)
    cum = np.concatenate([[0.0], np.cumsum(step_ds)]).astype(np.float32)
    total_len = float(cum[-1])
    progress = cum / total_len if total_len > 1e-5 else np.linspace(0.0, 1.0, n, dtype=np.float32)

    motion = np.where((actions >= 1) & (actions <= 7), actions - 1, -100).astype(np.int64)
    in_terminal_zone = (dist_xy <= soft_radius_m) & (progress >= 0.82)
    soft_decay = np.exp(-0.5 * (dist_xy / max(soft_sigma_m, 1e-3)) ** 2).astype(np.float32)
    stop_targets = np.where(in_terminal_zone, 0.85 * soft_decay, 0.0).astype(np.float32)
    stop_targets = np.where(actions == 0, 1.0, stop_targets).astype(np.float32)

    return {
        "motion_labels": motion,
        "stop_targets": stop_targets,
        "bearing_sc": np.stack([np.sin(bearing), np.cos(bearing)], axis=-1).astype(np.float32),
        "log_dist": np.log1p(dist_xy).astype(np.float32),
        "progress": progress.astype(np.float32),
    }


def _wrap_pi(rad: float) -> float:
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


def _carrot_point(pos_xyz: tuple[float, float, float], ref_xyz: np.ndarray, lookahead_m: float) -> tuple[np.ndarray, int, float]:
    """在参考路径上找最近点，并沿路径向前推进 lookahead_m 米作为胡萝卜引导点。"""
    diffs = ref_xyz[:, :3] - np.asarray(pos_xyz, dtype=np.float64)
    dists = np.linalg.norm(diffs, axis=1)
    nearest_idx = int(np.argmin(dists))
    nearest_d = float(dists[nearest_idx])
    acc = 0.0
    idx = nearest_idx
    while idx + 1 < len(ref_xyz) and acc < lookahead_m:
        step = float(np.linalg.norm(ref_xyz[idx + 1, :3] - ref_xyz[idx, :3]))
        acc += step
        idx += 1
    return ref_xyz[idx, :3], nearest_idx, nearest_d


def pure_pursuit_teacher_action(
    pos_xyz: tuple[float, float, float] | list[float],
    yaw_rad: float,
    ref_poses: np.ndarray,
    goal_xyz: tuple[float, float, float] | list[float],
    stop_radius_m: float = 15.0,
    lookahead_m: float = 15.0,
    turn_thresh_deg: float = 15.0,
    z_thresh_m: float = 2.0,
) -> tuple[int, str]:
    """机体系 Pure-Pursuit 纠偏教师：消除旧 world_label 反向 180° 时误标 UP 的坐标变换缺陷。

    规则：
      1. 已进入终点水平半径且高度差 <= 3m、路径接近尾段 -> STOP(0)
      2. 将前方 lookahead_m 胡萝卜点投到当前学生机体系：水平偏角 > 15° 先转向对准（RIGHT=3 / LEFT=2）
      3. 航向已对准后，高度偏差超过阈值先调高（dz < -z_thresh -> UP=4，dz > z_thresh -> DOWN=5）
      4. 其余状态稳定前飞 FORWARD(1)
    """
    ref_arr = np.asarray(ref_poses, dtype=np.float64)
    px, py, pz = float(pos_xyz[0]), float(pos_xyz[1]), float(pos_xyz[2])
    gx, gy, gz = float(goal_xyz[0]), float(goal_xyz[1]), float(goal_xyz[2])
    carrot, nearest_idx, _ = _carrot_point((px, py, pz), ref_arr, lookahead_m)

    goal_xy_d = math.hypot(gx - px, gy - py)
    near_end = nearest_idx >= max(0, len(ref_arr) - 6)
    if goal_xy_d <= stop_radius_m and abs(gz - pz) <= 3.0 and near_end:
        return 0, "stop_goal"

    bearing = _wrap_pi(math.atan2(float(carrot[1]) - py, float(carrot[0]) - px) - float(yaw_rad))
    turn_lim = math.radians(turn_thresh_deg)
    if bearing > turn_lim:
        return 3, "align_right"
    if bearing < -turn_lim:
        return 2, "align_left"

    horiz_d = math.hypot(float(carrot[0]) - px, float(carrot[1]) - py)
    dz = float(carrot[2]) - pz
    # 仅在垂直高度差超过阈值且坡度显著陡于常规巡航（|dz| > 0.45 * 水平距离）时才纯升降，避免缓坡全程误打 UP/DOWN
    vert_gate = max(z_thresh_m, 0.45 * horiz_d)
    if dz < -vert_gate:
        return 4, "climb_up"
    if dz > vert_gate:
        return 5, "descend_down"
    return 1, "pursuit_forward"
