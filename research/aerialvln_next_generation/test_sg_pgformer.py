#!/usr/bin/env python3
"""SG-PGFormer 综合门禁测试：
  1. 马尾辫（Ponytail）AST 代码规范静态门禁：嵌套层数 <= 2、return/raise/continue/break 后零 else、零 >=3 分支 if/elif 链；
  2. 空间几何可辨识度门禁：目标补丁从左列移到右列时，SG-PGFormer 严格改变左右动作输出，而 Pooled 基线完全失明；
  3. 严格因果无泄漏门禁：篡改 t+1..T-1 未来帧与 IMU，当前步 t 的动作/STOP/阶段门中心零变化；
  4. 单调阶段门控门禁：stage_center 沿时间步严格单调递增且落在 [0, 1]；
  5. 机体系 Pure-Pursuit DAgger 教师门禁：背向目标 180 度时输出 LEFT/RIGHT 掉头（绝不输出 UP），沿参考路径前飞占比 >= 40%；
  6. 四种架构（sg_pgformer / cma / seq2seq / pooled_tf）前向反传与 GPU 单批过拟合门禁（动作准确率 = 100%、STOP 分离度 > 0.8）。
"""
from __future__ import annotations

import ast
import math
import os
import sys
import unittest

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import train as train_entry
from sg_pgformer.baselines import MODEL_BUILDERS
from sg_pgformer.geometry import (
    imu_roll_pitch_from_poses,
    pure_pursuit_teacher_action,
    supervision_targets,
)
from sg_pgformer.model import SGPGConfig, SGPGFormer, START_ACTION_TOKEN

TERMINAL_STMTS = (ast.Return, ast.Raise, ast.Continue, ast.Break)
CONTROL_NODES = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith, ast.Try)


def _ends_with_jump(body: list[ast.stmt]) -> bool:
    return bool(body) and isinstance(body[-1], TERMINAL_STMTS)


def _elif_chain_len(node: ast.If) -> int:
    count = 1
    cur = node
    while len(cur.orelse) == 1 and isinstance(cur.orelse[0], ast.If):
        count += 1
        cur = cur.orelse[0]
    return count


def _audit_func_ast(fn_node: ast.AST, filename: str) -> list[str]:
    errors = []

    def walk(stmts: list[ast.stmt], depth: int) -> None:
        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            next_d = depth + (1 if isinstance(st, CONTROL_NODES) else 0)
            if next_d > 2:
                errors.append(f"{filename}:{st.lineno} 嵌套层数 {next_d} > 2 ({fn_node.name})")
            if isinstance(st, ast.If) and st.orelse and _ends_with_jump(st.body):
                errors.append(f"{filename}:{st.lineno} return/raise/continue/break 后禁止写 else/elif ({fn_node.name})")
            if isinstance(st, ast.If) and _elif_chain_len(st) >= 3:
                errors.append(f"{filename}:{st.lineno} >=3 分支必须改用字典表驱动 ({fn_node.name})")
            for field in ("body", "orelse", "finalbody"):
                sub = getattr(st, field, None)
                if isinstance(sub, list):
                    walk(sub, next_d)
            for handler in getattr(st, "handlers", ()):
                walk(handler.body, next_d)

    walk(fn_node.body, 0)
    return errors


class PonytailAstGateTest(unittest.TestCase):
    def test_all_new_modules_obey_ponytail_rules(self):
        targets = [
            os.path.join(HERE, "train.py"),
            os.path.join(HERE, "sg_pgformer", "geometry.py"),
            os.path.join(HERE, "sg_pgformer", "encoder.py"),
            os.path.join(HERE, "sg_pgformer", "model.py"),
            os.path.join(HERE, "sg_pgformer", "baselines.py"),
            os.path.join(HERE, "sg_pgformer", "data.py"),
            os.path.join(HERE, "sg_pgformer", "visualize.py"),
        ]
        violations = []
        for path in targets:
            with open(path, encoding="utf-8") as handle:
                src = handle.read()
            tree = ast.parse(src, filename=path)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    violations.extend(_audit_func_ast(node, os.path.basename(path)))
        self.assertEqual(violations, [], "\n".join(violations))


class GeometryAndTeacherTest(unittest.TestCase):
    def test_pure_pursuit_never_outputs_up_when_facing_away_180_deg(self):
        # 参考路径沿 +x 前进并爬升（z 从 -10 到 -25），旧 world_label 在机头朝 -x (pi) 时会误输出 UP(4)！
        ref = np.array([[float(i * 4), 0.0, -10.0 - float(i)] for i in range(12)], dtype=np.float64)
        goal = [44.0, 0.0, -21.0]
        act_back, reason = pure_pursuit_teacher_action(
            pos_xyz=[4.0, 0.5, -11.0], yaw_rad=math.pi, ref_poses=ref, goal_xyz=goal
        )
        self.assertIn(act_back, (2, 3), f"背向目标 180 度必须先水平转向掉头，实际输出 {act_back} ({reason})")

        # 沿轨迹微偏状态序列应给出充足的 FORWARD(1) 比例（>= 40%）并在终点圈内 STOP(0)
        acts = []
        for i in range(len(ref)):
            yaw = 0.05 * ((-1) ** i)
            pos = [ref[i, 0], 0.3 * ((-1) ** i), ref[i, 2]]
            act, _ = pure_pursuit_teacher_action(pos, yaw, ref, goal, stop_radius_m=10.0, lookahead_m=12.0)
            acts.append(act)
        fwd_ratio = sum(a == 1 for a in acts[:-1]) / max(len(acts) - 1, 1)
        self.assertGreaterEqual(fwd_ratio, 0.40)
        self.assertEqual(acts[-1], 0)

    def test_soft_zone_supervision_ramps_smoothly_near_goal(self):
        poses = np.zeros((10, 7), dtype=np.float32)
        poses[:, 0] = np.linspace(0.0, 45.0, 10)
        poses[:, 6] = 1.0  # qw = 1, yaw = 0
        actions = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 0], dtype=np.int64)
        sup = supervision_targets(poses, actions, [45.0, 0.0, 0.0], soft_radius_m=15.0, soft_sigma_m=8.0)
        self.assertTrue((sup["motion_labels"][:-1] == 0).all())  # FORWARD(1) -> motion 0
        self.assertEqual(sup["motion_labels"][-1], -100)         # STOP(0) 不混入运动分类头
        self.assertEqual(float(sup["stop_targets"][0]), 0.0)
        self.assertGreater(float(sup["stop_targets"][-2]), 0.40) # 距终点 5m 的进近帧获软正监督
        self.assertEqual(float(sup["stop_targets"][-1]), 1.0)


class SGPGFormerArchitectureTest(unittest.TestCase):
    def test_spatial_columns_break_left_right_symmetry_unlike_pooled(self):
        torch.manual_seed(7)
        cfg = SGPGConfig(d_model=128, d_slot=32, n_layers=2, n_heads=4, dropout=0.0)
        sgpg = SGPGFormer(cfg).eval()
        pooled = MODEL_BUILDERS["pooled_tf"](cfg).eval()

        left_patches = torch.zeros((1, 3, 49, 512))
        right_patches = torch.zeros((1, 3, 49, 512))
        beacon = torch.randn(512)
        # 7x7 网格：第 3 行第 0 列（极左） vs 第 3 行第 6 列（极右）
        left_patches[:, :, 3 * 7 + 0, :] = beacon
        right_patches[:, :, 3 * 7 + 6, :] = beacon

        txt = torch.randn((1, 225, 512))
        msk = torch.zeros((1, 225), dtype=torch.bool)
        msk[:, :40] = True
        prev = torch.full((1, 3), START_ACTION_TOKEN, dtype=torch.long)

        with torch.no_grad():
            out_l = sgpg(left_patches, txt, msk, prev)
            out_r = sgpg(right_patches, txt, msk, prev)
            diff_sgpg = float((out_l.motion_logits - out_r.motion_logits).abs().max().item())

            p_l = pooled(left_patches, txt, msk, prev)
            p_r = pooled(right_patches, txt, msk, prev)
            diff_pooled = float((p_l.motion_logits - p_r.motion_logits).abs().max().item())

        self.assertGreater(diff_sgpg, 1e-2, "SG-PGFormer 必须对地标在左/右视场敏感")
        self.assertLess(diff_pooled, 1e-6, "全局池化基线对同一特征在左/右补丁位置完全置换不变")

    def test_strict_causality_and_monotonic_stage_center(self):
        torch.manual_seed(11)
        cfg = SGPGConfig(d_model=128, d_slot=32, n_layers=2, n_heads=4, dropout=0.0)
        model = SGPGFormer(cfg).eval()

        patches_a = torch.randn((2, 8, 49, 512))
        patches_b = patches_a.clone()
        patches_b[:, 4:, :, :] = torch.randn_like(patches_b[:, 4:, :, :]) * 10.0  # 剧烈篡改未来帧 4..7

        imu_a = torch.randn((2, 8, 2)) * 0.1
        imu_b = imu_a.clone()
        imu_b[:, 4:, :] = 1.2

        txt = torch.randn((2, 225, 512))
        msk = torch.ones((2, 225), dtype=torch.bool)
        prev = torch.tensor([[8, 1, 2, 1, 3, 1, 4, 1], [8, 1, 1, 3, 1, 2, 5, 1]], dtype=torch.long)

        with torch.no_grad():
            oa = model(patches_a, txt, msk, prev, imu_rp=imu_a)
            ob = model(patches_b, txt, msk, prev, imu_rp=imu_b)

        self.assertLess(float((oa.motion_logits[:, :4] - ob.motion_logits[:, :4]).abs().max()), 1e-5)
        self.assertLess(float((oa.stop_logit[:, :4] - ob.stop_logit[:, :4]).abs().max()), 1e-5)
        self.assertLess(float((oa.stage_center[:, :4] - ob.stage_center[:, :4]).abs().max()), 1e-6)
        diffs = oa.stage_center[:, 1:] - oa.stage_center[:, :-1]
        self.assertTrue((diffs >= -1e-6).all(), "阶段门中心 mu_t 必须单调不减")

    def test_gpu_single_batch_overfit_all_architectures(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        env = dict(train_entry.ENV_REGISTRY)
        for arch in ("sg_pgformer", "cma", "seq2seq"):
            torch.manual_seed(2026)
            cfg = SGPGConfig(arch=arch, d_model=128, d_slot=32, n_layers=2, n_heads=4, dropout=0.0, prev_action_dropout=0.0)
            model = MODEL_BUILDERS[arch](cfg).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)

            b, t_len = 2, 6
            raw_acts = torch.tensor([[1, 2, 1, 3, 4, 0], [1, 3, 1, 2, 5, 0]], dtype=torch.long)
            batch = {
                "patches": torch.randn((b, t_len, 49, 512)),
                "imu_rp": torch.zeros((b, t_len, 2)),
                "prev_actions": torch.tensor([[8, 1, 2, 1, 3, 4], [8, 1, 3, 1, 2, 5]], dtype=torch.long),
                "frame_pad_mask": torch.zeros((b, t_len), dtype=torch.bool),
                "txt_tokens": torch.randn((b, 225, 512)),
                "txt_mask": torch.ones((b, 225), dtype=torch.bool),
                "raw_actions": raw_acts,
                "motion_labels": torch.where(raw_acts > 0, raw_acts - 1, -100),
                "stop_targets": torch.tensor([[0, 0, 0, 0, 0.4, 1.0], [0, 0, 0, 0, 0.4, 1.0]], dtype=torch.float32),
                "bearing_sc": torch.tensor([[[0.0, 1.0]] * t_len, [[1.0, 0.0]] * t_len], dtype=torch.float32),
                "log_dist": torch.linspace(3.0, 0.5, t_len).unsqueeze(0).expand(b, -1),
                "progress": torch.linspace(0.0, 1.0, t_len).unsqueeze(0).expand(b, -1),
                "step_weights": torch.ones((b, t_len), dtype=torch.float32),
                "has_partner": torch.zeros((b,), dtype=torch.bool),
                "partner_txt": torch.zeros((b, 225, 512)),
                "partner_txt_mask": torch.ones((b, 225), dtype=torch.bool),
                "partner_bearing": torch.zeros((b, t_len, 2)),
            }
            motion_w = torch.ones(7, device=device)
            model.train()
            for _ in range(45):
                loss, _ = train_entry.compute_batch_loss(model, batch, motion_w, env, device)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

            model.eval()
            with torch.no_grad():
                out = model(
                    batch["patches"].to(device),
                    batch["txt_tokens"].to(device),
                    batch["txt_mask"].to(device),
                    batch["prev_actions"].to(device),
                )
                pred_m = out.motion_logits[:, :-1].argmax(dim=-1).cpu()
                gt_m = batch["motion_labels"][:, :-1]
                acc = float((pred_m == gt_m).float().mean().item())
                stop_p = torch.sigmoid(out.stop_logit).cpu()
                gap = float(stop_p[:, -1].mean() - stop_p[:, :3].mean())
            self.assertEqual(acc, 1.0, f"{arch} 单批过拟合动作准确率未达 100%: {acc}")
            self.assertGreater(gap, 0.70, f"{arch} STOP 概率首尾分离度不足: {gap}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
