"""在同一条自采运动路径上，分别估计出门和留室的终局回报。"""
import math

import torch
from torch.nn import functional as F


def _before(log_prob):
    # 第 k 窗先决定是否停机，因此只累积此前运动和未停的概率。
    return F.pad(log_prob.cumsum(-1)[..., :-1], (1, 0))


def prefix_returns(move, stop, actions, rewards, lengths):
    """整条路径等概率选一句采样。返回 [批, 句]，训练时最大化其均值。

    move、stop 为两句各窗的原始分数，actions 是共享实执。lengths 包含
    首次碰撞动作所在窗，rewards 是各窗运动前改为 STOP 的严格验收结果。
    """
    if actions.ndim != 2 or actions.dtype != torch.long or lengths.dtype != torch.long:
        raise ValueError("实执动作须为二维 long，长度须为 long")
    batch, steps = actions.shape
    if not batch or not 1 <= steps <= 64 or lengths.shape != (batch,):
        raise ValueError("每条路径须有 1 至 64 窗及对应的长度")
    shape = (batch, 2, steps)
    if move.shape != (*shape, 4) or stop.shape != shape or rewards.shape != shape:
        raise ValueError("两句的四运动、STOP 和终局结果须与实执逐窗对齐")
    if not move.is_floating_point() or not stop.is_floating_point():
        raise ValueError("运动和 STOP 分数须为浮点数")
    if ((lengths < 1) | (lengths > steps)).any():
        raise ValueError("路径长度超出有效窗范围")

    # 先抹掉填充，避免越界索引或无效分数在反向传播时污染合法窗。
    padding = torch.arange(steps, device=actions.device) >= lengths[:, None]
    actions = actions.masked_fill(padding, 0)
    move = move.masked_fill(padding[:, None, :, None], 0)
    stop = stop.masked_fill(padding[:, None], 0)
    rewards = rewards.masked_fill(padding[:, None], 0)
    if ((actions < 0) | (actions > 3)).any():
        raise ValueError("有效窗必须有 0 至 3 的实执动作")
    if not torch.isfinite(move).all() or not torch.isfinite(stop).all():
        raise ValueError("有效窗的运动和 STOP 分数必须有限")
    if not ((rewards == 0) | (rewards == 1)).all():
        raise ValueError("终局结果只能是 0 或 1")

    # 长前缀的对数概率可能低于 -600，半精度会丢掉混合分母的 log(2)。
    move = move.to(torch.promote_types(move.dtype, torch.float32))
    stop = stop.to(torch.promote_types(stop.dtype, torch.float32))
    chosen = actions[:, None, :, None].expand(-1, 2, -1, -1)
    log_move = F.log_softmax(move, dim=-1).gather(-1, chosen).squeeze(-1)
    log_prefix = _before(log_move)
    # 分母是采样时两句的混合概率。让它参与反传会抵消运动梯度。
    log_total = torch.logsumexp(log_prefix, dim=1, keepdim=True)
    log_ratio = log_prefix - log_total.detach() + math.log(2)
    log_stop = _before(F.logsigmoid(-stop)) + F.logsigmoid(stop)
    weight = (log_ratio + log_stop).exp()
    return (weight * rewards).sum(-1)
