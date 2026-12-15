"""门洞学生。冻结的图文编码器只提供特征，四动作和 STOP 由同一时序网络预测。"""
from hashlib import sha256
import math
import re
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from proto.direct_vln import PREV_ACTION_NONE
from proto.doorway_vision import FOCUS

SCHEMA = "uavrgb.doorway-student.v1"
SEED = 421


def backbone():
    from proto.dino_encoder import DinoV3Encoder, WEIGHTS_SHA256

    if DinoV3Encoder.sha256() != WEIGHTS_SHA256:
        raise ValueError("DINOv3 权重摘要不符")
    return DinoV3Encoder(dtype="bfloat16"), WEIGHTS_SHA256


def load_model(path, language_sha, vision_sha):
    record = torch.load(path, weights_only=True, map_location="cpu")
    return restore_model(record, language_sha, vision_sha)


def restore_model(record, language_sha, vision_sha):
    """训练回执与飞行入口必须能恢复同一份可用的网络。"""
    if record["schema"] != SCHEMA or record["seed"] != SEED:
        raise ValueError("门洞学生权重协议不符")
    if record["language_sha256"] != language_sha or record["prompt"] != FOCUS:
        raise ValueError("学生拟合时的语言模型或提示已改变")
    if record.get("vision_sha256") != vision_sha:
        raise ValueError("学生拟合时的视觉模型已改变")
    if not re.fullmatch("[0-9a-f]{64}", record.get("fit_sha256", "")):
        raise ValueError("缺少学生拟合清单的有效摘要")
    net = DoorwayStudent(torch.zeros(2560))
    try:
        net.load_state_dict(record["state"])
    except (KeyError, RuntimeError, TypeError) as exc:
        raise ValueError("学生权重缺失或与网络结构不符") from exc
    if not all(torch.isfinite(v).all() for v in net.state_dict().values()):
        raise ValueError("学生权重无效")
    return net.eval()


@torch.no_grad()
def pool_rgb(encoder, rgb):
    if not isinstance(rgb, np.ndarray) or rgb.shape != (640, 640, 3) or rgb.dtype != np.uint8:
        raise ValueError("需要 640×640 的单目 RGB uint8 图像")
    patches, grid = encoder.encode(rgb)
    if (grid.grid_h, grid.grid_w) != (40, 40) or patches.shape != (1, 1600, 768):
        raise ValueError("需要原生 40×40 的 DINOv3 特征")
    return patches.float().reshape(1, 5, 8, 5, 8, 768).mean((2, 4)).reshape(1, 25, 768)


class DoorwayStudent(nn.Module):
    def __init__(self, center):
        super().__init__()
        self.register_buffer("center", center.detach().clone())
        self.image = nn.Sequential(
            nn.LayerNorm(768), nn.Linear(768, 32), nn.GELU(), nn.Flatten(-2),
            nn.Linear(25 * 32, 128), nn.LayerNorm(128), nn.GELU(),
        )
        self.language = nn.Sequential(nn.Linear(2560, 128), nn.GELU(), nn.Linear(128, 64), nn.LayerNorm(64))
        self.action = nn.Embedding(5, 24)
        self.history = nn.GRU(128 + 24, 128, batch_first=True)
        self.fusion = nn.Sequential(nn.Linear(128 + 64 + 128, 128), nn.LayerNorm(128), nn.GELU())
        self.move = nn.Linear(128, 4)
        self.stop = nn.Linear(128, 1)

    def project(self, sentence):
        unit = F.normalize(sentence - self.center, dim=-1)
        return self.language(unit * math.sqrt(self.center.numel()))

    def observe(self, images, previous, state=None):
        current = self.image(images)
        prior, hidden = state if state is not None else (torch.zeros_like(current[:, :1]), None)
        # 第 t 窗只能回顾第 t-1 帧和真正执行的动作。当前画面单独进入融合层。
        frames = torch.cat((prior, current[:, :-1]), dim=1)
        memory, hidden = self.history(torch.cat((frames, self.action(previous)), dim=-1), hidden)
        return current, memory, (current[:, -1:], hidden)

    def scores(self, current, memory, embedding):
        words = embedding[:, None].expand(-1, current.size(1), -1)
        fused = self.fusion(torch.cat((current, words, memory), dim=-1))
        return self.move(fused), self.stop(fused).squeeze(-1)

    def forward(self, images, embedding, previous, state=None):
        current, memory, state = self.observe(images, previous, state)
        move, stop = self.scores(current, memory, embedding)
        return move, stop, state


class StudentPolicy:
    name = "doorway_student"

    @torch.inference_mode()
    def __init__(self, encoder, model, sentence):
        if sentence.shape != (1, 2560) or not torch.isfinite(sentence).all():
            raise ValueError("每次飞行只能使用一条有效指令")
        self.encoder = encoder
        self.model = model
        self.words = model.project(sentence)
        self.state = None
        self.previous = PREV_ACTION_NONE
        self.pending = self.stop_requested = False
        self.last_decision = {}

    def note_executed(self, action):
        if not self.pending or type(action) is not int or action not in range(4):
            raise ValueError("缺失决策或执行动作无效")
        self.previous = action
        self.pending = False

    @torch.inference_mode()
    def __call__(self, rgb, depth, state):
        if depth is not None or state is not None or self.pending:
            raise ValueError("只接收单目画面，上一窗动作须先回写")
        start = time.perf_counter()
        visual = pool_rgb(self.encoder, rgb).unsqueeze(1)
        previous = torch.tensor([[self.previous]], device=self.words.device)
        logits, stop, memory = self.model(visual, self.words, previous, self.state)
        if not (torch.isfinite(logits).all() and torch.isfinite(stop).all()):
            raise ValueError("学生的动作或 STOP 分数无效")
        action = int(logits[0, 0].argmax())
        prob = stop.sigmoid().item()
        self.stop_requested = prob >= .5
        self.last_decision = dict(previous=self.previous, action_proposed=action, action_logits=logits[0, 0].tolist(),
                                  stop_prob=prob, rgb_sha256=sha256(rgb.tobytes()).hexdigest())
        self.state = memory
        self.pending = True
        return action, (time.perf_counter() - start) * 1000
