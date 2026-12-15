"""门洞无教师策略。每窗只读单目图块、原句特征和上一实执动作。"""
from dataclasses import dataclass
import math

import torch
from torch import nn

from proto.direct_vln import CausalALiBiTemporal, PREV_ACTION_NONE

WINDOWS = 64
DIM = 256


@dataclass(frozen=True)
class _State:
    sentence: torch.Tensor
    language_motion: bool
    history: torch.Tensor


class DoorwayTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.image = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, DIM))
        self.row = nn.Parameter(torch.randn(5, 1, DIM) * .02)
        self.column = nn.Parameter(torch.randn(1, 5, DIM) * .02)
        self.language = nn.Sequential(nn.LayerNorm(2560), nn.Linear(2560, DIM), nn.LayerNorm(DIM))
        self.attention = nn.MultiheadAttention(DIM, 8, batch_first=True)
        self.visual_norm = nn.LayerNorm(DIM)
        self.action = nn.Embedding(5, DIM)
        self.temporal = CausalALiBiTemporal(DIM, 8, 4, dropout=0, max_history=WINDOWS)
        self.move = nn.Linear(DIM, 4)
        self.stop = nn.Linear(DIM, 1)
        # 两组从相同的均匀运动分布和 1/65 的停机概率开始采样。
        nn.init.zeros_(self.move.weight)
        nn.init.zeros_(self.move.bias)
        nn.init.zeros_(self.stop.weight)
        nn.init.constant_(self.stop.bias, -math.log(WINDOWS))

    def _fuse(self, images, sentences, previous, language_motion):
        batch, steps = images.shape[:2]
        patches = self.image(images.flatten(0, 1)) + (self.row + self.column).flatten(0, 1)
        words = sentences[:, None]
        if not language_motion:
            words = torch.cat((words, torch.zeros_like(words)), dim=1)

        # 两个查询只看同一帧图块，彼此不可见。进入时序前把两条历史分到不同批行。
        query = self.language(words)[:, None].expand(-1, steps, -1, -1).flatten(0, 1)
        visual, _ = self.attention(query, patches, patches, need_weights=False)
        fused = (self.visual_norm(visual) + query).unflatten(0, (batch, steps))
        # 旧单流时序层忽略 prev_actions，必须在这里加入上一实执。
        fused = fused + self.action(previous)[:, :, None]
        return fused.transpose(1, 2).flatten(0, 1)

    def _predict(self, images, sentences, previous, language_motion, history=None):
        if images.ndim != 4 or images.shape[2:] != (25, 768):
            raise ValueError("每窗需要 5×5 个 768 维图块")
        batch, steps = images.shape[:2]
        past = 0 if history is None else history.size(1)
        if not batch or not steps or past + steps > WINDOWS or sentences.shape != (batch, 2560):
            raise ValueError("每次飞行需要一条原句和 1 至 64 窗画面")
        if not torch.isfinite(images).all() or not torch.isfinite(sentences).all():
            raise ValueError("图块和原句特征必须有限")
        if type(language_motion) is not bool:
            raise ValueError("运动是否读取原句须为布尔值")
        if not isinstance(previous, torch.Tensor) or previous.dtype != torch.long or previous.shape != (batch, steps):
            raise ValueError("每窗需要一个 long 型上一实执动作码")
        if not past and (previous[:, 0] != PREV_ACTION_NONE).any():
            raise ValueError("首窗须用哨兵 4")
        executed = previous if past else previous[:, 1:]
        if ((executed < 0) | (executed >= 4)).any():
            raise ValueError("首窗以后只接受实执动作 0 至 3")

        fused = self._fuse(images, sentences, previous, language_motion)
        output, history = self.temporal(fused, history)
        streams = output.unflatten(0, (batch, -1))
        move = self.move(streams[:, -1])
        stop = self.stop(streams[:, 0]).squeeze(-1)
        return move, stop, history

    def forward(self, images, sentences, previous, *, language_motion=True):
        """整段训练。右填充用有限图块和动作 0，由损失按实际长度屏蔽。"""
        move, stop, _ = self._predict(images, sentences, previous, language_motion)
        return move, stop

    @torch.no_grad()
    def step(self, image, sentence, previous, state=None, *, language_motion=True):
        """逐窗推理。新回合或换句后必须从首窗重算。"""
        if not isinstance(previous, torch.Tensor) or previous.ndim != 1:
            raise ValueError("逐窗推理需要每条轨迹的上一实执动作")
        if state is not None and (state.language_motion != language_motion or not torch.equal(state.sentence, sentence)):
            raise ValueError("更换原句或运动条件须从首窗重算")
        history = None if state is None else state.history
        move, stop, history = self._predict(image[:, None], sentence, previous[:, None], language_motion, history)
        original = sentence.detach().clone() if state is None else state.sentence
        return move[:, 0], stop[:, 0], _State(original, language_motion, history)
