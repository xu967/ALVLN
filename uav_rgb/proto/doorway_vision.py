"""门洞任务的语言模型和发布控制器的单目测距模型。"""
import hashlib
from pathlib import Path
import re
import sys
import unicodedata

import cv2
import numpy as np
import torch
from PIL import Image

DESTINATION = """你负责判断无人机导航任务是否超出可服务范围。无人机只能在原地、当前卧室出口内侧或外侧的公共过道停留。弄清实际的终点，特别注意排除用户禁止前往的地方，如果要求继续往前就以最后要停下的地方为准。
A 在卧室出口内侧或者刚出门的过道悬停
B 保持原位
C 目标是另一道门或其他房间，比如卫生间、浴室
D 其他任务，如靠近指定物品、到家具旁、找人、拍照等
指令：“{text}”
只回答字母："""
SCOPE = """你负责批准无人机的任务。只有一个允许抵达的地点：当前卧室出口的门槛附近，门里和门外都可以。用户说“出门”“出去”等也可以。判定最后的停留点，排除被否定的地点和只途经的位置。请判断指令属于下面的哪项。
A 要靠近出口或飞出卧室，停在门边或刚出门的过道口，未要求继续去别处。
B 保持现在的机位，原地停住，不需要往门飞。
C 需要去更远的地方或另一扇门，如去客厅深处、走廊中间、卫生间等。
D 需要找人、靠近具体的物件或其他任务。
用户：“{text}”
只答字母："""
SIDE = """你现在在房间里，面向出口。请判断用户真正指定的停止位置相对这扇门是在屋内还是屋外。只答一个字母。
A 屋外。比如跨出门、穿过门停、停在门那头或者外面的走廊。“出门后不要走远”也是屋外。
B 屋内。比如在门跟前、门槛以内停住，或者不准飞出去。门前就在屋内。
C 保持原地不动
D 其他或不清楚
指令：“{text}”
回答："""
STAY = """先明确终点，再回答一个字母。
A 原地不动，悬停点就是当前机位，不需要向任何目标移动。
B 前往出口，但留在房间里面，在门前或门内停。
C 离开房间，飞到门外面，在穿门之后停在过道上。
D 去其他地点或目标不清楚。
命令：“{text}”
选项："""
CONTINUE = """无人机悬停在卧室内，离门还有一定距离。只准它在自己原地或卧室出口附近停留。请读完整句话，特别注意要去的是出口本身，还是出了门继续去远处。根据最终目的地回答一个字母。
A 就在当前位置停住，无需移动。
B 移动到房门附近，门内门外都算，出门即停也算。
C 出了门还要去另一个地方，如沿走廊继续前进、飞到别的目的地或找东西。
D 无法判断，或者其他任务。
用户：“{text}”
回答："""
PANEL = """只回答一个选项字母。这张图片的主要内容最符合哪一项？
A 墙面，近处无明显通路
B 卫生间，可以看到马桶、浴室或洗漱用品
C 其他房间的家具，如床或柜子
D 房门，门扇侧边有门把手"""
HALL = """只根据相机画面判断，视野正前方能直接看到的是什么？只回答一个字母。
A 一段有纵深的走廊，沿走廊能看见客厅或起居区。
B 卫生间内部，可以看到马桶、浴室或洗漱用品。
C 近处的门板、空墙或柜子挡住视线。
D 其他房间或看不清。"""
MIN_CONFIDENCE = .70
# 当前动作只支持定性停靠。不能把带有明确米数的请求悄悄降级成“停在门附近”。
DISTANCE = re.compile(r"(?:\d+(?:\.\d+)?|[零〇一二两三四五六七八九十百千万半]+)\s*"
                      r"(?:公里|公尺|公分|分米|厘米|毫米|米(?!色)|(?:km|dm|cm|mm|m)(?![a-z]))", re.IGNORECASE)
DEPTH_WEIGHTS = "depth_anything_v2_metric_hypersim_vits.pth"
FOCUS = "请理解用户最终希望无人机停在哪里，再概括这个飞行任务。\n用户原话：\n"


def backbone():
    from proto.dino_encoder import DinoV3Encoder, WEIGHTS_SHA256

    if DinoV3Encoder.sha256() != WEIGHTS_SHA256:
        raise ValueError("DINOv3 权重摘要不符")
    return DinoV3Encoder(dtype="bfloat16"), WEIGHTS_SHA256


@torch.no_grad()
def pool_rgb(encoder, rgb):
    pixels = (isinstance(rgb, np.ndarray) and rgb.dtype == np.uint8) or (
        torch.is_tensor(rgb) and rgb.dtype == torch.uint8)
    if not pixels or rgb.shape != (640, 640, 3):
        raise ValueError("需要 640×640 的单目 RGB uint8 图像")
    patches, grid = encoder.encode(rgb)
    if (grid.grid_h, grid.grid_w) != (40, 40) or patches.shape != (1, 1600, 768):
        raise ValueError("需要原生 40×40 的 DINOv3 特征")
    return patches.float().reshape(1, 5, 8, 5, 8, 768).mean((2, 4)).reshape(1, 25, 768)


def language_digest(root):
    """将学生的拟合特征绑定到生成它的权重、分词器和聊天模板。"""
    files = sorted(p for p in Path(root).iterdir() if p.suffix in (".safetensors", ".json", ".jinja")
                   or p.name == "merges.txt")
    names = {p.name for p in files}
    if not {"config.json", "tokenizer.json"} <= names or not any(p.suffix == ".safetensors" for p in files):
        raise ValueError("缺少本地语言模型权重、配置或分词器")
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.name.encode())
        with path.open("rb") as file:
            digest.update(hashlib.file_digest(file, "sha256").digest())
    return digest.hexdigest()


class DoorwayLanguage:
    def __init__(self, vlm_dir):
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.processor = AutoProcessor.from_pretrained(vlm_dir, local_files_only=True)
        tokens = [self.processor.tokenizer.encode(c, add_special_tokens=False) for c in "ABCD"]
        if any(len(ids) != 1 for ids in tokens):
            raise ValueError("模型分词器无法用单个 token 区分选项")
        self.letters = [ids[0] for ids in tokens]
        self.vlm = Qwen3VLForConditionalGeneration.from_pretrained(
            vlm_dir, dtype=torch.float16, device_map="cuda:0", attn_implementation="sdpa", local_files_only=True,
        ).eval()

    def _inputs(self, prompt, rgb=None):
        content = []
        if rgb is not None:
            content.append({"type": "image", "image": Image.fromarray(rgb).resize((384, 384))})
        content.append({"type": "text", "text": prompt})
        inputs = self.processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=True, return_tensors="pt",
            return_dict=True, add_generation_prompt=True,
        ).to("cuda")
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].half()
        return inputs

    def validate_sentence(self, text):
        if not isinstance(text, str) or not text.strip() or len(text.encode()) > 128:
            raise ValueError("学生需要非空指令，最多 128 个 UTF-8 字节")
        tokenizer = self.processor.tokenizer
        if set(tokenizer.encode(text, add_special_tokens=False)).intersection(tokenizer.all_special_ids):
            raise ValueError("指令不能包含模型保留标记")

    @torch.inference_mode()
    def sentence(self, text):
        """取首个生成词之前的隐藏向量。授权选项和门侧判断不进入学生。"""
        self.validate_sentence(text)
        inputs = self._inputs(FOCUS + text)
        hidden = self.vlm.model(**inputs, use_cache=False).last_hidden_state
        vector = hidden[:, -1].float()
        if vector.shape != (1, 2560) or not torch.isfinite(vector).all():
            raise ValueError("指令向量无效")
        return vector

    @torch.inference_mode()
    def _scores(self, prompt, rgb=None):
        inputs = self._inputs(prompt, rgb)
        logits = self.vlm(**inputs, logits_to_keep=1).logits[0, -1].float()
        scores = logits[self.letters].softmax(0).tolist()
        if not np.isfinite(scores).all():
            raise ValueError("模型输出了无效的选项分数")
        return scores

    def instruction(self, text):
        # 先确定终点。去其他房间或找物也可能途经房门，不能据此启动穿门。
        scores = {"destination": None, "scope": None, "side": None}
        if DISTANCE.search(unicodedata.normalize("NFKC", text)):
            return "other", dict(scores, rejection="unsupported_distance")
        for name, prompt in (("destination", DESTINATION), ("scope", SCOPE)):
            dest = self._scores(prompt.format(text=text))
            scores[name] = dest
            if dest[1] > MIN_CONFIDENCE:
                return "stay", scores
            if dest[0] <= MIN_CONFIDENCE:
                reason = "outside_scope" if max(dest[2:]) > MIN_CONFIDENCE else "uncertain_destination"
                return "other", dict(scores, rejection=reason)
        side = self._scores(SIDE.format(text=text))
        scores["side"] = side
        if max(side[:2]) <= MIN_CONFIDENCE:
            return "other", dict(scores, rejection="uncertain_side")

        # 两项复核只能否决移动，不能把拒绝改成起飞，也不能改变门的侧别。
        scores["stay"] = self._scores(STAY.format(text=text))
        if scores["stay"][0] > MIN_CONFIDENCE:
            return "stay", scores
        limit = self._scores(CONTINUE.format(text=text))
        scores["continue"] = limit
        if limit[0] > MIN_CONFIDENCE:
            return "stay", scores
        if max(limit[2:]) > MIN_CONFIDENCE:
            return "other", dict(scores, rejection="outside_scope")
        return ("after" if side[0] > side[1] else "before"), scores


class DoorwayVision(DoorwayLanguage):
    def __init__(self, vlm_dir, depth_dir):
        super().__init__(vlm_dir)
        self.depth = _load_depth(Path(depth_dir))

    def panel_score(self, rgb):
        return self._scores(PANEL, rgb)[3]

    def hall_score(self, rgb):
        return self._scores(HALL, rgb)[0]

    @torch.inference_mode()
    def distance(self, rgb):
        return self.depth.infer_image(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), input_size=518)


def _load_depth(root):
    # 使用相对路径指向本地官方 metric_depth 源码，避免意外导入同名相对深度模型。
    source = root / "src" / "metric_depth"
    if not (source / "depth_anything_v2" / "dpt.py").is_file():
        raise FileNotFoundError(f"缺少 Depth Anything V2 源码 {source}")
    sys.path.insert(0, str(source))
    try:
        from depth_anything_v2 import dpt
    finally:
        sys.path.pop(0)
    if not Path(dpt.__file__).resolve().is_relative_to(source.resolve()):
        raise ImportError("已加载其他版本的 depth_anything_v2，请用独立进程运行")
    model = dpt.DepthAnythingV2(encoder="vits", features=64, out_channels=[48, 96, 192, 384], max_depth=20)
    model.load_state_dict(torch.load(root / "weights" / DEPTH_WEIGHTS, map_location="cpu", weights_only=True))
    return model.eval().cuda()
