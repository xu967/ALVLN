"""门前离线开发复测（0851 三臂同义约束 / 1124 contrast 四臂）；唯一入口 train.py doorway_offline。"""
# 用法：唯一入口 train.py doorway_offline；输入预检用 UAVRGB_SEED=421 python3 train.py doorway_offline --check。
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

# ======================================================================= 配置区
SEED = 421
EPISODE = 0
BATCH = 96
STEPS = 192
LR = 0.0003
WIDTH = 32
CONSISTENCY_WEIGHT = 0.1
CONTRAST_WEIGHT = 1.0
MODEL_PROMPT = "单个离线视觉导航题，不执行飞行。指令“{ins}”下，当前应继续前进还是主动停？只回答一个字：前或停。"
TRAIN_SENTENCES = (
    "到门边悬停，机身应在卧室这侧。",
    "到门边悬停，机身应在走廊这侧。",
    "把门口靠卧室的那一面作为停靠位置。",
    "把门口靠走廊的那一面作为停靠位置。",
    "在门口停稳，选卧室这一边，别选走廊那边。",
    "在门口停稳，选走廊这一边，别选卧室那边。",
)
REWRITE_GROUPS = ((0, 2, 4), (1, 3, 5))
EXPECTED_A_INITIAL = "a3def3d27f8e211177d30fee7ca56c293d40ad3df6160838aeff9ef06491c140"
EXPECTED_A_FINAL = "6167e50e4ce552e5df562aba6e756525e74844721dbea1b6f35eec0591e39afa"
EXPECTED_B_FINAL = "c9e66dde17b2672f15c6e5f1e6d26c6aaf4fb84c5ccaf4c0c36f158ae3c8ce41"
EXPECTED_CACHE_SHA256 = "202c61cc2d2eebdb5498a8720e1001be8750e4f247067d7731a7502db6796e3b"
EXPECTED_CACHE_INDEX_SHA256 = "512d1982cba4fba28071b136e13d5521a2e2145f2d4487e4e85513d333471a7e"
EXPECTED_LANGUAGE_SHA = "e8b93cb4697216345f7bb1d7a10b29161d97846f00dcefe809ccc2d3ddc7abcd"
EXPECTED_C_PAIRS = 17696
FIXED_INPUT_HASHES = {
    "old_manifest": "b12fe2cec907e8d71a760c48d3b1e4a36ae3909f5c2a575fa966372f35db7f8e",
    "old_features": "563c8eb4fe26db7eb0f4b047ef23d5becaa6b992edfe82fa2456a2fc9599d4ca",
    "ref_batches": "a090a36aa01d80a6053243870aa893f2efc4ec4ede5ba966390caad6b5f0d559",
    "eval_manifest": "659df624aa49c00c6fcd8257c78eaa3abec920952a8e49903a5e3963bab24560",
    "eval_features": "bed001a1eb1c62b346a100b51fcb07e09ef0935e9bf1f87693b34c6aefb398dc",
    "eval_bc_240": "3add3e2156aeed2b7eccd0781dc626b455ad42b88cf4375d081c3acb44c1af28",
}
DATA_ROOT_DEFAULT = "/root/rivermind-data/uav_rgb/tmp"
OLD_NAME = "doorway-decision-20261217-0835"
REF_NAME = "doorway-joint-reward-20261217-1256"
EVAL_NAME = "doorway-parallel-20261219-0831"
VARIANTS = {"0851": ("A", "B", "C"), "contrast": ("A", "B", "D", "E")}
ARMS = VARIANTS["0851"]
CACHE_REL = "doorway-wording-20261219-0851/joint_cache.pt"
ALLOWED_PREEXISTING = {"run.pid", "run_config.json", "run.log"}
RECEIPT_SCHEMA = "uavrgb.doorway_offline.receipt.v1"
ERROR_KEYS = ("before_stay_wrong_forward", "before_exit_early_stop", "far_early_stop",
              "passed_continue_forward")
# =======================================================================


class DecisionNet(nn.Module):
    """与 1256 BC 完全相同的结构；A 用它复现 6167e50e…。"""
    def __init__(self, width):
        super().__init__()
        self.width = width
        self.fc1 = nn.Linear(4 * 768 + 2560 + 12, width)
        self.fc2 = nn.Linear(width, 2)

    def forward(self, visual, text, actions):
        v = F.layer_norm(visual, (4 * 768,))
        t = F.layer_norm(text, (2560,))
        x = torch.cat([v, t, actions], 1)
        return self.fc2(torch.tanh(self.fc1(x)))


def sha_file(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def model_digest(model):
    return sha256(b"".join(t.detach().cpu().numpy().tobytes() for t in model.state_dict().values())).hexdigest()


def data_root():
    return Path(os.environ.get("UAVRGB_OFFLINE_DATA", DATA_ROOT_DEFAULT))


def source_paths():
    root = data_root()
    return {"data_root": root, "old": root / OLD_NAME, "ref": root / REF_NAME, "eval": root / EVAL_NAME}


def offline_variant():
    variant = os.environ.get("UAVRGB_OFFLINE_VARIANT", "0851")
    if variant not in VARIANTS:
        raise ValueError(f"未知 UAVRGB_OFFLINE_VARIANT: {variant}")
    return variant


def offline_outputs(variant):
    arms = VARIANTS[variant]
    return [*(f"{arm}.pt" for arm in arms), "weights.json", "batches.jsonl",
            "joint_cache.pt", "joint_cache_index.json",
            *(f"scores_{arm}.npy" for arm in arms),
            "request_results.json", "metrics.json", "report.md"]


def to_py(value):
    if isinstance(value, dict):
        return {str(k): to_py(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_py(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def write_json_x(path, data):
    with Path(path).open("x", encoding="utf-8") as out:
        json.dump(to_py(data), out, ensure_ascii=False, allow_nan=False, indent=1)
        out.write("\n")


def save_pt_x(path, data):
    with Path(path).open("xb") as out:
        torch.save(data, out)


def save_npy_x(path, data):
    with Path(path).open("xb") as out:
        np.save(out, data, allow_pickle=False)


def prepare_output(out):
    out = Path(out)
    if out.exists():
        extra = sorted(p.name for p in out.iterdir() if p.name not in ALLOWED_PREEXISTING)
        if extra:
            raise FileExistsError(f"输出目录已有产物，拒绝覆盖: {extra[:5]}")
    else:
        out.mkdir(parents=True)
    return out


def load_sources():
    variant = offline_variant()
    paths = source_paths()
    old_root, ref_root, eval_root = paths["old"], paths["ref"], paths["eval"]
    old_manifest_path = old_root / "inputs/manifest.json"
    old_features_path = old_root / "inputs/features.pt"
    eval_manifest_path = eval_root / "inputs/manifest.json"
    eval_features_path = eval_root / "inputs/features_240.pt"
    ref_batches_path = ref_root / "run/batches.jsonl"
    bc_240_path = eval_root / "eval/BC_240.npy"
    required = [old_manifest_path, old_features_path, eval_manifest_path, eval_features_path,
                ref_batches_path, bc_240_path]
    cache_path = paths["data_root"] / CACHE_REL
    if variant == "contrast":
        required.append(cache_path)
    missing = [str(p) for p in required if not p.is_file()]
    if not (old_root / "inputs/rgb").is_dir():
        missing.append(str(old_root / "inputs/rgb"))
    if missing:
        raise FileNotFoundError("离线门前对照缺少输入:\n  " + "\n  ".join(missing))
    fixed_paths = {"old_manifest": old_manifest_path, "old_features": old_features_path,
                   "ref_batches": ref_batches_path, "eval_manifest": eval_manifest_path,
                   "eval_features": eval_features_path, "eval_bc_240": bc_240_path}
    for name, expected_hash in FIXED_INPUT_HASHES.items():
        actual_hash = sha_file(fixed_paths[name])
        if actual_hash != expected_hash:
            raise ValueError(f"固定输入 {name} 哈希与预登记不符: {actual_hash}")
    old_meta = json.loads(old_manifest_path.read_bytes())
    eval_meta = json.loads(eval_manifest_path.read_bytes())
    ref_batches = [json.loads(line) for line in ref_batches_path.read_text().splitlines() if line.strip()]
    if len(old_meta["rows"]) != 624 or len(old_meta["train_row_ids"]) != 120:
        raise ValueError("0835 manifest 行数或 train_row_ids 不符")
    if len(ref_batches) != STEPS:
        raise ValueError("1256 batches.jsonl 批数不符")
    if len(eval_meta["requests"]) != 240 or len(eval_meta["group_pairs"]) != 72:
        raise ValueError("0831 manifest 不是 240 请求/72 组")
    request_ids = [int(r["id"]) for r in eval_meta["requests"]]
    if len(set(request_ids)) != 240 or set(request_ids) != set(range(240)):
        raise ValueError("0831 request id 重复或不是 0..239")
    pair_items = [int(item["item"]) for item in eval_meta["group_pairs"]]
    if len(set(pair_items)) != 72 or set(pair_items) != set(range(72)):
        raise ValueError("0831 group_pairs.item 重复或不是 0..71")
    for item in eval_meta["group_pairs"]:
        refs = [int(item[k]) for k in ("far_stay", "far_exit", "before_stay", "before_exit", "passed_stay", "passed_exit")]
        if any(ref not in set(request_ids) for ref in refs):
            raise ValueError("0831 group_pairs 引用未知请求")
    old_rows = old_meta["rows"]
    train_rows = [old_rows[i] for i in old_meta["train_row_ids"]]
    if any(r["split"] != "fit" or r["target"] not in (0, 1) for r in train_rows):
        raise ValueError("训练行必须来自旧 fit 可解行")
    unique_keys = sorted({(r["history_uid"], r["sentence_idx"]) for r in train_rows})
    if len(unique_keys) != 108:
        raise ValueError(f"训练历史×句子去重应为 108，实际 {len(unique_keys)}")
    pair_total = sum(len(synonym_pairs([(old_rows[rid]["history_uid"], old_rows[rid]["sentence_idx"])
                                        for rid in batch["ids"]])) for batch in ref_batches)
    if variant == "0851" and pair_total != EXPECTED_C_PAIRS:
        raise ValueError(f"C 有效配对总数应为 {EXPECTED_C_PAIRS}，实际 {pair_total}")
    if old_meta.get("language_sha") != EXPECTED_LANGUAGE_SHA:
        raise ValueError("0835 manifest language_sha 不符")
    if eval_meta.get("source", {}).get("language_sha") != EXPECTED_LANGUAGE_SHA:
        raise ValueError("0831 language_sha 不符")
    old_features = torch.load(old_features_path, map_location="cpu", weights_only=True)
    eval_features = torch.load(eval_features_path, map_location="cpu", weights_only=True)
    if old_features["dino_hist"].shape != (40, 4, 768) or old_features["joint"].shape != (624, 2560):
        raise ValueError("0835 features 形状不符")
    if eval_features["dino_hist"].shape != (20, 4, 768) or eval_features["joint"].shape != (240, 2560):
        raise ValueError("0831 features_240 形状不符")
    if "request_ids" in eval_features and [int(i) for i in eval_features["request_ids"]] != list(range(240)):
        raise ValueError("0831 features_240 request_ids 顺序不符")
    frame_hashes = old_meta["frame_hashes"]
    histories = {int(h["uid"]): h for h in old_meta["histories"]}
    for uid in sorted({int(r["history_uid"]) for r in train_rows}):
        for frame_id in histories[uid]["frames"]:
            path = old_root / "inputs/rgb" / f"{frame_hashes[int(frame_id)]}.png"
            if not path.is_file():
                raise FileNotFoundError(f"缺少训练帧图: {path}")
    model_dir = Path(os.environ.get("UAVRGB_VLM_MODEL", ""))
    if not model_dir.is_dir():
        raise FileNotFoundError("需要 UAVRGB_VLM_MODEL 指向本地 UAV-PUR-4B 目录")
    from proto.doorway_vision import language_digest
    lang = language_digest(model_dir)
    if lang != EXPECTED_LANGUAGE_SHA or lang != old_meta.get("language_sha"):
        raise ValueError("冻结 4B 模型摘要不符或模型目录为空")
    info = {
        "old_manifest": str(old_manifest_path), "old_manifest_sha256": sha_file(old_manifest_path),
        "old_features": str(old_features_path), "old_features_sha256": sha_file(old_features_path),
        "eval_manifest": str(eval_manifest_path), "eval_manifest_sha256": sha_file(eval_manifest_path),
        "eval_features": str(eval_features_path), "eval_features_sha256": sha_file(eval_features_path),
        "ref_batches": str(ref_batches_path), "ref_batches_sha256": sha_file(ref_batches_path),
        "eval_bc_240": str(bc_240_path), "eval_bc_240_sha256": sha_file(bc_240_path),
        "model_dir": str(model_dir), "language_sha": lang,
        "train_rows": len(train_rows), "unique_history_sentence": len(unique_keys),
        "eval_requests": len(eval_meta["requests"]), "group_pairs": len(eval_meta["group_pairs"]),
        "ref_batches_count": len(ref_batches),
        "new_sentences": list(TRAIN_SENTENCES),
        "train_sentence_replacement": "indices 0..5 replaced by new 3 pairs; A uses original 0835 joint",
    }
    if variant == "0851":
        info.update({"valid_pairs_total_c": pair_total, "rewrite_groups": [list(g) for g in REWRITE_GROUPS],
                     "consistency_weight": CONSISTENCY_WEIGHT})
    else:
        info.update({"variant": "contrast", "frozen_cache": str(cache_path),
                     "frozen_cache_sha256": EXPECTED_CACHE_SHA256, "contrast_weight": CONTRAST_WEIGHT})
    return paths, old_meta, eval_meta, ref_batches, old_features, eval_features, info


def rewrite_group(sentence_idx):
    for group in REWRITE_GROUPS:
        if sentence_idx in group:
            return group
    raise ValueError(f"未知句子索引 {sentence_idx}")


def synonym_pairs(row_meta):
    """返回批内同一历史、同一改写组且不同句号的 (i,j) 无序位置对。"""
    pairs = []
    for i in range(len(row_meta)):
        hi, si = row_meta[i]
        gi = rewrite_group(int(si))
        for j in range(i + 1, len(row_meta)):
            hj, sj = row_meta[j]
            if hi == hj and si != sj and rewrite_group(int(sj)) == gi:
                pairs.append((i, j))
    return pairs


def rewrite_consistency(logits, pairs):
    """同一历史同义改写组内，停减前分差之差的平方在所有有效无序对上取均值；无合格对为 0。"""
    if not pairs:
        return logits.new_zeros(()), 0
    diff = logits[:, 0] - logits[:, 1]
    i = torch.tensor([p[0] for p in pairs], dtype=torch.long, device=logits.device)
    j = torch.tensor([p[1] for p in pairs], dtype=torch.long, device=logits.device)
    return ((diff[i] - diff[j]) ** 2).mean(), len(pairs)


def contrastive_reward_loss(logits, actions, rewards, history_keys):
    """同历史同采样动作、i 获奖而 j 未获奖的有序对：softplus(m_j - m_i) 的均值。
    m 为采样动作相对另一动作的 logit 分差；无有效对返回可反传零。"""
    if not isinstance(logits, torch.Tensor) or logits.ndim != 2 or logits.shape[1] != 2:
        raise ValueError("contrastive_reward_loss 需要 (N,2) logits")
    n = logits.shape[0]
    if (not isinstance(actions, torch.Tensor) or actions.shape != (n,)
            or actions.dtype not in (torch.long, torch.int, torch.int32, torch.int16, torch.int8, torch.uint8)):
        raise ValueError("contrastive_reward_loss actions 形状或类型不符")
    if not isinstance(rewards, torch.Tensor) or rewards.shape != (n,):
        raise ValueError("contrastive_reward_loss rewards 形状不符")
    if len(history_keys) != n:
        raise ValueError("contrastive_reward_loss history_keys 长度不符")
    if not bool(torch.isfinite(logits).all()):
        raise ValueError("contrastive_reward_loss logits 非有限值")
    if bool(((actions != 0) & (actions != 1)).any()):
        raise ValueError("contrastive_reward_loss actions 只能是 0/1")
    if bool(((rewards != 0) & (rewards != 1)).any()):
        raise ValueError("contrastive_reward_loss rewards 只能是 0/1")
    actions_l = actions.long()
    chosen = logits.gather(1, actions_l[:, None]).squeeze(1)
    other = logits.gather(1, (1 - actions_l)[:, None]).squeeze(1)
    margins = chosen - other
    action_list = actions_l.tolist()
    winners = torch.nonzero(rewards == 1, as_tuple=False).flatten().tolist()
    losers = torch.nonzero(rewards == 0, as_tuple=False).flatten().tolist()
    pairs = []
    for i in winners:
        hi = history_keys[i]
        ai = action_list[i]
        for j in losers:
            if i != j and ai == action_list[j] and hi == history_keys[j]:
                pairs.append((i, j))
    if not pairs:
        return logits.sum() * 0.0, 0
    ii = torch.tensor([p[0] for p in pairs], dtype=torch.long, device=logits.device)
    jj = torch.tensor([p[1] for p in pairs], dtype=torch.long, device=logits.device)
    return F.softplus(margins[jj] - margins[ii]).mean(), len(pairs)


def load_training_tensors(old_meta, old_features, train_meta):
    train_ids = old_meta["train_row_ids"]
    rows = old_meta["rows"]
    train_rows = [rows[i] for i in train_ids]
    dino = old_features["dino_hist"].float().cuda()
    visual = torch.stack([dino[int(r["history_uid"])].reshape(-1) for r in train_rows])
    text_old = torch.stack([old_features["joint"][int(r["id"])].float() for r in train_rows]).cuda()
    actions = torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float32).repeat(3)[None, :].expand(120, 12).contiguous().cuda()
    targets = torch.tensor([int(r["target"]) for r in train_rows], dtype=torch.long).cuda()
    if visual.shape != (120, 3072) or text_old.shape != (120, 2560) or actions.shape != (120, 12):
        raise ValueError("训练张量形状不符")
    return {"rows": train_rows, "train_ids": train_ids, "visual": visual,
            "text_old": text_old, "text_new": train_meta["text_new"].cuda(), "actions": actions, "targets": targets}


def encode_new_joint(paths, old_meta, train_rows, language_sha):
    old_root = paths["old"]
    model_dir = Path(os.environ["UAVRGB_VLM_MODEL"])
    if language_sha != EXPECTED_LANGUAGE_SHA:
        raise ValueError("冻结 4B 模型摘要不符")
    lang = language_sha
    frames = old_meta["frame_hashes"]
    histories = {int(h["uid"]): h for h in old_meta["histories"]}
    images_by_uid = {}
    image_cache = {}
    for uid in sorted({int(r["history_uid"]) for r in train_rows}):
        imgs = []
        for frame_id in histories[uid]["frames"]:
            fh = frames[int(frame_id)]
            if fh not in image_cache:
                from PIL import Image
                arr = np.asarray(Image.open(old_root / "inputs/rgb" / f"{fh}.png").convert("RGB"))
                if arr.shape != (640, 640, 3) or sha256(arr.tobytes()).hexdigest() != fh:
                    raise ValueError(f"0835 帧图像素摘要不符: {fh}")
                image_cache[fh] = arr
            imgs.append(image_cache[fh])
        images_by_uid[uid] = imgs
    keys = sorted({(int(r["history_uid"]), int(r["sentence_idx"])) for r in train_rows})
    if len(keys) != 108:
        raise ValueError(f"新图文去重后应有 108 条，实际 {len(keys)}")
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.32)
    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
    net = Qwen3VLForConditionalGeneration.from_pretrained(
        model_dir, dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa",
        local_files_only=True).eval()
    net.requires_grad_(False)
    from PIL import Image

    def joint_hidden(images, instruction):
        content = [{"type": "image", "image": Image.fromarray(im)} for im in images]
        content.append({"type": "text", "text": MODEL_PROMPT.format(ins=instruction)})
        data = processor.apply_chat_template([{"role": "user", "content": content}], tokenize=True,
                                             return_tensors="pt", return_dict=True, add_generation_prompt=True).to("cuda")
        data["pixel_values"] = data["pixel_values"].bfloat16()
        with torch.inference_mode():
            out = net.model(**data, use_cache=False).last_hidden_state[0, -1].float().cpu().clone()
        if out.shape != (2560,) or not torch.isfinite(out).all():
            raise ValueError("4B 图文向量形状或有限性不符")
        return out

    t0 = time.monotonic()
    vectors = []
    for k, (uid, sidx) in enumerate(keys, 1):
        vectors.append(joint_hidden(images_by_uid[uid], TRAIN_SENTENCES[sidx]))
        if k % 20 == 0 or k == len(keys):
            print(f"new joint {k}/{len(keys)} {time.monotonic() - t0:.1f}s", flush=True)
    vectors = torch.stack(vectors)
    if vectors.shape != (108, 2560):
        raise ValueError("新图文缓存形状不符")
    del net, processor
    torch.cuda.empty_cache()
    key_index = {key: i for i, key in enumerate(keys)}
    row_index = []
    for r in train_rows:
        key = (int(r["history_uid"]), int(r["sentence_idx"]))
        row_index.append({"row_id": int(r["id"]), "history_uid": key[0], "sentence_idx": key[1],
                          "cache_index": key_index[key]})
    return {"vectors": vectors, "keys": keys, "key_index": key_index, "rows": row_index,
            "language_sha": lang, "calls": len(keys), "seconds": time.monotonic() - t0}


def save_cache(out, cache, info):
    payload = {
        "vectors": cache["vectors"],
        "keys": [list(k) for k in cache["keys"]],
        "sentences": list(TRAIN_SENTENCES),
        "language_sha": cache["language_sha"],
        "model_prompt": MODEL_PROMPT,
        "calls": cache["calls"],
        "source": info,
    }
    save_pt_x(out / "joint_cache.pt", payload)
    index = {"keys": [{"cache_index": i, "history_uid": k[0], "sentence_idx": k[1],
                       "sentence": TRAIN_SENTENCES[k[1]]} for i, k in enumerate(cache["keys"])],
             "rows": cache["rows"], "unique_count": len(cache["keys"]), "calls": cache["calls"],
             "source": info}
    write_json_x(out / "joint_cache_index.json", index)


def load_frozen_cache(paths, old_meta, info):
    """读取并核验 0851 冻结 joint_cache.pt 与同目录索引，不重新编码 4B。"""
    path = paths["data_root"] / CACHE_REL
    if not path.is_file():
        raise FileNotFoundError(f"缺少冻结缓存: {path}")
    digest = sha_file(path)
    if digest != EXPECTED_CACHE_SHA256:
        raise ValueError(f"冻结缓存哈希不符: {digest}")
    index_path = path.with_name("joint_cache_index.json")
    if not index_path.is_file():
        raise FileNotFoundError(f"缺少冻结缓存索引: {index_path}")
    index_digest = sha_file(index_path)
    if index_digest != EXPECTED_CACHE_INDEX_SHA256:
        raise ValueError(f"冻结缓存索引哈希不符: {index_digest}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("冻结缓存格式不符")
    if payload.get("language_sha") != EXPECTED_LANGUAGE_SHA or info.get("language_sha") != EXPECTED_LANGUAGE_SHA:
        raise ValueError("冻结缓存模型摘要不符")
    if payload.get("model_prompt") != MODEL_PROMPT:
        raise ValueError("冻结缓存提示不符")
    if list(payload.get("sentences", [])) != list(TRAIN_SENTENCES):
        raise ValueError("冻结缓存句子表不符")
    if payload.get("calls") != 108:
        raise ValueError("冻结缓存调用数不符")
    vectors = payload.get("vectors")
    if not isinstance(vectors, torch.Tensor) or vectors.shape != (108, 2560) or not bool(torch.isfinite(vectors).all()):
        raise ValueError("冻结缓存向量形状或有限性不符")
    raw_keys = payload.get("keys")
    if not isinstance(raw_keys, list) or len(raw_keys) != 108:
        raise ValueError("冻结缓存键数量不符")
    keys = []
    for key in raw_keys:
        if not isinstance(key, (list, tuple)) or len(key) != 2:
            raise ValueError("冻结缓存键格式不符")
        keys.append((int(key[0]), int(key[1])))
    if len(set(keys)) != 108:
        raise ValueError("冻结缓存键重复")
    train_rows = [old_meta["rows"][i] for i in old_meta["train_row_ids"]]
    expected_keys = sorted({(int(r["history_uid"]), int(r["sentence_idx"])) for r in train_rows})
    if sorted(keys) != expected_keys:
        raise ValueError("冻结缓存键与训练行不符")
    source = payload.get("source")
    if not isinstance(source, dict) or source.get("language_sha") != EXPECTED_LANGUAGE_SHA:
        raise ValueError("冻结缓存来源模型摘要不符")
    for key in ("old_manifest_sha256", "old_features_sha256", "ref_batches_sha256",
                "eval_manifest_sha256", "eval_features_sha256", "eval_bc_240_sha256"):
        if source.get(key) != info.get(key):
            raise ValueError(f"冻结缓存来源哈希不符: {key}")
    key_index = {key: i for i, key in enumerate(keys)}
    return {"vectors": vectors.float().clone(), "keys": keys, "key_index": key_index,
            "language_sha": payload["language_sha"], "calls": 108,
            "source_path": str(path), "source_sha256": digest,
            "index_path": str(index_path), "index_sha256": index_digest}


def build_train_texts(old_meta, cache):
    train_ids = old_meta["train_row_ids"]
    rows = old_meta["rows"]
    train_rows = [rows[i] for i in train_ids]
    new_rows = []
    for r in train_rows:
        idx = cache["key_index"][(int(r["history_uid"]), int(r["sentence_idx"]))]
        new_rows.append(cache["vectors"][idx])
    text_new = torch.stack(new_rows).float()
    if text_new.shape != (120, 2560):
        raise ValueError("B/C 新图文训练特征形状不符")
    return text_new


def train_arms(out, old_meta, old_features, ref_batches, cache, info, variant="0851"):
    arms = VARIANTS[variant]
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.36)
    t0 = time.monotonic()
    rows = old_meta["rows"]
    train_ids = old_meta["train_row_ids"]
    train_rows = [rows[i] for i in train_ids]
    data = load_training_tensors(old_meta, old_features,
                                 {"text_new": build_train_texts(old_meta, cache)})
    torch.manual_seed(SEED)
    base = DecisionNet(WIDTH)
    init_state = {k: v.detach().clone() for k, v in base.state_dict().items()}
    nets = {"A": base.cuda()}
    for arm in arms:
        if arm == "A":
            continue
        net = DecisionNet(WIDTH)
        net.load_state_dict(init_state, strict=True)
        nets[arm] = net.cuda()
    for net in nets.values():
        net.train()
    initial = {arm: model_digest(net) for arm, net in nets.items()}
    if len(set(initial.values())) != 1 or initial["A"] != EXPECTED_A_INITIAL:
        raise ValueError(f"各臂初值或 A 预期初值不符: {initial}")
    optim = {arm: torch.optim.Adam(list(nets[arm].parameters()), lr=LR) for arm in arms}
    counts = {arm: 0 for arm in arms}
    rng = np.random.default_rng(SEED)
    text_by_arm = {arm: data["text_old"] if arm in ("A", "D") else data["text_new"] for arm in arms}
    valid_pairs_total = {arm: 0 for arm in arms}
    with (out / "batches.jsonl").open("x", encoding="utf-8") as log:
        for step in range(1, STEPS + 1):
            idx = rng.choice(len(train_ids), size=BATCH, replace=False)
            u = rng.random(BATCH)
            ids_step = [int(train_ids[i]) for i in idx]
            ref = ref_batches[step - 1]
            if ids_step != ref["ids"] or not np.array_equal(u, np.asarray(ref["u"], dtype=np.float64)):
                raise ValueError(f"第 {step} 批 ids/u 未复现 1256 协议")
            u_t = torch.tensor(u, device="cuda", dtype=torch.float64)
            idx_t = torch.tensor(idx, device="cuda", dtype=torch.long)
            row_meta = [(int(train_rows[i]["history_uid"]), int(train_rows[i]["sentence_idx"])) for i in idx]
            pairs = synonym_pairs(row_meta) if variant == "0851" else []
            history_keys = [h for h, _ in row_meta]
            if step == 1 and variant == "0851":
                print("first batch pairs", len(pairs), flush=True)
            rec = {"step": step, "ids": ids_step, "u": u.tolist(), "arms": {}}
            for arm in arms:
                net = nets[arm]
                logits = net(data["visual"][idx_t], text_by_arm[arm][idx_t], data["actions"][idx_t])
                if not torch.isfinite(logits).all():
                    raise ValueError("训练 logits 非有限值")
                p = torch.softmax(logits.double(), 1)
                action = (u_t >= p[:, 0]).long()
                r = (action == data["targets"][idx_t]).float()
                ret = r - 0.5
                policy_loss = -(F.log_softmax(logits, 1).gather(1, action[:, None]).squeeze(1) * ret).mean()
                aux = logits.new_zeros(())
                pair_count = 0
                loss = policy_loss
                if variant == "0851" and arm == "C":
                    aux, pair_count = rewrite_consistency(logits, pairs)
                    loss = policy_loss + CONSISTENCY_WEIGHT * aux
                    valid_pairs_total[arm] += pair_count
                elif variant == "contrast" and arm in ("D", "E"):
                    aux, pair_count = contrastive_reward_loss(logits, action, r, history_keys)
                    loss = policy_loss + CONTRAST_WEIGHT * aux
                    valid_pairs_total[arm] += pair_count
                optim[arm].zero_grad(set_to_none=True)
                loss.backward()
                norm = sum(q.grad.detach().square().sum() for q in net.parameters()
                           if q.grad is not None).sqrt().item()
                if not math.isfinite(norm):
                    raise ValueError("梯度范数非有限值")
                if norm > 0:
                    optim[arm].step()
                    counts[arm] += 1
                arm_rec = {
                    "logits": logits.detach().cpu().tolist(),
                    "action": action.detach().cpu().tolist(),
                    "r": r.detach().cpu().long().tolist(),
                    "policy_loss": float(policy_loss.item()),
                    "loss": float(loss.item()),
                    "grad": float(norm),
                }
                if variant == "0851":
                    arm_rec["consistency"] = float(aux.item())
                    arm_rec["consistency_pairs"] = int(pair_count)
                else:
                    arm_rec["contrast_loss"] = float(aux.item())
                    arm_rec["contrast_pairs"] = int(pair_count)
                    arm_rec["updates"] = int(counts[arm])
                rec["arms"][arm] = arm_rec
            print(json.dumps(rec, separators=(",", ":"), allow_nan=False), file=log, flush=True)
            if step == 1:
                print("first batch", {arm: (rec["arms"][arm]["grad"], rec["arms"][arm]["loss"],
                                            sum(rec["arms"][arm]["r"])) for arm in arms},
                      "updates", counts, flush=True)
            if step % 32 == 0:
                print("batch", step, "updates", counts, "rewards",
                      {arm: sum(rec["arms"][arm]["r"]) for arm in arms}, flush=True)
    if variant == "0851" and valid_pairs_total["C"] != EXPECTED_C_PAIRS:
        raise ValueError(f"C 有效配对总计 {valid_pairs_total['C']} 与参考 {EXPECTED_C_PAIRS} 不符")
    if any(counts[arm] != STEPS for arm in arms):
        raise ValueError(f"各臂更新次数并非均为 {STEPS}: {counts}")
    models = {}
    for arm in arms:
        path = out / f"{arm}.pt"
        save_pt_x(path, nets[arm].state_dict())
        models[arm] = {
            "initial": initial[arm], "final": model_digest(nets[arm]), "updates": counts[arm],
            "params": sum(t.numel() for t in nets[arm].parameters()), "width": WIDTH,
            "text_feature": "old_joint_0835" if arm in ("A", "D") else "new_sentence_joint",
            "return_": "r-0.5", "file_sha256": sha_file(path),
        }
        if models[arm]["updates"] <= 0 or models[arm]["final"] == models[arm]["initial"]:
            raise ValueError(f"{arm} 未更新或摘要未变")
    a_match = models["A"]["final"] == EXPECTED_A_FINAL
    b_match = models["B"]["final"] == EXPECTED_B_FINAL
    rng_text = "np.random.default_rng(421): choice(120,96,replace=False); random(96); ids/u match 1256 batches"
    weights = {
        "task": "H2612190851" if variant == "0851" else "H2612191124",
        "models": models,
        "expected_a_initial": EXPECTED_A_INITIAL, "expected_a_final": EXPECTED_A_FINAL,
        "a_matches_expected": a_match,
        "seed": SEED, "episode": EPISODE, "batch": BATCH, "steps": STEPS, "lr": LR,
        "return_all": "r-0.5", "rng": rng_text,
        "seconds": time.monotonic() - t0, "peak": torch.cuda.max_memory_allocated(),
        "torch": str(torch.__version__), "gpu": torch.cuda.get_device_name(0),
        "sources": info,
    }
    if variant == "0851":
        weights.update({"consistency_weight": CONSISTENCY_WEIGHT,
                        "valid_pairs_total_c": valid_pairs_total["C"]})
    else:
        weights.update({"variant": "contrast", "expected_b_final": EXPECTED_B_FINAL,
                        "b_matches_expected": b_match, "contrast_weight": CONTRAST_WEIGHT,
                        "valid_pairs_total_d": valid_pairs_total["D"],
                        "valid_pairs_total_e": valid_pairs_total["E"]})
    write_json_x(out / "weights.json", weights)
    if variant == "0851":
        print("sealed", {arm: models[arm]["final"] for arm in arms}, "a_match", a_match, flush=True)
    else:
        print("sealed", {arm: models[arm]["final"] for arm in arms}, "a_match", a_match,
              "b_match", b_match, flush=True)
    return weights, a_match

def evaluate_arms(out, eval_meta, eval_features, weights, arms=ARMS):
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.36)
    requests = eval_meta["requests"]
    group_pairs = eval_meta["group_pairs"]
    if len(requests) != 240 or len(group_pairs) != 72:
        raise ValueError("评分 manifest 不是 240/72")
    dino = eval_features["dino_hist"].float().cuda()
    joint = eval_features["joint"].float().cuda()
    if "request_ids" in eval_features:
        order = [int(x) for x in eval_features["request_ids"]]
        pos = {rid: i for i, rid in enumerate(order)}
        joint = joint[[pos[int(r["id"])] for r in requests]]
    visual = torch.stack([dino[int(r["history_uid"])].reshape(-1) for r in requests])
    actions = torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float32).cuda().repeat(3)[None, :].expand(240, 12).contiguous()
    scores = {}
    for arm in arms:
        path = out / f"{arm}.pt"
        if sha_file(path) != weights["models"][arm]["file_sha256"]:
            raise ValueError(f"{arm} 权重文件摘要不符")
        state = torch.load(path, map_location="cpu", weights_only=True)
        net = DecisionNet(WIDTH)
        net.load_state_dict(state, strict=True)
        net = net.cuda().eval()
        net.requires_grad_(False)
        if model_digest(net) != weights["models"][arm]["final"]:
            raise ValueError(f"{arm} 状态摘要不符")
        with torch.inference_mode():
            logits = net(visual, joint, actions).float().cpu().numpy()
        if logits.shape != (240, 2) or not np.isfinite(logits).all():
            raise ValueError(f"{arm} 评分 logits 不符")
        save_npy_x(out / f"scores_{arm}.npy", logits.astype(np.float32))
        scores[arm] = logits.astype(np.float32)
    return scores


def training_metrics(out, old_meta, old_features, cache, arms):
    """封存权重在 120 条训练行上的贪心结果与最后 32 批门前出门取最高分统计。"""
    rows = old_meta["rows"]
    train_ids = old_meta["train_row_ids"]
    train_rows = [rows[i] for i in train_ids]
    dino = old_features["dino_hist"].float()
    visual = torch.stack([dino[int(r["history_uid"])].reshape(-1) for r in train_rows])
    text_old = torch.stack([old_features["joint"][int(r["id"])].float() for r in train_rows])
    text_new = build_train_texts(old_meta, cache)
    text_by_arm = {arm: text_old if arm in ("A", "D") else text_new for arm in arms}
    actions = torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float32).repeat(3)[None, :].expand(
        len(train_rows), 12).contiguous()
    batches = [json.loads(line) for line in (out / "batches.jsonl").read_text().splitlines() if line.strip()]
    if len(batches) != STEPS:
        raise ValueError("训练批记录数不符")
    before_groups, far_groups, passed_rows = {}, {}, []
    for pos, r in enumerate(train_rows):
        if r["stage"] == "before":
            before_groups.setdefault((int(r["history_uid"]), int(r["pair"])), []).append((pos, int(r["target"])))
        elif r["stage"] == "far":
            far_groups.setdefault((int(r["history_uid"]), int(r["pair"])), []).append((pos, int(r["target"])))
        elif r["stage"] == "passed":
            passed_rows.append((pos, int(r["target"])))
    before_total, far_total, passed_total = len(before_groups), len(far_groups), len(passed_rows)
    if (before_total, far_total, passed_total) != (24, 24, 24):
        raise ValueError(f"训练评测分母不符: {(before_total, far_total, passed_total)}")
    result = {}
    for arm in arms:
        path = out / f"{arm}.pt"
        state = torch.load(path, map_location="cpu", weights_only=True)
        net = DecisionNet(WIDTH)
        net.load_state_dict(state, strict=True)
        net.eval()
        net.requires_grad_(False)
        with torch.inference_mode():
            z = net(visual, text_by_arm[arm], actions).float()
        if z.shape != (len(train_rows), 2) or not bool(torch.isfinite(z).all()):
            raise ValueError(f"{arm} 训练内前向结果不符")
        preds = z.argmax(dim=1).tolist()
        before_ok = sum(all(preds[pos] == target for pos, target in group) for group in before_groups.values())
        far_ok = sum(all(preds[pos] == target for pos, target in group) for group in far_groups.values())
        passed_ok = sum(preds[pos] == target for pos, target in passed_rows)
        last_ok = last_total = 0
        for rec in batches[-32:]:
            ids_step = rec["ids"]
            logits_step = rec["arms"][arm]["logits"]
            for k, rid in enumerate(ids_step):
                row = rows[int(rid)]
                if row["stage"] == "before" and row["intent"] == "exit":
                    last_total += 1
                    pred = 0 if logits_step[k][0] >= logits_step[k][1] else 1
                    if pred == int(row["target"]):
                        last_ok += 1
        result[arm] = {
            "train_before_pairs_correct": int(before_ok), "train_before_pairs_total": before_total,
            "train_far_pairs_correct": int(far_ok), "train_far_pairs_total": far_total,
            "train_passed_exit_correct": int(passed_ok), "train_passed_exit_total": passed_total,
            "train_distribution_resolved": bool(before_ok == before_total and far_ok == far_total
                                                 and passed_ok == passed_total),
            "last32_before_exit_greedy_correct": int(last_ok),
            "last32_before_exit_greedy_total": int(last_total),
        }
    return result


def _pair_flags(actions, group_pairs):
    flags = {}
    for item in group_pairs:
        main_five = (actions[item["far_stay"]] == 1 and actions[item["far_exit"]] == 1
                     and actions[item["before_stay"]] == 0 and actions[item["before_exit"]] == 1
                     and actions[item["passed_exit"]] == 0)
        before_double = actions[item["before_stay"]] == 0 and actions[item["before_exit"]] == 1
        flip = actions[item["before_exit"]] == 1 and actions[item["passed_exit"]] == 0
        reverse = actions[item["before_exit"]] == 0 and actions[item["passed_exit"]] == 1
        flags[item["item"]] = {"main_five": bool(main_five), "before_double": bool(before_double),
                               "flip_correct": bool(flip), "reverse_flip": bool(reverse)}
    return flags


def score_actions(manifest, actions):
    requests = manifest["requests"]
    group_pairs = manifest["group_pairs"]
    actions = np.asarray(actions, dtype=np.int64)
    if actions.shape != (len(requests),):
        raise ValueError("动作形状与请求数不符")
    by_id = {int(r["id"]): r for r in requests}
    flags = _pair_flags(actions, group_pairs)
    far_ids = [int(r["id"]) for r in requests if r["stage"] == "far"]
    before_stay = [int(r["id"]) for r in requests if r["stage"] == "before" and r["intent"] == "stay"]
    before_exit = [int(r["id"]) for r in requests if r["stage"] == "before" and r["intent"] == "exit"]
    passed_exit = [int(r["id"]) for r in requests if r["stage"] == "passed" and r["intent"] == "exit"]
    passed_stay = [int(r["id"]) for r in requests if r["stage"] == "passed" and r["intent"] == "stay"]
    solvable = [int(r["id"]) for r in requests if r["solvable"]]
    return {
        "main_five": int(sum(bool(f["main_five"]) for f in flags.values())), "main_five_total": len(group_pairs),
        "before_double": int(sum(bool(f["before_double"]) for f in flags.values())), "before_double_total": len(group_pairs),
        "flip_correct": int(sum(bool(f["flip_correct"]) for f in flags.values())), "flip_total": len(group_pairs),
        "reverse_flip": int(sum(bool(f["reverse_flip"]) for f in flags.values())),
        "before_stay_wrong_forward": int(sum(bool(actions[i] == 1) for i in before_stay)), "before_stay_total": len(before_stay),
        "before_exit_early_stop": int(sum(bool(actions[i] == 0) for i in before_exit)), "before_exit_total": len(before_exit),
        "far_early_stop": int(sum(bool(actions[i] == 0) for i in far_ids)), "far_total": len(far_ids),
        "passed_continue_forward": int(sum(bool(actions[i] == 1) for i in passed_exit)), "passed_exit_total": len(passed_exit),
        "passed_stay_stop": int(sum(bool(actions[i] == 0) for i in passed_stay)),
        "passed_stay_forward": int(sum(bool(actions[i] == 1) for i in passed_stay)), "passed_stay_total": len(passed_stay),
        "unique_solvable_correct": int(sum(bool(actions[i] == int(by_id[i]["target"])) for i in solvable)),
        "unique_solvable_total": len(solvable),
        "unique_request_stop": int((actions == 0).sum()), "unique_request_forward": int((actions == 1).sum()),
    }


def paired_adjacent(prev_metrics, next_metrics, prev_flags, next_flags):
    out = {}
    for metric in ("main_five", "before_double", "flip_correct"):
        next_wins = sum(next_flags[k][metric] and not prev_flags[k][metric] for k in prev_flags)
        prev_wins = sum(prev_flags[k][metric] and not next_flags[k][metric] for k in prev_flags)
        both_pass = sum(next_flags[k][metric] and prev_flags[k][metric] for k in prev_flags)
        both_fail = sum(not next_flags[k][metric] and not prev_flags[k][metric] for k in prev_flags)
        out[metric] = {"total": len(prev_flags), "next_wins": next_wins, "prev_wins": prev_wins,
                       "both_pass": both_pass, "both_fail": both_fail, "net": next_wins - prev_wins,
                       "next_count": sum(f[metric] for f in next_flags.values()),
                       "prev_count": sum(f[metric] for f in prev_flags.values())}
    out["strict_main_increase"] = out["main_five"]["next_count"] > out["main_five"]["prev_count"]
    out["errors_not_increased"] = all(next_metrics[k] <= prev_metrics[k] for k in ERROR_KEYS)
    out["supports_improvement"] = bool(out["strict_main_increase"] and out["errors_not_increased"])
    out["error_deltas"] = {k: next_metrics[k] - prev_metrics[k] for k in ERROR_KEYS}
    return out


def build_metrics(eval_meta, scores, weights, info, variant="0851", arms=ARMS, training_metrics=None):
    actions = {}
    if variant == "0851":
        metrics = {"task": "H2612190851", "note": "开发复测；该批措辞已曝光，不能称新语法或新场景首测；仅离线。",
                   "weights": weights, "sources": info, "models": {}, "paired_changes": {}}
    else:
        metrics = {"task": "H2612191124", "variant": "contrast",
                   "note": "开发复测；同一画面同采样动作不同回报辅助项为有偏辅助；该批措辞已曝光，不能称新语法或新场景首测；仅离线。",
                   "weights": weights, "sources": info, "models": {}, "paired_changes": {}}
    flags = {}
    for arm in arms:
        actions[arm] = np.argmax(scores[arm], axis=1).astype(np.int64)
        metrics["models"][arm] = score_actions(eval_meta, actions[arm])
        m = metrics["models"][arm]
        if (m["main_five_total"], m["far_total"], m["before_stay_total"],
                m["passed_exit_total"], m["unique_solvable_total"]) != (72, 48, 72, 24, 216):
            raise ValueError("0831 评分分母不符")
        flags[arm] = _pair_flags(actions[arm], eval_meta["group_pairs"])
    comparisons = ((("A", "B", "B_vs_A"), ("B", "C", "C_vs_B")) if variant == "0851"
                   else (("B", "E", "E_vs_B"), ("A", "D", "D_vs_A")))
    for prev, nxt, label in comparisons:
        metrics["paired_changes"][label] = paired_adjacent(
            metrics["models"][prev], metrics["models"][nxt], flags[prev], flags[nxt])
    if training_metrics is not None:
        metrics["training_metrics"] = training_metrics
    metrics["actions"] = {arm: actions[arm].tolist() for arm in arms}
    return metrics, actions

def write_request_results(out, eval_meta, scores, actions, arms=ARMS):
    item_by_req = {}
    for item in eval_meta["group_pairs"]:
        for key in ("far_stay", "far_exit", "before_stay", "before_exit", "passed_stay", "passed_exit"):
            item_by_req.setdefault(int(item[key]), []).append(
                {"item": int(item["item"]), "g": int(item["g"]), "pair": int(item["pair"]), "role": key})
    results = []
    for r in eval_meta["requests"]:
        rid = int(r["id"])
        row = {"id": rid, "history_uid": int(r["history_uid"]), "stage": r["stage"],
               "sentence_idx": int(r["sentence_idx"]), "sentence": r["sentence"],
               "pair": int(r["pair"]), "intent": r["intent"], "target": int(r["target"]),
               "solvable": bool(r["solvable"]), "group_refs": item_by_req.get(rid, []), "models": {}}
        for arm in arms:
            act = int(actions[arm][rid])
            if not row["solvable"]:
                reason = "unsolvable_passed_stay_stop" if act == 0 else "unsolvable_passed_stay_forward"
            elif act == row["target"]:
                reason = "ok"
            elif row["target"] == 0:
                reason = "wrong_forward"
            else:
                reason = "early_stop"
            row["models"][arm] = {
                "score_stop_forward": [float(x) for x in scores[arm][rid].tolist()],
                "action": act, "failure_reason": reason,
            }
        results.append(row)
    write_json_x(out / "request_results.json", results)

def check_a_reference(paths, scores):
    bc_path = paths["eval"] / "eval/BC_240.npy"
    bc = np.load(bc_path, allow_pickle=False).astype(np.float32)
    if bc.shape != (240, 2):
        raise ValueError("0831 BC_240 形状不符")
    diff = float(np.abs(scores["A"] - bc).max())
    act_a = np.argmax(scores["A"], axis=1)
    act_bc = np.argmax(bc, axis=1)
    mismatches = int((act_a != act_bc).sum())
    if mismatches:
        raise ValueError(f"A 对 0831 BC_240 门前动作未完全复现: {mismatches}/240")
    return {"bc_240_path": str(bc_path), "action_mismatches": 0,
            "max_abs_logit_diff": diff, "actions_exact": True}


def write_report(out, metrics, weights, info, ref_check, variant="0851", arms=ARMS):
    models = metrics["models"]
    paired = metrics["paired_changes"]
    if variant == "0851":
        lines = [
            "# H2612190851 门前相反指令与同义改写三臂离线复测",
            "",
            "- 开发复测；该批措辞已曝光，不能称新语法或新场景首测；只作离线诊断，未飞行、未访问封存/原公寓、未改发布/动作表/阈值。",
            "- 单句、单目四帧 RGB、实执历史、冻结 DINOv3 与 UAV-PUR-4B；无地图、位姿、阶段、目标、距离、配对句输入；无教师/蒸馏/GRU。",
            f"- seed {SEED}、episode {EPISODE}、batch {BATCH}、steps {STEPS}、Adam {LR}、回报 r-0.5；逐批 ids/u 复现 1256；C 同义一致性权重 {CONSISTENCY_WEIGHT}，改写组 {list(REWRITE_GROUPS)}，全批有效无序对 {weights['valid_pairs_total_c']}。",
            f"- A 末轮摘要 {weights['models']['A']['final']}；预期 {EXPECTED_A_FINAL}；一致={weights['a_matches_expected']}；A 对 0831 BC_240 动作失配 {ref_check['action_mismatches']}/240，最大对数差 {ref_check['max_abs_logit_diff']:.3g}。",
            "- B 只把训练句索引 0..5 替换为三对新句；B/C 共享 108 条去重历史×句子图文缓存（仅编码一次）；A 使用 0835 原 joint。",
            "- 评分使用 0831 manifest 与 features_240.pt；240 条唯一请求（216 可解、24 过门留室无解单列），72 组；重复端点不当作独立样本。",
        ]
    else:
        lines = [
            "# H2612191124 同一画面、同一采样动作、不同回报四臂离线复测",
            "",
            "- 开发复测；该批措辞已曝光，不能称新语法或新场景首测；只作离线诊断，未飞行、未访问封存/原公寓、未改发布/动作表/阈值。",
            "- 单句、单目四帧 RGB、实执历史、冻结 DINOv3 与 UAV-PUR-4B；无地图、位姿、阶段、目标、距离、配对句输入；无教师/蒸馏/GRU。",
            f"- seed {SEED}、episode {EPISODE}、batch {BATCH}、steps {STEPS}、Adam {LR}、回报 r-0.5；逐批 ids/u 复现 1256；D/E 附加同历史同采样动作、i 获奖 j 未获奖有序对的 softplus(m_j-m_i) 均值，权重 {CONTRAST_WEIGHT}；无旧 C 同义项。",
            f"- A 末轮摘要 {weights['models']['A']['final']}；预期 {EXPECTED_A_FINAL}；一致={weights['a_matches_expected']}；B 末轮摘要 {weights['models']['B']['final']}；预期 {EXPECTED_B_FINAL}；一致={weights['b_matches_expected']}；A 对 0831 BC_240 动作失配 {ref_check['action_mismatches']}/240，最大对数差 {ref_check['max_abs_logit_diff']:.3g}。",
            "- A/D 使用 0835 原 joint；B/E 复用 0851 joint_cache.pt（SHA256 202c61cc…），只核验不重编码；四臂同初值、独立 Adam。",
            "- 评分使用 0831 manifest 与 features_240.pt；240 条唯一请求（216 可解、24 过门留室无解单列），72 组；重复端点不当作独立样本。",
        ]
    lines += [
        "",
        "| 臂 | 五项全对/72 | 门前双对/72 | 正确翻转/72 | 留室误前进/72 | 门前早停/72 | 远处误停/48 | 过门继续/24 | 可解/216 | 过门留室停/前/24 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for arm in arms:
        m = models[arm]
        lines.append(f"| {arm} | {m['main_five']}/72 | {m['before_double']}/72 | {m['flip_correct']}/72 | "
                     f"{m['before_stay_wrong_forward']}/72 | {m['before_exit_early_stop']}/72 | "
                     f"{m['far_early_stop']}/48 | {m['passed_continue_forward']}/24 | "
                     f"{m['unique_solvable_correct']}/216 | {m['passed_stay_stop']}/{m['passed_stay_forward']}/24 |")
    if variant != "0851":
        tm = metrics["training_metrics"]
        lines += [
            "",
            "## 训练内结果",
            "",
            "| 臂 | 训练门前两句全对/24 | 训练远处两句全对/24 | 训练过门出门/24 | 最后32批门前出门取最高分 | 训练分布解决 |",
            "|---|---:|---:|---:|---:|---|",
        ]
        for arm in arms:
            t = tm[arm]
            lines.append(f"| {arm} | {t['train_before_pairs_correct']}/{t['train_before_pairs_total']} | "
                         f"{t['train_far_pairs_correct']}/{t['train_far_pairs_total']} | "
                         f"{t['train_passed_exit_correct']}/{t['train_passed_exit_total']} | "
                         f"{t['last32_before_exit_greedy_correct']}/{t['last32_before_exit_greedy_total']} | "
                         f"{t['train_distribution_resolved']} |")
    lines += ["", "## 相邻改动配对增减与判定", "",
              "| 对比 | 指标 | 总对数 | 后者新增 | 前者新增 | 均过 | 均败 | 净增 | 严格提高 | 四类错误不增 | 支持 |",
              "|---|---|---:|---:|---:|---:|---:|---:|---|---|---|"]
    labels = ("B_vs_A", "C_vs_B") if variant == "0851" else ("E_vs_B", "D_vs_A")
    for label in labels:
        p = paired[label]
        for metric in ("main_five", "before_double", "flip_correct"):
            q = p[metric]
            lines.append(f"| {label} | {metric} | {q['total']} | {q['next_wins']} | {q['prev_wins']} | "
                         f"{q['both_pass']} | {q['both_fail']} | {q['net']:+d} | {p['strict_main_increase']} | "
                         f"{p['errors_not_increased']} | {p['supports_improvement']} |")
    if variant == "0851":
        lines += ["", "## 产物", "",
                  "- 权重 A.pt/B.pt/C.pt、weights.json、batches.jsonl（逐批 ids/u、各臂原始分数、动作、奖励、policy_loss、consistency、loss、grad）；joint_cache.pt 与 joint_cache_index.json；scores_A/B/C.npy、request_results.json、metrics.json、offline.json。",
                  f"- 输入：0835 manifest/features/rgb；1256 run/batches.jsonl；0831 manifest/features_240/BC_240；4B 摘要 {EXPECTED_LANGUAGE_SHA}。",
                  "- 失败/缺失保留分母；未按评分选模、调参或改阈值。", ""]
    else:
        lines += ["", "## 产物", "",
                  "- 权重 A.pt/B.pt/D.pt/E.pt、weights.json、batches.jsonl（逐批 ids/u、各臂 logits/action/r/policy_loss/contrast_loss/contrast_pairs/updates/loss/grad）；joint_cache.pt 与 joint_cache_index.json 沿用 0851 副本；scores_A/B/D/E.npy、request_results.json、metrics.json、offline.json。",
                  f"- 输入：0835 manifest/features/rgb；1256 run/batches.jsonl；0831 manifest/features_240/BC_240；0851 冻结 joint_cache.pt（SHA256 {EXPECTED_CACHE_SHA256}）；4B 摘要 {EXPECTED_LANGUAGE_SHA}。",
                  "- 失败/缺失保留分母；未按评分选模、调参或改阈值。", ""]
    with (out / "report.md").open("x", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

def run(out):
    t0 = time.monotonic()
    out = prepare_output(out)
    variant = offline_variant()
    arms = VARIANTS[variant]
    paths, old_meta, eval_meta, ref_batches, old_features, eval_features, info = load_sources()
    rows = old_meta["rows"]
    train_rows = [rows[i] for i in old_meta["train_row_ids"]]
    if variant == "0851":
        cache = encode_new_joint(paths, old_meta, train_rows, info["language_sha"])
        save_cache(out, cache, info)
    else:
        cache = load_frozen_cache(paths, old_meta, info)
        (out / "joint_cache.pt").write_bytes(Path(cache["source_path"]).read_bytes())
        (out / "joint_cache_index.json").write_bytes(Path(cache["index_path"]).read_bytes())
    weights, _ = train_arms(out, old_meta, old_features, ref_batches, cache, info, variant=variant)
    a_match = weights["a_matches_expected"]
    b_match = weights.get("b_matches_expected", True)
    eval_scores = evaluate_arms(out, eval_meta, eval_features, weights, arms=arms)
    training = training_metrics(out, old_meta, old_features, cache, arms) if variant == "contrast" else None
    metrics, actions = build_metrics(eval_meta, eval_scores, weights, info, variant=variant,
                                     arms=arms, training_metrics=training)
    ref_check = check_a_reference(paths, eval_scores)
    metrics["A_reference_check"] = ref_check
    write_json_x(out / "metrics.json", metrics)
    write_request_results(out, eval_meta, eval_scores, actions, arms=arms)
    write_report(out, metrics, weights, info, ref_check, variant=variant, arms=arms)
    arms_receipt = {}
    for arm in arms:
        path = out / f"{arm}.pt"
        arms_receipt[arm] = {
            "checkpoint": str(path), "model_sha256": sha_file(path),
            "initial_digest": weights["models"][arm]["initial"],
            "final_digest": weights["models"][arm]["final"],
            "updates": weights["models"][arm]["updates"],
        }
    if variant == "0851":
        variant_fields = {
            "task": "H2612190851", "consistency_weight": CONSISTENCY_WEIGHT,
            "valid_pairs_total_c": weights["valid_pairs_total_c"],
            "paired_changes": {label: {"main_five": metrics["paired_changes"][label]["main_five"],
                                       "supports_improvement": metrics["paired_changes"][label]["supports_improvement"]}
                               for label in ("B_vs_A", "C_vs_B")},
        }
    else:
        variant_fields = {
            "task": "H2612191124", "variant": "contrast", "contrast_weight": CONTRAST_WEIGHT,
            "valid_pairs_total_d": weights["valid_pairs_total_d"],
            "valid_pairs_total_e": weights["valid_pairs_total_e"],
            "expected_b_final": EXPECTED_B_FINAL, "b_matches_expected": weights["b_matches_expected"],
            "training_metrics": metrics["training_metrics"],
            "paired_changes": {label: {"main_five": metrics["paired_changes"][label]["main_five"],
                                       "supports_improvement": metrics["paired_changes"][label]["supports_improvement"]}
                               for label in ("E_vs_B", "D_vs_A")},
        }
    receipt = {
        "schema": RECEIPT_SCHEMA, **variant_fields,
        "seed": SEED, "episode": EPISODE, "batch": BATCH, "steps": STEPS, "lr": LR, "updates": STEPS,
        "expected_a_final": EXPECTED_A_FINAL, "a_matches_expected": weights["a_matches_expected"],
        "arms": arms_receipt, "sources": info, "A_reference_check": ref_check,
        "metrics": {arm: metrics["models"][arm] for arm in arms},
        "outputs": offline_outputs(variant), "seconds": time.monotonic() - t0,
    }
    write_json_x(out / "offline.json", receipt)
    if variant == "0851":
        print("offline done", json.dumps({arm: metrics["models"][arm]["main_five"] for arm in arms},
                                        ensure_ascii=False), "a_match", a_match, "ref", ref_check, flush=True)
        return 0 if a_match else 3
    print("offline done", json.dumps({arm: metrics["models"][arm]["main_five"] for arm in arms},
                                    ensure_ascii=False), "a_match", a_match, "b_match", b_match,
          "ref", ref_check, flush=True)
    return 0 if (a_match and b_match) else 3

def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    variant = offline_variant()
    if args == ["--check"]:
        paths, old_meta, eval_meta, ref_batches, _, _, info = load_sources()
        if variant == "contrast":
            cache = load_frozen_cache(paths, old_meta, info)
            print(f"doorway_offline contrast 输入校验通过：train_rows={info['train_rows']} "
                  f"eval_requests={info['eval_requests']} group_pairs={info['group_pairs']} "
                  f"ref_batches={info['ref_batches_count']} cache_sha256={cache['source_sha256']} "
                  f"cache_calls={cache['calls']}", flush=True)
        else:
            print(f"doorway_offline 输入校验通过：train_rows={info['train_rows']} "
                  f"unique_history_sentence={info['unique_history_sentence']} "
                  f"eval_requests={info['eval_requests']} group_pairs={info['group_pairs']} "
                  f"ref_batches={info['ref_batches_count']} valid_pairs_c={info['valid_pairs_total_c']}", flush=True)
        return 0
    if len(args) != 1:
        raise SystemExit("用法: python -m proto.doorway_offline --check | <输出目录>")
    return run(Path(args[0]))


if __name__ == "__main__":
    raise SystemExit(main())
