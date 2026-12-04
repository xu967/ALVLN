"""Episode worker: JSONL on stdin, correlated decisions on a reserved output FD."""
from functools import lru_cache

import base64
import io
import json
import os
import sys

ACTIONS = ("SAFE_NEUTRAL", "FORWARD_SLOW", "YAW_LEFT", "YAW_RIGHT")
SYSTEM = ('Use the instruction and front camera images (oldest to newest) to propose one next action. '
          'Output exactly {"kind":"action","action":"TOKEN"}, replacing TOKEN with one of '
          + ', '.join(ACTIONS) + '. SAFE_NEUTRAL means no motion, not completion. '
          'Only if the instruction is complete, output {"kind":"task_stop"}. No other keys or text.')


def unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def validate_request(req):
    if not isinstance(req, dict) or req.keys() != {"request_id", "instruction", "frames_b64"}:
        raise ValueError("invalid request fields")
    for key in ("request_id", "instruction"):
        if not isinstance(req[key], str) or not req[key].strip():
            raise ValueError(key)
    frames = req["frames_b64"]
    if not isinstance(frames, list) or not 1 <= len(frames) <= 4:
        raise ValueError("expected one to four frames")
    if not all(isinstance(f, str) and f for f in frames):
        raise ValueError("invalid frame")


def messages_for(req, size):
    from PIL import Image

    validate_request(req)
    content = []
    for data in req["frames_b64"]:
        with Image.open(io.BytesIO(base64.b64decode(data, validate=True))) as frame:
            image = frame.convert("RGB").resize(size, Image.Resampling.BILINEAR)
        content.append({"type": "image", "image": image})
    content.append({"type": "text", "text": req["instruction"]})
    return [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
            {"role": "user", "content": content}]


@lru_cache(maxsize=1)
def load_model(size):
    cache = os.environ.get("UAV_RGB_CACHE_ROOT", "/root/rivermind-data/uav_rgb/cache")
    for key, sub in (("HF_HOME", "hf"), ("TRANSFORMERS_CACHE", "transformers"),
                     ("TORCH_HOME", "torch"), ("TMPDIR", "tmp")):
        os.environ[key] = os.path.join(cache, sub)
        os.makedirs(os.environ[key], exist_ok=True)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    path = os.environ.get("UAV_RGB_VLM_MODEL", "/root/rivermind-fs/data/Drone-PUR/models/UAV-PUR-4B")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    free = torch.cuda.mem_get_info()[0] // (1024 * 1024)
    if free < int(os.environ.get("UAV_RGB_VLM_MIN_VRAM_MIB", "6000")):
        raise RuntimeError("insufficient free CUDA memory")
    placement = {"device_map": "cuda:0"} if free >= 12000 else {
        "device_map": "auto", "max_memory": {0: f"{max(4800, free - 2200)}MiB", "cpu": "32GiB"}}
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    processor.image_processor.size = {"shortest_edge": 16384, "longest_edge": size[0] * size[1] * 2}
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        path, dtype=torch.float16, attn_implementation="sdpa", local_files_only=True, **placement).eval()
    return processor, model


def infer(messages, size):
    import torch
    processor, model = load_model(size)
    inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                           return_dict=True, return_tensors="pt").to("cuda:0")
    inputs["pixel_values"] = inputs["pixel_values"].to(torch.float16)
    with torch.inference_mode():
        ids = model.generate(**inputs, max_new_tokens=40, do_sample=False)
    return processor.batch_decode(ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]


def handle(line, generate=infer):
    request_id = None
    try:
        req = json.loads(line, object_pairs_hook=unique_object)
        if isinstance(req, dict) and isinstance(req.get("request_id"), str):
            request_id = req["request_id"]
        size = (int(os.environ.get("UAV_RGB_VLM_W", "288")), int(os.environ.get("UAV_RGB_VLM_H", "192")))
        raw = generate(messages_for(req, size), size)
        result = json.loads(raw, object_pairs_hook=unique_object)
        if result != {"kind": "task_stop"} and result not in ({"kind": "action", "action": a} for a in ACTIONS):
            raise ValueError("invalid decision")
    except Exception as exc:
        print(type(exc).__name__, file=sys.stderr)
        result = {"kind": "invalid"}
    return {"request_id": request_id, "decision": result}


def serve(generate=infer):
    # Reserve the protocol FD before model imports; native and Python logs go to stderr.
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8") as protocol:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        for line in sys.stdin:
            reply = handle(line, generate)
            print(json.dumps(reply), file=protocol)
            if reply["decision"] == {"kind": "task_stop"}:
                print(json.dumps({"stop_receipt": reply["request_id"]}), file=protocol)
            protocol.flush()


if __name__ == "__main__":
    serve()
