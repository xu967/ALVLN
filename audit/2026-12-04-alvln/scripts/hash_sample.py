#!/usr/bin/env python3
"""Small-sample hashing for ALVLN dataset audit (read-only, stdlib only).

Usage:
  python3 -I hash_sample.py --out hashes.json \
      --item name=/abs/path --item name2=/abs/path2 --sample-bytes 0

--sample-bytes 0 hashes the whole file; N > 0 hashes only the first N bytes
(recorded explicitly). Never writes outside --out; never modifies inputs.
"""
import argparse
import hashlib
import json
import os
import time


def sha256_file(path, sample_bytes=0):
    h = hashlib.sha256()
    n = 0
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            if sample_bytes and n + len(chunk) > sample_bytes:
                chunk = chunk[: sample_bytes - n]
            h.update(chunk)
            n += len(chunk)
            if sample_bytes and n >= sample_bytes:
                break
    return h.hexdigest(), n


def png_size(path):
    try:
        with open(path, "rb") as f:
            head = f.read(24)
        if head[:8] != b"\x89PNG\r\n\x1a\n":
            return None
        w = int.from_bytes(head[16:20], "big")
        h = int.from_bytes(head[20:24], "big")
        return {"width": w, "height": h}
    except OSError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--item", action="append", required=True, help="label=/abs/path")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sample-bytes", type=int, default=0)
    args = ap.parse_args()

    items = []
    for spec in args.item:
        if "=" not in spec:
            raise SystemExit(f"bad --item (need label=path): {spec}")
        label, path = spec.split("=", 1)
        rec = {"label": label, "path": path, "exists": os.path.exists(path)}
        if not rec["exists"]:
            items.append(rec)
            continue
        st = os.stat(path)
        rec["bytes"] = st.st_size
        rec["mtime"] = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(st.st_mtime))
        rec["algorithm"] = "sha256"
        rec["sample_bytes"] = args.sample_bytes or st.st_size
        rec["sha256"], rec["bytes_hashed"] = sha256_file(path, args.sample_bytes)
        if path.lower().endswith(".png"):
            rec["png"] = png_size(path)
        items.append(rec)

    out = {
        "schema": "alvln.hash_sample.v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "note": "sample_bytes=0 in CLI means full-file hash; per-item sample_bytes records actual bytes hashed",
        "items": items,
    }
    with open(args.out, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
