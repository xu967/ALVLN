#!/usr/bin/env python3
"""Read-only bounded inventory scanner for ALVLN dataset audit.

Standard library only. Does not follow symlinks by default (records them),
detects directory cycles via (st_dev, st_ino), and never reads file contents.

Usage:
  python3 -I inventory_scan.py --out scan.json \
      --root /path:a --root /path/b --max-depth 4 --exclude .git --exclude __pycache__

Each root spec is "path" or "path::maxdepth". Output is JSON with per-root
file/dir/byte totals, extension histogram, per-child stats, symlinks, errors,
and largest files (top 20).
"""
import argparse
import heapq
import json
import os
import re
import sys
import time

DEFAULT_EXCLUDES = [".git", "__pycache__", "node_modules", ".mypy_cache", ".pytest_cache"]


def human(n):
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024.0 or unit == "TiB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024.0


def scan_root(root, max_depth, excludes, follow_symlinks=False, largest_n=20):
    root = os.path.abspath(root)
    st = {
        "root": root,
        "exists": os.path.exists(root),
        "is_symlink": os.path.islink(root),
        "is_dir": os.path.isdir(root),
        "max_depth": max_depth,
        "follow_symlinks": follow_symlinks,
        "files": 0,
        "dirs": 0,
        "symlinks": 0,
        "bytes": 0,
        "excluded_dirs": [],
        "symlink_list": [],
        "errors": [],
        "cycles": [],
        "ext": {},
        "top_children": [],
        "largest_files": [],
    }
    if not st["exists"]:
        st["errors"].append({"path": root, "error": "does not exist"})
        return st
    if not st["is_dir"]:
        try:
            sz = os.stat(root).st_size
        except OSError as e:
            st["errors"].append({"path": root, "error": repr(e)})
            return st
        st["files"] = 1
        st["bytes"] = sz
        st["largest_files"] = [{"path": root, "bytes": sz}]
        return st

    # child accumulators keyed by first path component relative to root
    child = {}
    seen_dirs = {}  # (dev, ino) -> path, only meaningful when following links
    largest = []

    def add_child(name, nbytes=0, is_dir=False):
        c = child.setdefault(name, {"files": 0, "dirs": 0, "bytes": 0, "symlinks": 0})
        if is_dir:
            c["dirs"] += 1
        else:
            c["files"] += 1
            c["bytes"] += nbytes

    def walk(path, depth, rel):
        try:
            dst = os.stat(path)
        except OSError as e:
            st["errors"].append({"path": path, "error": repr(e)})
            return
        key = (dst.st_dev, dst.st_ino)
        if key in seen_dirs and seen_dirs[key] != path:
            st["cycles"].append({"path": path, "already_seen": seen_dirs[key]})
            return
        seen_dirs[key] = path
        try:
            entries = list(os.scandir(path))
        except OSError as e:
            st["errors"].append({"path": path, "error": repr(e)})
            return
        for ent in entries:
            name = ent.name
            if name in excludes:
                st["excluded_dirs"].append(os.path.join(path, name))
                continue
            try:
                is_link = ent.is_symlink()
                if is_link:
                    st["symlinks"] += 1
                    target = os.readlink(ent.path)
                    st["symlink_list"].append(
                        {"path": ent.path, "target": target, "rel": rel + "/" + name if rel else name}
                    )
                    if not follow_symlinks:
                        # Count the link itself; never descend.
                        add_child((rel + "/" + name).split("/")[0] if rel else name, 0, False)
                        continue
                if ent.is_dir(follow_symlinks=follow_symlinks):
                    st["dirs"] += 1
                    if depth == 1:
                        add_child(name, is_dir=True)
                    if depth < max_depth:
                        walk(ent.path, depth + 1, rel + "/" + name if rel else name)
                elif ent.is_file(follow_symlinks=follow_symlinks):
                    info = ent.stat(follow_symlinks=follow_symlinks)
                    n = info.st_size
                    st["files"] += 1
                    st["bytes"] += n
                    ext = os.path.splitext(name)[1].lower() or "<none>"
                    st["ext"][ext] = st["ext"].get(ext, 0) + 1
                    if depth == 1:
                        add_child(name, n, False)
                    item = (n, ent.path)
                    if len(largest) < largest_n:
                        heapq.heappush(largest, item)
                    elif n > largest[0][0]:
                        heapq.heapreplace(largest, item)
                else:
                    # fifo/socket/device: record, don't size
                    st["files"] += 1
                    if depth == 1:
                        add_child(name, 0, False)
            except OSError as e:
                st["errors"].append({"path": ent.path, "error": repr(e)})

    walk(root, 0, "")
    st["ext"] = dict(sorted(st["ext"].items(), key=lambda kv: -kv[1])[:20])
    st["top_children"] = [
        {"name": k, **v} for k, v in sorted(child.items(), key=lambda kv: -kv[1]["bytes"])
    ]
    st["largest_files"] = [
        {"path": p, "bytes": n} for n, p in sorted(largest, reverse=True)
    ]
    st["bytes_human"] = human(st["bytes"])
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", action="append", required=True,
                    help="path or path::maxdepth; repeatable")
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude", action="append", default=[])
    ap.add_argument("--follow-symlinks", action="store_true")
    ap.add_argument("--largest", type=int, default=20)
    args = ap.parse_args()

    excludes = set(DEFAULT_EXCLUDES) | set(args.exclude)
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    roots = []
    for spec in args.root:
        if "::" in spec:
            p, d = spec.rsplit("::", 1)
            depth = int(d)
        else:
            p, depth = spec, 4
        roots.append(scan_root(p, depth, excludes, args.follow_symlinks, args.largest))

    out = {
        "schema": "alvln.inventory_scan.v1",
        "generated_at": started,
        "excludes": sorted(excludes),
        "follow_symlinks": args.follow_symlinks,
        "roots": roots,
        "totals": {
            "files": sum(r["files"] for r in roots),
            "dirs": sum(r["dirs"] for r in roots),
            "symlinks": sum(r["symlinks"] for r in roots),
            "bytes": sum(r["bytes"] for r in roots),
            "errors": sum(len(r["errors"]) for r in roots),
            "cycles": sum(len(r["cycles"]) for r in roots),
        },
    }
    out["totals"]["bytes_human"] = human(out["totals"]["bytes"])
    with open(args.out, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps({"out": args.out, "totals": out["totals"]}, ensure_ascii=False))
    for r in roots:
        print(f'{r["root"]}: files={r["files"]} dirs={r["dirs"]} link={r["symlinks"]} '
              f'bytes={r["bytes"]} ({r.get("bytes_human","")}) errors={len(r["errors"])} '
              f'cycles={len(r["cycles"])}', file=sys.stderr)


if __name__ == "__main__":
    main()
