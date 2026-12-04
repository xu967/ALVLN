#!/usr/bin/env python3
"""Verify every file listed in MANIFEST.json by SHA-256 and byte size."""
import argparse, hashlib, json, sys
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='.')
    ap.add_argument('--manifest', default='MANIFEST.json')
    a = ap.parse_args()
    root = Path(a.root)
    data = json.loads((root / a.manifest).read_text(encoding='utf-8'))
    bad = 0
    for item in data.get('files', []):
        p = root / item['path']
        if not p.is_file():
            print('MISSING', item['path']); bad += 1; continue
        size = p.stat().st_size
        if size != item['bytes']:
            print('SIZE', item['path'], size, item['bytes']); bad += 1
        if sha256(p) != item['sha256']:
            print('SHA', item['path']); bad += 1
    print(f"checked={len(data.get('files', []))} bad={bad}")
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
