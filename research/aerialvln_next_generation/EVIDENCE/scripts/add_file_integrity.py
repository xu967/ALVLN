#!/usr/bin/env python3
"""Add byte sizes and SHA-256 / git-blob hashes to version_audit.json.

The expected values come from the captured Hugging Face file trees in
/root/rivermind-data/scratch_audit/nextgen/tree_*.json. LFS files expose a
SHA-256 ("lfs.oid"); non-LFS JSON files are identified by their git blob
SHA-1, which is what the HF tree reports.
"""
import hashlib
import json
from pathlib import Path

BASE = Path("/root/rivermind-data/scratch_audit/nextgen")
ORIG = Path("/root/rivermind-data/uav_rgb/downloads/AerialVLN")
VAR = BASE / "variants"
AUDIT = Path("/root/rivermind-data/scratch_audit/nextgen/repo_next/research/"
             "aerialvln_next_generation/EVIDENCE/json/version_audit.json")

REPOS = {
    "AerialVLN": BASE / "tree_AerialVLN.json",
    "AerialVLN-S": BASE / "tree_AerialVLN-S.json",
    "AerialVLN-Verified": BASE / "tree_AerialVLN-Verified.json",
    "AerialVLN-S-Verified": BASE / "tree_AerialVLN-S-Verified.json",
}


def hash_file(path):
    sha = hashlib.sha256()
    git = hashlib.sha1()
    size = Path(path).stat().st_size
    git.update(f"blob {size}\0".encode())
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(8 * 1024 * 1024)
            if not chunk:
                break
            sha.update(chunk)
            git.update(chunk)
    return size, sha.hexdigest(), git.hexdigest()


def expected_map(tree_path):
    tree = json.load(open(tree_path, encoding="utf-8"))
    out = {}
    for item in tree:
        out[item["path"]] = {
            "size": item["size"],
            "git_blob_oid": item["oid"],
            "lfs_sha256": (item.get("lfs") or {}).get("oid"),
        }
    return out


def local_paths():
    paths = {}
    for name in ["train.json", "val_seen.json", "val_unseen.json", "test.json",
                 "train_vocab.txt"]:
        paths[("AerialVLN", name)] = ORIG / name
    for repo in ["AerialVLN-S", "AerialVLN-Verified", "AerialVLN-S-Verified"]:
        for split in ["train", "val_seen", "val_unseen", "test"]:
            paths[(repo, f"{split}.json")] = VAR / f"{repo}_{split}.json"
    return paths


def main():
    audit = json.load(open(AUDIT, encoding="utf-8"))
    exp = {repo: expected_map(p) for repo, p in REPOS.items()}
    integrity = {}
    for (repo, name), path in local_paths().items():
        size, sha, git = hash_file(path)
        e = exp[repo].get(name, {})
        rec = {
            "local_path": str(path),
            "bytes": size,
            "sha256": sha,
            "git_blob_oid": git,
            "hf_bytes": e.get("size"),
            "hf_lfs_sha256": e.get("lfs_sha256"),
            "hf_git_blob_oid": e.get("git_blob_oid"),
            "bytes_match_hf": size == e.get("size"),
        }
        if e.get("lfs_sha256"):
            rec["hash_kind"] = "sha256-lfs"
            rec["hash_match_hf"] = sha == e["lfs_sha256"]
        else:
            rec["hash_kind"] = "git-blob-sha1"
            rec["hash_match_hf"] = git == e.get("git_blob_oid")
        integrity.setdefault(repo, {})[name] = rec
    audit["file_integrity"] = {
        "expected_source": {
            "AerialVLN": str(REPOS["AerialVLN"]),
            "AerialVLN-S": str(REPOS["AerialVLN-S"]),
            "AerialVLN-Verified": str(REPOS["AerialVLN-Verified"]),
            "AerialVLN-S-Verified": str(REPOS["AerialVLN-S-Verified"]),
        },
        "original_manifest": json.load(open(ORIG / "manifest.json",
                                            encoding="utf-8")),
        "files": integrity,
        "all_present_files_match_hf_tree": all(
            rec["bytes_match_hf"] and rec["hash_match_hf"]
            for repo in integrity.values() for rec in repo.values()),
    }
    with open(AUDIT, "w", encoding="utf-8") as fh:
        json.dump(audit, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    print(f"wrote {AUDIT}")
    for repo, files in integrity.items():
        for name, rec in files.items():
            print(repo, name, rec["bytes"], rec["hash_kind"],
                  rec["bytes_match_hf"], rec["hash_match_hf"])


if __name__ == "__main__":
    main()
