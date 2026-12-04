#!/usr/bin/env python3
"""Build a route-isolated scene fixture from the authorized 839992 dev episode."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

DEV_ROOT = Path("/root/rivermind-data/uav_rgb/exp-m3-retrain-20261202/s1_subgoal/collect_val")
SCENE_NAME = "sage3d_839992"
AUTHORIZED_SCENE_PATH = Path("/root/rivermind-data/uav_rgb/3dgs-scenes/sage3d_839992/scene.json")
PROOF_SCHEMA = "uavrgb.direct_dino_isolation.v1"
RUNTIME_INPUTS_ALLOWLIST = ("rgb", "instruction", "causal_history")
SELECTION_BIAS = "collect_val sample used during v1 model selection; smoke only"
PROOF_FIELDS = {
    "schema", "source_scene_path", "source_scene_sha256", "episode_manifest_path",
    "episode_manifest_sha256", "source_route_index", "source_route_name",
    "source_instruction_index", "route_count", "multi_stage_route_count",
    "episode_key", "instruction_text", "route_max_steps", "manifest_split",
    "selection_bias", "runtime_oracle_used", "runtime_inputs_allowlist",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def validate_direct_dino_fixture(path: str | Path, route_key: str) -> dict:
    """Independently verify the versioned, one-route runtime attestation."""
    path = Path(path).resolve()
    fixture_root = DEV_ROOT / "direct-dino-fixtures"
    if not _inside(path, fixture_root) or not path.is_file():
        raise ValueError("direct_dino accepts only an existing fixture under collect_val/direct-dino-fixtures")
    scene = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(scene, dict):
        raise ValueError("fixture scene must be a JSON object")
    proof = scene.get("direct_dino_isolation")
    if not isinstance(proof, dict) or set(proof) != PROOF_FIELDS:
        raise ValueError("fixture isolation proof does not match the canonical versioned schema")
    if proof["schema"] != PROOF_SCHEMA:
        raise ValueError("fixture isolation proof version is unsupported")
    if proof["runtime_oracle_used"] is not False:
        raise ValueError("fixture must certify runtime_oracle_used=false")
    if proof["runtime_inputs_allowlist"] != list(RUNTIME_INPUTS_ALLOWLIST):
        raise ValueError("fixture runtime input allowlist is invalid")
    if type(proof["route_count"]) is not int or proof["route_count"] != 1:
        raise ValueError("fixture route-count proof must be exactly one")
    if type(proof["multi_stage_route_count"]) is not int or proof["multi_stage_route_count"] != 0:
        raise ValueError("fixture multi-stage route count must be zero")
    if (scene.get("schema") != "uavrgb.3dgs_scene.v1" or scene.get("name") != SCENE_NAME
            or not isinstance(scene.get("routes"), list) or len(scene["routes"]) != 1):
        raise ValueError("fixture scene must contain exactly one authorized route")
    if scene.get("multi_stage_routes") != []:
        raise ValueError("fixture scene must contain zero multi-stage routes")
    if proof["manifest_split"] != "val" or proof["selection_bias"] != SELECTION_BIAS:
        raise ValueError("fixture manifest split is protected or selection provenance is missing")

    source_scene_path = Path(proof["source_scene_path"]).resolve()
    if source_scene_path != AUTHORIZED_SCENE_PATH.resolve() or not source_scene_path.is_file():
        raise ValueError("authorized source scene path verification failed")
    if _sha256(source_scene_path) != proof["source_scene_sha256"]:
        raise ValueError("authorized source scene hash verification failed")
    manifest_path = Path(proof["episode_manifest_path"]).resolve()
    if (not _inside(manifest_path, DEV_ROOT) or manifest_path.name != "episode_manifest.json"
            or not manifest_path.is_file()):
        raise ValueError("episode manifest path is outside the authorized collect_val root")
    if _sha256(manifest_path) != proof["episode_manifest_sha256"]:
        raise ValueError("episode manifest hash verification failed")

    source_scene = json.loads(source_scene_path.read_text(encoding="utf-8"))
    if (source_scene.get("schema") != "uavrgb.3dgs_scene.v1"
            or source_scene.get("name") != SCENE_NAME):
        raise ValueError("authorized source scene schema or name is invalid")
    source_routes = source_scene.get("routes") or []
    route_index = proof["source_route_index"]
    instruction_index = proof["source_instruction_index"]
    route_name = proof["source_route_name"]
    if type(route_index) is not int or not 0 <= route_index < len(source_routes):
        raise ValueError("proof source route index is outside the authorized scene")
    if type(instruction_index) is not int or not isinstance(route_name, str):
        raise ValueError("proof selected route or instruction index is invalid")
    if (not isinstance(source_routes, list)
            or any(not isinstance(route, dict) for route in source_routes)
            or [i for i, route in enumerate(source_routes) if route.get("name") == route_name] != [route_index]):
        raise ValueError("proof source route index/name does not identify exactly one route")
    source_route = source_routes[route_index]
    source_sage = source_route.get("vln") or source_route.get("sage") or {}
    source_instructions = source_sage.get("instructions") or []
    if (not isinstance(source_instructions, list)
            or not 0 <= instruction_index < len(source_instructions)
            or not isinstance(source_instructions[instruction_index], dict)):
        raise ValueError("proof source instruction index is outside the selected route")
    instruction = source_instructions[instruction_index]
    instruction_text = instruction.get("text")
    if not isinstance(instruction_text, str) or not instruction_text.strip():
        raise ValueError("selected source instruction is empty")
    if proof["instruction_text"] != instruction_text:
        raise ValueError("proof instruction does not match the selected source instruction")
    if (source_route.get("name") != route_name or source_sage.get("split") != "train"
            or type(proof["route_max_steps"]) is not int
            or proof["route_max_steps"] != source_route.get("max_steps")
            or proof["route_max_steps"] <= 0):
        raise ValueError("proof route identity, split, or frame budget is invalid")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_route = manifest.get("route") or {}
    manifest_scene = manifest.get("scene") or {}
    manifest_vln = manifest.get("vln") or {}
    if (manifest.get("split") != "val" or manifest_scene.get("name") != SCENE_NAME
            or manifest_scene.get("scene_json_sha256") != proof["source_scene_sha256"]
            or manifest_route.get("index") != route_index
            or manifest_route.get("name") != route_name
            or manifest_vln.get("route_index") != route_index
            or manifest_vln.get("route_name") != route_name
            or manifest_vln.get("instruction_index") != instruction_index
            or manifest_vln.get("split") != "train"
            or manifest_vln.get("key") != proof["episode_key"]
            or manifest_vln.get("text") != instruction_text
            or manifest_vln.get("route_contract") == "sage.multi_stage.v2"):
        raise ValueError("episode manifest does not match the authorized single-stage train route")
    if proof["episode_key"] != route_key:
        raise ValueError("--route-key does not match this fixture's episode")

    expected_route = json.loads(json.dumps(source_route))
    expected_sage = expected_route.get("vln") or expected_route.get("sage") or {}
    expected_sage["instructions"] = [instruction]
    if "vln" in expected_route:
        expected_route["vln"] = expected_sage
    else:
        expected_route["sage"] = expected_sage
    if scene["routes"][0] != expected_route:
        raise ValueError("fixture route or instruction differs from the authorized source route")
    if scene.get("route") != {"index": 0, "name": route_name, "source_index": route_index}:
        raise ValueError("fixture selected route metadata is invalid")
    if (scene.get("spawn") != source_route.get("spawn")
            or scene.get("waypoint") != source_route.get("waypoint")
            or scene.get("max_steps") != source_route.get("max_steps")):
        raise ValueError("fixture episode geometry differs from the selected source route")
    expected_ply = (source_scene_path.parent / source_scene.get("ply", "")).resolve()
    if Path(scene.get("ply", "")).resolve() != expected_ply:
        raise ValueError("isolated fixture must use the selected source scene PLY path")
    if scene.get("collision") != source_scene.get("collision"):
        raise ValueError("fixture collision configuration differs from the authorized scene")
    return proof


def build_single_route_fixture(scene_path: str | Path, episode_dir: str | Path,
                               output_path: str | Path) -> dict:
    """Validate episode provenance, then persist a one-route scene copy."""
    scene_path = Path(scene_path).resolve()
    episode_dir = Path(episode_dir).resolve()
    output_path = Path(output_path).resolve()
    if not _inside(episode_dir, DEV_ROOT) or not (episode_dir / "episode_manifest.json").is_file():
        raise ValueError("episode must be an existing manifest directory under the authorized collect_val root")
    if not _inside(output_path, DEV_ROOT) or output_path == scene_path:
        raise ValueError("fixture output must be a new file under the authorized collect_val root")
    if output_path.exists():
        raise FileExistsError(f"fixture output already exists: {output_path}")

    manifest_path = episode_dir / "episode_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    episode = manifest.get("vln") or {}
    route_meta = manifest.get("route") or {}
    scene_meta = manifest.get("scene") or {}
    if (manifest.get("split") != "val" or episode.get("split") != "train"
            or episode.get("scene") not in (None, SCENE_NAME)):
        raise ValueError("only the authorized 839992 collect_val train episode is accepted")
    if scene_meta.get("name") != SCENE_NAME or episode_dir.parts[-2] != SCENE_NAME:
        raise ValueError("episode and scene identity mismatch")
    if episode.get("route_contract") == "sage.multi_stage.v2":
        raise ValueError("multi-stage routes are not permitted")

    scene_sha = _sha256(scene_path)
    if scene_sha != scene_meta.get("scene_json_sha256"):
        raise ValueError("scene JSON hash differs from the episode's recorded source")
    scene = json.loads(scene_path.read_text(encoding="utf-8"))
    if scene.get("schema") != "uavrgb.3dgs_scene.v1" or scene.get("name") != SCENE_NAME:
        raise ValueError("unexpected scene schema or name")

    source_index = route_meta.get("index")
    source_name = route_meta.get("name")
    routes = scene.get("routes") or []
    matches = [i for i, route in enumerate(routes) if route.get("name") == source_name]
    if type(source_index) is not int or source_index >= len(routes) or source_index < 0:
        raise ValueError("manifest route index is outside the source scene")
    if matches != [source_index] or routes[source_index].get("name") != source_name:
        raise ValueError("manifest route index/name does not identify exactly one source route")

    route = json.loads(json.dumps(routes[source_index]))
    sage = route.get("vln") or route.get("sage") or {}
    ins_index = episode.get("instruction_index")
    instructions = sage.get("instructions") or []
    if type(ins_index) is not int or not 0 <= ins_index < len(instructions):
        raise ValueError("manifest instruction index is outside the selected route")
    instruction = instructions[ins_index]
    if instruction.get("text") != episode.get("text") or not str(episode.get("text", "")).strip():
        raise ValueError("manifest instruction does not match selected route instruction")
    sage["instructions"] = [instruction]
    if "vln" in route:
        route["vln"] = sage
    else:
        route["sage"] = sage

    fixture = json.loads(json.dumps(scene))
    fixture["ply"] = str((scene_path.parent / scene["ply"]).resolve())
    fixture["routes"] = [route]
    fixture["multi_stage_routes"] = []
    fixture["spawn"] = dict(route["spawn"])
    fixture["waypoint"] = dict(route["waypoint"])
    fixture["max_steps"] = int(route["max_steps"])
    fixture["route"] = {"index": 0, "name": source_name, "source_index": source_index}
    fixture["direct_dino_isolation"] = {
        "schema": PROOF_SCHEMA,
        "source_scene_path": str(scene_path),
        "source_scene_sha256": scene_sha,
        "episode_manifest_path": str(manifest_path),
        "episode_manifest_sha256": _sha256(manifest_path),
        "source_route_index": source_index,
        "source_route_name": source_name,
        "source_instruction_index": ins_index,
        "route_count": len(fixture["routes"]),
        "multi_stage_route_count": len(fixture["multi_stage_routes"]),
        "episode_key": episode.get("key"),
        "instruction_text": episode.get("text"),
        "route_max_steps": int(route["max_steps"]),
        "manifest_split": manifest["split"],
        "selection_bias": SELECTION_BIAS,
        "runtime_oracle_used": False,
        "runtime_inputs_allowlist": list(RUNTIME_INPUTS_ALLOWLIST),
    }
    if len(fixture["routes"]) != 1 or fixture["multi_stage_routes"]:
        raise RuntimeError("fixture isolation invariant failed")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    temp_path.write_text(json.dumps(fixture, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temp_path, output_path)
    return fixture["direct_dino_isolation"]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--episode-dir", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    print(json.dumps(build_single_route_fixture(args.scene, args.episode_dir, args.out), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
