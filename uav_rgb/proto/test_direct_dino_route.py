#!/usr/bin/env python3
"""CPU tests for direct-DINO route isolation; no torch, renderer, or simulator imports."""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from proto import direct_dino_route as route_builder  # noqa: E402


class SingleRouteFixtureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.dev_root = self.root / "collect_val"
        self.episode_dir = self.dev_root / "sage3d_839992" / "tr_1_1"
        self.episode_dir.mkdir(parents=True)
        self.scene_path = self.root / "scene.json"
        self.output_path = self.dev_root / "fixtures" / "single.json"
        self.scene = {
            "schema": "uavrgb.3dgs_scene.v1", "name": "sage3d_839992", "ply": "/tmp/scene.ply",
            "routes": [
                {"name": "tr_1", "spawn": {"x": 1, "y": 2, "z": 1},
                 "waypoint": {"x": 3, "y": 4, "z": 1}, "max_steps": 20,
                 "sage": {"split": "train", "instructions": [
                     {"text": "move to the light"}, {"text": "find the shelf"}]}},
                {"name": "tr_2", "spawn": {"x": 0, "y": 0, "z": 1},
                 "waypoint": {"x": 2, "y": 2, "z": 1}, "max_steps": 20,
                 "sage": {"split": "train", "instructions": [{"text": "other route"}]}},
            ],
            "multi_stage_routes": [{"name": "other multi-stage"}],
        }
        self.scene_path.write_text(json.dumps(self.scene), encoding="utf-8")
        self._write_manifest()
        self.root_patch = patch.object(route_builder, "DEV_ROOT", self.dev_root)
        self.root_patch.start()
        self.scene_patch = patch.object(route_builder, "AUTHORIZED_SCENE_PATH", self.scene_path)
        self.scene_patch.start()

    def tearDown(self):
        self.scene_patch.stop()
        self.root_patch.stop()
        self.temp.cleanup()

    def _write_manifest(self, **changes):
        manifest = {
            "split": "val", "route": {"index": 0, "name": "tr_1"},
            "scene": {"name": "sage3d_839992", "scene_json_sha256": _sha(self.scene_path)},
            "vln": {"key": "sage3d_839992/tr_1/1", "route_index": 0,
                    "route_name": "tr_1", "instruction_index": 1,
                    "split": "train", "text": "find the shelf"},
        }
        manifest.update(changes)
        (self.episode_dir / "episode_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    def test_fixture_contains_only_episode_route_and_instruction(self):
        proof = route_builder.build_single_route_fixture(self.scene_path, self.episode_dir, self.output_path)
        fixture = json.loads(self.output_path.read_text(encoding="utf-8"))
        self.assertEqual(len(fixture["routes"]), 1)
        self.assertEqual(fixture["routes"][0]["name"], "tr_1")
        self.assertEqual([x["text"] for x in fixture["routes"][0]["sage"]["instructions"]], ["find the shelf"])
        self.assertEqual(fixture["multi_stage_routes"], [])
        self.assertEqual(proof["schema"], route_builder.PROOF_SCHEMA)
        self.assertEqual(proof["route_count"], 1)
        self.assertEqual(proof["multi_stage_route_count"], 0)
        self.assertEqual(proof["source_route_index"], 0)
        self.assertEqual(proof["source_route_name"], "tr_1")
        self.assertEqual(proof["source_instruction_index"], 1)
        self.assertEqual(proof["runtime_oracle_used"], False)
        self.assertEqual(proof["runtime_inputs_allowlist"], ["rgb", "instruction", "causal_history"])
        self.assertEqual(proof["manifest_split"], "val")
        manifest_path = self.episode_dir / "episode_manifest.json"
        self.assertEqual(proof["episode_manifest_path"], str(manifest_path.resolve()))
        self.assertEqual(proof["episode_manifest_sha256"], _sha(manifest_path))
        self.assertTrue(Path(fixture["ply"]).is_absolute())
        self.assertNotIn("source_oracle_ref", proof)

    def test_runner_gate_validates_hash_route_count_and_route_key(self):
        route_builder.build_single_route_fixture(self.scene_path, self.episode_dir,
                                                 self.dev_root / "direct-dino-fixtures" / "isolated.json")
        path = self.dev_root / "direct-dino-fixtures" / "isolated.json"
        proof = route_builder.validate_direct_dino_fixture(path, "sage3d_839992/tr_1/1")
        self.assertEqual(proof["route_count"], 1)
        with self.assertRaisesRegex(ValueError, "does not match"):
            route_builder.validate_direct_dino_fixture(path, "wrong")

    def test_runner_gate_rejects_tampered_proof_fields(self):
        path = self.dev_root / "direct-dino-fixtures" / "isolated.json"
        route_builder.build_single_route_fixture(self.scene_path, self.episode_dir, path)
        original = json.loads(path.read_text(encoding="utf-8"))
        mutations = {
            "source_scene_sha256": "0" * 64,
            "episode_manifest_sha256": "0" * 64,
            "route_count": 2,
            "runtime_oracle_used": True,
            "manifest_split": "holdout",
            "runtime_inputs_allowlist": ["rgb", "instruction"],
        }
        for field, value in mutations.items():
            with self.subTest(field=field):
                altered = json.loads(json.dumps(original))
                altered["direct_dino_isolation"][field] = value
                path.write_text(json.dumps(altered), encoding="utf-8")
                with self.assertRaises(ValueError):
                    route_builder.validate_direct_dino_fixture(path, "sage3d_839992/tr_1/1")
        path.write_text(json.dumps(original), encoding="utf-8")

    def test_rejects_replaced_collision_asset(self):
        path = self.dev_root / "direct-dino-fixtures" / "isolated.json"
        route_builder.build_single_route_fixture(self.scene_path, self.episode_dir, path)
        doc = json.loads(path.read_text())
        doc["collision"] = {"geometry": "replacement.ply"}
        path.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, "collision configuration"):
            route_builder.validate_direct_dino_fixture(path, "sage3d_839992/tr_1/1")

    def test_rejects_episode_outside_authorized_val_root(self):
        with self.assertRaisesRegex(ValueError, "authorized collect_val"):
            route_builder.build_single_route_fixture(self.scene_path, self.root, self.output_path)

    def test_rejects_scene_hash_mismatch(self):
        self._write_manifest(scene={"name": "sage3d_839992", "scene_json_sha256": "0" * 64})
        with self.assertRaisesRegex(ValueError, "hash differs"):
            route_builder.build_single_route_fixture(self.scene_path, self.episode_dir, self.output_path)

    def test_rejects_manifest_route_index_name_mismatch(self):
        self._write_manifest(route={"index": 1, "name": "tr_1"})
        with self.assertRaisesRegex(ValueError, "index/name"):
            route_builder.build_single_route_fixture(self.scene_path, self.episode_dir, self.output_path)

    def test_rejects_instruction_mismatch(self):
        self._write_manifest(vln={"key": "x", "route_index": 0, "route_name": "tr_1",
                                  "instruction_index": 1, "split": "train", "text": "wrong"})
        with self.assertRaisesRegex(ValueError, "instruction does not match"):
            route_builder.build_single_route_fixture(self.scene_path, self.episode_dir, self.output_path)

    def test_refuses_to_overwrite_fixture(self):
        route_builder.build_single_route_fixture(self.scene_path, self.episode_dir, self.output_path)
        with self.assertRaisesRegex(FileExistsError, "already exists"):
            route_builder.build_single_route_fixture(self.scene_path, self.episode_dir, self.output_path)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    unittest.main()
