#!/usr/bin/env python3
"""E1 MINI 固件在环参数视图与指纹计算（Gazebo 已退役，仅保留 3DGS 与参数工具共用的纯函数）。"""
import hashlib
import json
import os

SIM_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_PARAMS = os.path.join(
    os.environ.get("UAVRGB_REPO_ROOT") or os.path.dirname(SIM_DIR),
    "sim", "dynamics", "e1_mini.json",
)
PROFILE_PREFIX = "cf_sitl_v1"
TAKEOFF_HEIGHT_M = 2.0


def params_values_sha256(obj):
    """只对含 value 键的物理参数做规范化哈希，改注释不改指纹。"""
    values = {k: v["value"] for k, v in obj.items() if isinstance(v, dict) and "value" in v}
    canon = json.dumps(values, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def format_profile(values_sha256, lib_version):
    ver = "?" if lib_version is None else int(lib_version)
    return f"{PROFILE_PREFIX}:{values_sha256[:8]}:lib{ver}"


class CfSitlParams:
    """e1_mini.json 只读参数封装。"""

    altitude_assumption = "firmware_height_hold"
    altitude_target = TAKEOFF_HEIGHT_M

    def __init__(self, path, raw, obj, lib_version=None):
        self.path, self.raw, self.obj = path, raw, obj
        self.sha256 = hashlib.sha256(raw).hexdigest()
        self.values_sha256 = params_values_sha256(obj) if isinstance(obj, dict) else self.sha256
        self.lib_version = lib_version
        self.calibrated = bool(obj.get("calibrated", False)) if isinstance(obj, dict) else False

    @classmethod
    def from_json(cls, path):
        with open(path, "rb") as f:
            raw = f.read()
        obj = json.loads(raw.decode("utf-8"))
        if not isinstance(obj, dict):
            raise ValueError(f"{path}: 顶层必须是对象")
        return cls(path, raw, obj)

    def profile(self):
        return format_profile(self.values_sha256, self.lib_version)

    def _value(self, key):
        v = self.obj.get(key)
        return v.get("value") if isinstance(v, dict) and "value" in v else v

    def manifest(self):
        return {
            "params_path": os.path.abspath(self.path),
            "params_sha256": self.sha256,
            "params_values_sha256": self.values_sha256,
            "lib_version": self.lib_version,
            "calibrated": self.calibrated,
            "mass_flight": self._value("mass_flight"),
            "inertia_diag": self._value("inertia_diag"),
            "takeoff_height_m": self.altitude_target,
        }
