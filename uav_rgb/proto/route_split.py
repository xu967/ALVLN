"""SAGE 单目标 train 航线按场景原始顺序切分。各边界为 Python 切片的右端点。"""

STUDENT_END = 25   # 示范、DAgger 与选模
FRESH_END = 40     # 已反复评测的开发航线
DEV_END = 55       # 之后的航线禁止用于训练、借句或离线选模
HOLDOUT_END = 70   # 旧 holdout 已飞过，之后的正式候选也有借句暴露记录

TRAIN_SCENES = ("sage3d_839992", "sage3d_840139", "sage3d_841012", "sage3d_841150")
UNSEEN_SCENES = ("sage3d_840865", "sage3d_841980", "sage3d_839934")
PAIR_TYPE = "Relative_Relationship"


def relation_index(route):
    """同起点配对与离线复算都取原航线的第一条有效关系句。"""
    instructions = route["sage"].get("instructions") or []
    return next((i for i, ins in enumerate(instructions) if ins.get("instruction_type") == PAIR_TYPE
                 and (ins.get("text") or "").strip() and ins.get("start") and ins.get("end")), None)


def train_routes(scene):
    return [route["name"] for route in scene.get("routes", [])
            if (route.get("sage") or {}).get("split") == "train"]


def compass_route_roles(scene):
    """按原始单目标航线确定建库和监督范围。测试 split 只作评测。"""
    name = scene.get("name")
    if name not in (*TRAIN_SCENES, *UNSEEN_SCENES):
        raise ValueError(f"{name}: 不在罗盘开发场地清单内")
    if scene.get("pair_protocol") or not scene.get("routes"):
        raise ValueError(f"{name}: 需要包含原始航线的场景，不能从任务对建库")
    roles = {}
    train_index = 0
    for route in scene.get("routes", []):
        key = route.get("name")
        split = (route.get("sage") or {}).get("split")
        if not isinstance(key, str) or not key.strip() or key in roles or not split or route.get("vln"):
            raise ValueError(f"{name}: 航线名缺失、重复或没有 split，无法切分")
        if split not in ("train", "test_Instruction_Unseen", "test_Trajectory_Unseen", "test_Scene_Unseen"):
            raise ValueError(f"{name}/{key}: 未知 split {split}")
        role = "eval"
        if split == "train" and name in TRAIN_SCENES and train_index < STUDENT_END:
            role = "train"
        if split == "train" and train_index >= DEV_END:
            role = "sealed"
        roles[key] = role
        train_index += int(split == "train")
    return roles
