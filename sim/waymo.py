"""Select a Waymo reconstruction and map the fixed LATTE layout frame into it."""
import json
import math
from pathlib import Path
import re

import numpy as np


ROOT = Path("resources/HUGSIM_data")
DEFAULT = "113792265837"
STARTS = Path(__file__).resolve().parents[1] / "examples/scenarios/waymo/easy-00.json"


def add_arguments(parser):
    parser.add_argument("--waymo-scene", metavar="ID_OR_YAML",
                        help=f"Waymo ID, reconstruction name, or scenario YAML (default {DEFAULT})")
    parser.add_argument("--hugsim-root", type=Path, default=ROOT,
                        help="HUGSIM data directory containing scenes/ and optionally scenarios/waymo/")


def validate(config):
    if not isinstance(config, dict) or config.get("data_type", "waymo") != "waymo":
        raise ValueError("Expected a Waymo scenario")
    name = config.get("scene_name")
    if not isinstance(name, str) or not re.fullmatch(r"[0-9]+_[0-9]+_[0-9]+", name):
        raise ValueError("Expected scene_name such as 113792265837_0_200")
    if config.get("plan_list"):
        raise ValueError("Select an empty plan_list. LATTE supplies the actors from its edit plan.")
    result = {"scene_name": name}
    for key, size in (("start_ab", 2), ("start_euler", 3), ("start_velo", 0), ("start_steer", 0)):
        value = config.get(key)
        values = value if size else [value]
        if (not isinstance(values, list) or len(values) != (size or 1)
                or not all(type(n) in (int, float) and math.isfinite(n) for n in values)):
            raise ValueError(f"Invalid or missing Waymo {key}")
        result[key] = value
    if result["start_euler"][::2] != [0, 0]:
        raise ValueError("Expected a planar Waymo start_euler of [0, yaw_degrees, 0]")
    return result


def resolve(selector=None, root=ROOT):
    """Prefer a supplied HUGSIM scenario. Never guess the start for an unknown road."""
    key = str(DEFAULT if selector is None else selector)
    requested = None
    if re.fullmatch(r"[0-9]+(?:_[0-9]+_[0-9]+)?", key):
        sid = key.split("_")[0]
        requested = key if "_" in key else f"{key}_0_200"
        path = root / "scenarios/waymo" / f"scene-{sid}-easy-00.yaml"
        if not path.is_file():
            rows = json.loads(STARTS.read_text(encoding="utf8"))
            if requested not in rows:
                raise ValueError(f"No start for {requested}. Supply --waymo-scene path/to/scenario.yaml")
            x, z, yaw = rows[requested]
            return validate(dict(scene_name=requested, start_ab=[x, z], start_euler=[0, yaw, 0],
                                 start_velo=1, start_steer=0))
    else:
        path = Path(key)
        if path.suffix.lower() not in {".yaml", ".yml", ".json"} or not path.is_file():
            raise ValueError(f"Expected a Waymo ID or an existing scenario file, got {key!r}")
    content = path.read_text(encoding="utf8")
    if path.suffix.lower() == ".json":
        config = validate(json.loads(content))
    else:
        import yaml
        config = validate(yaml.safe_load(content))
    if requested and config["scene_name"] != requested:
        raise ValueError(f"{path} does not describe {requested}")
    return config


def scene_dir(root, config):
    directory = root / "scenes" / config["scene_name"]
    for filename in ("cfg.yaml", "ground_param.pkl", "scene.pth"):
        path = directory / filename
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty {path}. Check --hugsim-root and the scene archive.")
    return directory


class LayoutFrame:
    """The initial ego at (0, 10) facing +Z maps to the scenario's native pose."""
    def __init__(self, scenario):
        self.x, self.z = scenario["start_ab"]
        self.angle = math.radians(scenario["start_euler"][1])
        self.c, self.s = math.cos(self.angle), math.sin(self.angle)
        c, s = self.c, self.s
        self.to_world = np.array([[c, 0, s, self.x - 10*s],
                                  [0, 1, 0, 0],
                                  [-s, 0, c, self.z - 10*c],
                                  [0, 0, 0, 1]], dtype=float)

    def world_xz(self, x, z):
        return self.x + x*self.c + (z-10)*self.s, self.z - x*self.s + (z-10)*self.c

    def local_xz(self, x, z):
        dx, dz = x-self.x, z-self.z
        return dx*self.c - dz*self.s, 10 + dx*self.s + dz*self.c

    def local_points(self, points):
        if self.angle == 0 and self.x == 0 and self.z == 10:
            return points
        out = points.astype(np.result_type(points.dtype, np.float32), copy=True)
        out[:, 0], out[:, 2] = self.local_xz(points[:, 0], points[:, 2])
        return out
