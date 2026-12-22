"""Recheck an AutoPlan drive from its saved placements, dimensions and trajectory."""
import argparse
import json
import math
from pathlib import Path

from agents.scene_trials import assess, rect, save


def interpolate(a, b, t):
    x, z = [a[k] + t*(b[k]-a[k]) for k in ("x", "z")]
    return x, z, a["yaw"] + t*math.remainder(b["yaw"]-a["yaw"], math.tau)


def check(turn, minimum=.5, subdivisions=10):
    def read(name):
        return json.loads((turn / name).read_text(encoding="utf8"))

    if not math.isfinite(minimum) or minimum < 0 or not 1 <= subdivisions <= 100:
        raise ValueError("Invalid clearance threshold or interpolation count")
    report = read("drive/rollout.json")
    trace = report["trajectory"]
    if not trace or len(trace) != report["steps"]:
        raise ValueError("Empty or truncated trajectory")
    if report["collision_steps"] != [t["step"] for t in trace if t["collision"]]:
        raise ValueError("Inconsistent collision log")
    if not math.isclose(report["min_clearance_m"], min(t["clearance_m"] for t in trace),
                        abs_tol=1e-5):
        raise ValueError("Inconsistent minimum clearance")
    boxes, moving, previous, paths = [], {}, {}, {}
    for obj in read("placements.json"):
        key = obj["asset_key"]
        if not key.replace("_", "").replace("-", "").isalnum():
            raise ValueError("Invalid saved asset key")
        w, l, _ = read(f"SAM3D_ASSETS/{key}/wlh.json")
        if "motion" in obj:
            name = str(obj["id"])
            moving[name] = w, l
            previous[name] = obj
            paths[name] = 0.
        else:
            boxes.append(rect(obj["x"], obj["z"], obj["yaw"], w, l))
    if not boxes and not moving:
        raise ValueError("No foreground objects")
    prev = dict(x=0., z=10., yaw=0.)
    nearest = math.inf
    for index, pose in enumerate(trace, 1):
        if pose["step"] != index:
            raise ValueError("Out-of-order pose")
        current = pose.get("actors", {})
        if current.keys() != moving.keys():
            raise ValueError(f"Missing or unexpected actor at step {index}")
        for k, actor in current.items():
            paths[k] += math.hypot(actor["x"]-previous[k]["x"], actor["z"]-previous[k]["z"])
        for j in range(0 if index == 1 else 1, subdivisions+1):
            t = j / subdivisions
            x, z, camera = interpolate(prev, pose, t)
            car = rect(x, z, -camera, 1.6, 3.)
            actors = [rect(*interpolate(previous[k], current[k], t), *moving[k]) for k in moving]
            gap = min(car.distance(box) for box in boxes + actors)
            nearest = min(nearest, gap)
            if j == subdivisions and not math.isclose(gap, pose["clearance_m"], abs_tol=1e-5):
                raise ValueError(f"Recorded clearance differs at step {index}")
        prev = pose
        previous = current
    summary = assess(report, minimum)
    return dict(passed=bool(summary["passed"] and nearest >= minimum and nearest > 0),
                steps=report["steps"], event=report["event"], objects=len(boxes)+len(moving),
                moving=len(moving), actor_path_m=paths,
                collision_steps=report["collision_steps"], sampled_min_m=report["min_clearance_m"],
                interpolated_min_m=nearest, subdivisions=subdivisions)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("turn", type=Path)
    p.add_argument("--min-clearance", type=float, default=.5)
    p.add_argument("--subdivisions", type=int, default=10)
    p.add_argument("--require-passage", action="store_true",
                   help="Fail on a collision, deviation or inadequate clearance")
    args = p.parse_args()
    result = check(args.turn, args.min_clearance, args.subdivisions)
    save(args.turn / "recheck.json", result)
    print(json.dumps(result, indent=2))
    if result["event"] == "step_limit" or (args.require_passage and not result["passed"]):
        raise SystemExit(2)
