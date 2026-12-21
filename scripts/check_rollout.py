"""Recheck an AutoPlan drive from its saved placements, dimensions and trajectory."""
import argparse
import json
import math
from pathlib import Path

from agents.scene_trials import assess, rect, save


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
    boxes = []
    for obj in read("placements.json"):
        key = obj["asset_key"]
        if not key.replace("_", "").replace("-", "").isalnum():
            raise ValueError("Invalid saved asset key")
        w, l, _ = read(f"SAM3D_ASSETS/{key}/wlh.json")
        boxes.append(rect(obj["x"], obj["z"], obj["yaw"], w, l))
    if not boxes:
        raise ValueError("No foreground objects")
    prev = dict(x=0., z=10., yaw=0.)
    nearest = math.inf
    for index, pose in enumerate(trace, 1):
        if pose["step"] != index:
            raise ValueError("Out-of-order pose")
        for j in range(0 if index == 1 else 1, subdivisions+1):
            t = j / subdivisions
            x, z = [prev[k] + t*(pose[k]-prev[k]) for k in ("x", "z")]
            camera = prev["yaw"] + t*math.remainder(pose["yaw"]-prev["yaw"], math.tau)
            car = rect(x, z, -camera, 1.6, 3.)
            gap = min(car.distance(box) for box in boxes)
            nearest = min(nearest, gap)
            if j == subdivisions and not math.isclose(gap, pose["clearance_m"], abs_tol=1e-5):
                raise ValueError(f"Recorded clearance differs at step {index}")
        prev = pose
    summary = assess(report, minimum)
    return dict(passed=bool(summary["passed"] and nearest >= minimum and nearest > 0),
                steps=report["steps"], event=report["event"], objects=len(boxes),
                collision_steps=report["collision_steps"], sampled_min_m=report["min_clearance_m"],
                interpolated_min_m=nearest, subdivisions=subdivisions)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("turn", type=Path)
    p.add_argument("--min-clearance", type=float, default=.5)
    p.add_argument("--subdivisions", type=int, default=10)
    args = p.parse_args()
    result = check(args.turn, args.min_clearance, args.subdivisions)
    save(args.turn / "recheck.json", result)
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(2)
