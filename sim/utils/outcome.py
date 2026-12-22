"""Portable rollout evidence for scene review. No images or pickles in the JSON."""
import math
from pathlib import Path
import json


def terminal_event(bg, fg, progress, deviation):
    if bg or fg:
        return "foreground_collision" if fg else "background_collision"
    if not math.isfinite(deviation) or deviation > 10:
        return "route_deviation"
    return "complete" if progress >= 1 else "running"


def static_yaw(matrix):
    # Length is local Z. IMU (forward, left) is world (Z, -X).
    return math.atan2(-float(matrix[0, 2]), float(matrix[2, 2]))


def summarize(frames, stop):
    from sim.utils.collision import footprint

    trace = []
    for i, frame in enumerate(frames, 1):
        box = frame["ego_box"]
        ego = footprint(box)
        gap = min((ego.distance(footprint(b)) for b in frame["obj_boxes"]), default=None)
        trace.append(dict(step=i, x=float(-box[1]), z=float(box[0]), yaw=float(-box[6]),
                          rc=float(frame["rc"]), deviation_m=float(frame["route_error_m"]),
                          collision=bool(frame["collision"]), clearance_m=gap))
        if frame.get("actors"):
            trace[-1]["actors"] = frame["actors"]
        if "time_s" in frame:
            trace[-1]["time_s"] = frame["time_s"]
    if not trace:
        raise RuntimeError("Policy returned no frames")
    collisions = [t["step"] for t in trace if t["collision"]]
    event = frames[-1]["event"] if stop == "terminated" else stop
    return dict(event=event, steps=len(trace), collision_steps=collisions,
                complete=event == "complete" and not collisions and trace[-1]["rc"] >= 1,
                end_rc=trace[-1]["rc"], peak_rc=max(t["rc"] for t in trace),
                min_clearance_m=min((t["clearance_m"] for t in trace
                                     if t["clearance_m"] is not None), default=None),
                max_deviation_m=max(t["deviation_m"] for t in trace), trajectory=trace)


def save_rollout(output, data):
    report = summarize(data["frames"], data["stop_reason"])
    Path(output, "rollout.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
