"""Geometry, isolated SAM 3D variants and real HUGSIM subprocesses for AutoPlan."""
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

from PIL import Image, ImageDraw
from shapely.geometry import Polygon


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def catalog(root, allow_empty=False):
    bank = {}
    if not root.is_dir():
        raise ValueError("No runtime bank. Run python -m scripts.install_sam3d_bank or pass --asset-root.")
    for folder in sorted(root.iterdir()):
        if (not re.fullmatch(r"[A-Za-z0-9_-]+", folder.name)
                or not (folder / "gs.pth").is_file() or not (folder / "wlh.json").is_file()):
            continue
        dims = json.loads((folder / "wlh.json").read_text())
        if len(dims) != 3 or not all(math.isfinite(v) and v > 0 for v in dims):
            raise ValueError(f"Invalid dimensions for {folder.name}")
        bank[folder.name] = dims
    if not bank and not allow_empty:
        raise ValueError("No runtime assets. Install the calibrated bank first.")
    return bank


def rect(x, z, yaw, w, l):
    c, s = math.cos(yaw), math.sin(yaw)
    return Polygon([(x + i*w*c/2 - j*l*s/2, z + i*w*s/2 + j*l*c/2)
                    for i, j in [(-1, -1), (1, -1), (1, 1), (-1, 1)]])


def ego(z=10):
    return rect(0, z, 0, 1.6, 3.0)


def validate(objects, bank, *, initial=False):
    if not isinstance(objects, list) or not 1 <= len(objects) <= 16:
        raise ValueError("Place between 1 and 16 objects")
    shapes, sizes = [], []
    ranges = dict(x=(-14, 14), z=(12, 65), yaw=(-math.pi, math.pi),
                  scale=(0.4, 2.5), lift_m=(-0.15, 0.25))
    for i, obj in enumerate(objects, 1):
        if not isinstance(obj, dict) or set(obj) - {"motion"} != set(ranges) | {"asset_key"}:
            raise ValueError(f"Object {i} needs asset_key, x, z, yaw, scale, lift_m and optional motion")
        key = obj["asset_key"]
        if not isinstance(key, str) or key not in bank:
            raise ValueError(f"Unknown asset at object {i}. Use a catalog key")
        for field, (lo, hi) in ranges.items():
            v = obj[field]
            if type(v) not in (float, int) or not lo <= v <= hi:
                raise ValueError(f"Object {i} requires {field} in [{lo}, {hi}]")
        w, l, h = (v * obj["scale"] for v in bank[key])
        shape = rect(obj["x"], obj["z"], obj["yaw"], w, l)
        for j, other in enumerate([ego()] + shapes):
            if not initial and shape.intersects(other):
                raise ValueError(f"Object {i} overlaps " + (f"object {j}" if j else "the starting ego"))
        shapes.append(shape)
        sizes.append([round(v, 4) for v in (w, l, h)])
    return shapes, sizes


def variant(source, dest, factor):
    import torch
    params, step = torch.load(source / "gs.pth", map_location="cpu", weights_only=True)
    params = list(params)
    if len(params) < 8 or params[1].shape[1] != 3 or params[5].shape != params[1].shape:
        raise ValueError("Expected LATTE Gaussian checkpoint")
    params[1] = params[1] * factor
    params[5] = params[5] + math.log(factor)
    bottom = float(torch.quantile(params[1][:, 1].float(), 0.02))
    if not math.isfinite(bottom):
        raise ValueError("Invalid asset coordinates")
    dest.mkdir(parents=True)
    torch.save((tuple(params), step), dest / "gs.pth")
    save(dest / "wlh.json", [v * factor for v in json.loads((source / "wlh.json").read_text())])
    return bottom


def materialize(root, trial, objects, assets=None):
    placements, variants = [], {}
    for i, obj in enumerate(objects, 1):
        key, scale = obj["asset_key"], obj["scale"]
        if (key, scale) not in variants:
            name = f"{key}_v{i}"
            bottom = variant(root / key, trial / "SAM3D_ASSETS" / name, scale)
            variants[key, scale] = name, bottom
        name, bottom = variants[key, scale]
        placements.append(dict(id=i, asset_key=name, x=obj["x"], z=obj["z"],
                               yaw=obj["yaw"], y=bottom - 0.025 - obj["lift_m"]))
        if "motion" in obj:
            from sim.motion import validate_motion
            facing = (assets[key]["facing"] if assets is not None else
                      json.loads((root / key / "asset.json").read_text()).get("facing_at_yaw_zero"))
            validate_motion(obj["motion"], facing)
            placements[-1].update(facing=facing, motion=obj["motion"])
    save(trial / "placements.json", placements)
    return placements


def run_sim(trial, args, drive=False):
    from sim.waymo import ROOT
    command = ["-m", "sim.run", str(trial),
               "--waymo-scene", str(trial.parent / "waymo.json"),
               "--hugsim-root", str(getattr(args, "hugsim_root", ROOT))]
    if drive:
        command += ["--drive", "--ad-cuda", args.ad_cuda, "--max-steps", str(args.max_steps),
                    "--policy", getattr(args, "policy", "uniad")]
    env = {k: v for k, v in os.environ.items() if not k.endswith("_API_KEY")}
    log = trial / ("policy.log" if drive else "render.log")
    with log.open("w") as f:
        rc = subprocess.run([sys.executable, "-B", "-u", *command],
                            env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    if rc:
        raise RuntimeError(f"Simulator exited {rc}. Inspect {log}")


def road_samples(view):
    import numpy as np
    pts = np.load(view / "ground.npy", allow_pickle=False)
    pts = pts[(abs(pts[:, 0]) < 16) & (pts[:, 2] >= 5) & (pts[:, 2] <= 70)]
    rows = []
    for z in range(6, 70, 2):
        xs = pts[abs(pts[:, 2] - z) < 1, 0]
        if len(xs) >= 20:
            rows.append([z, *np.quantile(xs, [.01, .99]).round(2).tolist()])
    if not rows:
        raise RuntimeError("No usable ground samples in the reference scene")
    return rows


def draw_map(path, road, shapes, objects=(), headings=None, vehicles=None):
    from agents.surface import paint_vehicles
    im = Image.new("RGB", (450, 800), "#182033")
    draw = ImageDraw.Draw(im)

    def point(x, z):
        return round(225 + 11*x), round(820 - 11*z)

    for z, left, right in road:
        draw.rectangle([point(left, z+1), point(right, z-1)], fill="#425168")
    for x in range(-15, 16, 5):
        draw.line([point(x, 5), point(x, 70)], fill="#65768a")
        draw.text(point(x, 72), str(x), anchor="mt")
    for z in range(10, 71, 5):
        draw.line([point(-16, z), point(16, z)], fill="#65768a")
        draw.text(point(-19, z), str(z), anchor="lm")
    if vehicles is not None:
        # Keep the tick labels and legend outside the displayed scene.
        inside = (abs(vehicles[:, 0]) <= 16) & (vehicles[:, 2] >= 5) & (vehicles[:, 2] <= 70)
        im = paint_vehicles(im, vehicles[inside], (225, 820), 11)
    draw = ImageDraw.Draw(im)
    for i, box in enumerate([ego()] + shapes):
        draw.polygon([point(x, z) for x, z in box.exterior.coords],
                     fill="#28d7b3" if not i else "#ffae47")
        draw.text(point(box.bounds[2]+0.4, box.centroid.y), str(i) if i else "ego", anchor="lm")
    for i, obj in enumerate(objects, 1):
        angle = (headings or {}).get(f"o{i}")
        if angle is None:
            continue
        x, z = obj["x"], obj["z"]
        dx, dz = -math.sin(angle), math.cos(angle)
        motion = obj.get("motion", {})
        if motion:
            if motion["type"] == "constant":
                length = motion["speed_mps"] * motion["duration_s"]
                waypoints = [(x+length*dx, z+length*dz)]
            else:
                waypoints = motion["waypoints"]
            track = [point(x, z)] + [point(*p) for p in waypoints]
            draw.line(track, fill="#6fddff", width=3)
            a, b = track[-1]
            draw.ellipse((a-4, b-4, a+4, b+4), fill="#6fddff")
        draw.polygon([point(x+dx, z+dz), point(x-.4*dz, z+.4*dx),
                      point(x+.4*dz, z-.4*dx)], fill="#0c1c33")
    if headings:
        draw.text((225, 18), "Triangle = facing    Blue = requested motion", anchor="mm")
    draw.text((225, 783), "X right / Z forward (m)   |   estimated ground", anchor="mm")
    im.save(path)


def road_hints(road, shapes, sizes, objects):
    """Signed edge margins and unsigned long-axis angle. Ground is only a proxy."""
    import numpy as np
    z_grid, left, right = np.asarray(road).T
    centers = (left + right) / 2
    hints = []
    for shape, size, obj in zip(shapes, sizes, objects):
        x, z = np.asarray(shape.exterior.coords).T
        center = obj["z"]
        if z.min() < z_grid.min() or z.max() > z_grid.max():
            hints.append({"coverage": "partial"})
            continue
        lo, hi = max(center-3, z_grid.min()), min(center+3, z_grid.max())
        dx = np.interp(hi, z_grid, centers) - np.interp(lo, z_grid, centers)
        road_angle = math.atan2(hi-lo, dx)
        axis = obj["yaw"] + (math.pi/2 if size[1] > size[0] else 0)
        error = math.degrees(math.acos(min(1, abs(math.cos(axis-road_angle)))))
        hints.append(dict(left_margin_m=round(float(min(x-np.interp(z, z_grid, left))), 3),
                          right_margin_m=round(float(min(np.interp(z, z_grid, right)-x)), 3),
                          long_axis_error_deg=round(error, 1) if max(size[:2]) > 1.2*min(size[:2]) else None))
    return hints


def toy_drive(shapes):
    trace = []
    for z in range(10, 71):
        gap = min(ego(z).distance(s) for s in shapes)
        trace.append(dict(step=len(trace)+1, x=0, z=z, clearance_m=round(gap, 5)))
        if gap == 0:
            break
    return dict(event="complete" if gap else "foreground_collision", complete=bool(gap),
                steps=len(trace), collision_steps=[] if gap else [len(trace)],
                end_rc=(z-10)/60, min_clearance_m=min(t["clearance_m"] for t in trace),
                trajectory=trace)


def assess(report, minimum):
    trace = report["trajectory"]
    valid = [t for t in trace if t.get("clearance_m") is not None]
    nearest = min(valid, key=lambda t: t["clearance_m"], default=None)
    gap = report["min_clearance_m"]
    passed = (report["complete"] and report["event"] == "complete" and report["end_rc"] >= 1
              and not report["collision_steps"] and gap is not None and gap >= minimum
              and len(trace) == report["steps"] and nearest is not None
              and nearest["clearance_m"] >= minimum and not any(t.get("collision") for t in trace))
    info = {k: v for k, v in report.items() if k != "trajectory"}
    info.update(passed=bool(passed), nearest=nearest, last=trace[-1],
                path_xz=[[round(t["x"], 2), round(t["z"], 2)] for t in trace[::max(1, len(trace)//14)]])
    return info


def critical_frame(trial, info):
    import cv2
    cap = cv2.VideoCapture(str(trial / "drive/video.mp4"))
    try:
        focus = info["last"] if info["event"] != "complete" else info["nearest"]
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, (focus or info["last"])["step"] - 2))
        ok, image = cap.read()
        dest = trial / "near_event.jpg"
        if ok and cv2.imwrite(str(dest), image):
            return dest
    finally:
        cap.release()
