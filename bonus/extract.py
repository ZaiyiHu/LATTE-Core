"""Prepare one inserted object for optional front-camera video postprocessing."""

import argparse
import json
from pathlib import Path

import numpy as np


def select(items, object_id):
    ids = [o["id"] for o in items]
    if ids.count(object_id) != 1:
        raise ValueError(f"Choose a unique placement ID from {ids}")
    return ids.index(object_id)


def camera_layer(renderer, camera, intrinsic, target, width, height):
    """Rasterize visible coverage and conditional depth through all occluders."""
    import torch
    from gsplat.rendering import rasterization

    xyz, opacity, scale, rotation, _, semantics = renderer.fields
    view = torch.as_tensor(np.linalg.inv(camera), dtype=xyz.dtype, device=xyz.device)
    k = torch.as_tensor(intrinsic, dtype=xyz.dtype, device=xyz.device)
    rgb = torch.zeros_like(xyz)
    rgb[target, 0] = 1
    rgb[target, 1] = xyz[target] @ view[2, :3] + view[2, 3]
    image, _, _ = rasterization(
        means=xyz,
        quats=rotation,
        scales=scale,
        opacities=opacity[:, 0],
        colors=rgb,
        viewmats=view[None],
        Ks=k[None],
        width=width,
        height=height,
        smts=semantics[None],
        flows=renderer.flows,
        render_mode="RGB+ED+S",
        sh_degree=None,
        near_plane=0.01,
        far_plane=500,
        packed=False,
        backgrounds=torch.zeros_like(renderer.bg),
    )
    alpha, moment = image[0, ..., :2].cpu().numpy().transpose(2, 0, 1)
    depth = np.divide(moment, alpha, out=np.zeros_like(moment), where=alpha > 0.01)
    return np.uint8(255 * np.clip(alpha, 0, 1) + 0.5), depth


def extract(trial, root, object_id, out):
    import cv2
    import torch
    from sim.run import World
    from sim.utils.sim_utils import fov2focal

    items = json.loads((trial / "placements.json").read_text())
    idx = select(items, object_id)
    item = items[idx]
    trace = json.loads((trial / "drive/rollout.json").read_text())["trajectory"]
    if not trace or not (trial / "waymo.json").is_file():
        raise ValueError("Expected a completed Waymo drive and its scenario")
    if out.exists():
        raise FileExistsError(out)
    world = World(trial, root=root)
    r = world.renderer
    intr = world.cameras["CAM_FRONT"]["intrinsic"]
    w, h = intr["W"], intr["H"]
    k = np.array(
        [
            [fov2focal(intr["fovx"], w), 0, intr["cx"]],
            [0, fov2focal(intr["fovy"], h), intr["cy"]],
            [0.0, 0.0, 1.0],
        ]
    )
    # Assets follow the background in placement order, with one splat per XYZ.
    sizes = {}
    for obj in items[idx:]:
        key = obj["asset_key"]
        if key not in sizes:
            data, _ = torch.load(
                trial / "SAM3D_ASSETS" / key / "gs.pth",
                weights_only=True,
                map_location="meta",
            )
            sizes[key] = len(data[1])
    start = len(r.fields[0]) - sum(sizes[o["asset_key"]] for o in items[idx:])
    target = slice(start, start + sizes[item["asset_key"]])
    out.mkdir(parents=True)
    poses, counts = [], []
    cap = cv2.VideoCapture(str(trial / "drive/video.mp4"))
    try:
        if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS) * world.dt - 1) > 0.001:
            raise ValueError("Missing video or incompatible frame rate")
        for i in range(len(trace)):
            if i:
                last = trace[i - 1]
                world.x, world.z = world.frame.world_xz(last["x"], last["z"])
                world.rot[1] = last["yaw"] + world.frame.angle
                actors = r.advance(world.dt, world.asset_floor)
                if "motion" in item:
                    state = last["actors"][str(object_id)]
                    if any(
                        abs(actors[str(object_id)][key] - state[key]) > 1e-4
                        for key in ("x", "z", "yaw")
                    ):
                        raise ValueError("Controller and recorded motion differ")
                    item = {**item, **state}
            ok, mosaic = cap.read()
            if not ok or mosaic.shape[:2] != (2 * h, 3 * w):
                raise ValueError(f"Invalid camera mosaic at frame {i}")
            original = mosaic[:h, w : 2 * w]
            camera = world.ego @ world.rect
            if i in (0, len(trace) // 2, len(trace) - 1):
                check = r.render(camera, intr)[:, :, ::-1]
                if np.abs(check.astype(float) - original).mean() > 10:
                    raise ValueError("Re-render does not match recorded front view")
            pose, _ = r.pose_box(
                item, world.asset_floor(item["x"], item["z"]), (1, 1, 1)
            )
            poses.append(np.linalg.inv(camera) @ world.frame.to_world @ pose)
            mask, depth = camera_layer(r, camera, k, target, w, h)
            counts.append(int((mask > 160).sum()))
            if not cv2.imwrite(str(out / f"{i:04d}.png"), original):
                raise OSError("Unable to write the front image")
            np.savez_compressed(
                out / f"{i:04d}.npz", mask=mask, depth=depth.astype("float16")
            )
        if cap.read()[0]:
            raise ValueError("Extra frames in the camera video")
    finally:
        cap.release()
    meta = dict(
        asset=item["asset_key"],
        object_id=object_id,
        dt=world.dt,
        K=k.tolist(),
        poses=np.asarray(poses).tolist(),
        pixels=counts,
    )
    (out / "track.json").write_text(json.dumps(meta, allow_nan=False))
    print(
        item["asset_key"],
        len(trace),
        "frames, largest visible area",
        max(counts),
        flush=True,
    )


if __name__ == "__main__":
    import torch
    from sim.waymo import ROOT

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("--object-id", required=True, type=int)
    parser.add_argument("--hugsim-root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with torch.no_grad():
        extract(args.trial, args.hugsim_root, args.object_id, args.out)
