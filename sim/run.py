"""Render a Waymo trial or execute a UniAD or VAD closed loop on Linux."""
import argparse
import json
import os
from pathlib import Path
import pickle

import cv2
import numpy as np
from omegaconf import OmegaConf
from PIL import Image
import torch

from sim.bev import MovingBEV, SIZE
from sim.renderer import Renderer
from sim import waymo
from sim.utils.collision import bg_collision_det, footprint
from sim.utils.launch_ad import launch, check_alive, stop_policy, policy_io
from sim.utils.outcome import terminal_event, save_rollout
from sim.utils.sim_utils import dense_cam_poses, load_camera_cfg, pose2rt, rt2pose, traj2control

FRONT = ["CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT"]
BACK = ["CAM_BACK_RIGHT", "CAM_BACK", "CAM_BACK_LEFT"]


def mosaic(rgb):
    return np.vstack([np.hstack([rgb[k] for k in row]) for row in (FRONT, BACK)])


class World:
    def __init__(self, trial, scenario=None, root=waymo.ROOT):
        if scenario is None:
            saved = trial / "waymo.json"
            scenario = waymo.resolve(saved if saved.exists() else None, root)
        scene = waymo.scene_dir(root, scenario)
        self.frame = waymo.LayoutFrame(scenario)
        config = OmegaConf.load(scene / "cfg.yaml")
        self.cameras, _, self.rect = load_camera_cfg(OmegaConf.load("configs/sim/waymo_camera.yaml"))
        kinematics = OmegaConf.load("configs/sim/kinematic.yaml")
        self.dt = kinematics.dt
        self.wheelbase = kinematics.Lr + kinematics.Lf
        self.x, self.z = map(float, scenario["start_ab"])
        self.rot = np.radians(np.asarray(scenario["start_euler"]))
        self.velo, self.steer = scenario["start_velo"], scenario["start_steer"]
        self.rate = self.time = 0.
        self.acceleration = 0.
        with (scene / "ground_param.pkl").open("rb") as f:
            poses, self.height, commands = pickle.load(f)
        self.poses, self.commands = dense_cam_poses(poses, commands)
        self.renderer = Renderer(scene, config.affine, config.model.white_background, self.frame.to_world)
        for obj in json.loads((trial / "placements.json").read_text()):
            floor = self.asset_floor(obj["x"], obj["z"])
            self.renderer.insert(trial / "SAM3D_ASSETS", obj, floor)
        self.renderer.prepare()
        self.obstacles = [footprint(box) for box in self.renderer.boxes]

    def asset_floor(self, x, z):
        return self.ground_height(*self.frame.world_xz(x, z)) + self.height

    def nearest(self, x, z):
        distances = np.hypot(self.poses[:, 0, 3] - x, self.poses[:, 2, 3] - z)
        index = int(distances.argmin())
        return index, float(distances[index])

    def ground_height(self, x, z):
        i, _ = self.nearest(x, z)
        pose = self.poses[i]
        local = np.linalg.inv(pose) @ [x, 0, z, 1]
        local[1] = 0
        return (pose @ local)[1]

    @property
    def ego(self):
        return rt2pose(self.rot, [self.x, self.ground_height(self.x, self.z), self.z])

    def ego_box(self, pose):
        x, z = self.frame.local_xz(self.x, self.z)
        return [z, -x, -pose[1, 3], 1.6, 3., 1.5, self.frame.angle - self.rot[1]]

    def map_layers(self):
        return tuple(self.frame.local_points(points) for points in
                     (self.renderer.ground, self.renderer.sidewalk, self.renderer.native_vehicles))

    def observation(self):
        rgb = {}
        front = self.cameras["CAM_FRONT"]["v2c"]
        ego = self.ego
        for name, params in self.cameras.items():
            intr = params["intrinsic"]
            if name in BACK:
                # The reference Waymo preset masks rear views.
                rgb[name] = np.zeros((intr["H"], intr["W"], 3), dtype=np.uint8)
            else:
                c2front = front @ np.linalg.inv(params["v2c"]) @ self.rect
                rgb[name] = self.renderer.render(ego @ c2front, intr)
        rot, pos = pose2rt(ego)
        index = np.sum((self.poses[:, :3, 3] - pos)**2, axis=1).argmin()
        info = dict(ego_pos=pos.tolist(), ego_rot=rot.tolist(), ego_velo=self.velo,
                    ego_steer=self.steer, steer_rate=self.rate, timestamp=self.time,
                    accelerate=self.acceleration, command=self.commands[index], cam_params=self.cameras)
        return dict(rgb=rgb), info

    def step(self, acceleration, rate):
        self.time += self.dt
        self.acceleration = acceleration
        self.rate = rate
        self.velo += acceleration * self.dt
        self.steer += rate * self.dt
        self.x += self.velo * np.sin(self.rot[1]) * self.dt
        self.z += self.velo * np.cos(self.rot[1]) * self.dt
        self.rot[1] += self.velo * np.tan(self.steer) / self.wheelbase * self.dt
        pose = self.ego
        # Policy, route, and background stay in native coordinates. Foreground
        # geometry and the saved trace use the common frame of the layout.
        box = self.ego_box(pose)
        polygon = footprint(box)
        actors = self.renderer.advance(self.dt, self.asset_floor)
        if actors:
            self.obstacles = [footprint(box) for box in self.renderer.boxes]
        fg = any(polygon.intersects(obstacle) for obstacle in self.obstacles)
        corners = np.array([[x, y, z] for x in (.8, -.8) for y in (0, 1.5) for z in (1.5, -1.5)])
        # The background detector expects three perpendicular edges from vertex 0.
        corners[[4, 5]] = corners[[5, 4]]
        vertices = (pose[:3, :3] @ corners.T).T + pose[:3, 3]
        bg = bg_collision_det(self.renderer.background, torch.as_tensor(vertices, device="cuda", dtype=torch.float32))
        nearest, error = self.nearest(self.x, self.z)
        rc = (nearest+1) / len(self.poses)
        return dict(ego_box=box, obj_boxes=list(self.renderer.boxes), actors=actors, time_s=self.time,
                    collision=bg or fg,
                    route_error_m=error, rc=rc, event=terminal_event(bg, fg, rc, error))


def drive(world, out, args):
    bev = MovingBEV(*world.map_layers())
    moving = {index: planner.item for planner, _, _, index, _ in world.renderer.moving}
    obs_path, plan_path = out / "obs_pipe", out / "plan_pipe"
    os.mkfifo(obs_path, 0o600)
    os.mkfifo(plan_path, 0o600)
    process = launch("sim/policy.sh", args.ad_cuda, str(out.resolve()), args.policy)
    frames, video, overhead = [], None, None
    try:
        for step in range(1, args.max_steps+1):
            obs, info = world.observation()
            image = mosaic(obs["rgb"])
            if video is None:
                video = cv2.VideoWriter(str(out / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                        1/world.dt, image.shape[1::-1])
                overhead = cv2.VideoWriter(str(out / "bev2d_simulation.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                           1/world.dt, (SIZE, SIZE))
                if not video.isOpened() or not overhead.isOpened():
                    raise RuntimeError("OpenCV could not open the video writer")
            # Both streams observe time step n before the policy advances to n+1.
            top = bev.render(world.ego_box(world.ego), world.renderer.boxes, moving)
            video.write(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            overhead.write(cv2.cvtColor(np.asarray(top), cv2.COLOR_RGB2BGR))
            with policy_io(process):
                with obs_path.open("wb") as pipe:
                    pipe.write(pickle.dumps((obs, info)))
                with plan_path.open("rb") as pipe:
                    plan = pickle.loads(pipe.read())
            frame = world.step(*traj2control(plan, info))
            frames.append(frame)
            print(step, frame["event"], round(frame["rc"], 5), flush=True)
            if frame["event"] != "running":
                break
        with policy_io(process), obs_path.open("wb") as pipe:
            pipe.write(pickle.dumps("Done"))
        check_alive(process)
        stop = "step_limit" if frames[-1]["event"] == "running" else "terminated"
        save_rollout(out, dict(frames=frames, stop_reason=stop))
    except BaseException:
        stop_policy(process)
        raise
    finally:
        if video is not None:
            video.release()
        if overhead is not None:
            overhead.release()
        obs_path.unlink(missing_ok=True)
        plan_path.unlink(missing_ok=True)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    waymo.add_arguments(parser)
    parser.add_argument("--drive", action="store_true")
    parser.add_argument("--ad-cuda", default="1")
    parser.add_argument("--policy", choices=["uniad", "vad"], default="uniad")
    parser.add_argument("--max-steps", type=int, default=401)
    args = parser.parse_args()
    if not 1 <= args.max_steps <= 401:
        parser.error("Expected 1 to 401 steps")
    snapshot = args.trial / "waymo.json"
    selector = args.waymo_scene or (snapshot if snapshot.exists() else None)
    scenario = waymo.resolve(selector, args.hugsim_root)
    if snapshot.exists() and scenario != waymo.resolve(snapshot):
        parser.error("This trial belongs to another Waymo scene or starting pose")
    waymo.scene_dir(args.hugsim_root, scenario)
    if not snapshot.exists():
        snapshot.write_text(json.dumps(scenario, indent=2) + "\n", encoding="utf8")
    out = args.trial / ("drive" if args.drive else "view")
    out.mkdir(mode=0o700)
    world = World(args.trial, scenario, args.hugsim_root)
    if args.drive:
        drive(world, out, args)
    else:
        obs, _ = world.observation()
        Image.fromarray(mosaic(obs["rgb"])).save(out / "sim_first_frame_6cam.png")
        if args.trial.name == "baseline":
            (out / "dt.json").write_text(json.dumps(float(world.dt)))
            ground, sidewalk, vehicles = world.map_layers()
            np.save(out / "native_vehicles.npy", vehicles, allow_pickle=False)
            np.save(out / "ground.npy", ground, allow_pickle=False)
            from agents.surface import project
            np.save(out / "surface.npy", project(ground, sidewalk),
                    allow_pickle=False)


if __name__ == "__main__":
    main()
