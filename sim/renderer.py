"""Inference-only HUGSIM renderer for the Waymo preset."""
from pathlib import Path
import math

import numpy as np
import roma
import torch
from gsplat.rendering import rasterization
from scipy.spatial.transform import Rotation

from agents.surface import native_mask
from sim.utils.sim_utils import fov2focal
from sim.utils.outcome import static_yaw
from sim.motion import controller


def decode(params, ground=False):
    _, xyz, dc, rest, logits, scale, rotation, opacity = params[:8]
    if ground:
        vertical = torch.full_like(scale[:, 0], math.log(.001))
        scale = torch.stack((scale[:, 0], vertical, scale[:, 1]), dim=1)
    return (xyz, opacity.sigmoid(), scale.exp(), torch.nn.functional.normalize(rotation),
            torch.cat((dc, rest), dim=1), logits.softmax(dim=-1))


def transform(fields, pose):
    xyz, opacity, scale, rotation, colors, semantics = fields
    matrix = torch.as_tensor(pose, dtype=torch.float32, device=xyz.device)
    xyz = (matrix[:3, :3] @ xyz.T).T + matrix[:3, 3]
    basis = roma.unitquat_to_rotmat(roma.quat_wxyz_to_xyzw(rotation))
    rotation = roma.quat_xyzw_to_wxyz(roma.rotmat_to_unitquat(matrix[:3, :3] @ basis))
    return xyz, opacity, scale, rotation, colors, semantics


class Renderer:
    def __init__(self, scene, affine, white, layout_to_world):
        self.layout_to_world = layout_to_world
        # The original HUGSIM scene is a trusted local training checkpoint.
        params, _ = torch.load(scene / "scene.pth", map_location="cuda", weights_only=False)
        self.degree = params[0]
        self.bg = torch.full((1, 3), float(white), device="cuda")
        self.affine = affine
        if affine:
            import tinycudann as tcnn
            self.position = tcnn.Encoding(3, {"otype": "Frequency", "n_frequencies": 2})
            self.direction = tcnn.Encoding(3, {"otype": "SphericalHarmonics", "degree": 3})
            self.appearance = tcnn.Network(
                self.position.n_output_dims + self.direction.n_output_dims, 12,
                {"otype": "FullyFusedMLP", "activation": "ReLU", "output_activation": "None",
                 "n_neurons": 32, "n_hidden_layers": 2})
            self.appearance.load_state_dict(params[9], strict=False)
        scene_fields = decode(params)
        ground = decode(params[10], ground=True)
        self.parts = [scene_fields, ground]
        labels = [p[-1].argmax(dim=-1) for p in self.parts]
        mask = (labels[0] > 1) & (labels[0] != 10) & (scene_fields[1][:, 0] > .8)
        self.background = scene_fields[0][mask]

        # Collect the reconstruction before any SAM 3D assets are inserted.
        def centers(select):
            return torch.cat([p[0][select(ids, p[1][:, 0])]
                              for p, ids in zip(self.parts, labels)]).cpu().numpy()

        self.ground = centers(lambda ids, _: ids == 0)
        self.sidewalk = centers(lambda ids, _: ids == 1)
        vehicles = centers(native_mask)
        self.native_vehicles = vehicles[np.isfinite(vehicles).all(axis=1)]
        self.boxes = []
        self.moving = []

    def insert(self, root: Path, item, ground_y):
        key = item["asset_key"]
        if not key.replace("_", "").replace("-", "").isalnum():
            raise ValueError("Invalid asset ID")
        params, _ = torch.load(root / key / "gs.pth", map_location="cuda", weights_only=True)
        fields = decode(params)
        spans = (fields[0].amax(0) - fields[0].amin(0)).tolist()
        pose, box = self.pose_box(item, ground_y, spans)
        if "motion" in item:
            start = sum(len(p[0]) for p in self.parts)
            indices = slice(start, start + len(fields[0]))
            self.moving.append((controller(item), fields, indices, len(self.boxes), spans))
        # Keep controllers and boxes in the layout frame. Only splats move into
        # the reconstruction's coordinate system, including the very first frame.
        self.parts.append(transform(fields, self.layout_to_world @ pose))
        self.boxes.append(box)

    @staticmethod
    def pose_box(item, ground_y, spans):
        x, z, yaw = item["x"], item["z"], item["yaw"]
        pose = np.eye(4)
        pose[:3, :3] = (Rotation.from_euler("y", -yaw).as_matrix()
                        @ Rotation.from_euler("x", np.pi).as_matrix())
        pose[:3, 3] = x, ground_y + item["y"], z
        return pose, [z, -x, -pose[1, 3], spans[0], spans[2], spans[1], static_yaw(pose)]

    def advance(self, dt, ground):
        actors = {}
        for planner, original, indices, index, spans in self.moving:
            item = planner.update(dt)
            pose, self.boxes[index] = self.pose_box(item, ground(item["x"], item["z"]), spans)
            updated = transform(original, self.layout_to_world @ pose)
            for field in (0, 3):
                self.fields[field][indices] = updated[field]
            actors[str(item["id"])] = {k: item[k] for k in ("x", "z", "yaw")}
        return actors

    def prepare(self):
        # Downselect object SH bands to the background's degree once per layout.
        bands = self.parts[0][4].shape[1]
        self.fields = [torch.cat([p[:, :bands] if i == 4 else p for p in parts])
                       for i, parts in enumerate(zip(*self.parts))]
        self.parts.clear()
        self.flows = torch.zeros_like(self.fields[0])[None]

    def render(self, c2w, intr):
        w, h = intr["W"], intr["H"]
        k = torch.tensor([[fov2focal(intr["fovx"], w), 0, intr["cx"]],
                          [0, fov2focal(intr["fovy"], h), intr["cy"]], [0, 0, 1]],
                         dtype=torch.float32, device="cuda")
        cam = torch.as_tensor(c2w, dtype=torch.float32, device="cuda")
        xyz, opacity, scales, rotation, colors, semantics = self.fields
        rendered, _, _ = rasterization(
            means=xyz, quats=rotation, scales=scales, opacities=opacity[:, 0],
            colors=colors, viewmats=torch.linalg.inv(cam)[None], Ks=k[None], width=w, height=h,
            smts=semantics[None], flows=self.flows, render_mode="RGB+ED+S",
            sh_degree=self.degree, near_plane=.01, far_plane=500, packed=False, backgrounds=self.bg)
        rgb = rendered[0, ..., :3]
        if self.affine:
            inputs = torch.cat((self.position(cam[None, :3, 3] / 60),
                                self.direction(cam[None, :3, 2])), dim=1)
            coeffs = self.appearance(inputs) * .1
            weight = coeffs[:, :9].view(3, 3) + torch.eye(3, device="cuda")
            rgb = (rgb.reshape(-1, 3) @ weight + coeffs[:, -3:]).view(h, w, 3)
        return (rgb.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
