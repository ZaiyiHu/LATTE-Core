"""Render isolated splats in the simulator's yaw-zero frame for visual review."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from sim.renderer import Renderer, decode, transform


class Profiles(Renderer):
    """Use the same pose, Gaussian transforms and rasterizer as the drive."""

    def __init__(self, checkpoint):
        params, _ = torch.load(checkpoint, map_location="cuda", weights_only=True)
        fields = decode(params)
        self.degree = int(params[0])
        self.bg = torch.full((1, 3), .91, device="cuda")
        self.affine = False
        pose, _ = self.pose_box(dict(x=0, y=0, z=0, yaw=0), 0, [1, 1, 1])
        self.parts = [transform(fields, pose)]
        self.prepare()

    def sheet(self):
        xyz = self.fields[0]
        low, high = xyz.amin(0).cpu().numpy(), xyz.amax(0).cpu().numpy()
        center = (low+high)/2
        w, h, focal = 480, 320, 880
        intr = dict(W=w, H=h, cx=w/2, cy=h/2, fovx=2*np.arctan(w/(2*focal)),
                    fovy=2*np.arctan(h/(2*focal)))
        sheet = Image.new("RGB", (2*w, 2*(h+24)), "#182033")
        draw = ImageDraw.Draw(sheet)
        for i, (right, axis) in enumerate([([1, 0, 0], "+X"), ([-1, 0, 0], "-X"),
                                           ([0, 0, 1], "+Z"), ([0, 0, -1], "-Z")]):
            down = [0, 1, 0]
            forward = np.cross(right, down)
            cam = np.eye(4)
            cam[:3, :3] = np.array([right, down, forward]).T
            sx, sy, sz = np.abs((high-low) @ cam[:3, :3])
            distance = sz/2 + 1.14*focal*max(sx/w, sy/h)
            cam[:3, 3] = center - distance*forward
            x, y = i%2*w, i//2*(h+24)
            sheet.paste(Image.fromarray(self.render(cam, intr)), (x, y))
            draw.text((x+w/2, y+h+12), f"{i+1}    screen right = {axis}", anchor="mm")
        return sheet


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("keys", nargs="+")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for key in args.keys:
        if not key.replace("_", "").replace("-", "").isalnum():
            raise ValueError("Invalid asset ID")
        Profiles(args.root / key / "gs.pth").sheet().save(args.output / f"{key}.png")


if __name__ == "__main__":
    main()
