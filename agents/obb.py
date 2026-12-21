"""BEV kernels adapted from LATTE scripts/test_diff_layout_opt.py."""
from typing import Tuple

import torch


def _yaw_from_sc(sc: torch.Tensor) -> torch.Tensor:
    # sc: (..., 2) -> yaw
    s = sc[..., 0]
    c = sc[..., 1]
    norm = torch.sqrt(s * s + c * c + 1e-12)
    s = s / norm
    c = c / norm
    return torch.atan2(s, c)


def _corners_xy(
    x: torch.Tensor,
    z: torch.Tensor,
    yaw: torch.Tensor,
    w: torch.Tensor,
    l: torch.Tensor,
) -> torch.Tensor:
    # Return (N, 4, 2) corners in (x,z)
    # local corners order: (-w/2,-l/2), (-w/2,+l/2), (+w/2,+l/2), (+w/2,-l/2)
    hw = 0.5 * w
    hl = 0.5 * l
    local = torch.stack(
        [
            torch.stack([-hw, -hl], dim=-1),
            torch.stack([-hw, hl], dim=-1),
            torch.stack([hw, hl], dim=-1),
            torch.stack([hw, -hl], dim=-1),
        ],
        dim=1,
    )

    c = torch.cos(yaw)
    s = torch.sin(yaw)
    R = torch.stack(
        [
            torch.stack([c, -s], dim=-1),
            torch.stack([s, c], dim=-1),
        ],
        dim=-2,
    )  # (N,2,2)

    world = torch.matmul(local, R.transpose(-1, -2))
    world[..., 0] += x[:, None]
    world[..., 1] += z[:, None]
    return world


def _loss_in_boundary(
    corners: torch.Tensor,
    boundary: Tuple[float, float, float, float],
) -> Tuple[torch.Tensor, torch.Tensor]:
    x_min, x_max, z_min, z_max = boundary
    cx = corners[..., 0]
    cz = corners[..., 1]

    vx1 = torch.relu(x_min - cx)
    vx2 = torch.relu(cx - x_max)
    vz1 = torch.relu(z_min - cz)
    vz2 = torch.relu(cz - z_max)

    squared = (vx1 + vx2).square() + (vz1 + vz2).square()
    loss = squared.sum()
    max_viol = squared.detach().max().sqrt()
    return loss, max_viol
