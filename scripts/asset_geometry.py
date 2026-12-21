"""Rigid frame conversion for SAM 3D PLYs and their anisotropic Gaussians."""
import numpy as np
from scipy.spatial.transform import Rotation


def transform_asset(xyz, wxyz, scale, yaw_rad=0.0):
    """Map Z-up source centers and scalar-first local rotations into LATTE."""
    if not (np.isfinite(scale) and scale > 0 and np.isfinite(yaw_rad)):
        raise ValueError("Invalid scale or heading")
    if not np.isfinite(xyz).all() or not np.isfinite(wxyz).all():
        raise ValueError("Non-finite Gaussian geometry")
    # LATTE positive yaw sends local +X towards +Z.
    frame = Rotation.from_euler("y", -yaw_rad) * Rotation.from_euler("x", -np.pi / 2)
    points = frame.apply(xyz) * scale
    # The planner and renderer place a box by its midpoint. A centroid can
    # drift towards densely sampled surfaces, especially on forks and poles.
    points -= (points.min(axis=0) + points.max(axis=0)) * 0.5
    local = Rotation.from_quat(wxyz[:, [1, 2, 3, 0]])
    rotations = (frame * local).as_quat()[:, [3, 0, 1, 2]]
    return points.astype(np.float32), rotations.astype(np.float32)
