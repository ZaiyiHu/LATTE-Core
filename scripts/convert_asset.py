"""Convert a catalog PLY with the uniform scaling convention of the LATTE bank."""
import json
from pathlib import Path

import numpy as np
from plyfile import PlyData
from scipy.spatial.transform import Rotation
import torch


def convert_ply_to_gs_pth(source, output, uniform_scale):
    vertex = PlyData.read(source)["vertex"]
    props = set(vertex.data.dtype.names)
    n = len(vertex.data)

    def fields(names, default=0.):
        columns = [vertex[name] if name in props else np.full(n, default) for name in names]
        return np.stack(columns, axis=1).astype(np.float32)

    if not {"x", "y", "z"} <= props or not n:
        raise ValueError("Empty PLY or missing positions")
    xyz = fields("xyz")
    basis = Rotation.from_euler("x", -90, degrees=True).as_matrix()
    xyz = (basis @ (xyz - xyz.mean(axis=0)).T).T * uniform_scale
    dc = fields([f"f_dc_{i}" for i in range(3)])[:, None, :]
    rest = fields([f"f_rest_{i}" for i in range(45)]).reshape(n, 3, 15).transpose(0, 2, 1)
    names = [f"semantic_{i}" for i in range(20)]
    semantics = fields(names)
    if not set(names) <= props:
        semantics.fill(0)
        semantics[:, 14] = 1
    radii = fields([f"scale_{i}" for i in range(3)], -5) + np.log(uniform_scale)
    rotation = fields([f"rot_{i}" for i in range(4)])
    if "rot_0" not in props:
        rotation[:, 0] = 1
    opacity = fields(["opacity"], .5)
    arrays = [xyz, dc, rest, semantics, radii, rotation, opacity]
    tensors = [torch.as_tensor(a, dtype=torch.float32).contiguous() for a in arrays]
    dims = np.ptp(xyz, axis=0)[[0, 2, 1]].tolist()
    output = Path(output)
    torch.save(((3, *tensors, 1.), 0), output / "gs.pth")
    (output / "wlh.json").write_text(json.dumps(dims))
