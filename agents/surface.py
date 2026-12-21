"""Semantic BEV shared by the Layout Agent and SCLO. Row zero is farthest."""
import numpy as np
from scipy.ndimage import gaussian_filter
from PIL import Image

# The original traffic DSL samples x = -16..16 and z = 4..70, endpoints included.
RES = .2
W, H = 161, 331
META = dict(width=W, height=H, resolution=RES, origin_x=.1, origin_z=37.1)


def project(road, sidewalk):
    def density(xyz):
        x, z = xyz[:, 0], xyz[:, 2]
        counts = np.histogram2d(z, x, bins=(H, W), range=((3.9, 70.1), (-16.1, 16.1)))[0]
        return gaussian_filter(counts[::-1].astype("float32"), 1.5)
    data = np.stack([density(road), density(sidewalk)])
    return data / np.maximum(1., data.sum(axis=0))


def synthetic(road):
    z, left, right = np.asarray(road).T
    x = np.linspace(-16, 16, W)
    rows = np.linspace(70, 4, H)
    mask = (x >= np.interp(rows, z, left)[:, None]) & (x <= np.interp(rows, z, right)[:, None])
    return np.stack([mask, np.zeros_like(mask)]).astype("float32")


def preview(field, path):
    colors = np.array([[128, 64, 128], [244, 35, 232]])
    rgb = np.clip(field.transpose(1, 2, 0) @ colors, 0, 255)
    Image.fromarray(rgb.astype("uint8")).resize((W*3, H*3)).save(path)
