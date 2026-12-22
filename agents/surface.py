"""Semantic BEV shared by the Layout Agent and SCLO. Row zero is farthest."""
import numpy as np
from scipy.ndimage import gaussian_filter
from PIL import Image

# The original traffic DSL samples x = -16..16 and z = 4..70, endpoints included.
RES = .2
W, H = 161, 331
META = dict(width=W, height=H, resolution=RES, origin_x=.1, origin_z=37.1)


def native_mask(labels, opacity):
    """Use the original HUGSIM overlay's vehicle classes and opacity cutoff."""
    return (labels >= 13) & (labels <= 19) & (opacity > .2)


def project(road, sidewalk, bounds=(-16, 16, 4, 70)):
    x0, x1, z0, z1 = bounds
    h, w = round((z1-z0)/RES)+1, round((x1-x0)/RES)+1

    def density(xyz):
        x, z = xyz[:, 0], xyz[:, 2]
        counts = np.histogram2d(z, x, bins=(h, w),
                                range=((z0-RES/2, z1+RES/2), (x0-RES/2, x1+RES/2)))[0]
        return gaussian_filter(counts[::-1].astype("float32"), 1.5)
    data = np.stack([density(road), density(sidewalk)])
    return data / np.maximum(1., data.sum(axis=0))


def synthetic(road):
    z, left, right = np.asarray(road).T
    x = np.linspace(-16, 16, W)
    rows = np.linspace(70, 4, H)
    mask = (x >= np.interp(rows, z, left)[:, None]) & (x <= np.interp(rows, z, right)[:, None])
    return np.stack([mask, np.zeros_like(mask)]).astype("float32")


def paint_vehicles(image, vehicles, origin, pixels_per_m):
    """Project native XYZ centers directly, with the layout origin at (u, v)."""
    if vehicles is None or not len(vehicles):
        return image
    u = np.rint(origin[0] + vehicles[:, 0] * pixels_per_m)
    v = np.rint(origin[1] - vehicles[:, 2] * pixels_per_m)
    keep = (u >= 0) & (u < image.width) & (v >= 0) & (v < image.height)
    rgb = np.array(image)
    rgb[v[keep].astype(int), u[keep].astype(int)] = (255, 0, 0)
    return Image.fromarray(rgb)


def colorize(field):
    colors = np.array([[128, 64, 128], [244, 35, 232]])
    rgb = np.clip(field.transpose(1, 2, 0) @ colors, 0, 255)
    h, w = rgb.shape[:2]
    return Image.fromarray(rgb.astype("uint8")).resize((w*3, h*3))


def preview(field, path, vehicles=None):
    # Each cell becomes 3 x 3 pixels, centered one pixel from the upper left.
    ppm = 3 / RES
    paint_vehicles(colorize(field), vehicles, (1+16*ppm, 1+70*ppm), ppm).save(path)
