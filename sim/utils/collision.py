import numpy as np
from shapely.geometry import Polygon as ShapelyPolygon


def create_rectangle(center_x, center_y, width, length, yaw):
    """Create a rectangle polygon."""
    cos_yaw = np.cos(yaw)
    sin_yaw = np.sin(yaw)

    x_offs = [length/2, length/2, -length/2, -length/2]
    y_offs = [width/2, -width/2, -width/2, width/2]

    x_pts = [center_x + x_off*cos_yaw - y_off *
                sin_yaw for x_off, y_off in zip(x_offs, y_offs)]
    y_pts = [center_y + x_off*sin_yaw + y_off *
                cos_yaw for x_off, y_off in zip(x_offs, y_offs)]

    return ShapelyPolygon(zip(x_pts, y_pts))

def bg_collision_det(points, box):
    import torch
    O, A, B, C = box[0], box[1], box[2], box[5]
    OA = A - O
    OB = B - O
    OC = C - O
    POA, POB, POC = (points @ OA[..., None])[:, 0], (points @ OB[..., None])[:, 0], (points @ OC[..., None])[:, 0]
    mask = (torch.dot(O, OA) < POA) & (POA < torch.dot(A, OA)) & \
        (torch.dot(O, OB) < POB) & (POB < torch.dot(B, OB)) & \
        (torch.dot(O, OC) < POC) & (POC < torch.dot(C, OC))
    return True if torch.sum(mask) > 100 else False


def footprint(box):
    return create_rectangle(box[0], box[1], box[3], box[4], box[6])
