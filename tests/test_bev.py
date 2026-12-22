import math

import numpy as np
from PIL import Image, ImageColor

from agents import surface
from agents.scene_trials import draw_map
from sim.bev import EGO, MOVING, STATIC, MovingBEV
from sim.waymo import LayoutFrame

EMPTY = np.empty((0, 3))
RED = (255, 0, 0)


def test_reconstruction_filter_and_clip():
    labels = np.arange(12, 21)
    opacity = np.full(len(labels), .3)
    opacity[2] = .2
    assert labels[surface.native_mask(labels, opacity)].tolist() == [13, 15, 16, 17, 18, 19]
    points = np.array([[-1, 0, 0], [0, 0, 1], [4, 0, 0], [np.nan, 0, 0], [2, 0, -2]])
    image = surface.paint_vehicles(Image.new("RGB", (4, 4)), points, (0, 0), 1)
    assert image.getpixel((2, 2)) == RED
    assert np.count_nonzero(np.asarray(image)) == 1


def test_native_points_on_both_maps_do_not_change_solver_input(tmp_path):
    frame = LayoutFrame({"start_ab": [33, 20], "start_euler": [0, 70, 0]})
    a, b = frame.world_xz(2, 20)
    native = frame.local_points(np.array([[a, 0, b]]))
    field = surface.project(EMPTY, EMPTY)
    surface.preview(field, tmp_path / "semantic.png", native)
    draw_map(tmp_path / "map.png", [], [], vehicles=native)
    assert field.shape == (2, 331, 161) and not field.any()
    with Image.open(tmp_path / "semantic.png") as im:
        assert im.getpixel((271, 751)) == RED
    with Image.open(tmp_path / "map.png") as im:
        assert im.getpixel((247, 600)) == RED


def test_ego_following_crop_crosses_tile_and_planning_boundaries():
    native = np.array([[3., 0, 83.]])
    top = MovingBEV(EMPTY, EMPTY, native)
    for z in (59, 60, 61, 79):
        ego = [z, -1, 0, 1.6, 3., 1.5, 0]
        im = top.render(ego, [], {})
        assert im.getpixel((330, 450-(83-z)*15)) == RED
        assert im.getpixel((300, 465)) == ImageColor.getrgb(EGO)


def test_distinct_actors_and_current_heading():
    top = MovingBEV(EMPTY, EMPTY, EMPTY)
    ego = [10, 0, 0, 1.6, 3., 1.5, 0]
    boxes = [[20, 4, 0, 2, 4, 2, 0], [20, -4, 0, 4, 2, 2, -math.pi/2]]
    moving = {1: {"yaw": -math.pi/2, "facing": "front_-X"}}
    im = top.render(ego, boxes, moving)
    assert im.getpixel((240, 300)) == ImageColor.getrgb(STATIC)
    assert im.getpixel((360, 312)) == ImageColor.getrgb(MOVING)
    assert im.getpixel((360, 295)) == ImageColor.getrgb("#101c30")
    boxes[1][0] += 4
    im = top.render(ego, boxes, moving)
    assert im.getpixel((360, 312)) == (0, 0, 0)
    assert im.getpixel((360, 252)) == ImageColor.getrgb(MOVING)
