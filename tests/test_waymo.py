"""Portable Waymo scene selection and the boundary between layout and reconstruction."""
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from agents import autoplan, scene_trials, surface
from sim import waymo
from sim.motion import controller
from sim.utils.sim_utils import rt2pose


def test_default_is_identity_and_selectors_agree(tmp_path):
    default = waymo.resolve(root=tmp_path)
    assert default["scene_name"] == "113792265837_0_200"
    np.testing.assert_array_equal(waymo.LayoutFrame(default).to_world, np.eye(4))
    for name in json.loads(waymo.STARTS.read_text()):
        config = waymo.resolve(name, tmp_path)
        assert config == waymo.resolve(name.split("_")[0], tmp_path)
        frame = waymo.LayoutFrame(config)
        np.testing.assert_allclose(frame.world_xz(0, 10), config["start_ab"])
        np.testing.assert_allclose(frame.to_world @ rt2pose([0, 0, 0], [0, 0, 10]),
                                   rt2pose(config["start_euler"], [frame.x, 0, frame.z], degrees=True),
                                   atol=1e-12)


def test_world_splats_road_and_local_trajectory_agree(tmp_path):
    frame = waymo.LayoutFrame(waymo.resolve("881121006469", tmp_path))
    assert frame.angle == pytest.approx(math.radians(70))
    item = dict(x=.43, z=27., yaw=-math.pi/2, facing="front_-X",
                motion=dict(type="constant", speed_mps=1, duration_s=4))
    planner = controller(item)
    path = [item] + [planner.update(.25).copy() for _ in range(16)]
    xyz = np.array([[p["x"], 1., p["z"]] for p in path])
    world = (frame.to_world @ np.c_[xyz, np.ones(len(xyz))].T).T[:, :3]
    np.testing.assert_allclose(frame.local_points(world), xyz, atol=1e-10)
    np.testing.assert_allclose(world[-1]-world[0], [4*math.sin(frame.angle), 0, 4*math.cos(frame.angle)])
    assert frame.world_xz(.43, 31) == pytest.approx(world[-1, [0, 2]])
    road = surface.project(frame.local_points(world), np.empty((0, 3)))[0]
    z, x = np.unravel_index(np.argmax(road), road.shape)
    assert abs((x / 5 - 16) - .43) < .11 and 27 <= 70 - z / 5 <= 31


def test_scenario_snapshot_and_missing_files(tmp_path):
    scenario = waymo.resolve("398895700423", tmp_path)
    snapshot = tmp_path / "my road.json"
    snapshot.write_text(json.dumps(dict(scenario, ignored="private")))
    assert waymo.resolve(snapshot) == scenario
    with pytest.raises(ValueError, match="No start"):
        waymo.resolve("999999999999", tmp_path)
    with pytest.raises(ValueError, match="scenario file"):
        waymo.resolve("bad", tmp_path)
    folder = tmp_path / "scenes" / scenario["scene_name"]
    folder.mkdir(parents=True)
    for name in ("cfg.yaml", "ground_param.pkl", "scene.pth"):
        with pytest.raises(FileNotFoundError, match=name):
            waymo.scene_dir(tmp_path, scenario)
        (folder / name).write_bytes(b"ok")
    assert waymo.scene_dir(tmp_path, scenario) == folder


@pytest.mark.parametrize("change", [
    dict(data_type="kitti"), dict(scene_name="../secret"), dict(start_ab=[1, math.nan]),
    dict(start_velo=True), dict(start_steer="0"), dict(start_euler=[0, 90]),
    dict(start_euler=[20, 90, 0]), dict(plan_list=[{"actor": 1}]),
])
def test_invalid_native_scenarios(tmp_path, change):
    with pytest.raises(ValueError):
        waymo.validate({**waymo.resolve(root=tmp_path), **change})


def test_render_and_drive_use_same_snapshot(monkeypatch, tmp_path):
    commands = []
    args = SimpleNamespace(hugsim_root=tmp_path / "road data", ad_cuda="1", policy="vad", max_steps=48)
    trial = tmp_path / "turn-01"
    trial.mkdir()
    monkeypatch.setattr(scene_trials.subprocess, "run",
                        lambda cmd, **kw: commands.append(cmd) or SimpleNamespace(returncode=0))
    scene_trials.run_sim(trial, args)
    scene_trials.run_sim(trial, args, drive=True)
    for cmd in commands:
        assert cmd[cmd.index("--waymo-scene")+1] == str(tmp_path / "waymo.json")
        assert cmd[cmd.index("--hugsim-root")+1] == str(args.hugsim_root)
    assert "--drive" not in commands[0] and "--drive" in commands[1]


def test_toy_does_not_silently_ignore_scene():
    with pytest.raises(ValueError, match="render or drive"):
        autoplan.run(SimpleNamespace(engine="toy", waymo_scene="881121006469"))
