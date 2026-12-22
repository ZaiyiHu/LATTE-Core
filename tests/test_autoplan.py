"""CPU regression tests for the geometry, review protocol and completion gate."""
import json
import math
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from agents import autoplan as ap
from agents.scene_trials import assess, rect, road_hints, toy_drive, validate
from sim.utils.outcome import static_yaw, summarize, terminal_event
from sim.utils.sim_utils import dense_cam_poses, traj2control


def cfg(out, **kw):
    defaults = dict(backend="demo", engine="toy", prompt="Place one van", turns=8,
                    min_clearance=0.5, max_steps=401, out=out)
    return SimpleNamespace(**{**defaults, **kw})


def test_path_heading(monkeypatch):
    found = []
    monkeypatch.setitem(sys.modules, "sim.ilqr.lqr",
                        SimpleNamespace(plan2control=lambda p, s: (found.append(p), 0)))
    traj2control([[1, 1], [1, 2], [1, 2], [0, 2], [0, 1]], dict(ego_velo=1, ego_steer=0))
    np.testing.assert_allclose(found[0][:, 2], [0, math.pi/4, 0, 0, -math.pi/2, math.pi])
    with pytest.raises(ValueError):
        traj2control([[0, np.nan]], {})


def test_last_command():
    poses = np.stack([np.eye(4), np.eye(4)])
    poses[-1, 2, 3] = 1
    dense, labels = dense_cam_poses(poses, [2, 4])
    assert len(labels) == len(dense) > 2
    assert labels[-1] == 4
    np.testing.assert_allclose(dense[-1], poses[-1])
    with pytest.raises(ValueError):
        dense_cam_poses(poses, [2])


@pytest.mark.parametrize("yaw", [0, -1.405, math.pi/2, 2.9])
def test_sam_box(yaw):
    r = Rotation.from_euler("y", -yaw).as_matrix() @ Rotation.from_euler("x", math.pi).as_matrix()
    # Local Z projected to the IMU forward/left plane, modulo 180 degrees.
    assert abs(math.cos(static_yaw(r) - yaw)) == pytest.approx(1)
    shape = rect(0, 0, yaw, 4.72, 1.87)
    for i, j in [(-1, -1), (1, 1)]:
        vertex = r @ [i*2.36, 0, j*.935]
        assert any(np.allclose(vertex[[0, 2]], p) for p in shape.exterior.coords)


def test_terminal_priority():
    assert terminal_event(False, True, 1, 0) == "foreground_collision"
    assert terminal_event(True, False, 1, 12) == "background_collision"
    assert terminal_event(False, False, 1, 11) == "route_deviation"
    assert terminal_event(False, False, .999, 0) == "running"
    assert terminal_event(False, False, 1, 0) == "complete"


def test_invalid_edits():
    van = ap.demo()[0]["objects"][0]
    bank = {"demo_van": [3, 1.2, 1.35]}
    for bad in [dict(scale=-2), dict(yaw=float("nan")), dict(asset_key="../van"),
                dict(z=True), dict(lift_m=100), dict(command="echo"), dict(z=12)]:
        with pytest.raises(ValueError):
            validate([{**van, **bad}], bank)
    with pytest.raises(ValueError, match="overlaps"):
        validate([van, van], bank)


def test_gate():
    result = toy_drive([rect(3, 20, 0, 1, 1)])
    assert assess(result, .5)["passed"]
    assert not assess(result, 2)["passed"]
    for change in [dict(event="step_limit"), dict(complete=False), dict(collision_steps=[1]),
                   dict(end_rc=.99), dict(min_clearance_m=None), dict(steps=2)]:
        assert not assess({**result, **change}, 0)["passed"]


def test_demo(tmp_path):
    args = cfg(tmp_path / "scene")
    assert ap.run(args) == "toy_pass"
    history = json.loads((args.out / "history.json").read_text())
    assert history["turns"][1]["rollout"]["collision_steps"]
    assert history["turns"][-1]["rollout"]["passed"]
    with pytest.raises(FileExistsError):
        ap.run(args)


@pytest.mark.parametrize("backend", ["astra", "qwen"])
def test_offline_live_recovery(tmp_path, monkeypatch, backend):
    args = cfg(tmp_path / "test", backend=backend)
    monkeypatch.setattr(ap.astra_api, "get_key", lambda: "mock")
    calls = []
    decisions = iter(["bad json", json.dumps(ap.demo()[1])] + [json.dumps(d) for d in ap.demo()])

    def local(messages):
        parts = ap.astra_api.prepare_input(messages)[1]["content"]
        calls.append(json.loads(parts[0]["text"]))
        assert parts[1]["image_url"].startswith("data:image/png;base64,")
        return next(decisions), {"total_tokens": 7}

    monkeypatch.setattr(ap.BACKENDS[backend], "ask", local)
    assert ap.run(args) == "toy_pass"
    history = json.loads((args.out / "history.json").read_text())
    assert history["backend"] == backend and history["model"] == ap.BACKENDS[backend].model_id()
    assert len(calls) == 6 and "error" in calls[2]["feedback"]
    assert calls[4]["last_drive"]["collision_steps"] and not calls[4]["review_allowed"]
    assert "mock" not in (args.out / "history.json").read_text()


def test_no_key_or_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(ap.astra_api, "get_key", lambda: "")
    with pytest.raises(RuntimeError, match="No request"):
        ap.run(cfg(tmp_path / "no", backend="astra"))
    assert not (tmp_path / "no").exists()
    assert ap.run(cfg(tmp_path / "limited", turns=2)) == "budget_exhausted"


def test_road_angle_and_margins():
    road = [[10, -4, 4], [30, -4, 4]]
    for angle, expected in [(0, 90), (-math.pi/2, 0), (math.pi/2, 0)]:
        obj = dict(x=3.1, z=20, yaw=angle)
        hints = road_hints(road, [rect(3.1, 20, angle, 4, 1.6)], [[4, 1.6, 2]], [obj])[0]
        assert hints["long_axis_error_deg"] == expected
        assert hints["right_margin_m"] == (-1.1 if angle == 0 else .1)


def test_history_replay(tmp_path):
    assert ap.run(cfg(tmp_path / "original")) == "toy_pass"
    args = cfg(tmp_path / "copy", backend="replay", responses=tmp_path / "original/history.json")
    assert ap.run(args) == "toy_pass"
    assert (args.out / "turn-03/rollout.json").read_bytes() == (
        tmp_path / "original/turn-03/rollout.json").read_bytes()


def test_fail_closed_on_exhaustion(tmp_path):
    path = tmp_path / "actions.json"
    path.write_text(json.dumps(ap.demo()[:2]))
    assert ap.run(cfg(tmp_path / "run", backend="replay", responses=path)) == "replay_exhausted"


def test_executed_clearance_and_step_limit():
    frame = dict(ego_box=[10, 0, 0, 1.6, 3, 1.5, 0],
                 obj_boxes=[[13, 0, 0, 1, 1, 1, 0]], route_error_m=0,
                 collision=False, rc=1, event="complete")
    assert summarize([frame], "terminated")["min_clearance_m"] == pytest.approx(1)
    assert not summarize([frame], "step_limit")["complete"]
    assert not summarize([dict(frame, collision=True)], "terminated")["complete"]
