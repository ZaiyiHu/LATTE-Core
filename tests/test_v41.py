"""Regression tests for calibrated headings, role retries and moving foregrounds."""
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from agents import autoplan, surface, team
from agents.heading import heading, offset
from agents.scene_trials import save
from scripts.check_rollout import check
from scripts.install_sam3d_bank import convert
from sim.motion import controller, validate_motion
from sim.uniad import vad_plan

VAN = "delivery_van_0000"
LANE = dict(id="lane", type="align_with_lane", target="o1", lane_id="forward")


def setup_solver():
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    from agents.sclo import refine
    field = surface.synthetic([[6, -10, 10], [68, -10, 10]])
    return refine, field


def van(**changes):
    return dict(dict(asset_key=VAN, x=.43, z=31, yaw=-1.405, scale=1., lift_m=.095), **changes)


@pytest.mark.parametrize("axis,yaw", [("front_-X", -math.pi/2), ("travel_+X", math.pi/2),
                                       ("seat_-Z", math.pi), ("front_+Z", 0.)])
def test_calibrated_lane(axis, yaw):
    refine, field = setup_solver()
    result, log = refine([van(yaw=0.)], team.bundled()[0], field, ["road"], [LANE],
                         facings={VAN: axis})
    angle = result[0]["yaw"]
    assert abs(log["heading_rad"]["o1"]) < .01
    assert math.cos(angle-yaw) > .999
    assert heading(angle, axis) == pytest.approx(log["heading_rad"]["o1"])


def test_van_v4_regression_and_unmarked_objects():
    refine, field = setup_solver()
    args = ([van()], team.bundled()[0], field, ["road"], [LANE])
    result, log = refine(*args)
    assert abs(math.degrees(log["heading_rad"]["o1"])) < .1
    assert abs(result[0]["yaw"] + math.pi/2) < .002
    for label in ("unknown", "unconstrained", None):
        assert offset(label) is None
        with pytest.raises(ValueError, match="calibrated"):
            refine(*args, facings={VAN: label})


def test_cross_asset_alignment_and_pointing():
    refine, field = setup_solver()
    rules = [dict(type="align_with", id="pair", a="o1", b="o2", tolerance_deg=15),
             dict(type="point_towards", id="look", src="o1", dst="o2", tolerance_deg=15)]
    items = [van(yaw=-math.pi/2), van(asset_key="b", yaw=math.pi/2, z=41)]
    bank = {VAN: [4, 2, 2], "b": [4, 2, 2]}
    _, log = refine(items, bank, field, ["road"]*2, rules,
                    facings={VAN: "front_-X", "b": "travel_+X"})
    assert log["rules"] == {"pair": 0., "look": 0.}
    assert log["iteration"] == 0
    _, log = refine([van(yaw=.2), items[1]], bank, field, ["road"]*2, rules,
                    max_shift_m=.1, facings={VAN: "front_-X", "b": "travel_+X"})
    assert max(log["shift_m"]) < .10001
    assert max(log["rules"].values()) < .001


@pytest.mark.parametrize("extra", [dict(min_dist=9.), dict(typo=False),
                                   dict(params={"sigma": 3}), dict(params={"min_dist": True})])
def test_reject_silent_spacing_defaults(extra):
    pytest.importorskip("torch")
    from agents.sclo import check_rules
    rule = dict(type="spacing", id="d", group=["o1", "o2"], mode="min_dist", **extra)
    with pytest.raises(ValueError):
        check_rules([rule], {"o1": 0, "o2": 1}, {})


def test_role_retry_and_budget(tmp_path):
    manager = [dict(category="delivery_van", count=1, region="road")]
    replies = iter(["bad", json.dumps([dict(manager[0], category="missing")]),
                    json.dumps(manager), '["fake"]', json.dumps([VAN])])
    contexts = []

    def ask(ctx, images, system):
        contexts.append(ctx)
        return next(replies), {}

    bank, assets = team.bundled()
    args = SimpleNamespace(prompt="Van")
    plan, _ = team.prepare(args, tmp_path, bank, [], [], ask, metadata=assets)
    assert plan["editor"] == [VAN]
    assert ["feedback" in ctx for ctx in contexts] == [False, True, True, False, True]
    replies = iter(["bad"]*3)
    with pytest.raises(ValueError, match="Three rejected"):
        team.prepare(args, tmp_path, bank, [], [], ask, metadata=assets)
    assert len(json.loads((tmp_path / "role_attempts.json").read_text())["manager"]) == 3


def test_constant_and_waypoint_motion():
    item = van(x=0., yaw=-math.pi/2, facing="front_-X", motion=dict(
        type="constant", duration_s=.4, speed_mps=2.))
    agent = controller(item)
    for _ in range(5):
        state = agent.update(.25)
    assert state["x"] == pytest.approx(0.)
    assert state["z"] == pytest.approx(31.8)
    assert item["z"] == 31
    item["motion"] = dict(type="waypoints", speed_mps=4., waypoints=[[0, 31], [3, 31]])
    agent = controller(item)
    for _ in range(5):
        state = agent.update(.25)
    assert state["x"] == pytest.approx(3.)
    assert heading(state["yaw"], state["facing"]) == pytest.approx(-math.pi/2)
    for bad in (dict(speed_mps=float("nan")), dict(waypoints=[]), dict(extra="x")):
        with pytest.raises(ValueError):
            validate_motion({**item["motion"], **bad}, item["facing"])
    with pytest.raises(ValueError):
        validate_motion(item["motion"], "unknown")


def test_preserve_collision_when_evaluating_scene(tmp_path):
    args = SimpleNamespace(engine="toy", backend="demo", min_clearance=.5, goal="scene",
                           prompt="Block the lane", turns=4, max_steps=401, out=tmp_path / "trial")
    assert autoplan.run(args) == "scene_evaluated"
    history = json.loads((args.out / "history.json").read_text())
    assert len(history["turns"]) == 2
    assert history["policy_event"] == "foreground_collision"
    assert not history["turns"][-1]["rollout"]["passed"]


def test_moving_actor_crosses_between_frames(tmp_path):
    bank = tmp_path / "SAM3D_ASSETS" / VAN
    bank.mkdir(parents=True)
    (tmp_path / "drive").mkdir()
    save(bank / "wlh.json", [1, 1, 1])
    save(tmp_path / "placements.json", [van(x=-3., z=10., yaw=0., id=1, motion={})])
    pose = dict(x=0., z=10., yaw=0., step=1, clearance_m=1.7, collision=False,
                actors={"1": dict(x=3., z=10., yaw=0.)})
    report = dict(trajectory=[pose], steps=1, event="complete", min_clearance_m=1.7,
                  complete=True, end_rc=1., collision_steps=[])
    save(tmp_path / "drive/rollout.json", report)
    result = check(tmp_path)
    assert not result["passed"] and result["interpolated_min_m"] == 0
    assert result["actor_path_m"] == {"1": 6.}
    pose.pop("actors")
    save(tmp_path / "drive/rollout.json", report)
    with pytest.raises(ValueError, match="actor"):
        check(tmp_path)


def test_vad_offsets_by_command():
    modes = np.zeros((3, 6, 2))
    modes[2] = [1, 2]
    data = dict(ego_fut_preds=modes, ego_fut_cmd=[0, 0, 1])
    np.testing.assert_array_equal(vad_plan(data)[-1], [6, 12])
    for cmd in ([1, 1, 0], [0, 0, 0], [0, 0, -1]):
        with pytest.raises(ValueError):
            vad_plan(dict(data, ego_fut_cmd=cmd))


def test_install_reuse_and_tamper(tmp_path, monkeypatch):
    pytest.importorskip("plyfile")
    pytest.importorskip("torch")
    from scripts import convert_asset

    def fake(src, out, **kwargs):
        (out / "gs.pth").write_bytes(b"fixture")
        save(out / "wlh.json", [1, 2, 3])

    monkeypatch.setattr(convert_asset, "convert_ply_to_gs_pth", fake)
    root = Path("examples/assets")
    row = next(r for r in json.loads((root / "catalog.json").read_text()) if r["asset_id"] == VAN)
    convert(row, root, tmp_path)
    convert(row, root, tmp_path)
    with pytest.raises(FileExistsError):
        convert(dict(row, facing_at_yaw_zero="unknown"), root, tmp_path)
    (tmp_path / VAN / "gs.pth").write_bytes(b"corrupt")
    with pytest.raises(FileExistsError):
        convert(row, root, tmp_path)
