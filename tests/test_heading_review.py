"""Regression cases for motion-preserving refinement and visual review."""
import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from agents import surface, team, visual_review as review
from agents.heading import heading, wrap
from sim.motion import controller


def setup(mode="constant", facing="front_+X"):
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    bank = {"vehicle": [3., 1.4, 2.]}
    assets = {"vehicle": dict(category="vehicle", facing=facing, size=bank["vehicle"])}
    slots = team.manager([dict(category="vehicle", motion=mode, count=1, region="road")])
    plan = dict(editor=["vehicle"], bindings=team.editor(slots, ["vehicle"], assets), max_shift_m=.15)
    field = surface.synthetic([[6, -4, 4], [68, -4, 4]])
    obj = dict(asset_key="vehicle", x=3., z=26, yaw=math.pi, scale=1., lift_m=0.)
    if mode != "static":
        obj["motion"] = dict(type="constant", speed_mps=2, duration_s=3)
    return obj, bank, field, plan, assets


@pytest.mark.parametrize("mode", ["static", "constant"])
@pytest.mark.parametrize("yaw", [math.pi, -math.pi, -math.pi/2, .12])
def test_coverage_cannot_turn_vehicle(mode, yaw):
    obj, bank, field, plan, assets = setup(mode)
    obj["yaw"] = yaw
    result, log = team.layout([obj], bank, field, plan, [], assets)
    assert result[0]["yaw"] == yaw
    assert log["orientation"]["o1"]["error_deg"] == 0
    assert log["shift_m"][0] <= .15001
    if yaw == math.pi:
        assert log["cost"] < log["initial_cost"]


@pytest.mark.parametrize("facing", ["front_+X", "front_-X", "travel_+Z", "travel_-Z"])
def test_world_heading_is_independent_of_local_axis(facing):
    obj, bank, field, plan, assets = setup(facing=facing)
    with pytest.raises(ValueError, match="semantic"):
        team.layout([obj], bank, field, plan, [], assets, require_heading=True)
    obj.pop("yaw")
    obj["heading_deg"] = 90
    (item,), _ = team.layout([obj], bank, field, plan, [], assets, require_heading=True)
    assert heading(item["yaw"], facing) == pytest.approx(math.pi/2)
    forecast = review.motion_evidence([dict(item, id=1, facing=facing)], .25)["o1"]
    assert forecast["end"] == pytest.approx([item["x"]-6, item["z"]])
    assert forecast["first_stationary_s"] == 3.


@pytest.mark.parametrize("mode", ["constant", "static"])
def test_conflicting_lane_rule_cannot_reverse_heading(mode):
    obj, bank, field, plan, assets = setup(mode)
    obj.pop("yaw")
    obj["heading_deg"] = 180
    rule = dict(type="align_with_lane", id="lane", target="o1", lane_id="forward", weight=.00001)
    with pytest.raises(ValueError, match="Direction conflict"):
        team.layout([obj], bank, field, plan, [rule], assets)


def test_waypoints_use_controller_lookahead_and_move_with_origin():
    obj, bank, field, plan, assets = setup("waypoints")
    obj["motion"] = dict(type="waypoints", speed_mps=4, waypoints=[[3, 26], [2, 26], [3, 30], [1, 35]])
    source = copy.deepcopy(obj)
    (item,), _ = team.layout([obj], bank, field, plan, [], assets, dt=.25)
    assert obj == source
    for before, after in zip(obj["motion"]["waypoints"], item["motion"]["waypoints"]):
        assert [after[0]-item["x"], after[1]-item["z"]] == pytest.approx(
            [before[0]-obj["x"], before[1]-obj["z"]])
    first = controller(dict(item, facing="front_+X")).update(.25)
    assert wrap(first["yaw"]-item["yaw"]) == pytest.approx(0)
    assert heading(item["yaw"], "front_+X") == pytest.approx(0)
    obj["motion"]["waypoints"] = [[3, 26], [3, 26]]
    with pytest.raises(ValueError, match="starts at its end"):
        team.layout([obj], bank, field, plan, [], assets)


def test_installed_van_scenario():
    pytest.importorskip("torch")
    path = Path("examples")
    plan = json.loads((path / "moving_van_plan.json").read_text())
    proposal = json.loads((path / "moving_van_lane_review.json").read_text())[0]
    bank, assets = team.bundled()
    plan["bindings"] = team.editor(team.manager(plan["manager"]), plan["editor"], assets)
    field = surface.synthetic([[6, -4, 4], [68, -4, 4]])
    (_,), log = team.layout(proposal["objects"], bank, field, plan, proposal["constraints"], assets)
    assert log["heading_rad"]["o1"] == pytest.approx(0.)


def reading(**kwargs):
    return dict(dict(right=1, head_on=3, confidence=.95, evidence="Forks"), **kwargs)


@pytest.mark.parametrize("right,front,axis", [(1, 3, "+X"), (2, 4, "-X"), (3, 2, "+Z"), (4, 1, "-Z")])
def test_panel_axes(right, front, axis):
    assert review.direction(reading(right=right, head_on=front), "unknown", True) == "front_"+axis


@pytest.mark.parametrize("bad", [dict(head_on=4), dict(confidence=.79), dict(right=True),
                                 dict(confidence=float("nan")), dict(evidence=""), dict(right=0)])
def test_ambiguous_moving_asset_is_rejected(bad):
    with pytest.raises(ValueError):
        review.direction(reading(**bad), "unknown", True)
    with pytest.raises(ValueError, match="conflicts"):
        review.direction(reading(), "front_-X", True)


@pytest.mark.parametrize("backend", ["astra", "qwen"])
def test_visual_overlay_and_replay(tmp_path, monkeypatch, backend):
    path = tmp_path / "vehicle"
    path.mkdir()
    (path / "gs.pth").write_bytes(b"fixture")
    (path / "wlh.json").write_text("[3,1,1]")
    images = []
    monkeypatch.setattr(review.subprocess, "run", lambda *a, **kw: images.append(a[0]))
    args = SimpleNamespace(asset_root=tmp_path, backend=backend, prompt="Drive left")
    choices = iter([[dict(category="vehicle", motion="constant", count=1, region="road")],
                    ["vehicle"], reading(head_on=2), reading()])
    calls = []

    def ask(context, images, system):
        calls.append(context)
        return json.dumps(next(choices)), {}

    bank = {"vehicle": [3, 1, 1]}
    plan, assets = team.prepare(args, tmp_path, bank, [], [], ask)
    assert assets["vehicle"]["facing"] == "front_+X"
    assert len(images) == 1 and "feedback" in calls[-1]
    assert not (path / "asset.json").exists()
    args.backend = "replay"
    assert team.prepare(args, tmp_path, bank, [], [], None, plan)[1] == assets
    (path / "gs.pth").write_bytes(b"changed")
    with pytest.raises(ValueError, match="stale"):
        team.prepare(args, tmp_path, bank, [], [], None, plan)


def test_partial_trace_and_wrong_direction():
    item = dict(x=0, z=20, id=1, yaw=math.pi, facing="front_+X",
                motion=dict(type="constant", speed_mps=2, duration_s=4))
    frames = [{"actors": {"1": dict(x=-.5, z=20, yaw=math.pi)}}]
    result = review.motion_evidence([item], .25, frames)["o1"]
    assert result["path_m"] == .5 and result["first_stationary_s"] is None
    frames[0]["actors"]["1"]["x"] = .5
    with pytest.raises(ValueError, match="controller"):
        review.motion_evidence([item], .25, frames)
    frames[0]["actors"]["1"]["x"] = float("nan")
    with pytest.raises(ValueError, match="controller"):
        review.motion_evidence([item], .25, frames)


def test_pointing_rule_cannot_disappear_inside_dead_zone():
    obj, bank, field, _, _ = setup("constant")
    from agents.sclo import refine
    other = dict(obj, z=36)
    rule = dict(type="point_towards", id="look", src="o1", dst="o2", eps_dist=15)
    with pytest.raises(ValueError, match="Direction undefined"):
        refine([obj, other], bank, field, ["road"]*2, [rule], steps=2,
               facings={"vehicle": "front_+X"}, max_shift_m=.15)


@pytest.mark.parametrize("decision", ["pass", None, {"verdict": "revise", "reason": ""}])
def test_invalid_scene_review(decision):
    with pytest.raises(ValueError, match="verdict"):
        review.verdict(decision)
