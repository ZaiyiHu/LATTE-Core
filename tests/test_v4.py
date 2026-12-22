import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from agents import autoplan, surface, team
from agents.scene_trials import rect
from scripts.igac import crop, retrieve

EX = Path("examples")


def test_manager_and_editor():
    slots = team.manager([dict(category="bench", count=2, region="sidewalk")])
    assets = {"a": {"category": "bench"}, "b": {"category": "cone"}}
    assert team.editor(slots, ["a", "a"], assets)[1]["id"] == "o2"
    for wrong in (["a"], ["a", "b"], ["a", "missing"]):
        with pytest.raises(ValueError):
            team.editor(slots, wrong, assets)
    with pytest.raises(ValueError):
        team.manager([dict(category="bench", count=17, region="road")])


def test_role_handoff(tmp_path):
    replies = iter([[dict(category="van", count=1, region="road")], ["van_0000"]])
    def fake(ctx, images, system):
        assert images == ["bev", "rgb"]
        return json.dumps(next(replies)), {}
    args = SimpleNamespace(asset_root=tmp_path, prompt="A van")
    folder = tmp_path / "van_0000"
    folder.mkdir()
    (folder / "asset.json").write_text(json.dumps({"facing_at_yaw_zero": "front_-X"}))
    plan, assets = team.prepare(args, tmp_path, {"van_0000": [4, 2, 1]}, [], ["bev", "rgb"], fake)
    assert assets["van_0000"]["facing"] == "front_-X"
    assert plan["bindings"][0]["asset_key"] == "van_0000"


def test_extent_and_identity(tmp_path):
    demo = autoplan.demo()
    demo[0]["objects"][0]["x"] = 13.
    demo[2]["objects"] += [dict(demo[2]["objects"][0], z=35)]
    path = tmp_path / "choices.json"
    path.write_text(json.dumps(demo))
    args = SimpleNamespace(engine="toy", backend="replay", responses=path, min_clearance=.5,
                           prompt="A van", turns=2, max_steps=401, out=tmp_path / "outside")
    assert autoplan.run(args) == "budget_exhausted"
    assert "envelope" in (args.out / "history.json").read_text()
    demo[0]["objects"][0]["x"] = 0
    path.write_text(json.dumps(demo))
    args.turns, args.out = 4, tmp_path / "swapped"
    assert autoplan.run(args) == "budget_exhausted"
    assert "counts" in (args.out / "history.json").read_text()


def test_visibility_excludes_self():
    objects = [{"asset_key": "cone"}] * 2
    score = team.impact(objects, [rect(0, 17, 0, 2, 2), rect(0, 20, 0, 1, 1)])
    assert score["per_asset"]["o1"]["V"] == 1.
    assert score["per_asset"]["o2"]["V"] == 0.


def test_empty_and_full_crops():
    image = Image.new("RGB", (100, 120))
    assert crop(image, [0, .25, .5, .75]).size == (50, 60)
    with pytest.raises(ValueError):
        crop(image, [0, 0, 0, 1])
    with pytest.raises(ValueError):
        retrieve("nothing", [])


def test_semantic_projection():
    data = np.repeat([[0., 0., 20.]], 80, axis=0)
    field = surface.project(data, data + [4, 0, 0])
    assert field[0, 250, 80] == 1. and field[1, 250, 100] == 1.
    assert not field[:, 0, 0].any()


def test_sclo():
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    from agents.sclo import refine
    first = json.loads((EX / "sclo_review.json").read_text())[0]
    cones = first["objects"]
    bank = {"traffic_cone_0000": [.596, .603, .8]}
    field = surface.synthetic([[6, -4, 4], [68, -4, 4]])
    args = (cones, bank, field, ["road"] * 4)
    refined, log = refine(*args, first["constraints"])
    assert log["initial_cost"] > 1 and log["cost"] < .001
    assert log["rules"]["spacing"] < .001
    assert len(refined) == 4 and log["collision"] == 0.
    with pytest.raises(ValueError):
        refine(*args, [dict(type="in_region", target="bad", region_id="road", id="x")])
    with pytest.raises(ValueError):
        refine(cones, bank, field, ["sidewalk"] * 4, [])


def test_registration_transform(tmp_path):
    pytest.importorskip("torch")
    ply = pytest.importorskip("plyfile")
    from scripts.igac import calibrate
    from scripts.convert_asset import convert_ply_to_gs_pth
    source = tmp_path / "splat.ply"
    v = np.array([(x, y, z) for x in (-1, 1) for y in (-3, 3) for z in (0, 2)],
                 dtype=[("x", "f4"), ("y", "f4"), ("z", "f4")])
    ply.PlyData([ply.PlyElement.describe(v, "vertex")]).write(source)
    scale, yaw = calibrate(source, 1., 0.)
    convert_ply_to_gs_pth(source, tmp_path, scale, yaw)
    assert json.loads((tmp_path / "wlh.json").read_text()) == pytest.approx([3, 1, 1])


def test_all_relations_and_tied_centers():
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    from agents.sclo import refine
    obj = dict(asset_key="a", x=2., z=18., yaw=0., scale=1., lift_m=0.)
    bank = {"a": [.6, .6, .8]}
    field = surface.synthetic([[6, -4, 4], [68, -4, 4]])
    _, score = refine([obj, obj], bank, field, ["road"]*2, [])
    assert score["collision"] == 0.
    rules = [
        dict(type="point_towards", src="o1", dst="o2"),
        dict(type="align_with", a="o1", b="o2"),
        dict(type="near_edge", target="o1", edge_id="road", offset_range=[0., 1.]),
        dict(type="in_region", target="o2", region_id="road"),
        dict(type="keep_clear", region_id="ego_corridor"),
        dict(type="spacing", group=["o1", "o2"], mode="min_dist"),
        dict(type="align_with_lane", target="o2", lane_id="forward"),
    ]
    rules = [dict(r, id=r["type"]) for r in rules]
    _, log = refine([obj, dict(obj, z=20.)], bank, field, ["road"]*2, rules, steps=4,
                    facings={"a": "front_+Z"})
    assert len(log["rules"]) == 7 and log["cost"] < log["initial_cost"]


def test_turn_recheck_detects_between_step_contact(tmp_path):
    from scripts.check_rollout import check
    from agents.scene_trials import save
    (tmp_path / "drive").mkdir()
    folder = tmp_path / "SAM3D_ASSETS/cone"
    folder.mkdir(parents=True)
    save(folder / "wlh.json", [.6, .6, .8])
    save(tmp_path / "placements.json", [dict(x=0., z=15., yaw=0., asset_key="cone")])
    trace = [dict(step=1, x=0., z=20., yaw=0., clearance_m=3.2, collision=False)]
    report = dict(trajectory=trace, min_clearance_m=3.2, steps=1, event="complete",
                  end_rc=1., collision_steps=[], complete=True)
    save(tmp_path / "drive/rollout.json", report)
    assert check(tmp_path, subdivisions=1)["passed"]
    assert not check(tmp_path)["passed"]
    for change in ({"steps": 2}, {"collision_steps": [1]}, {"min_clearance_m": 4.}):
        save(tmp_path / "drive/rollout.json", dict(report, **change))
        with pytest.raises(ValueError):
            check(tmp_path)


def test_cpu_sclo_replay(tmp_path):
    pytest.importorskip("torch")
    args = SimpleNamespace(backend="replay", engine="toy", prompt="Four cones", turns=2,
                           plan=EX/"sclo_plan.json", responses=EX/"sclo_review.json",
                           min_clearance=.5, max_steps=401, out=tmp_path / "first")
    assert autoplan.run(args) == "toy_pass"
    args.responses, args.plan, args.out = args.out / "history.json", None, tmp_path / "second"
    assert autoplan.run(args) == "toy_pass"
    assert (args.out/"turn-01/proposal.json").read_bytes() == (
        tmp_path/"first/turn-01/proposal.json").read_bytes()


def test_lift_offloads_each_stage_even_on_failure(monkeypatch):
    torch = pytest.importorskip("torch")
    from scripts.igac_worker import stage_models
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    active = set()

    class Unit:
        def __init__(self, name):
            self.name = name

        def to(self, device):
            assert device == "cuda"
            active.add(self.name)

        def cpu(self):
            active.remove(self.name)

    def fail():
        assert active == {"slat_generator", "slat_condition_embedder"}
        raise ValueError("bad input")

    pipe = SimpleNamespace(
        device="cuda", depth_model=SimpleNamespace(model=Unit("depth")),
        models={k: Unit(k) for k in ("ss_generator", "ss_decoder", "slat_generator", "slat_decoder_gs")},
        condition_embedders={k: Unit(k) for k in ("ss_condition_embedder", "slat_condition_embedder")},
        compute_pointmap=active.copy, sample_sparse_structure=active.copy,
        sample_slat=fail, decode_slat=active.copy)
    stage_models(pipe)
    assert pipe.compute_pointmap() == {"depth"}
    assert pipe.sample_sparse_structure() == {"ss_generator", "ss_decoder", "ss_condition_embedder"}
    with pytest.raises(ValueError, match="bad input"):
        pipe.sample_slat()
    assert pipe.decode_slat() == {"slat_decoder_gs"}
    assert not active
