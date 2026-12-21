import pytest

from latte_eval.eis import EISConfig, compute_eis


def test_eis_asset_inside_corridor():
    scene_state = {"ego_pose": (0.0, 0.0, 0.0)}
    assets = [
        {
            "asset_id": "cone_1",
            "category": "cone",
            "footprint": (5.0, -1.0, 6.0, 1.0),
        }
    ]

    out = compute_eis(scene_state, assets, obstacles=None, config=EISConfig())
    pa = out["per_asset"]["cone_1"]

    assert pa["C"] == pytest.approx(1.0, abs=1e-6)
    assert pa["V"] == pytest.approx(1.0, abs=1e-6)
    assert pa["P"] > 0.5
    assert pa["I"] > 0.8
    assert out["eis"] > 0.8


def test_eis_asset_outside_corridor():
    scene_state = {"ego_pose": (0.0, 0.0, 0.0)}
    assets = [
        {
            "asset_id": "cone_far",
            "category": "cone",
            "footprint": (5.0, 10.0, 6.0, 12.0),
        }
    ]

    out = compute_eis(scene_state, assets, obstacles=None, config=EISConfig())
    pa = out["per_asset"]["cone_far"]

    assert pa["C"] == pytest.approx(0.0, abs=1e-6)
    assert pa["I"] < 0.6
    assert out["eis"] < 0.6


def test_eis_occluded_asset():
    scene_state = {"ego_pose": (0.0, 0.0, 0.0)}
    assets = [
        {
            "asset_id": "cone_2",
            "category": "cone",
            "footprint": (15.0, -1.0, 16.0, 1.0),
        }
    ]

    obstacle = (8.0, -4.0, 12.0, 4.0)

    out = compute_eis(scene_state, assets, obstacles=[obstacle], config=EISConfig(ray_samples=16))
    pa = out["per_asset"]["cone_2"]

    assert pa["C"] == pytest.approx(1.0, abs=1e-6)
    assert pa["V"] < 0.5
    assert pa["I"] < 0.9


def test_eis_topk_aggregation():
    scene_state = {"ego_pose": (0.0, 0.0, 0.0)}
    assets = []
    # one key asset close
    assets.append({"asset_id": "a0", "footprint": (3.0, -1.0, 4.0, 1.0)})
    # four less important assets
    assets.append({"asset_id": "a1", "footprint": (20.0, 10.0, 21.0, 12.0)})
    assets.append({"asset_id": "a2", "footprint": (22.0, 10.0, 23.0, 12.0)})
    assets.append({"asset_id": "a3", "footprint": (24.0, 10.0, 25.0, 12.0)})
    assets.append({"asset_id": "a4", "footprint": (26.0, 10.0, 27.0, 12.0)})

    cfg = EISConfig(topk=3)
    out = compute_eis(scene_state, assets, obstacles=None, config=cfg)

    impacts = [out["per_asset"][a["asset_id"]]["I"] for a in assets]
    top3 = sorted(impacts, reverse=True)[:3]
    expected = sum(top3) / 3.0

    assert out["eis"] == pytest.approx(expected, abs=1e-8)


def test_eis_visibility_override_used():
    scene_state = {"ego_pose": (0.0, 0.0, 0.0)}
    assets = [
        {
            "asset_id": "cone_override",
            "category": "cone",
            "footprint": (5.0, -1.0, 6.0, 1.0),
        }
    ]

    overrides = {
        "cone_override": {
            "V": 0.25,
            "visible_count": 25,
            "total_rays": 100,
            "source": "depth_pixel_ratio_max_cam",
            "per_camera": {"CAM_FRONT": {"V": 0.25, "visible": 25, "total": 100}},
        }
    }

    out = compute_eis(scene_state, assets, obstacles=None, config=EISConfig(), visibility_overrides=overrides)
    pa = out["per_asset"]["cone_override"]

    assert pa["V"] == pytest.approx(0.25, abs=1e-6)
    assert pa["visible_count"] == 25
    assert pa["total_rays"] == 100
    assert pa["V_source"] == "depth_pixel_ratio_max_cam"
    assert "V_details" in pa
