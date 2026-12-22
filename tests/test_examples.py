"""Check the release assets without importing any GPU dependencies."""
import json
from pathlib import Path

import pytest

from agents.heading import resolve_pose
from agents.scene_trials import validate
from scripts.install_sam3d_bank import select, verify_source
from scripts.reproduce import PROMPTS, check_corridor, review_path


ROOT = Path(__file__).resolve().parents[1] / "examples"


def layout(name):
    return json.loads((ROOT / review_path(name).name).read_text())[0]["objects"]


def test_bundled_assets():
    bank = ROOT / "assets"
    rows = select(json.loads((bank / "catalog.json").read_text()), [])
    assert len(rows) == 3
    used = {obj["asset_key"] for name in PROMPTS for obj in layout(name)}
    assert used == {row["asset_id"] for row in rows}
    for row in rows:
        assert len(row["sha256"]) == 64
        verify_source(row, bank)
        with pytest.raises(ValueError, match="Checksum"):
            verify_source(dict(row, sha256="0" * 64), bank)


def test_example_footprints():
    bank = {"traffic_cone_0000": [.596, .603, .801],
            "delivery_van_0000": [4.723, 1.868, 2.088],
            "street_bench_0000": [1.617, .695, .878]}
    rows = json.loads((ROOT / "assets/catalog.json").read_text())
    axes = {r["asset_id"]: r["facing_at_yaw_zero"] for r in rows}
    for name in PROMPTS:
        validate([resolve_pose(o, axes[o["asset_key"]]) for o in layout(name)], bank)


def test_corridor_checks_every_gate():
    pairs = layout("corridor")
    trace = [dict(x=(a["x"] + b["x"]) / 2, z=a["z"])
             for a, b in zip(pairs[::2], pairs[1::2])]
    trace.append(dict(x=trace[-1]["x"], z=trace[-1]["z"] + 1))
    assert len(check_corridor(pairs, trace)) == 8
    with pytest.raises(ValueError, match="Missing"):
        check_corridor(pairs, trace[:4])
    trace[3]["x"] += 8
    with pytest.raises(ValueError, match="outside"):
        check_corridor(pairs, trace)
