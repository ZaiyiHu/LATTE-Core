import json
from pathlib import Path
from pprint import pprint

from latte_eval.eis import EISConfig, compute_eis


def main():
    scene_state = {
        "ego_pose": (0.0, 0.0, 0.0),
        # optional: provide ego_traj; if omitted, corridor uses straight line from yaw
        # "ego_traj": [(i, 0.0) for i in range(26)],
    }

    placed_assets = [
        {
            "asset_id": "cone_near",
            "category": "cone",
            "footprint": (5.0, -1.0, 6.0, 1.0),
        },
        {
            "asset_id": "barrier_right",
            "category": "barrier",
            "footprint": (10.0, 3.5, 12.0, 4.5),
        },
        {
            "asset_id": "cone_far",
            "category": "cone",
            "footprint": (18.0, 10.0, 19.0, 11.0),
        },
    ]

    obstacles = [
        (7.0, -4.0, 9.0, 4.0),
    ]

    cfg = EISConfig(ray_samples=16, topk=3)
    out = compute_eis(scene_state, placed_assets, obstacles=obstacles, config=cfg)

    print("=== EIS Demo Output ===")
    pprint(out["per_asset"])
    print("eis =", out["eis"])

    out_path = Path("outputs/eis_demo.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print("saved:", out_path)


if __name__ == "__main__":
    main()
