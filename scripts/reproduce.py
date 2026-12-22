"""Replay a paper-inspired scene using only the three bundled object assets."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

from PIL import Image

from sim import waymo


PROMPTS = {
    "van": "Park a delivery van facing forward on the right.",
    "moving_van": "A delivery van ahead drives forward four metres, then stops in the lane.",
    "corridor": "Create a gentle one-lane S-shaped detour using only traffic cones on the road.",
    "roadside": "Build a scene with a short roadside occupation, while keeping the main road open.",
}


def review_path(name):
    suffix = "_lane" if name in ("van", "moving_van") else ""
    return Path("examples") / f"{name}{suffix}_review.json"


def check_van(turn, moving):
    """Verify the scene independently of the policy's terminal event."""
    from agents.heading import heading
    from agents.scene_trials import save

    def read(name):
        return json.loads((turn / name).read_text())

    van, = read("proposal.json")
    if van["asset_key"] != "delivery_van_0000" or van["scale"] != 1:
        raise ValueError("Expected the bundled delivery van at catalog scale")
    theta = heading(van["yaw"], "front_-X")
    correct_position = (abs(van["x"]) <= 1 and 25 <= van["z"] <= 28 if moving
                        else math.hypot(van["x"]-1.65, van["z"]-22.) <= .351)
    if abs(math.degrees(theta)) > 2 or not correct_position:
        raise ValueError("Van does not face forward in the requested part of the road")
    evidence = dict(heading_deg=math.degrees(theta), start_xz_m=[van["x"], van["z"]])
    if moving != ("motion" in van):
        raise ValueError("Unexpected van motion")
    if (turn / "drive/rollout.json").exists():
        report = read("drive/rollout.json")
        evidence["policy_event"] = report["event"]
        if moving:
            for pose in report["trajectory"]:
                actor = pose["actors"]["1"]
                expected = min(4., pose["time_s"])
                dx, dz = actor["x"] - van["x"], actor["z"] - van["z"]
                if (math.hypot(dx + expected*math.sin(theta), dz - expected*math.cos(theta)) > 1e-4
                        or abs(actor["yaw"] - van["yaw"]) > 1e-5):
                    raise ValueError(f"Unexpected motion at step {pose['step']}")
            evidence.update(displacement_m=math.hypot(dx, dz), stop_observed=pose["time_s"] > 4.,
                            end_xz_m=[actor["x"], actor["z"]])
    save(turn / "scene_check.json", evidence)
    print("Van scene", evidence)


def check_corridor(objects, trace):
    """Require the ego center to cross all eight cone pairs in travel order."""
    if len(objects) != 16:
        raise ValueError("Expected eight pairs of cones")
    i = 0
    crossings = []
    for a, b in zip(objects[::2], objects[1::2]):
        z = a["z"]
        if b["z"] != z or a["x"] >= b["x"] or (crossings and z <= crossings[-1]["z"]):
            raise ValueError("Each gate needs a left and right cone at the same increasing Z")
        while i + 1 < len(trace) and not trace[i]["z"] <= z < trace[i + 1]["z"]:
            i += 1
        if i + 1 >= len(trace):
            raise ValueError(f"Missing forward crossing at z={z}")
        p, q = trace[i:i+2]
        x = p["x"] + (q["x"] - p["x"]) * (z - p["z"]) / (q["z"] - p["z"])
        if not a["x"] < x < b["x"]:
            raise ValueError(f"Vehicle passed outside the corridor at z={z}")
        crossings.append(dict(z=z, left=a["x"], ego_x=x, right=b["x"]))
    return crossings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    waymo.add_arguments(parser)
    parser.add_argument("--scene", choices=PROMPTS, default="corridor")
    parser.add_argument("--drive", action="store_true", help="Run the selected policy after rendering")
    parser.add_argument("--policy", choices=["uniad", "vad"], default="uniad")
    parser.add_argument("--goal", choices=["scene", "passage"])
    parser.add_argument("--ad-cuda", default="1")
    parser.add_argument("--out", type=Path, required=True, help="A new directory for this run")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh --out directory to keep earlier results intact.")
    try:
        waymo.scene_dir(args.hugsim_root, waymo.resolve(args.waymo_scene, args.hugsim_root))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if args.drive:
        subprocess.run(["bash", "sim/policy.sh", args.ad_cuda, "--check", args.policy], check=True)
    bank = args.out / "assets"
    run = args.out / "run"
    python = [sys.executable, "-m"]
    subprocess.run([*python, "scripts.install_sam3d_bank", "--target", str(bank)], check=True)
    team = args.scene in ("van", "moving_van")
    goal = args.goal or ("scene" if team else "passage")
    result = subprocess.run([
        *python, "agents.autoplan", "--backend", "replay",
        "--waymo-scene", args.waymo_scene or waymo.DEFAULT, "--hugsim-root", str(args.hugsim_root),
        "--engine", "drive" if args.drive else "render", "--ad-cuda", args.ad_cuda, "--goal", goal,
        "--prompt", PROMPTS[args.scene], "--asset-root", str(bank), "--policy", args.policy,
        "--responses", str(review_path(args.scene)), "--out", str(run),
        *(["--plan", f"examples/{args.scene}_plan.json"] if team else []),
    ])
    for stage, name in [("baseline", "before"), ("turn-01", "after")]:
        path = run / stage / "view/sim_first_frame_6cam.png"
        if path.exists():
            with Image.open(path) as image:
                w, h = image.width // 3, image.height // 2
                image.crop((w, 0, 2*w, h)).save(args.out / f"{name}.png")
    if result.returncode:
        raise SystemExit(result.returncode)
    status = json.loads((run / "history.json").read_text())["status"]
    expected = "scene_evaluated" if goal == "scene" else "drive_pass"
    if status != (expected if args.drive else "render_approved"):
        raise SystemExit(f"Unexpected result: {status}")
    if team:
        check_van(run / "turn-01", args.scene == "moving_van")
    if args.scene == "corridor" and args.drive and goal == "passage":
        turn = run / "turn-01"
        objects = json.loads((turn / "proposal.json").read_text())
        trace = json.loads((turn / "drive/rollout.json").read_text())["trajectory"]
        crossings = check_corridor(objects, trace)
        (args.out / "crossings.json").write_text(json.dumps(crossings, indent=2) + "\n")
        print("Crossed all eight gates.")
    print(status, args.out)


if __name__ == "__main__":
    main()
