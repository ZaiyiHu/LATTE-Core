"""Replay a paper-inspired scene using only the three bundled object assets."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from PIL import Image


PROMPTS = {
    "corridor": "Create a gentle one-lane S-shaped detour using only traffic cones on the road.",
    "roadside": "Build a scene with a short roadside occupation, while keeping the main road open.",
}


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
    parser.add_argument("--scene", choices=PROMPTS, default="corridor")
    parser.add_argument("--drive", action="store_true", help="Run UniAD after rendering")
    parser.add_argument("--ad-cuda", default="1")
    parser.add_argument("--out", type=Path, required=True, help="A new directory for this run")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh --out directory to keep earlier results intact.")
    if args.drive:
        subprocess.run(["bash", "sim/policy.sh", args.ad_cuda, "--check"], check=True)
    bank = args.out / "assets"
    run = args.out / "run"
    python = [sys.executable, "-m"]
    subprocess.run([*python, "scripts.install_sam3d_bank", "--target", str(bank)], check=True)
    result = subprocess.run([
        *python, "agents.autoplan", "--backend", "replay",
        "--engine", "drive" if args.drive else "render", "--ad-cuda", args.ad_cuda,
        "--prompt", PROMPTS[args.scene], "--asset-root", str(bank),
        "--responses", f"examples/{args.scene}_review.json", "--out", str(run),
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
    if status != ("drive_pass" if args.drive else "render_approved"):
        raise SystemExit(f"Unexpected result: {status}")
    if args.scene == "corridor" and args.drive:
        turn = run / "turn-01"
        objects = json.loads((turn / "proposal.json").read_text())
        trace = json.loads((turn / "drive/rollout.json").read_text())["trajectory"]
        crossings = check_corridor(objects, trace)
        (args.out / "crossings.json").write_text(json.dumps(crossings, indent=2) + "\n")
        print("Crossed all eight gates.")
    print(status, args.out)


if __name__ == "__main__":
    main()
