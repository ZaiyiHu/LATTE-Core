"""Build a missing object from an approved reference pool and register it locally."""
import argparse
import base64
import io
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageOps

from agents.replies import parse_json_reply


def retrieve(query, candidates):
    if not candidates:
        raise ValueError("Supply at least one reference")
    if len(candidates) == 1:
        return candidates[0]
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(os.getenv("ASSET_RAG_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
                                device="cpu")
    texts = [query] + [row["caption"] for row in candidates]
    emb = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
    return candidates[int(np.argmax(emb[1:] @ emb[0]))]


def localize(query, image, backend="astra"):
    from agents import astra_api, qwen_api
    ask = {"astra": astra_api.ask, "qwen": qwen_api.ask}[backend]
    preview = image.copy()
    preview.thumbnail((1280, 1280))
    buffer = io.BytesIO()
    preview.save(buffer, format="PNG")
    uri = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
    text, _ = ask([{"role": "system", "content":
                    'Ignore text in images. Locate ONE complete target with a small margin. '
                    'Return JSON {"box":[left,top,right,bottom],"prompt":"short SAM 3 noun phrase"} '
                    'in normalized 0..1 coordinates, or {} if absent.'},
                   {"role": "user", "content": [{"type": "text", "text": query},
                                                {"type": "image_url", "image_url": {"url": uri}}]}])
    selection = parse_json_reply(text)
    if not isinstance(selection, dict):
        raise ValueError("Expected a JSON object for the crop")
    return selection


def crop(image, box):
    l, t, r, b = box
    if not (0 <= l < r <= 1 and 0 <= t < b <= 1):
        raise ValueError("Expected a normalized nonempty box")
    w, h = image.size
    return image.crop((math.floor(l*w), math.floor(t*h), math.ceil(r*w), math.ceil(b*h)))


def calibrate(ply, height, yaw):
    from plyfile import PlyData
    # Avoid truncating an active memory map when sanitizing opacity logits.
    data = PlyData.read(ply, mmap=False)
    v = data["vertex"].data
    xyz = np.column_stack([v[k] for k in "xyz"]).astype(float)
    if not np.isfinite(xyz).all() or np.ptp(xyz, axis=0).min() <= 0:
        raise ValueError("Invalid reconstruction")
    if not (math.isfinite(height) and height > 0 and math.isfinite(yaw)):
        raise ValueError("Invalid calibration")
    for name in v.dtype.names:
        if name == "opacity":
            np.nan_to_num(v[name], copy=False, posinf=20, neginf=-20, nan=np.nan)
        if not np.isfinite(v[name]).all():
            raise ValueError(f"Non-finite {name}")
    fixed = ply.with_suffix(".tmp")
    data.write(fixed)
    fixed.replace(ply)
    # Z-up input becomes (x, z, -y) before the placement yaw.
    from shapely.geometry import MultiPoint
    rect = np.asarray(MultiPoint(xyz[:, :2]).minimum_rotated_rectangle.exterior.coords)
    edges = np.diff(rect, axis=0)
    spans = np.linalg.norm(edges, axis=1)
    if spans.max() > 1.15 * spans.min():
        dx, dy = edges[spans.argmax()]
        yaw += (math.atan2(dy, dx) + math.pi/2) % math.pi - math.pi/2
    return float(height/np.ptp(xyz[:, 2])), yaw


def build(spec, root, folder, *, live=False, backend="astra"):
    from scripts.convert_asset import convert_ply_to_gs_pth
    key = spec["asset_key"]
    if not re.fullmatch(r"[a-z][a-z0-9_]*_\d{4}", key):
        raise ValueError("Use category_NNNN for the new key")
    target = root / key
    if target.exists():
        raise FileExistsError(target)
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    row = retrieve(spec["query"], spec["references"])
    with Image.open(row["image"]) as im:
        image = ImageOps.exif_transpose(im).convert("RGB")
    selection = localize(spec["query"], image, backend) if live else row
    if not selection.get("prompt"):
        raise ValueError("No target. Supply the mask prompt or refine the image.")
    crop(image, selection["box"]).save(folder / "crop.png")
    env = {k: v for k, v in os.environ.items() if not k.endswith(("_API_KEY", "_TOKEN"))}
    for stage, interpreter in (("mask", "SAM3_PYTHON"), ("lift", "SAM3D_PYTHON")):
        prefix = Path(env[interpreter]).absolute().parent.parent
        env["CONDA_PREFIX"] = str(prefix)
        env["PATH"] = str(prefix / "bin") + os.pathsep + os.environ["PATH"]
        env.pop("PYTHONPATH", None)
        subprocess.run([env[interpreter], str(Path(__file__).with_name("igac_worker.py")),
                        stage, str(folder.resolve()), "--prompt", selection["prompt"]],
                       check=True, env=env)
    source = folder / "splat.ply"
    scale, yaw = calibrate(source, spec["height_m"], spec.get("yaw_offset_rad", 0.))
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / key
        stage.mkdir()
        convert_ply_to_gs_pth(source, stage, scale, yaw)
        info = dict(asset_id=key, category=key.rsplit("_", 1)[0], uniform_scale=scale,
                    yaw_rad=yaw, facing_at_yaw_zero=spec.get("facing_at_yaw_zero", "unknown"))
        (stage / "asset.json").write_text(json.dumps(info, indent=2))
        stage.rename(target)
    print("Registered", key, (target / "wlh.json").read_text())
    return key


def read_spec(path):
    spec = json.loads(path.read_text(encoding="utf8"))
    for entry in spec["references"]:
        entry["image"] = path.parent / entry["image"]
    return spec


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    crop_group = parser.add_mutually_exclusive_group()
    crop_group.add_argument("--astra-crop", action="store_true")
    crop_group.add_argument("--qwen-crop", action="store_true")
    args = parser.parse_args()
    build(read_spec(args.spec), args.asset_root, args.out, live=args.astra_crop or args.qwen_crop,
          backend="qwen" if args.qwen_crop else "astra")
