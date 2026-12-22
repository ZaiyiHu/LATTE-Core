"""Preview diffusion textures and project a selected one onto a recorded front view."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


# Order is fixed. The sheet shows suggestions sorted by local detail and fidelity.
TRIALS = [
    (0.50, 1547),
    (0.60, 1547),
    (0.70, 1547),
    (0.60, 37),
    (0.675, 37),
    (0.60, 67),
    (0.675, 67),
]


def anchor(track, meta, override=None):
    indices = np.argsort(meta["pixels"])[::-1] if override is None else [override]
    best, choice = -1, None
    for i in indices:
        if not 0 <= i < len(meta["poses"]):
            raise ValueError("Reference frame out of range")
        if meta["pixels"][i] < 500:
            break
        with np.load(track / f"{i:04d}.npz", allow_pickle=False) as data:
            m = data["mask"]
        x, y, w, h = cv2.boundingRect(np.uint8(m > 120))
        margin = min(x, y, m.shape[1] - x - w, m.shape[0] - y - h)
        if min(w, h) < 18 or margin < 7:
            continue
        score = meta["pixels"][i] * (0.25 + 0.75 * min(1, margin / (0.2 * max(w, h))))
        if score > best:
            best, choice = score, (int(i), (x, y, w, h))
    if choice is None:
        raise ValueError(
            "No suitable reference. Choose a larger object away from the image edge."
        )
    return choice


def patch(track, i, box, context):
    x, y, w, h = box
    frame, mask, _ = read_frame(track, i)
    sc = 512 / (max(w, h) * context)
    mat = np.array(
        [[sc, 0, 256 - sc * (x + 0.5 * w)], [0, sc, 256 - sc * (y + 0.5 * h)]]
    )

    def warp(a):
        return cv2.warpAffine(
            a, mat, (512, 512), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101
        )

    return mat, warp(frame), warp(mask)


def infer(pipe, crop, name, strength, seed):
    import torch
    from PIL import Image

    prompt = f"a sharp documentary street photograph, {name}, realistic surface texture, subtle weathering, natural daylight, detailed, in focus, clear, photojournalism, 35mm"
    negative = "cartoon, CGI, 3D render, low poly, toy, miniature, video game, computer graphics, stylized, illustration, text, watermark, logo, people, distorted, smudged, painting, motion blur, oversaturated, blurry, out of focus, duplicate, artifacts, pixel art, blocky, deformed"
    gen = torch.Generator(device="cuda").manual_seed(seed)
    result = pipe(
        prompt=prompt,
        negative_prompt=negative,
        image=Image.fromarray(crop[:, :, ::-1]),
        num_inference_steps=40,
        strength=strength,
        guidance_scale=7.5,
        generator=gen,
        output_type="np",
    ).images[0]
    if not np.isfinite(result).all() or not np.any(result):
        raise RuntimeError("invalid output")
    return np.ascontiguousarray(np.rint(result[:, :, ::-1] * 255).astype(np.uint8))


def quality(before, after, mask):
    """Prefer localized detail without large color or low-frequency drift."""
    inner = cv2.erode(np.uint8(mask > 200), np.ones((9, 9), np.uint8)).astype(bool)
    if inner.sum() < 200:
        return -1.0, {}

    def edges(rgb):
        gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY).astype("float32")
        gray = cv2.GaussianBlur(gray, (0, 0), 1.4)
        return cv2.magnitude(cv2.Sobel(gray, -1, 1, 0), cv2.Sobel(gray, -1, 0, 1)) / 8

    old, new = edges(before), edges(after)

    def vector(a):
        return cv2.resize(a, (64, 64), interpolation=cv2.INTER_AREA).astype(float)

    region = vector(inner.astype("uint8")) > 0.5
    difference = np.abs(vector(before)[region] - vector(after)[region]).mean()
    drift = np.linalg.norm(before[inner].mean(0) - after[inner].mean(0))
    response = cv2.dilate(new, np.ones((11, 11), np.uint8))
    retained = np.minimum(old, response)[inner].sum() / max(1, old[inner].sum())
    detail = float(np.minimum(new[inner], 20.0).mean())
    score = np.log1p(detail) + 0.5 * retained - difference / 100 - drift / 150
    if difference > 42 or drift > 55 or retained < 0.45:
        score = -1.0
    return float(score), dict(
        change=float(difference),
        color=float(drift),
        kept=float(retained),
        detail=detail,
    )


def read_frame(folder, i):
    image = cv2.imread(str(folder / f"{i:04d}.png"))
    with np.load(folder / f"{i:04d}.npz", allow_pickle=False) as rec:
        return image, rec["mask"], rec["depth"].astype("float32")


def sample(image, uv):
    chunks = np.array_split(uv, 1 + len(uv) // 30000)
    return np.concatenate(
        [
            cv2.remap(image, a.astype("float32")[:, None], None, cv2.INTER_LINEAR)[:, 0]
            for a in chunks
        ]
    )


def project(x, y, z, K, source_pose, dest_pose):
    rays = np.stack([x + 0.5, y + 0.5, np.ones_like(x)], 1) @ np.linalg.inv(K).T
    transform = dest_pose @ np.linalg.inv(source_pose)
    points = (rays * z[:, None]) @ transform[:3, :3].T + transform[:3, 3]
    projected = points @ K.T
    return projected[:, :2] / np.maximum(projected[:, 2:], 0.001) - 0.5, projected[:, 2]


def transfer(frame, ref, poses, K, i, a, mat, texture, mix=0.9):
    """Blend visible surfaces in actor coordinates, preserving occlusions and background."""
    raw, mask, depth = frame
    _, refmask, refdepth = ref
    y, x = np.where((mask > 40) & np.isfinite(depth) & (depth > 0))
    if len(x) < 48:
        return raw.copy(), 0

    def blur(a):
        return cv2.GaussianBlur(a, (0, 0), 1.2)

    weight = (mask.astype("float32") / 255) ** 2
    smooth = blur(np.nan_to_num(depth) * weight) / np.maximum(blur(weight), 1e-6)
    uv, z = project(x, y, smooth[y, x], K, poses[i], poses[a])
    coverage = sample(refmask, uv).astype(float)
    error = abs(sample(refdepth, uv) - z)
    support = np.clip((coverage - 65) / 150, 0, 1) * np.clip(
        1.5 - error / (0.18 + 0.025 * z.clip(0)), 0, 1
    )
    support = np.where(np.isfinite(support) & (z > 0), support, 0)
    strength = np.zeros_like(depth)
    strength[y, x] = support
    alpha = np.minimum(blur(strength), strength * 2)[y, x]
    alpha *= mix * np.clip((mask[y, x].astype(float) - 40) / 180, 0, 1)
    coords = uv @ mat[:, :2].T + mat[:, 2]
    values = sample(texture, coords)
    result = raw.copy()
    result[y, x] = np.rint(
        raw[y, x] * (1 - alpha[:, None]) + values * alpha[:, None]
    ).clip(0, 255)
    return result, int((alpha > 0.25).sum())


def save_png(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Cannot write {path.name}")


def fingerprint(track, i):
    digest = hashlib.sha256()
    for path in [track / "track.json", track / f"{i:04d}.png", track / f"{i:04d}.npz"]:
        digest.update(path.read_bytes())
    return digest.hexdigest()


def preview(args):
    if not 1.1 <= args.context <= 3:
        raise ValueError("Use a crop width of 1.1 to 3 object spans.")
    meta = json.loads((args.track / "track.json").read_text())
    i, box = anchor(args.track, meta, args.frame)
    mat, crop, mask = patch(args.track, i, box, args.context)
    if not args.model.is_dir() or not args.description.strip():
        raise ValueError(
            "Supply a local Diffusers directory and a description of the visible object."
        )
    if args.out.exists():
        raise FileExistsError(args.out)
    import torch
    from diffusers import DDIMScheduler, StableDiffusionImg2ImgPipeline

    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        str(args.model),
        torch_dtype=torch.float16,
        local_files_only=True,
        use_safetensors=True,
    ).to("cuda")
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    candidates = []
    with torch.inference_mode():
        for strength, seed in TRIALS:
            tex = infer(pipe, crop, args.description, strength, seed)
            score, diagnostics = quality(crop, tex, mask)
            candidates.append(
                (
                    score,
                    dict(seed=seed, strength=strength, diagnostics=diagnostics),
                    tex,
                )
            )
    args.out.mkdir(parents=True)
    alpha = np.clip((mask.astype(float) - 40) / 180, 0, 1)[:, :, None] * 0.90
    entries = []
    tiles = [crop.copy()]
    for j, (score, entry, tex) in enumerate(
        sorted(candidates, key=lambda row: row[0], reverse=True), 1
    ):
        save_png(args.out / f"texture-{j}.png", tex)
        entries.append(dict(entry, score=score))
        tiles.append(np.uint8(np.rint(crop * (1 - alpha) + tex * alpha)))
    for j, tile in enumerate(tiles):
        cv2.rectangle(tile, (0, 0), (165 if not j else 65, 49), (23, 24, 25), -1)
        cv2.putText(
            tile,
            str(j) if j else "Original",
            (12, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            2,
        )
    save_png(
        args.out / "preview.png",
        np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])]),
    )
    spec = dict(
        frame=i,
        context=args.context,
        description=args.description,
        fingerprint=fingerprint(args.track, i),
        matrix=mat.tolist(),
        candidates=entries,
    )
    (args.out / "options.json").write_text(json.dumps(spec, indent=2, allow_nan=False))
    print(
        f"Inspect preview.png at frame {i}. Check direction, shape, lights and lettering before rendering."
    )


def render(args):
    meta = json.loads((args.track / "track.json").read_text())
    spec = json.loads((args.options / "options.json").read_text())
    i = spec["frame"]
    if fingerprint(args.track, i) != spec["fingerprint"]:
        raise ValueError("These candidates belong to another track or reference frame")
    if not 1 <= args.choice <= len(spec["candidates"]):
        raise ValueError("Select a numbered candidate from preview.png")
    tex = cv2.imread(str(args.options / f"texture-{args.choice}.png"))
    if tex is None or tex.shape != (512, 512, 3):
        raise ValueError("Missing or invalid candidate")
    poses = np.array(meta["poses"])
    K = np.array(meta["K"])
    mat = np.array(spec["matrix"])
    ref = read_frame(args.track, i)
    h, w = ref[0].shape[:2]
    args.out.mkdir(parents=True, exist_ok=False)
    target = args.out / "refined.mp4"
    video = cv2.VideoWriter(
        str(target), cv2.VideoWriter_fourcc(*"mp4v"), 1 / meta["dt"], (w, h)
    )
    if not video.isOpened():
        raise OSError("Could not open the MP4 writer")
    coverage = []
    try:
        for j in range(len(poses)):
            frame = read_frame(args.track, j)
            image, count = transfer(frame, ref, poses, K, j, i, mat, tex)
            if np.any(image[frame[1] == 0] != frame[0][frame[1] == 0]):
                raise ValueError("Unmasked pixels changed before encoding")
            video.write(image)
            coverage.append(count)
    finally:
        video.release()
    cap = cv2.VideoCapture(str(target))
    try:
        if (
            not cap.isOpened()
            or abs(cap.get(cv2.CAP_PROP_FPS) * meta["dt"] - 1) > 0.001
        ):
            raise OSError("Cannot verify the output video")
        n = 0
        while cap.grab():
            n += 1
        if n != len(poses):
            raise OSError("Incomplete output video")
    finally:
        cap.release()
    record = dict(
        asset=meta["asset"],
        object_id=meta["object_id"],
        frames=n,
        dt=meta["dt"],
        reference=i,
        choice=args.choice,
        description=spec["description"],
        settings=spec["candidates"][args.choice - 1],
        pixels_above_quarter_blend=coverage,
    )
    (args.out / "summary.json").write_text(
        json.dumps(record, indent=2, allow_nan=False)
    )
    print("Verified", n, "frames in", target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    p = subs.add_parser("preview", help="Generate seven local texture suggestions")
    r = subs.add_parser(
        "render", help="Apply one reviewed suggestion to a separate MP4"
    )
    for sub in [p, r]:
        sub.add_argument("track", type=Path)
        sub.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--description", required=True)
    p.add_argument(
        "--frame", type=int, help="Zero-based reference frame, default is automatic"
    )
    p.add_argument(
        "--context", type=float, default=1.48, help="Crop size in object spans"
    )
    r.add_argument("--options", type=Path, required=True)
    r.add_argument("--choice", type=int, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    (preview if args.command == "preview" else render)(args)


if __name__ == "__main__":
    main()
