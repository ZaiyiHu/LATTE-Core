"""Materialize selected SAM 3D Gaussian checkpoints from the indexed PLY bank."""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path
import tempfile


def select(rows, ids, include_rejected=False, selection="curated"):
    wanted = set(ids)
    found = set()
    chosen = []
    for row in rows:
        key = row["asset_id"]
        if not re.fullmatch(r"[A-Za-z0-9_]+", row["category"]) or not re.fullmatch(re.escape(row["category"]) + r"_\d{4}", key):
            raise ValueError("Malformed asset identifier")
        if key in found:
            raise ValueError(f"Duplicate ID: {key}")
        found.add(key)
        if wanted and key not in wanted:
            continue
        if not wanted and not include_rejected and selection == "curated" and not row.get("curated", row["usable"]):
            continue
        if row["usable"] == 1:
            scale = float(row["uniform_scale"])
            if not math.isfinite(scale) or scale <= 0:
                raise ValueError(f"Invalid scale: {key}")
        elif not include_rejected:
            if key in wanted:
                raise ValueError(f"{key} did not pass manual filtering. Use --include-rejected to opt in.")
            continue
        if not math.isfinite(float(row.get("yaw_rad", 0))):
            raise ValueError(f"Invalid yaw: {key}")
        chosen.append(row)
    if wanted - found:
        raise ValueError(f"Unknown IDs: {sorted(wanted - found)}")
    return chosen


def verify_source(row, bank):
    key = row["asset_id"]
    src = bank / row["category"] / key / "splat.ply"
    if not src.is_file() or src.stat().st_size != row["ply_bytes"]:
        raise ValueError(f"Missing or truncated input: {src}")
    if "sha256" in row:
        with src.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != row["sha256"]:
                raise ValueError(f"Checksum mismatch: {src}")
    return src


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def convert(row, bank, target):
    from scripts.convert_asset import convert_ply_to_gs_pth
    key = row["asset_id"]
    src = verify_source(row, bank)
    out = target / key
    meta = {name: row[name] for name in ("asset_id", "category", "facing_at_yaw_zero",
            "uniform_scale", "yaw_rad", "sha256") if name in row}
    meta.setdefault("sha256", row.get("sha256") or digest(src))
    files = ("gs.pth", "wlh.json", "asset.json")
    if out.exists():
        try:
            receipt = json.loads((out / "receipt.json").read_text())
            if (receipt.get("format") == 1 and json.loads((out / "asset.json").read_text()) == meta
                    and receipt["files"] == {k: digest(out / k) for k in files}):
                print(f"Reusing verified {key}")
                return
        except (OSError, ValueError, KeyError, AttributeError):
            pass
        raise FileExistsError(f"Unverified or changed asset {out}. Choose a fresh --target.")
    target.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target) as temp:
        folder = Path(temp) / key
        folder.mkdir()
        (folder / "asset.json").write_text(json.dumps(meta, indent=2))
        convert_ply_to_gs_pth(src, folder, uniform_scale=float(row["uniform_scale"] or 1.0),
                              yaw_rad=float(row.get("yaw_rad", 0)))
        values = json.loads((folder / "wlh.json").read_text())
        if len(values) != 3 or not all(math.isfinite(v) and v > 0 for v in values):
            raise ValueError(f"Invalid dimensions: {key}")
        receipt = dict(format=1, files={k: digest(folder / k) for k in files})
        (folder / "receipt.json").write_text(json.dumps(receipt, indent=2))
        folder.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, default=Path("examples/assets"),
                        help="Indexed PLY bank. Defaults to the three bundled examples.")
    parser.add_argument("--target", type=Path, default=Path("resources/SAM3D_ASSETS"))
    parser.add_argument("--ids", nargs="+", default=[])
    parser.add_argument("--selection", choices=("curated", "original"), default="curated",
                        help="Default to the shortlist, or use the original manual filter")
    parser.add_argument("--include-rejected", action="store_true",
                        help="Select all rows including inspection-only objects, optionally restricted by --ids")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verify-only", action="store_true",
                        help="Read selected PLYs and check sizes and available SHA-256 hashes.")
    args = parser.parse_args()
    rows = json.loads((args.bank / "catalog.json").read_text(encoding="utf-8"))
    chosen = select(rows, args.ids, args.include_rejected, args.selection)
    print(f"Selected {len(chosen)} of {len(rows)} assets.")
    if args.verify_only:
        for row in chosen:
            verify_source(row, args.bank)
        print("Selected PLY files verified.")
        return
    if args.dry_run:
        return
    for row in chosen:
        convert(row, args.bank, args.target)


if __name__ == "__main__":
    main()
