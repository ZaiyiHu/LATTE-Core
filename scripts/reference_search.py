"""Optional image discovery for IGAC. Save candidates locally for inspection."""
import argparse
import json
from pathlib import Path
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

from PIL import Image
import io


def fetch(url, limit):
    if urlsplit(url).hostname not in {"commons.wikimedia.org", "upload.wikimedia.org"} or not url.startswith("https://"):
        raise ValueError("Expected a Wikimedia HTTPS URL")
    req = Request(url, headers={"User-Agent": "LATTE-Core/4.0 (https://github.com/ZaiyiHu/LATTE-Core)"})
    with urlopen(req, timeout=30) as stream:
        data = stream.read(limit+1)
    if len(data) > limit:
        raise ValueError("Candidate exceeds size limit")
    return data


def search(query, count):
    params = dict(action="query", generator="search", gsrsearch="filetype:bitmap " + query,
                  gsrnamespace=6, gsrlimit=count, prop="imageinfo", iiprop="url|mime",
                  iiurlwidth=1280, format="json", formatversion=2)
    reply = json.loads(fetch("https://commons.wikimedia.org/w/api.php?" + urlencode(params), 2_000_000))
    if "error" in reply:
        raise RuntimeError(reply["error"]["info"])
    for row in reply.get("query", {}).get("pages", []):
        for item in row.get("imageinfo", []):
            if item["mime"] in ("image/jpeg", "image/png", "image/webp"):
                yield row["title"].removeprefix("File:"), item


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, choices=range(1, 11), default=5)
    parser.add_argument("--fetch", action="store_true", help="Save the candidate images too")
    args = parser.parse_args()
    entries = []
    candidates = list(search(args.query, args.count))
    if not candidates:
        raise SystemExit("No candidate images returned. Supply local references instead.")
    args.out.mkdir(mode=0o700, exist_ok=False, parents=True)
    for i, (caption, item) in enumerate(candidates):
        filename = f"reference-{i}.png"
        entry = dict(caption=caption, source=item["descriptionurl"], image=filename,
                     prompt=args.query, box=[0., 0., 1., 1.])
        if args.fetch:
            data = fetch(item.get("thumburl") or item["url"], 12_000_000)
            with Image.open(io.BytesIO(data)) as im:
                if im.width * im.height > 24_000_000:
                    raise ValueError("Image dimensions exceed the local preview limit")
                im.convert("RGB").save(args.out / filename)
        entries.append(entry)
        print(caption, entry["source"])
    (args.out / "candidates.json").write_text(json.dumps(
        dict(query=args.query, references=entries), indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
