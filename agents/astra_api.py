"""OpenAI Responses adapter for LATTE. Importing this module makes no requests."""
import argparse
import base64
import json
import mimetypes
import os
from pathlib import Path

DEFAULT_MODEL = "gpt-6.3-astra"


def model_id():
    return os.getenv("ASTRA_MODEL", "").strip() or DEFAULT_MODEL


def get_key():
    return (os.getenv("ASTRA_API_KEY", "").strip() or
            os.getenv("OPENAI_API_KEY", "").strip())


def prepare_input(messages):
    """Translate LATTE's Chat-style text, images, and conversation history."""
    result = []
    for message in messages:
        role = message["role"]
        if role not in ("system", "developer", "user", "assistant"):
            raise ValueError(f"Unsupported LATTE role: {role}")
        content = message["content"]
        if isinstance(content, str):
            result.append({"role": role, "content": content})
            continue
        if not isinstance(content, list) or not content:
            raise ValueError("Expected a non-empty text/image message.")
        parts = []
        for part in content:
            kind = part.get("type")
            if kind in ("text", "input_text", "output_text"):
                if not isinstance(part.get("text"), str):
                    raise ValueError("Invalid text part.")
                parts.append({"type": "input_text", "text": part["text"]})
            elif kind in ("image_url", "input_image") and role == "user":
                image = part["image_url"]
                url = image.get("url") if isinstance(image, dict) else image
                if not isinstance(url, str) or not url.startswith(("https://", "data:image/")):
                    raise ValueError("Use a base64 image data URL or an HTTPS image URL.")
                detail = image.get("detail", "auto") if isinstance(image, dict) else part.get("detail", "auto")
                parts.append({"type": "input_image", "image_url": url, "detail": detail})
            else:
                raise ValueError(f"Unsupported {role} content part: {kind}")
        if role == "assistant":
            parts = "\n".join(p["text"] for p in parts)
        result.append({"role": role, "content": parts})
    if not result:
        raise ValueError("No messages supplied.")
    return result


def ask(messages, *, client=None, timeout=None, retries=2):
    """Return (text, usage). No fallback to another service on error."""
    inputs = prepare_input(messages)
    if client is None:
        key = get_key()
        if not key or key in {"EMPTY", "YOUR_API_KEY"}:
            raise RuntimeError("Astra requires ASTRA_API_KEY or OPENAI_API_KEY. No request sent.")
        from openai import OpenAI
        client = OpenAI(api_key=key, base_url="https://api.openai.com/v1",
                        timeout=float(os.getenv("ASTRA_TIMEOUT", "180") or 180) if timeout is None else timeout,
                        max_retries=max(0, min(int(retries), 2)))
    response = client.responses.create(model=model_id(), input=inputs, store=False)
    if getattr(response, "status", "completed") != "completed":
        raise RuntimeError(f"Astra response status: {response.status}. No layout accepted.")
    text = (response.output_text or "").strip()
    if not text:
        raise RuntimeError("Astra returned no text. No layout accepted.")
    usage = getattr(response, "usage", None)
    return text, {
        "prompt_tokens": getattr(usage, "input_tokens", None),
        "completion_tokens": getattr(usage, "output_tokens", None),
        "total_tokens": getattr(usage, "total_tokens", None),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--image", action="append", type=Path, default=[])
    parser.add_argument("--dry-run", action="store_true", help="Check input without a network call")
    args = parser.parse_args()
    parts = [{"type": "text", "text": args.prompt}]
    for path in args.image:
        mime = mimetypes.guess_type(str(path))[0]
        if mime not in ("image/png", "image/jpeg", "image/webp"):
            parser.error("Use PNG, JPEG or WebP images.")
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}})
    messages = [{"role": "user", "content": parts}]
    if args.dry_run:
        prepare_input(messages)
        print(json.dumps({"mode": "offline", "model": model_id(), "images": len(args.image),
                          "sent": False}))
        return
    try:
        text, usage = ask(messages)
    except Exception as exc:
        if not get_key():
            parser.error("Set ASTRA_API_KEY or OPENAI_API_KEY in the environment.")
        parser.error(f"Astra request failed ({type(exc).__name__}). Check model access and configuration.")
    print(json.dumps({"text": text, "usage": usage}, ensure_ascii=False))


if __name__ == "__main__":
    main()
