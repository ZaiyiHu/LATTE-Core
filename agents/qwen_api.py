"""Qwen3-VL via a user-operated OpenAI-compatible Chat Completions server."""
import math
import os
from urllib.parse import urlsplit

DEFAULT_MODEL = "Qwen/Qwen3-VL-32B-Instruct"
DEFAULT_URL = "http://127.0.0.1:8000/v1"


def model_id():
    return os.getenv("QWEN_VL_MODEL", "").strip() or DEFAULT_MODEL


def settings():
    url = os.getenv("QWEN_VL_BASE_URL", "").strip().rstrip("/") or DEFAULT_URL
    parsed = urlsplit(url)
    if (parsed.scheme not in ("http", "https") or not parsed.hostname or
            parsed.username is not None or parsed.query or parsed.fragment or
            parsed.path.endswith("/chat/completions")):
        raise ValueError("Set QWEN_VL_BASE_URL to the API root, e.g. http://127.0.0.1:8000/v1")
    timeout = float(os.getenv("VLM_TIMEOUT_SEC", "").strip() or 3600)
    limit = int(os.getenv("VLM_MAX_TOKENS", "").strip() or 4096)
    if not math.isfinite(timeout) or timeout <= 0 or limit <= 0:
        raise ValueError("Expected a positive VLM_TIMEOUT_SEC and VLM_MAX_TOKENS")
    return url, timeout, limit


def ask(messages, *, client=None):
    """Accept LATTE chat messages and return text and usage, including JSON arrays."""
    url, timeout, limit = settings()
    params = dict(model=model_id(), messages=messages, temperature=.2, max_tokens=limit)
    if client is None:
        from openai import OpenAI
        # A local vLLM server often has no key. Never inherit the Astra credential.
        key = os.getenv("QWEN_VL_API_KEY", "").strip() or "EMPTY"
        with OpenAI(api_key=key, base_url=url, timeout=timeout, max_retries=2) as local:
            result = local.chat.completions.create(**params)
    else:
        result = client.chat.completions.create(**params)
    if not result.choices or result.choices[0].finish_reason != "stop":
        raise RuntimeError("Qwen did not finish normally. No decision accepted.")
    text = result.choices[0].message.content
    if not isinstance(text, str) or not text.strip():
        raise RuntimeError("Qwen returned no text. No decision accepted.")
    usage = getattr(result, "usage", None)
    return text.strip(), {k: getattr(usage, k, None)
                          for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
