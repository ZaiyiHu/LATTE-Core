"""Exercise Qwen requests without loading weights or reaching a live server."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

from agents import qwen_api as api
from scripts import igac


def reply(text, finish="stop"):
    client = Mock()
    choice = SimpleNamespace(message=SimpleNamespace(content=text), finish_reason=finish)
    usage = SimpleNamespace(prompt_tokens=7, completion_tokens=3, total_tokens=10)
    client.chat.completions.create.return_value = SimpleNamespace(choices=[choice], usage=usage)
    return client


def test_array_response_and_endpoint(monkeypatch):
    monkeypatch.setenv("QWEN_VL_MODEL", "local-vl")
    monkeypatch.setenv("QWEN_VL_BASE_URL", "http://localhost:9000/v1/")
    monkeypatch.setenv("VLM_TIMEOUT_SEC", "12")
    monkeypatch.setenv("VLM_MAX_TOKENS", "2048")
    assert api.settings() == ("http://localhost:9000/v1", 12, 2048)
    client = reply(' ["van_0000"] ')
    messages = [{"role": "user", "content": "Choose a van"}]
    text, usage = api.ask(messages, client=client)
    assert text == '["van_0000"]' and usage["total_tokens"] == 10
    client.chat.completions.create.assert_called_once_with(
        model="local-vl", messages=messages, max_tokens=2048, temperature=.2)


@pytest.mark.parametrize("reason,text", [("length", "{}"), ("stop", ""), ("stop", None)])
def test_qwen_does_not_accept_incomplete_answers(reason, text):
    with pytest.raises(RuntimeError):
        api.ask([{"role": "user", "content": "Test"}], client=reply(text, reason))


@pytest.mark.parametrize("url", ["ftp://localhost", "http://host/v1/chat/completions",
                                  "https://user:password@host/v1", "https://host/v1?key=value"])
def test_invalid_root(monkeypatch, url):
    monkeypatch.setenv("QWEN_VL_BASE_URL", url)
    with pytest.raises(ValueError):
        api.settings()


def test_qwen_igac_crop(monkeypatch):
    def inspect(messages):
        text, photo = messages[1]["content"]
        assert text["text"] == "cone"
        assert photo["image_url"]["url"].startswith("data:image/png;base64,")
        return '{"box":[0,0,1,1],"prompt":"cone"}', {}

    monkeypatch.setattr(api, "ask", inspect)
    assert igac.localize("cone", Image.new("RGB", (10, 10)), "qwen")["prompt"] == "cone"
