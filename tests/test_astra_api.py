"""Offline tests. No credentials, network, GPU or model packages required."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agents import astra_api as api
from scripts.install_sam3d_bank import select


def test_vision_history(monkeypatch):
    monkeypatch.delenv("ASTRA_MODEL", raising=False)
    messages = [
        {"role": "system", "content": "Plan a layout."},
        {"role": "user", "content": [
            {"type": "text", "text": "Inspect the view."},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA==", "detail": "high"}},
        ]},
        {"role": "assistant", "content": [{"type": "text", "text": "Move left."}]},
        {"role": "user", "content": "Check again."},
    ]
    client = Mock()
    client.responses.create.return_value = SimpleNamespace(
        output_text=' {"x": 0.5} ', status="completed",
        usage=SimpleNamespace(input_tokens=9, output_tokens=6, total_tokens=15),
    )
    text, usage = api.ask(messages, client=client)
    payload = client.responses.create.call_args.kwargs
    assert payload["model"] == api.DEFAULT_MODEL and payload["store"] is False
    assert payload["input"][1]["content"][1] == {
        "type": "input_image", "image_url": "data:image/png;base64,AA==", "detail": "high"}
    assert payload["input"][2]["content"] == "Move left."
    assert text == '{"x": 0.5}' and usage["total_tokens"] == 15


def test_missing_key(monkeypatch):
    for key in ("ASTRA_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(RuntimeError, match="No request sent"):
        api.ask([{"role": "user", "content": "Test"}])


@pytest.mark.parametrize("status,text", [("incomplete", "{}"), ("completed", " ")])
def test_no_partial_layout(status, text):
    client = Mock()
    client.responses.create.return_value = SimpleNamespace(status=status, output_text=text)
    with pytest.raises(RuntimeError):
        api.ask([{"role": "user", "content": "Test"}], client=client)


def test_bank_selection():
    rows = [dict(category="cone", asset_id=f"cone_{i:04}", usable=i, uniform_scale=i or None)
            for i in range(2)]
    assert select(rows, []) == rows[1:]
    with pytest.raises(ValueError):
        select(rows, ["cone_0000"])
    assert select(rows, [], include_rejected=True) == rows
    with pytest.raises(ValueError):
        select(rows, ["unknown"])
    with pytest.raises(ValueError):
        select(rows + rows, [])
