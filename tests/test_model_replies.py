"""Offline regression checks for model replies and the recovery CLI."""
import json
from pathlib import Path
import sys

import pytest
from PIL import Image

from agents import astra_api, autoplan, qwen_api, team
from agents.replies import parse_json_reply
from scripts import igac


@pytest.mark.parametrize("backend,api", [("astra", astra_api), ("qwen", qwen_api)])
@pytest.mark.parametrize("wrapper", ["{}", "```json\n{}\n```", "  ```JSON\r\n{}\r\n``` ", "```\n{}\n```"])
def test_crop_reply(monkeypatch, backend, api, wrapper):
    expected = {"box": [0.1, 0.2, 0.9, 0.8], "prompt": "traffic cone"}
    reply = wrapper.format(json.dumps(expected))
    monkeypatch.setattr(api, "ask", lambda messages: (reply, {}))
    photo = Image.new("RGB", (100, 100))
    result = igac.localize("cone", photo, backend)
    assert result == expected
    assert igac.crop(photo, result["box"]).size == (80, 60)


@pytest.mark.parametrize("invalid", ["```json\n{}", "Here is the result: {}", "```{}\n```\n```{}```",
                                    "```python\n{}\n```", "```json\n{bad}\n```"])
def test_reject_partial_or_ambiguous_json(invalid):
    with pytest.raises(ValueError):
        parse_json_reply(invalid)


def test_roles_keep_their_schema_checks():
    response = '```JSON\n["van"]\n```'
    assert team.role(lambda *a, **kw: (response, {}), "", {}, [], lambda values: None, []) == ["van"]
    with pytest.raises(ValueError, match="Expected action"):
        autoplan.parse(response)
    assert autoplan.parse('```json\n{"action":"accept","reason":"aligned"}\n```')["action"] == "accept"


@pytest.mark.parametrize("custom", [False, True])
def test_recovery_bank_reaches_planner(monkeypatch, tmp_path, custom):
    pytest.importorskip("openai")
    from scripts import offline_astra_check as cli

    args = ["offline_astra_check", "--out", str(tmp_path / "run"), "--engine", "drive"]
    bank = tmp_path / "custom bank" if custom else Path("resources/SAM3D_ASSETS")
    if custom:
        args.extend(["--asset-root", str(bank)])
    monkeypatch.setattr(sys, "argv", args)

    def before_simulation(options):
        assert options.asset_root == bank
        raise RuntimeError("stop before simulation")

    monkeypatch.setattr(autoplan, "run", before_simulation)
    with pytest.raises(RuntimeError, match="stop before simulation"):
        cli.main()
