"""Exercise the real Responses SDK with a local HTTP mock and the LATTE planner."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import httpx
import openai

from agents import autoplan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--engine", choices=["toy", "drive"], default="toy")
    parser.add_argument("--ad-cuda", default="1")
    parser.add_argument("--policy", choices=["uniad", "vad"], default="uniad")
    args = parser.parse_args()
    real = openai.OpenAI
    calls = []
    toy = args.engine == "toy"
    actions = autoplan.demo() if toy else json.loads(Path("examples/cones_recovery.json").read_text())
    if not toy:
        actions = [[dict(category="traffic_cone", count=8, region="road")],
                   ["traffic_cone_0000"] * 8, *actions]

    def handle(request):
        data = json.loads(request.content)
        assert request.url.path == "/v1/responses" and data["store"] is False
        parts = data["input"][1]["content"]
        ctx = json.loads(parts[0]["text"])
        assert all(p["type"] == "input_image" and p["image_url"].startswith("data:image/")
                   for p in parts[1:])
        i = len(calls)
        assert len(parts) >= (2 if toy else 3)
        if i == (2 if toy else 4):
            assert ctx["last_drive"]["collision_steps"] and not ctx["review_allowed"]
            if not toy:
                assert len(parts) == 5
        action = actions[i]
        label = action["action"] if isinstance(action, dict) else ["manager", "editor"][i]
        calls.append(dict(turn=i+1, images=len(parts)-1, action=label,
                          review=ctx.get("review_allowed"), last_event=(ctx.get("last_drive") or {}).get("event")))
        print("LOCAL HTTP MOCK", calls[-1], flush=True)
        (args.out / "sdk-mock-trace.json").write_text(json.dumps(calls, indent=2))
        content = dict(type="output_text", text=json.dumps(action), annotations=[])
        msg = dict(type="message", id="msg_test", role="assistant", status="completed", content=[content])
        return httpx.Response(200, json=dict(id="resp_test", object="response", created_at=1,
                                            status="completed", model=data["model"], output=[msg]))

    def client(**kw):
        return real(http_client=httpx.Client(transport=httpx.MockTransport(handle)), **kw)

    args.backend = "astra"
    args.goal = "passage"
    args.max_steps, args.min_clearance, args.turns = 401, 0.5, 4
    args.asset_root = Path("resources/SAM3D_ASSETS")
    args.prompt = "Park a van on the right." if toy else "Create a gentle detour with eight cones."
    with patch.object(autoplan.astra_api, "get_key", return_value="local-mock"), \
            patch("openai.OpenAI", side_effect=client):
        status = autoplan.run(args)
    if len(calls) != len(actions) or status != ("toy_pass" if toy else "drive_pass"):
        raise SystemExit(f"Offline recovery check failed with {status}")
    print("PASS with scripted decisions and no API traffic")


if __name__ == "__main__":
    main()
