"""Exercise either SDK request path with a local HTTP mock and the LATTE planner."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
from unittest.mock import patch

import httpx
import openai

from agents import autoplan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backend", choices=["astra", "qwen"], default="astra")
    parser.add_argument("--engine", choices=["toy", "drive"], default="toy")
    parser.add_argument("--asset-root", type=Path, default=Path("resources/SAM3D_ASSETS"),
                        help="Converted asset directory for drives (installer --target)")
    parser.add_argument("--ad-cuda", default="1")
    parser.add_argument("--policy", choices=["uniad", "vad"], default="uniad")
    parser.add_argument("--motion-review", action="store_true", help="Drive the van twice with local visual replies")
    args = parser.parse_args()
    real = openai.OpenAI
    calls = []
    toy = args.engine == "toy"
    actions = autoplan.demo() if toy else json.loads(Path("examples/cones_recovery.json").read_text())
    if args.motion_review:
        if toy:
            parser.error("--motion-review requires --engine drive")
        plan = json.loads(Path("examples/moving_van_plan.json").read_text())
        place, accept = json.loads(Path("examples/moving_van_lane_review.json").read_text())
        short = deepcopy(place)
        short["objects"][0]["motion"]["duration_s"] = 2
        reading = dict(right=2, head_on=4, confidence=.95, evidence="Cab and grille at the negative X end.")
        actions = [plan["manager"], plan["editor"], dict(reading, head_on=3), reading,
                   short, accept, dict(verdict="revise", reason="Travel was only 2 m. Use four seconds."),
                   place, accept, dict(verdict="match", reason="The van drove four metres and stopped.")]
    elif not toy:
        actions = [[dict(category="traffic_cone", count=8, region="road")],
                   ["traffic_cone_0000"] * 8, *actions]

    def handle(request):
        data = json.loads(request.content)
        if args.backend == "qwen":
            assert str(request.url) == "http://127.0.0.1:8000/v1/chat/completions"
            assert request.headers["authorization"] == "Bearer EMPTY"
            assert data["model"] == "Qwen/Qwen3-VL-32B-Instruct"
            parts = data["messages"][1]["content"]
            assert all(p["type"] == "image_url" and p["image_url"]["url"].startswith("data:image/")
                       for p in parts[1:])
        else:
            assert request.url.path == "/v1/responses" and data["store"] is False
            parts = data["input"][1]["content"]
            assert all(p["type"] == "input_image" and p["image_url"].startswith("data:image/")
                       for p in parts[1:])
        ctx = json.loads(parts[0]["text"])
        i = len(calls)
        assert len(parts) >= (2 if toy or args.motion_review else 3)
        if args.motion_review:
            if i == 3:
                assert "Inconsistent" in ctx["feedback"]
            if i in (6, 9):
                actor = ctx["observed"]["o1"]
                assert abs(actor["path_m"] - (2 if i == 6 else 4)) < .001
                assert actor["first_stationary_s"] is not None and len(parts) >= 4
            if i == 7:
                assert ctx["feedback"]["scene_review"]["verdict"] == "revise"
                assert not ctx["review_allowed"]
        elif i == (2 if toy else 4):
            assert ctx["last_drive"]["collision_steps"] and not ctx["review_allowed"]
            if not toy:
                assert len(parts) == 5
        action = actions[i]
        label = (action.get("action", action.get("verdict", "profile"))
                 if isinstance(action, dict) else ["manager", "editor"][i])
        calls.append(dict(turn=i+1, images=len(parts)-1, action=label,
                          review=ctx.get("review_allowed"), last_event=(ctx.get("last_drive") or {}).get("event")))
        print("LOCAL HTTP MOCK", calls[-1], flush=True)
        (args.out / "sdk-mock-trace.json").write_text(json.dumps(calls, indent=2))
        if args.backend == "qwen":
            msg = dict(role="assistant", content=json.dumps(action))
            return httpx.Response(200, json=dict(id="chat_test", object="chat.completion", created=1,
                model=data["model"], choices=[dict(index=0, message=msg, finish_reason="stop")]))
        content = dict(type="output_text", text=json.dumps(action), annotations=[])
        msg = dict(type="message", id="msg_test", role="assistant", status="completed", content=[content])
        return httpx.Response(200, json=dict(id="resp_test", object="response", created_at=1,
                                            status="completed", model=data["model"], output=[msg]))

    def client(**kw):
        return real(http_client=httpx.Client(transport=httpx.MockTransport(handle)), **kw)

    args.goal = "passage"
    args.max_steps, args.min_clearance, args.turns = 401, 0.5, 4
    args.prompt = "Park a van on the right." if toy else "Create a gentle detour with eight cones."
    if args.motion_review:
        args.goal = "scene"
        args.prompt = "A delivery van ahead drives forward four metres, then stops in the lane."
    with patch.dict(os.environ, QWEN_VL_BASE_URL="", QWEN_VL_API_KEY="", QWEN_VL_MODEL="",
                    VLM_TIMEOUT_SEC="", VLM_MAX_TOKENS="", OPENAI_API_KEY="never-forward"), \
            patch.object(autoplan.astra_api, "get_key", return_value="local-mock"), \
            patch("openai.OpenAI", side_effect=client):
        status = autoplan.run(args)
    expected = "scene_evaluated" if args.motion_review else ("toy_pass" if toy else "drive_pass")
    if len(calls) != len(actions) or status != expected:
        raise SystemExit(f"Offline recovery check failed with {status}")
    print("PASS with scripted decisions and no API traffic")


if __name__ == "__main__":
    main()
