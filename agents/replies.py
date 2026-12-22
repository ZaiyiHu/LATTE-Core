"""JSON replies shared by the scene agents and IGAC."""
import json
import re


def parse_json_reply(text):
    """Accept plain JSON or a single Markdown block, without surrounding prose."""
    text = text.strip()
    block = re.fullmatch(r"```(?:json\b)?(.*)```", text, flags=re.IGNORECASE | re.DOTALL)
    return json.loads(block.group(1) if block else text)
