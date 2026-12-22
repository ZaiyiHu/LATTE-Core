"""Heading is measured from layout +Z towards -X. Placement yaw rotates the asset."""
import math

OFFSETS = {"+Z": 0., "-Z": math.pi, "+X": -math.pi/2, "-X": math.pi/2}


def offset(facing):
    if not isinstance(facing, str):
        return None
    label, _, axis = facing.partition("_")
    return OFFSETS.get(axis) if label in ("front", "travel", "seat") else None


def wrap(angle):
    return (angle + math.pi) % math.tau - math.pi


def heading(yaw, facing):
    delta = offset(facing)
    if delta is None:
        raise ValueError("Direction requires a calibrated front, seat or travel axis")
    return wrap(yaw + delta)


def resolve_pose(obj, facing):
    """Convert a layout's semantic direction to a raw pose without modifying the decision."""
    obj = dict(obj)
    if "heading_deg" in obj:
        degrees = obj.pop("heading_deg")
        delta = offset(facing)
        if ("yaw" in obj or delta is None or type(degrees) not in (int, float)
                or not -180 <= degrees <= 180):
            raise ValueError("Give heading_deg alone in [-180,180] for calibrated objects")
        obj["yaw"] = wrap(math.radians(degrees) - delta)
    return obj
