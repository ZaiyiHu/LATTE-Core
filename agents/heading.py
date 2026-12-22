"""Heading is measured from world +Z towards -X. Placement yaw rotates the asset."""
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
