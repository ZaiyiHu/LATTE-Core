"""HUGSIM ConstantPlanner and LATTE waypoint follower adapted for portable JSON poses."""
import math

from agents.heading import heading, offset, wrap


def validate_motion(motion, facing):
    if not isinstance(motion, dict) or motion.get("type") not in ("constant", "waypoints"):
        raise ValueError("Motion requires type constant or waypoints")
    if offset(facing) is None or not facing.startswith(("front_", "travel_")):
        raise ValueError("Moving objects require a calibrated front or travel direction")
    constant = motion["type"] == "constant"
    if set(motion) != {"type", "speed_mps", "duration_s" if constant else "waypoints"}:
        raise ValueError("Specify type, speed_mps and either duration_s or waypoints")

    def bounded(v, lo, hi):
        return type(v) in (int, float) and lo <= v <= hi

    if not bounded(motion["speed_mps"], .01, 30):
        raise ValueError("speed_mps must be in [0.01, 30]")
    if constant:
        if not bounded(motion["duration_s"], .01, 100):
            raise ValueError("duration_s must be in [0.01, 100]")
    else:
        points = motion["waypoints"]
        if (not isinstance(points, list) or not 2 <= len(points) <= 128
                or any(not isinstance(p, list) or len(p) != 2 or not bounded(p[0], -16, 16)
                       or not bounded(p[1], 5, 70) for p in points)):
            raise ValueError("Use 2..128 world [x,z] waypoints in the reference scene")


class ConstantPlanner:
    def __init__(self, item):
        self.item = dict(item)
        self.motion = item["motion"]
        self.facing = item["facing"]
        validate_motion(self.motion, self.facing)
        self.elapsed = 0.

    def update(self, dt):
        item = self.item
        step = min(dt, max(0., self.motion["duration_s"] - self.elapsed))
        self.elapsed += dt
        angle = heading(item["yaw"], self.facing)
        distance = self.motion["speed_mps"] * step
        item["x"] -= distance * math.sin(angle)
        item["z"] += distance * math.cos(angle)
        return item


class MotionFollowerController(ConstantPlanner):
    """Track the next point beyond the HUGSIM lookahead, stopping at the last point."""
    def update(self, dt):
        item = self.item
        x, z = item["x"], item["z"]
        points = self.motion["waypoints"]
        advance = self.motion["speed_mps"] * dt
        distances = [math.hypot(a-x, b-z) for a, b in points]
        nearest = min(range(len(points)), key=distances.__getitem__)
        target = next((i for i in range(nearest+1, len(points))
                       if distances[i] > max(2., advance)), len(points)-1)
        distance = distances[target]
        if distance > 1e-6:
            a, b = points[target]
            ratio = min(1., advance / distance)
            item["x"] += (a-x) * ratio
            item["z"] += (b-z) * ratio
            item["yaw"] = wrap(math.atan2(x-a, b-z) - offset(self.facing))
        return item


def controller(item):
    cls = MotionFollowerController if item["motion"]["type"] == "waypoints" else ConstantPlanner
    return cls(item)
