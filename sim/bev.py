"""A moving 40 m window in the initial ego frame. All inputs are pre-action."""
import math

from PIL import ImageDraw

from agents import surface
from agents.heading import heading
from sim.utils.collision import footprint

PPM = 3 / surface.RES
SIZE = int(40 * PPM)
EGO, MOVING, STATIC = "#73c6ff", "#ffbe60", "#66f3c0"


class MovingBEV:
    def __init__(self, road, sidewalk, vehicles):
        self.road, self.sidewalk, self.vehicles = road, sidewalk, vehicles
        self.center = None
        self.trail = []

    def background(self, x, z):
        # Cache an overlapping tile. The extra border keeps the Gaussian kernel
        # outside the displayed crop even when the route leaves the planning map.
        cx, cz = 20 * round(x/20), 20 * round((z+10)/20)
        if self.center != (cx, cz):
            bounds = (cx-32, cx+32, cz-32, cz+32)
            field = surface.project(self.road, self.sidewalk, bounds)
            origin = (1-bounds[0]*PPM, 1+bounds[3]*PPM)
            self.tile = surface.paint_vehicles(surface.colorize(field), self.vehicles, origin, PPM)
            self.center = (cx, cz)
        left = 1 + round((x-cx+12)*PPM)
        top = 1 + round((cz-z+2)*PPM)
        return self.tile.crop((left, top, left+SIZE, top+SIZE))

    def render(self, ego, boxes, moving):
        x, z = -ego[1], ego[0]
        image = self.background(x, z)
        draw = ImageDraw.Draw(image)

        def pixel(a, b):
            return round((a-x+20)*PPM), round((z+30-b)*PPM)

        def actor(box, color, angle=None):
            draw.polygon([pixel(-left, forward) for forward, left in footprint(box).exterior.coords],
                         fill=color, outline="#101c30", width=2)
            if angle is not None:
                c, s = math.cos(angle), math.sin(angle)
                draw.polygon([pixel(-box[1]+u*c-v*s, box[0]+u*s+v*c)
                              for u, v in [(0, .5), (.32, -.26), (-.32, -.26)]], fill="#101c30")

        self.trail.append((x, z))
        if len(self.trail) > 1:
            draw.line([pixel(*p) for p in self.trail], fill=EGO, width=3)
        for index, box in enumerate(boxes):
            item = moving.get(index)
            if item is None:
                actor(box, STATIC)
            else:
                actor(box, MOVING, heading(item["yaw"], item["facing"]))
        actor(ego, EGO, ego[6])
        draw.line((15, SIZE-17, 15+5*PPM, SIZE-17), fill="white", width=2)
        draw.text((15, SIZE-35), "5 m", fill="white", stroke_width=1, stroke_fill="black")
        return image
