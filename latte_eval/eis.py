"""EIS (Ego-Impact Score)

EIS measures how much newly placed assets can practically affect the ego.
For each asset a, compute corridor relevance C(a), visibility V(a), and proximity P(a).
I(a) = alpha*C + beta*V + gamma*P, and scene-level eis is the mean of top-k I(a).

Inputs are lightly adapted (Polygon or bbox), and outputs include per-asset breakdown and debug geometry.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union


try:
    from shapely.geometry import LineString, Point, Polygon, box
    from shapely.ops import nearest_points

    HAS_SHAPELY = True
except Exception:  # pragma: no cover
    LineString = None  # type: ignore
    Point = None  # type: ignore
    Polygon = None  # type: ignore
    box = None  # type: ignore
    nearest_points = None  # type: ignore
    HAS_SHAPELY = False


Point2D = Tuple[float, float]


@dataclass
class EISConfig:
    L: float = 25.0
    W: float = 8.0
    lambda_: float = 10.0
    alpha: float = 0.5
    beta: float = 0.3
    gamma: float = 0.2
    ray_samples: int = 16
    topk: int = 3
    traj_step: float = 1.0
    use_corridor: bool = True
    aggregate: str = "topk"  # 'topk' or 'mean'


def compute_eis(
    scene_state: Mapping[str, Any],
    placed_assets: Sequence[Mapping[str, Any]],
    obstacles: Optional[Sequence[Any]] = None,
    config: Optional[Union[EISConfig, Mapping[str, Any]]] = None,
    visibility_overrides: Optional[Mapping[str, Mapping[str, Any]]] = None,
    *,
    exclude_self: bool = False,
) -> Dict[str, Any]:
    cfg = _normalize_config(config)
    ego_xy, ego_yaw = _parse_ego_pose(scene_state)
    traj = _build_or_get_traj(scene_state, ego_xy, ego_yaw, cfg)

    corridor = _build_corridor_polygon(traj, cfg) if bool(getattr(cfg, "use_corridor", True)) else None

    obstacle_polys: List[Any] = []
    if obstacles:
        for i, obs in enumerate(obstacles):
            obstacle_polys.append(_coerce_footprint(obs, name=f"obstacles[{i}]") )

    per_asset: Dict[str, Any] = {}
    impacts: List[float] = []

    for i, asset in enumerate(placed_assets):
        asset_id = asset.get("asset_id")
        if not asset_id or not isinstance(asset_id, str):
            raise ValueError(f"placed_assets[{i}] missing valid 'asset_id' (string)")

        footprint_raw = asset.get("footprint")
        if footprint_raw is None:
            raise ValueError(f"placed_assets[{i}] (asset_id={asset_id}) missing 'footprint'")

        poly = _coerce_footprint(footprint_raw, name=f"placed_assets[{i}].footprint")

        C = _corridor_relevance(poly, corridor) if corridor is not None else 0.0
        v_source = "raycast_2d"
        v_details = None
        if visibility_overrides is not None and asset_id in visibility_overrides:
            o = visibility_overrides.get(asset_id) or {}
            try:
                V = float(o.get("V", 1.0))
            except Exception:
                V = 1.0
            try:
                visible_count = int(o.get("visible_count", 0))
            except Exception:
                visible_count = 0
            try:
                total_rays = int(o.get("total_rays", 0))
            except Exception:
                total_rays = 0
            V = float(max(0.0, min(1.0, V)))
            v_source = str(o.get("source", "override"))
            if isinstance(o.get("per_camera"), Mapping):
                v_details = o.get("per_camera")
        else:
            V, visible_count, total_rays = _visibility(
                ego_xy=ego_xy,
                asset_poly=poly,
                obstacles=([p for p in obstacle_polys if not p.equals(poly)]
                           if exclude_self and HAS_SHAPELY else obstacle_polys),
                samples=int(cfg.ray_samples),
            )

        d_forward = _forward_distance_to_traj(poly, traj, ego_xy)
        try:
            if HAS_SHAPELY:
                c = poly.centroid
                ax, ay = float(c.x), float(c.y)
            else:
                ax, ay = _bbox_center(poly)
            fx = math.cos(float(ego_yaw))
            fy = math.sin(float(ego_yaw))
            dx = ax - float(ego_xy[0])
            dy = ay - float(ego_xy[1])
            if (dx * fx + dy * fy) < 0.0:
                d_forward = -abs(float(d_forward))
        except Exception:
            pass

        P = math.exp(-float(d_forward) / float(cfg.lambda_)) if d_forward >= 0 else 0.0

        I = (cfg.alpha * C) + (cfg.beta * V) + (cfg.gamma * P)
        I = float(max(0.0, min(1.0, I)))

        impacts.append(I)
        per_asset[asset_id] = {
            "asset_id": asset_id,
            "category": asset.get("category"),
            "C": float(C),
            "V": float(V),
            "P": float(P),
            "I": float(I),
            "d_forward": float(d_forward),
            "visible_count": int(visible_count),
            "total_rays": int(total_rays),
            "V_source": v_source,
        }
        if v_details is not None:
            per_asset[asset_id]["V_details"] = v_details

    if not impacts:
        eis = 0.0
    else:
        agg = str(getattr(cfg, "aggregate", "topk") or "topk").strip().lower()
        if agg == "mean":
            eis = float(sum(impacts) / float(len(impacts)))
        else:
            k = int(min(max(1, int(getattr(cfg, "topk", 3))), len(impacts)))
            topk_vals = sorted(impacts, reverse=True)[:k]
            eis = float(sum(topk_vals) / float(k))
        eis = float(max(0.0, min(1.0, eis)))

    debug = {
        "trajectory": [list(map(float, p)) for p in traj],
        "corridor": _polygon_to_coords(corridor) if corridor is not None else None,
    }

    return {
        "eis": eis,
        "per_asset": per_asset,
        "debug": debug,
    }


def _bbox_center(b: Tuple[float, float, float, float]) -> Point2D:
    x0, y0, x1, y1 = b
    return (0.5 * (x0 + x1), 0.5 * (y0 + y1))


def _bbox_area(b: Tuple[float, float, float, float]) -> float:
    x0, y0, x1, y1 = b
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def _bbox_intersection_area(
    a: Tuple[float, float, float, float],
    b: Tuple[float, float, float, float],
) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    return max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)


def _bbox_perimeter_point(b: Tuple[float, float, float, float], t: float) -> Point2D:
    x0, y0, x1, y1 = b
    w = max(0.0, x1 - x0)
    h = max(0.0, y1 - y0)
    per = 2.0 * (w + h)
    if per <= 1e-12:
        return (x0, y0)
    s = (t % 1.0) * per
    if s <= w:
        return (x0 + s, y0)
    s -= w
    if s <= h:
        return (x1, y0 + s)
    s -= h
    if s <= w:
        return (x1 - s, y1)
    s -= w
    return (x0, y1 - s)


def _segment_rect_intersection_u1(
    p0: Point2D,
    p1: Point2D,
    rect: Tuple[float, float, float, float],
) -> Optional[float]:
    """Return entry param u1 in [0,1] if segment intersects rect, else None.

    Uses Liang–Barsky clipping.
    """
    x0, y0 = p0
    x1, y1 = p1
    xmin, ymin, xmax, ymax = rect
    dx = x1 - x0
    dy = y1 - y0
    u1, u2 = 0.0, 1.0

    def clip(p: float, q: float) -> bool:
        nonlocal u1, u2
        if abs(p) < 1e-12:
            return q >= 0.0
        r = q / p
        if p < 0.0:
            if r > u2:
                return False
            if r > u1:
                u1 = r
        else:
            if r < u1:
                return False
            if r < u2:
                u2 = r
        return True

    if not clip(-dx, x0 - xmin):
        return None
    if not clip(dx, xmax - x0):
        return None
    if not clip(-dy, y0 - ymin):
        return None
    if not clip(dy, ymax - y0):
        return None

    if u1 <= u2 and u2 >= 0.0 and u1 <= 1.0:
        return float(max(0.0, u1))
    return None


def _normalize_config(config: Optional[Union[EISConfig, Mapping[str, Any]]]) -> EISConfig:
    if config is None:
        return EISConfig()
    if isinstance(config, EISConfig):
        return config
    if isinstance(config, Mapping):
        base = EISConfig()
        for k, v in config.items():
            if not hasattr(base, k):
                continue
            setattr(base, k, v)
        return base
    raise TypeError("config must be None, EISConfig, or Mapping")


def _parse_ego_pose(scene_state: Mapping[str, Any]) -> Tuple[Point2D, float]:
    ego_pose = scene_state.get("ego_pose")
    if ego_pose is None:
        raise ValueError("scene_state missing 'ego_pose' (x, y, yaw)")

    if isinstance(ego_pose, Mapping):
        try:
            x = float(ego_pose["x"])
            y = float(ego_pose["y"])
            yaw = float(ego_pose.get("yaw", 0.0))
            return (x, y), yaw
        except Exception as exc:
            raise ValueError("scene_state.ego_pose dict must contain x,y (and optional yaw)") from exc

    if isinstance(ego_pose, (list, tuple)):
        if len(ego_pose) < 2:
            raise ValueError("scene_state.ego_pose must have at least (x,y)")
        x = float(ego_pose[0])
        y = float(ego_pose[1])
        yaw = float(ego_pose[2]) if len(ego_pose) >= 3 else 0.0
        return (x, y), yaw

    raise ValueError("scene_state.ego_pose must be a dict or a tuple/list")


def _build_or_get_traj(
    scene_state: Mapping[str, Any],
    ego_xy: Point2D,
    ego_yaw: float,
    cfg: EISConfig,
) -> List[Point2D]:
    ego_traj = scene_state.get("ego_traj")
    if isinstance(ego_traj, (list, tuple)) and ego_traj:
        pts: List[Point2D] = []
        for i, p in enumerate(ego_traj):
            if not isinstance(p, (list, tuple)) or len(p) < 2:
                raise ValueError(f"scene_state.ego_traj[{i}] must be (x,y)")
            pts.append((float(p[0]), float(p[1])))
        pts = _keep_forward_points(pts, ego_xy, ego_yaw)
        if len(pts) >= 2:
            return pts

    return _straight_traj(ego_xy, ego_yaw, cfg.L, cfg.traj_step)


def _keep_forward_points(traj: List[Point2D], ego_xy: Point2D, ego_yaw: float) -> List[Point2D]:
    fx = math.cos(float(ego_yaw))
    fy = math.sin(float(ego_yaw))
    ex, ey = ego_xy
    out = []
    for x, y in traj:
        dx, dy = x - ex, y - ey
        if dx * fx + dy * fy >= -1e-6:
            out.append((x, y))
    return out


def _straight_traj(ego_xy: Point2D, ego_yaw: float, L: float, step: float) -> List[Point2D]:
    ex, ey = ego_xy
    fx = math.cos(float(ego_yaw))
    fy = math.sin(float(ego_yaw))
    n = int(max(2, math.floor(float(L) / float(step)) + 1))
    pts: List[Point2D] = []
    for i in range(n):
        s = float(i) * float(step)
        pts.append((ex + s * fx, ey + s * fy))
    return pts


def _build_corridor_polygon(traj: List[Point2D], cfg: EISConfig) -> Any:
    if not HAS_SHAPELY:
        # Minimal fallback: only supports straight corridor when shapely is missing.
        if len(traj) < 2:
            raise ValueError("Need at least 2 trajectory points to build corridor")
        x0, y0 = traj[0]
        x1, y1 = traj[-1]
        xmin, xmax = (x0, x1) if x0 <= x1 else (x1, x0)
        ymin, ymax = (y0, y1) if y0 <= y1 else (y1, y0)
        pad = float(cfg.W) * 0.5
        return (xmin - pad, ymin - pad, xmax + pad, ymax + pad)

    line = LineString(traj)
    # flat caps and mitre joins make corridor closer to a driving lane tube
    corridor = line.buffer(float(cfg.W) * 0.5, cap_style=2, join_style=2)
    return corridor


def _coerce_footprint(obj: Any, name: str) -> Any:
    if HAS_SHAPELY:
        if isinstance(obj, Polygon):
            return obj
        if isinstance(obj, Mapping):
            if "bbox" in obj:
                return _coerce_footprint(obj["bbox"], name=name)
            if all(k in obj for k in ("xmin", "ymin", "xmax", "ymax")):
                return box(float(obj["xmin"]), float(obj["ymin"]), float(obj["xmax"]), float(obj["ymax"]))
        if isinstance(obj, (list, tuple)):
            if len(obj) == 4 and all(isinstance(v, (int, float)) for v in obj):
                xmin, ymin, xmax, ymax = obj
                return box(float(xmin), float(ymin), float(xmax), float(ymax))
            if len(obj) >= 3 and all(isinstance(p, (list, tuple)) and len(p) >= 2 for p in obj):
                pts = [(float(p[0]), float(p[1])) for p in obj]
                return Polygon(pts)
        raise ValueError(f"{name}: unsupported footprint type for shapely mode")

    # bbox-only fallback
    if isinstance(obj, Mapping) and all(k in obj for k in ("xmin", "ymin", "xmax", "ymax")):
        return (float(obj["xmin"]), float(obj["ymin"]), float(obj["xmax"]), float(obj["ymax"]))
    if isinstance(obj, (list, tuple)) and len(obj) == 4:
        return (float(obj[0]), float(obj[1]), float(obj[2]), float(obj[3]))
    raise ValueError(f"{name}: shapely not available and footprint is not a bbox")


def _corridor_relevance(asset_poly: Any, corridor: Any) -> float:
    if HAS_SHAPELY:
        area = float(asset_poly.area)
        if area <= 1e-12:
            return 0.0
        inter = asset_poly.intersection(corridor)
        return float(max(0.0, min(1.0, float(inter.area) / area)))

    # bbox fallback
    ax0, ay0, ax1, ay1 = asset_poly
    cx0, cy0, cx1, cy1 = corridor
    area = _bbox_area((ax0, ay0, ax1, ay1))
    if area <= 1e-12:
        return 0.0
    ia = _bbox_intersection_area((ax0, ay0, ax1, ay1), (cx0, cy0, cx1, cy1))
    return float(max(0.0, min(1.0, ia / area)))


def _sample_polygon_boundary(poly: Any, n: int) -> List[Point2D]:
    if not HAS_SHAPELY:
        raise ValueError("Boundary sampling requires shapely")
    n = int(max(1, n))
    pts: List[Point2D] = []
    for i in range(n):
        t = (i + 0.5) / float(n)
        p = poly.exterior.interpolate(t, normalized=True)
        pts.append((float(p.x), float(p.y)))
    return pts


def _iter_intersection_points(geom: Any) -> Iterable[Point2D]:
    gt = getattr(geom, "geom_type", "")
    if gt == "Point":
        yield (float(geom.x), float(geom.y))
        return
    if gt == "MultiPoint":
        for g in geom.geoms:
            yield from _iter_intersection_points(g)
        return
    if gt in ("LineString", "LinearRing"):
        for x, y in geom.coords:
            yield (float(x), float(y))
        return
    if gt == "MultiLineString":
        for g in geom.geoms:
            yield from _iter_intersection_points(g)
        return
    if gt == "GeometryCollection":
        for g in geom.geoms:
            yield from _iter_intersection_points(g)
        return
    # Polygon intersection with a segment yields LineString/Point in typical cases.
    if gt in ("Polygon", "MultiPolygon"):
        try:
            for g in getattr(geom, "geoms", [geom]):
                for x, y in g.exterior.coords:
                    yield (float(x), float(y))
        except Exception:
            return


def _visibility(
    ego_xy: Point2D,
    asset_poly: Any,
    obstacles: Sequence[Any],
    samples: int,
) -> Tuple[float, int, int]:
    if not obstacles:
        return 1.0, int(samples), int(samples)
    if not HAS_SHAPELY:
        # bbox-only fallback
        if not isinstance(asset_poly, (list, tuple)) or len(asset_poly) != 4:
            return 1.0, int(samples), int(samples)
        asset_bbox = (float(asset_poly[0]), float(asset_poly[1]), float(asset_poly[2]), float(asset_poly[3]))
        obs_bboxes: List[Tuple[float, float, float, float]] = []
        for obs in obstacles:
            if isinstance(obs, (list, tuple)) and len(obs) == 4:
                obs_bboxes.append((float(obs[0]), float(obs[1]), float(obs[2]), float(obs[3])))
        if not obs_bboxes:
            return 1.0, int(samples), int(samples)

        visible = 0
        pts = [_bbox_perimeter_point(asset_bbox, (i + 0.5) / float(max(1, samples))) for i in range(int(samples))]
        for p in pts:
            blocked = False
            for rect in obs_bboxes:
                u1 = _segment_rect_intersection_u1(ego_xy, p, rect)
                if u1 is None:
                    continue
                if u1 < 1.0 - 1e-6:
                    blocked = True
                    break
            if not blocked:
                visible += 1
        V = float(visible) / float(max(1, len(pts)))
        return float(max(0.0, min(1.0, V))), int(visible), int(len(pts))

    ego_pt = Point(float(ego_xy[0]), float(ego_xy[1]))
    boundary_pts = _sample_polygon_boundary(asset_poly, samples)

    visible = 0
    for bx, by in boundary_pts:
        ray = LineString([(ego_pt.x, ego_pt.y), (float(bx), float(by))])
        ray_len = float(ray.length)
        blocked = False
        for obs in obstacles:
            if obs is None:
                continue
            if not ray.intersects(obs):
                continue
            inter = ray.intersection(obs)
            if inter.is_empty:
                continue
            min_proj = None
            for px, py in _iter_intersection_points(inter):
                s = float(ray.project(Point(px, py)))
                if min_proj is None or s < min_proj:
                    min_proj = s
            if min_proj is None:
                continue
            if min_proj < ray_len - 1e-6:
                blocked = True
                break
        if not blocked:
            visible += 1

    V = float(visible) / float(max(1, len(boundary_pts)))
    return float(max(0.0, min(1.0, V))), int(visible), int(len(boundary_pts))


def _forward_distance_to_traj(asset_poly: Any, traj: List[Point2D], ego_xy: Point2D) -> float:
    if HAS_SHAPELY:
        line = LineString(traj)
        p_line, _ = nearest_points(line, asset_poly)
        s = float(line.project(p_line))
        return max(0.0, s)

    # bbox fallback: use bbox center and project to polyline, returning forward arc-length
    if not isinstance(asset_poly, (list, tuple)) or len(asset_poly) != 4:
        ex, ey = ego_xy
        return float(math.hypot(ex, ey))
    p = _bbox_center((float(asset_poly[0]), float(asset_poly[1]), float(asset_poly[2]), float(asset_poly[3])))
    if len(traj) < 2:
        ex, ey = ego_xy
        return float(math.hypot(p[0] - ex, p[1] - ey))

    seg_lengths: List[float] = []
    cum: List[float] = [0.0]
    for i in range(len(traj) - 1):
        x0, y0 = traj[i]
        x1, y1 = traj[i + 1]
        L = float(math.hypot(x1 - x0, y1 - y0))
        seg_lengths.append(L)
        cum.append(cum[-1] + L)

    best_dist = None
    best_s = 0.0
    px, py = p
    for i in range(len(traj) - 1):
        ax, ay = traj[i]
        bx, by = traj[i + 1]
        vx, vy = bx - ax, by - ay
        denom = vx * vx + vy * vy
        if denom <= 1e-12:
            t = 0.0
        else:
            t = ((px - ax) * vx + (py - ay) * vy) / denom
        t = max(0.0, min(1.0, t))
        qx, qy = ax + t * vx, ay + t * vy
        d = float(math.hypot(px - qx, py - qy))
        if best_dist is None or d < best_dist:
            best_dist = d
            best_s = cum[i] + t * seg_lengths[i]
    return float(max(0.0, best_s))


def _polygon_to_coords(poly: Any) -> Any:
    if HAS_SHAPELY:
        try:
            return [list(map(float, xy)) for xy in poly.exterior.coords]
        except Exception:
            return None
    return poly
