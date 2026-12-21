"""LATTE traffic relations. The caller resolves object and region IDs before evaluation."""
import math
from typing import Any, Dict, List, Optional, Tuple

import torch


ALLOWED_CONSTRAINT_TYPES = {
    "in_region",
    "keep_clear",
    "near_edge",
    "align_with_lane",
    "point_towards",
    "align_with",
    "spacing",
}


TRAFFIC_DSL_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "in_region": {
        "type": "object",
        "required": ["type", "id", "target", "region_id"],
        "properties": {
            "type": {"const": "in_region"},
            "id": {"type": "string"},
            "target": {"type": "string"},
            "region_id": {"type": "string"},
            "weight": {"type": "number"},
            "eps": {"type": "number"},
        },
        "additionalProperties": True,
    },
    "keep_clear": {
        "type": "object",
        "required": ["type", "id", "region_id"],
        "properties": {
            "type": {"const": "keep_clear"},
            "id": {"type": "string"},
            "region_id": {"type": "string"},
            "targets": {"type": "array", "items": {"type": "string"}},
            "weight": {"type": "number"},
            "eps": {"type": "number"},
            "margin": {"type": "number"},
        },
        "additionalProperties": True,
    },
    "near_edge": {
        "type": "object",
        "required": ["type", "id", "target", "edge_id", "offset_range"],
        "properties": {
            "type": {"const": "near_edge"},
            "id": {"type": "string"},
            "target": {"type": "string"},
            "edge_id": {"type": "string"},
            "offset_range": {
                "type": "array",
                "minItems": 2,
                "maxItems": 2,
                "items": {"type": "number"},
            },
            "weight": {"type": "number"},
            "eps": {"type": "number"},
        },
        "additionalProperties": True,
    },
    "align_with_lane": {
        "type": "object",
        "required": ["type", "id", "target", "lane_id"],
        "properties": {
            "type": {"const": "align_with_lane"},
            "id": {"type": "string"},
            "target": {"type": "string"},
            "lane_id": {"type": "string"},
            "weight": {"type": "number"},
            "eps": {"type": "number"},
        },
        "additionalProperties": True,
    },
    "point_towards": {
        "type": "object",
        "required": ["type", "id", "src", "dst"],
        "properties": {
            "type": {"const": "point_towards"},
            "id": {"type": "string"},
            "src": {"type": "string"},
            "dst": {"type": "string"},
            "offset_deg": {"type": "number"},
            "tolerance_deg": {"type": "number"},
            "eps_dist": {"type": "number"},
            "weight": {"type": "number"},
            "eps": {"type": "number"},
        },
        "additionalProperties": True,
    },
    "align_with": {
        "type": "object",
        "required": ["type", "id", "a", "b"],
        "properties": {
            "type": {"const": "align_with"},
            "id": {"type": "string"},
            "a": {"type": "string"},
            "b": {"type": "string"},
            "offset_deg": {"type": "number"},
            "tolerance_deg": {"type": "number"},
            "weight": {"type": "number"},
            "eps": {"type": "number"},
        },
        "additionalProperties": True,
    },
    "spacing": {
        "type": "object",
        "required": ["type", "id", "group", "mode"],
        "properties": {
            "type": {"const": "spacing"},
            "id": {"type": "string"},
            "group": {"type": "array", "items": {"type": "string"}},
            "mode": {"type": "string"},
            "params": {"type": "object"},
            "weight": {"type": "number"},
            "eps": {"type": "number"},
        },
        "additionalProperties": True,
    },
}


def validate_constraints_json(constraints: Any) -> Tuple[bool, str]:
    if not isinstance(constraints, list):
        return False, "constraints must be a list"
    for c in constraints:
        if not isinstance(c, dict):
            return False, "constraint must be an object"
        for bad_key in ("yaw", "yaw_deg", "yaw_rad", "heading"):
            if bad_key in c:
                return False, f"forbidden field '{bad_key}': do not output absolute yaw"
        t = c.get("type")
        if t not in ALLOWED_CONSTRAINT_TYPES:
            return False, f"unknown constraint type: {t}"
        schema = TRAFFIC_DSL_SCHEMAS.get(t)
        if schema is None:
            return False, f"missing schema for type: {t}"
        for req in schema.get("required", []):
            if req not in c:
                return False, f"missing required field {req} for type {t}"

        if t in ("point_towards", "align_with"):
            off = c.get("offset_deg", 0)
            tol = c.get("tolerance_deg", 30)
            try:
                off_i = int(round(float(off)))
            except Exception:
                return False, f"invalid offset_deg for type {t}"
            try:
                tol_i = int(round(float(tol)))
            except Exception:
                return False, f"invalid tolerance_deg for type {t}"
            if off_i not in {0, 90, 180, -90}:
                return False, f"offset_deg must be one of {{0,90,180,-90}} for type {t}"
            if tol_i not in {15, 30, 45}:
                return False, f"tolerance_deg must be one of {{15,30,45}} for type {t}"
    return True, "ok"


def make_fixed_local_grid(nx: int, nz: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    nx = int(nx)
    nz = int(nz)
    xs = torch.linspace(-0.45, 0.45, nx, device=device, dtype=dtype)
    zs = torch.linspace(-0.45, 0.45, nz, device=device, dtype=dtype)
    gx, gz = torch.meshgrid(xs, zs, indexing="ij")
    return torch.stack([gx.reshape(-1), gz.reshape(-1)], dim=-1)


def build_local_points(base_grid: torch.Tensor, w: torch.Tensor, l: torch.Tensor) -> torch.Tensor:
    if base_grid.ndim != 2 or base_grid.shape[-1] != 2:
        raise ValueError("base_grid must be (P,2)")
    scale = torch.stack([w, l], dim=-1)
    return base_grid[None, :, :].expand(int(w.shape[0]), int(base_grid.shape[0]), 2) * scale[:, None, :]


def transform_points(x: torch.Tensor, z: torch.Tensor, yaw: torch.Tensor, local_points: torch.Tensor) -> torch.Tensor:
    s = torch.sin(yaw)[:, None]
    c = torch.cos(yaw)[:, None]
    lx = local_points[..., 0]
    lz = local_points[..., 1]
    wx = x[:, None] + lx * c - lz * s
    wz = z[:, None] + lx * s + lz * c
    return torch.stack([wx, wz], dim=-1)


def points_to_grid(
    points_xz: torch.Tensor,
    *,
    width: int,
    height: int,
    resolution: float,
    origin_x: float,
    origin_z: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    H = float(height)
    W = float(width)
    res = float(resolution)
    ox = float(origin_x)
    oz = float(origin_z)

    xw = points_xz[..., 0]
    zw = points_xz[..., 1]

    px = (xw - (ox - 0.5 * W * res)) / res
    py = (zw - (oz - 0.5 * H * res)) / res

    gx = (px / (W - 1.0)) * 2.0 - 1.0
    gy = (py / (H - 1.0)) * 2.0 - 1.0
    gy = -gy

    grid = torch.stack([gx, gy], dim=-1)
    oob = (gx < -1.0) | (gx > 1.0) | (gy < -1.0) | (gy > 1.0)
    return grid, oob


def grid_sample_flat(field: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    N = int(grid.shape[0])
    P = int(grid.shape[1])
    grid_flat = grid.reshape(1, N * P, 1, 2)
    out = torch.nn.functional.grid_sample(field, grid_flat, mode="bilinear", padding_mode="border", align_corners=True)
    return out.reshape(1, 1, N, P)[0, 0]


def rect_sdf(points_xz: torch.Tensor, *, cx: float, cz: float, half_w: float, half_l: float, yaw: float) -> torch.Tensor:
    dx = points_xz[..., 0] - float(cx)
    dz = points_xz[..., 1] - float(cz)
    ca = math.cos(-float(yaw))
    sa = math.sin(-float(yaw))
    lx = dx * ca - dz * sa
    lz = dx * sa + dz * ca
    qx = torch.abs(lx) - float(half_w)
    qz = torch.abs(lz) - float(half_l)
    outside = torch.linalg.vector_norm(torch.stack([qx.relu(), qz.relu()]), dim=0)
    inside = torch.clamp(torch.maximum(qx, qz), max=0.0)
    return outside + inside


def _wrap_to_pi(x: torch.Tensor) -> torch.Tensor:
    return (x + math.pi) % (2 * math.pi) - math.pi


def compute_constraint_losses(
    constraints: List[Dict[str, Any]],
    *,
    x: torch.Tensor,
    z: torch.Tensor,
    yaw: torch.Tensor,
    w: torch.Tensor,
    l: torch.Tensor,
    agent_index: Dict[str, int],
    semantic_sdf: Dict[str, torch.Tensor],
    semantic_meta: Dict[str, float],
    local_points: torch.Tensor,
    lane_yaw_map: Optional[Dict[str, float]] = None,
    ego_corridor: Optional[Dict[str, Any]] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], float, Dict[str, Dict[str, Any]]]:
    lane_yaw_map = lane_yaw_map or {}

    points = transform_points(x, z, yaw, local_points)
    grid, oob = points_to_grid(
        points,
        width=int(semantic_meta["width"]),
        height=int(semantic_meta["height"]),
        resolution=float(semantic_meta["resolution"]),
        origin_x=float(semantic_meta["origin_x"]),
        origin_z=float(semantic_meta["origin_z"]),
    )
    oob_frac = float(oob.to(dtype=torch.float32).mean().detach().cpu().item())

    total = torch.tensor(0.0, device=x.device)
    per: Dict[str, torch.Tensor] = {}
    details: Dict[str, Dict[str, Any]] = {}

    def _rot2(v: torch.Tensor, deg: float) -> torch.Tensor:
        r = float(deg) * (math.pi / 180.0)
        c = float(math.cos(r))
        s = float(math.sin(r))
        vx = v[..., 0]
        vz = v[..., 1]
        return torch.stack([vx * c - vz * s, vx * s + vz * c], dim=-1)

    def _forward(y: torch.Tensor) -> torch.Tensor:
        return torch.stack([-torch.sin(y), torch.cos(y)], dim=-1)

    for c in constraints:
        cid = str(c.get("id"))
        t = str(c.get("type"))
        weight = float(c.get("weight", 1.0))

        if t == "in_region":
            target = str(c.get("target"))
            rid = str(c.get("region_id"))
            idx = agent_index.get(target)
            sdf = semantic_sdf.get(rid)
            if idx is None or sdf is None:
                loss_r = torch.tensor(0.0, device=x.device)
            else:
                d = grid_sample_flat(sdf, grid[idx : idx + 1])
                loss_r = torch.mean(torch.clamp(d, min=0.0))

        elif t == "keep_clear":
            rid = str(c.get("region_id"))
            margin = float(c.get("margin", 0.5))
            targets = c.get("targets")
            if isinstance(targets, list):
                idxs = [agent_index.get(str(tid)) for tid in targets]
                idxs = [ii for ii in idxs if ii is not None]
            else:
                idxs = list(agent_index.values())

            if rid == "ego_corridor" and isinstance(ego_corridor, dict):
                cx = float(ego_corridor.get("cx", 0.0))
                cz = float(ego_corridor.get("cz", 0.0))
                half_w = float(ego_corridor.get("half_w", 1.6))
                half_l = float(ego_corridor.get("half_l", 12.0))
                cyaw = float(ego_corridor.get("yaw", 0.0))
                if idxs:
                    sdf_vals = rect_sdf(points[idxs], cx=cx, cz=cz, half_w=half_w, half_l=half_l, yaw=cyaw)
                    loss_r = torch.mean(torch.clamp(margin - sdf_vals, min=0.0))
                else:
                    loss_r = torch.tensor(0.0, device=x.device)
            else:
                sdf = semantic_sdf.get(rid)
                if (not idxs) or sdf is None:
                    loss_r = torch.tensor(0.0, device=x.device)
                else:
                    d = grid_sample_flat(sdf, grid[idxs])
                    loss_r = torch.mean(torch.clamp(margin - d, min=0.0))

        elif t == "near_edge":
            target = str(c.get("target"))
            eid = str(c.get("edge_id"))
            rr = c.get("offset_range")
            dmin = float(rr[0]) if isinstance(rr, (list, tuple)) and len(rr) >= 2 else 0.2
            dmax = float(rr[1]) if isinstance(rr, (list, tuple)) and len(rr) >= 2 else 1.0
            idx = agent_index.get(target)
            sdf = semantic_sdf.get(eid)
            if idx is None or sdf is None:
                loss_r = torch.tensor(0.0, device=x.device)
            else:
                d = grid_sample_flat(sdf, grid[idx : idx + 1])
                loss_r = torch.mean(torch.clamp(dmin - d, min=0.0) + torch.clamp(d - dmax, min=0.0))

        elif t == "align_with_lane":
            target = str(c.get("target"))
            lid = str(c.get("lane_id"))
            idx = agent_index.get(target)
            ref = lane_yaw_map.get(lid)
            if idx is None or ref is None:
                loss_r = torch.tensor(0.0, device=x.device)
            else:
                dy = _wrap_to_pi(yaw[idx] - float(ref))
                loss_r = 1.0 - torch.cos(dy)

        elif t == "point_towards":
            src = str(c.get("src"))
            dst = str(c.get("dst"))
            idx_s = agent_index.get(src)
            idx_d = agent_index.get(dst)
            try:
                offset_deg = float(c.get("offset_deg", 0.0))
            except Exception:
                offset_deg = 0.0
            try:
                tol_deg = float(c.get("tolerance_deg", 30.0))
            except Exception:
                tol_deg = 30.0
            try:
                eps_dist = float(c.get("eps_dist", 0.5))
            except Exception:
                eps_dist = 0.5

            if idx_s is None or idx_d is None:
                loss_r = torch.tensor(0.0, device=x.device)
                details[cid] = {
                    "type": t,
                    "src": src,
                    "dst": dst,
                    "offset_deg": float(offset_deg),
                    "tolerance_deg": float(tol_deg),
                    "valid": False,
                }
            else:
                dx = x[idx_d] - x[idx_s]
                dz = z[idx_d] - z[idx_s]
                dist = torch.sqrt(dx * dx + dz * dz + 1e-12)
                mask = (dist >= float(eps_dist)).to(dtype=torch.float32)
                dist_safe = torch.clamp(dist, min=float(eps_dist))
                v = torch.stack([dx, dz], dim=-1) / dist_safe
                v = _rot2(v, float(offset_deg))
                u = _forward(yaw[idx_s])
                cos_sim = torch.sum(u * v)
                cos_sim = torch.where(mask > 0.5, cos_sim, torch.tensor(1.0, device=x.device))
                cos_tol = float(math.cos(float(tol_deg) * (math.pi / 180.0)))
                margin = torch.tensor(cos_tol, device=x.device)
                loss_r = (torch.clamp(margin - cos_sim, min=0.0) ** 2) * mask
                details[cid] = {
                    "type": t,
                    "src": src,
                    "dst": dst,
                    "offset_deg": float(offset_deg),
                    "tolerance_deg": float(tol_deg),
                    "cos_sim": cos_sim,
                    "valid": bool(mask.detach().cpu().item() > 0.5),
                }

        elif t == "align_with":
            a = str(c.get("a"))
            b = str(c.get("b"))
            idx_a = agent_index.get(a)
            idx_b = agent_index.get(b)
            try:
                offset_deg = float(c.get("offset_deg", 0.0))
            except Exception:
                offset_deg = 0.0
            try:
                tol_deg = float(c.get("tolerance_deg", 30.0))
            except Exception:
                tol_deg = 30.0

            if idx_a is None or idx_b is None:
                loss_r = torch.tensor(0.0, device=x.device)
                details[cid] = {
                    "type": t,
                    "a": a,
                    "b": b,
                    "offset_deg": float(offset_deg),
                    "tolerance_deg": float(tol_deg),
                    "valid": False,
                }
            else:
                ua = _forward(yaw[idx_a])
                vb = _rot2(_forward(yaw[idx_b]), float(offset_deg))
                cos_sim = torch.sum(ua * vb)
                cos_tol = float(math.cos(float(tol_deg) * (math.pi / 180.0)))
                margin = torch.tensor(cos_tol, device=x.device)
                loss_r = torch.clamp(margin - cos_sim, min=0.0) ** 2
                details[cid] = {
                    "type": t,
                    "a": a,
                    "b": b,
                    "offset_deg": float(offset_deg),
                    "tolerance_deg": float(tol_deg),
                    "cos_sim": cos_sim,
                    "valid": True,
                }

        elif t == "spacing":
            group = c.get("group")
            mode = str(c.get("mode"))
            params_any = c.get("params")
            if isinstance(params_any, dict):
                params = params_any
            elif isinstance(params_any, (int, float)) and mode == "min_dist":
                params = {"min_dist": float(params_any)}
            else:
                params = {}
            if not isinstance(group, list) or len(group) < 2:
                loss_r = torch.tensor(0.0, device=x.device)
            else:
                idxs = [agent_index.get(str(tid)) for tid in group]
                idxs = [ii for ii in idxs if ii is not None]
                if len(idxs) < 2:
                    loss_r = torch.tensor(0.0, device=x.device)
                else:
                    xs = x[idxs]
                    zs = z[idxs]
                    dx = xs[:, None] - xs[None, :]
                    dz = zs[:, None] - zs[None, :]
                    dist = torch.sqrt(dx * dx + dz * dz + 1e-6)
                    if mode == "min_dist":
                        md = float(params.get("min_dist", 3.0))
                        m = torch.triu(torch.ones_like(dist), diagonal=1)
                        loss_r = torch.sum(torch.clamp(md - dist, min=0.0) * m) / (torch.sum(m) + 1e-6)
                    else:
                        sigma = float(params.get("sigma", 3.0))
                        m = torch.triu(torch.ones_like(dist), diagonal=1)
                        loss_r = torch.sum(torch.exp(-dist / max(1e-6, sigma)) * m) / (torch.sum(m) + 1e-6)

        else:
            loss_r = torch.tensor(0.0, device=x.device)

        per[cid] = loss_r
        total = total + float(weight) * loss_r

    return total, per, oob_frac, details
