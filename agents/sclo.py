"""LATTE Sec. 3.3. Adam refinement of the Layout Agent's complete proposal."""
import math

from scipy.ndimage import distance_transform_edt
import torch

from agents import traffic_dsl as dsl
from agents.obb import _corners_xy, _loss_in_boundary, _yaw_from_sc
from agents.surface import META, RES
from agents.scene_trials import validate
from agents.heading import offset, wrap


def collision(x, z, yaw, w, l):
    """Vectorized four-axis SAT penetration, including a fixed ego rectangle."""
    def extend(t, v):
        return torch.cat([t, t.new_tensor([v])])
    centers = torch.stack([extend(x, 0), extend(z, 10)], 1)
    half = torch.stack([extend(w, 1.6), extend(l, 3.)], 1) / 2
    a = extend(yaw, 0)
    u = torch.stack([a.cos(), a.sin()], 1)
    axes = torch.stack([u, torch.stack([-a.sin(), a.cos()], 1)], 1)
    i, j = torch.triu_indices(len(a), len(a), 1)
    dirs = torch.cat([axes[i], axes[j]], 1)

    def radius(ids):
        return ((dirs @ axes[ids].transpose(1, 2)).abs() * half[ids, None]).sum(-1)

    sep = ((centers[j] - centers[i])[:, None] * dirs).sum(-1).abs()
    depth = (radius(i) + radius(j) + .03 - sep).amin(1).relu()
    return depth.square().sum()


def fields(surface):
    result, sdf = {}, {}
    for name, p in zip(("road", "sidewalk"), surface):
        mask = p >= .5
        if not mask.any():
            continue
        result[name] = torch.tensor(p, dtype=torch.float32)[None, None]
        distances = distance_transform_edt(~mask) - distance_transform_edt(mask)
        sdf[name] = torch.tensor(distances * RES, dtype=torch.float32)[None, None]
    # The original Waymo preset has no dedicated parking channel.
    if "road" in result:
        result["parking"], sdf["parking"] = result["road"], sdf["road"]
    return result, sdf


def check_rules(rules, ids, known):
    if not isinstance(rules, list) or len(rules) > 48:
        raise ValueError("Expected up to 48 traffic rules")
    if any(not isinstance(c, dict) or not isinstance(c.get("type"), str) for c in rules):
        raise ValueError("Each DSL rule needs a type")
    ok, reason = dsl.validate_constraints_json(rules)
    if not ok:
        raise ValueError(reason)
    seen = set()
    for rule in rules:
        name = rule["id"]
        if not isinstance(name, str) or not name or name in seen:
            raise ValueError("Duplicate or invalid rule ID")
        seen.add(name)
        keys = [rule[k] for k in ("target", "src", "dst", "a", "b") if k in rule]
        for label in ("group", "targets"):
            if label in rule:
                values = rule[label]
                if (not isinstance(values, list) or len(values) < (2 if label == "group" else 1)
                        or not all(isinstance(v, str) for v in values) or len(set(values)) != len(values)):
                    raise ValueError("Invalid DSL target list")
                keys.extend(values)
        if any(not isinstance(k, str) or k not in ids for k in keys):
            raise ValueError("Unknown object in relation")
        for key in ("region_id", "edge_id"):
            allowed = set(known)
            if rule["type"] == "keep_clear":
                allowed.add("ego_corridor")
            if key in rule and (not isinstance(rule[key], str) or rule[key] not in allowed):
                raise ValueError("Unknown reference surface")
        if rule.get("lane_id", "forward") != "forward":
            raise ValueError("Only the forward lane is defined")
        if rule.get("mode", "min_dist") not in ("min_dist", "repel"):
            raise ValueError("Unknown spacing mode")
        weight = rule.get("weight", 1.)
        if type(weight) not in (int, float) or not 0 < weight <= 100:
            raise ValueError("Invalid rule weight")
        params = rule.get("params", {})
        if not isinstance(params, dict):
            raise ValueError("Expected a spacing parameter object")
        if rule["type"] == "spacing":
            key = "min_dist" if rule["mode"] == "min_dist" else "sigma"
            if set(params) - {key} or (key in params and (
                    type(params[key]) not in (int, float) or not 0 < params[key] <= 100)):
                raise ValueError(f"Use params.{key} in (0, 100] for {rule['mode']}")
        if (rule.get("a") == rule.get("b") and "a" in rule or
                rule.get("src") == rule.get("dst") and "src" in rule):
            raise ValueError("A direction rule needs distinct objects")
        offsets = rule.get("offset_range", [0., 1.])
        if not isinstance(offsets, list) or len(offsets) != 2:
            raise ValueError("Expected a pair of edge offsets")
        numbers = [*offsets, *params.values(), rule.get("margin", 0), rule.get("eps_dist", .5)]
        if not all(type(v) in (float, int) and 0 <= v <= 100 and math.isfinite(v) for v in numbers):
            raise ValueError("Invalid relation distance")
        if offsets[0] > offsets[1] or rule.get("eps_dist", .5) <= 0:
            raise ValueError("Invalid distance bounds")


def refine(objects, bank, surface, regions, rules, steps=200, *, facings=None, max_shift_m=None):
    _, sizes = validate(objects, bank, initial=True)
    if len(objects) != len(regions) or not 1 <= steps <= 500:
        raise ValueError("Invalid object count or iteration limit")
    ids = {f"o{i+1}": i for i in range(len(objects))}
    prob, sdf = fields(surface)
    if any(k not in prob for k in regions):
        raise ValueError("Missing semantic surface for requested region")
    check_rules(rules, ids, sdf)
    if facings is None:
        from agents.team import bundled
        facings = {k: v["facing"] for k, v in bundled()[1].items()}
    deltas = [offset(facings.get(o["asset_key"])) for o in objects]
    needs = {"point_towards": ("src",), "align_with": ("a", "b"),
             "align_with_lane": ("target",)}
    for rule in rules:
        for key in needs.get(rule["type"], ()):
            if deltas[ids[rule[key]]] is None:
                raise ValueError(f"{rule[key]} has no calibrated direction. Omit its direction rule.")
    offsets = torch.tensor([d or 0. for d in deltas], dtype=torch.float32)
    w, l, _ = torch.tensor(sizes, dtype=torch.float32).T
    local = dsl.build_local_points(dsl.make_fixed_local_grid(5, 5, w.device, w.dtype), w, l)
    seed = torch.tensor([[o[k] for k in ("x", "z", "yaw")] for o in objects], dtype=w.dtype)
    origins = seed[:, :2].clone()
    if max_shift_m is not None and (type(max_shift_m) not in (int, float)
                                    or not 0 <= max_shift_m <= 50):
        raise ValueError("max_shift_m must be in [0, 50]")
    # Coincident boxes have no separation gradient at zero displacement.
    # Break only exact ties, deterministically, without moving other proposals.
    groups = {}
    for i, o in enumerate(objects):
        groups.setdefault((o["x"], o["z"]), []).append(i)
    for group in groups.values():
        if len(group) > 1:
            jitter = torch.linspace(-.002, .002, len(group))
            seed[group, 0] += jitter
            seed[group, 1] += jitter
    x, z, angle = seed.T.clone().unbind()
    x, z = x.clone().requires_grad_(), z.clone().requires_grad_()

    @torch.no_grad()
    def project_positions():
        if max_shift_m is not None:
            delta = torch.stack((x, z), 1) - origins
            ratio = (max_shift_m / delta.norm(dim=1, keepdim=True).clamp_min(1e-8)).clamp_max(1.)
            bounded = origins + delta * ratio
            x.copy_(bounded[:, 0])
            z.copy_(bounded[:, 1])
        z.clamp_(12., 65.)
        x.clamp_(-14., 14.)

    project_positions()
    sc = torch.stack([angle.sin(), angle.cos()], 1).requires_grad_()
    opt = torch.optim.Adam([x, z, sc], lr=.05)
    best = None
    for step in range(steps + 1):
        yaw = _yaw_from_sc(sc)
        corners = _corners_xy(x, z, yaw, w, l)
        bound, violation = _loss_in_boundary(corners, (-14, 14, 11.5, 65))
        overlap = collision(x, z, yaw, w, l)
        grid, _ = dsl.points_to_grid(dsl.transform_points(x, z, yaw, local), **META)
        coverage = torch.stack([dsl.grid_sample_flat(prob[r], grid[i:i+1]).mean()
                                for i, r in enumerate(regions)])
        semantic = (1 - coverage).sum()
        # Supply an inward gradient in flat, unsupported cells of the probability map.
        distance = sum(dsl.grid_sample_flat(sdf[r], grid[i:i+1]).relu().mean()
                       for i, r in enumerate(regions))
        relation, per, _, _ = dsl.compute_constraint_losses(
            rules, x=x, z=z, yaw=yaw, headings=yaw + offsets, w=w, l=l,
            agent_index=ids, semantic_sdf=sdf,
            semantic_meta=META, local_points=local, lane_yaw_map={"forward": 0.},
            ego_corridor=dict(cx=0., cz=22., half_w=1.3, half_l=12.))
        loss = 10*bound + 5*overlap + 10*semantic + 5*relation + distance
        if not torch.isfinite(loss):
            raise ValueError("Non-finite layout cost")
        cost = float(loss.detach())
        if step == 0:
            initial = cost
        if best is None or cost < best["cost"]:
            poses = torch.stack([x, z, yaw], 1).detach().tolist()
            best = dict(cost=cost, iteration=step, initial_cost=initial,
                        boundary=float(violation), collision=float(overlap.detach()),
                        coverage=coverage.detach().tolist(), region=regions,
                        rules={k: float(v.detach()) for k, v in per.items()})
            result = [dict(o, x=a, z=b, yaw=c) for o, (a, b, c) in zip(objects, poses)]
        if step == steps or cost < 1e-6:
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            sc[:] = torch.nn.functional.normalize(sc, dim=1)
            project_positions()
    if best["boundary"] > .001 or min(best["coverage"]) < .5:
        raise ValueError(f"Outside target region after refinement: {best}")
    validate(result, bank)
    best["shift_m"] = [math.hypot(a["x"]-b["x"], a["z"]-b["z"]) for a, b in zip(result, objects)]
    best["heading_rad"] = {key: wrap(result[i]["yaw"] + deltas[i])
                           for key, i in ids.items() if deltas[i] is not None}
    return result, best
