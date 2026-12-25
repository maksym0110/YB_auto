"""(v0.7 R10-C) Environment-aware collision diagnostics over every frame of a scene plan (validate_plan output).

Geometry: the L2 outline points of every rigid part (`Model.hull_points`, the solver's own outline) against
  - every solid environment part of the character's shot (box, tapered box, cylinder, sphere / ellipsoid; planes
    and empties have no volume), by the primitive's own shape in its local frame;
  - every part of every other character in the same shot (the part's box; the head as its sphere).
Depth = how far the deepest outline point lies inside the other volume (metres, > 0 inside).

Classes (per character, part, object and frame):
  intended_contact      the part is the proxy part of a contact enforced on that frame with that object (or a foot
                        on the floor of a standing / walking character) and the depth is within the tolerance
  numerical_tolerance   0 < depth <= tolerance (default 5 mm: R9's provisional diagnostic value, not an official rule)
  penetration           depth > tolerance (also for an intended contact that goes too deep)
Events group consecutive frames of one (character, part, object, class). Nothing is changed or hidden.
"""
from __future__ import annotations

import math

from . import kinematics as K
from .basemodel import PARTS

SCHEMA = "yb.collision-report/1"
TOLERANCE_M = 0.005
SOLID_TYPES = ("box", "tapered_box", "cylinder", "sphere")


_SAMPLES: dict = {}


def sample_points(model: K.Model, part: str, spacing: float = 0.03) -> list:
    """Points of a rigid part in its local frame for volume tests: the outline (hull) vertices plus a grid on every
    face of the part's box (the head: points on its sphere). Vertices alone miss a thin object crossing the middle
    of a part. Cached per model geometry."""
    key = (id(model), model.scale, part, spacing)
    if key in _SAMPLES:
        return _SAMPLES[key]
    lo, hi = model.bbox[part]
    pts = [tuple(q) for q in model.hull[part]]
    if part == "head":
        c = tuple((a + b) / 2.0 for a, b in zip(lo, hi))
        r = model.head_radius
        n = 8
        for i in range(1, n):
            th = math.pi * i / n
            for j in range(2 * n):
                ph = math.pi * j / n
                pts.append((c[0] + r * math.sin(th) * math.cos(ph), c[1] + r * math.cos(th),
                            c[2] + r * math.sin(th) * math.sin(ph)))
    else:
        steps = [max(2, int(math.ceil((hi[i] - lo[i]) / spacing)) + 1) for i in range(3)]
        axes = [[lo[i] + (hi[i] - lo[i]) * k / (steps[i] - 1) for k in range(steps[i])] for i in range(3)]
        seen = set(pts)
        for i in range(3):
            for v in (lo[i], hi[i]):
                a, b = [k for k in range(3) if k != i]
                for x in axes[a]:
                    for y in axes[b]:
                        q = [0.0, 0.0, 0.0]
                        q[i], q[a], q[b] = v, x, y
                        q = tuple(q)
                        if q not in seen:
                            seen.add(q)
                            pts.append(q)
    _SAMPLES[key] = pts
    return pts


def depth_local(item: dict, q) -> float:
    """Signed depth of a point (in the primitive's local frame) inside the primitive; > 0 inside."""
    t = item["type"]
    if t in ("box", "tapered_box"):
        sx, sy, sz = (s / 2.0 for s in item["size"])
        if t == "tapered_box":
            f = min(1.0, max(0.0, (q[2] + sz) / (2 * sz)))
            ts = item.get("top_scale") or [1.0, 1.0]
            sx, sy = sx * (1.0 + (ts[0] - 1.0) * f), sy * (1.0 + (ts[1] - 1.0) * f)
        return min(sx - abs(q[0]), sy - abs(q[1]), sz - abs(q[2]))
    if t == "cylinder":
        return min(item["radius"] - math.hypot(q[0], q[1]), item["height"] / 2.0 - abs(q[2]))
    if t == "sphere":
        r = [s / 2.0 for s in item["size"]] if item.get("size") else [item["radius"]] * 3
        v = math.sqrt(sum((q[i] / r[i]) ** 2 for i in range(3)))
        return (1.0 - v) * min(r)
    return -math.inf


def shot_solids(plan: dict) -> dict:
    """{shot id: [(item, inverse world transform, group name)]}: solid environment parts under each shot's groups."""
    from .envplace import world_transform
    items = plan.get("environment") or []
    by = {e["name"]: e for e in items}

    def top(e):
        seen = 0
        while e.get("parent") and e["parent"] in by and seen < 64:
            e = by[e["parent"]]
            seen += 1
        return e["name"]

    def group(e):                       # the object directly under the shot group (e.g. B_ContactObject)
        chain = [e["name"]]
        while e.get("parent") and e["parent"] in by:
            e = by[e["parent"]]
            chain.append(e["name"])
        return chain[-2] if len(chain) >= 2 else chain[0]

    out = {}
    for s in plan.get("shots") or []:
        roots = set(s.get("environment") or [])
        out[s["id"]] = [(e, K.inverse(world_transform(e, by)), group(e)) for e in items
                        if e.get("type") in SOLID_TYPES and (not roots or top(e) in roots)]
    return out


def _part_volume(model: K.Model, part: str):
    lo, hi = model.bbox[part]
    if part == "head":
        return ("sphere", model.head_radius, tuple((a + b) / 2.0 for a, b in zip(lo, hi)))
    return ("box", lo, hi)


def _depth_in_part(vol, q) -> float:
    if vol[0] == "sphere":
        return vol[1] - math.dist(q, vol[2])
    lo, hi = vol[1], vol[2]
    return min(min(q[i] - lo[i], hi[i] - q[i]) for i in range(3))


def _intended(contacts, root, part, group, obj, f):
    for c in contacts:
        if (c["character"] == root and c["proxy"]["part"] == part and c["frames"][0] <= f <= c["frames"][1]
                and (c["object"] == obj or c["object"].split("__")[0] == group)):
            return c["id"]
    return None


_ENV_SAMPLES: dict = {}
SMALL_SOLID_M = 0.6          # solids up to this bounding radius are also sampled (thin rails, bottles, posts)


def env_sample_points(item: dict, spacing: float = 0.02) -> list:
    """Local points on the faces of a small box-like solid (box / tapered box by its box, cylinder / sphere by their
    bounding box, kept only where inside or on the shape): the reverse test that finds a thin object crossing a part
    between the part's own sample points."""
    key = (item["name"], item["type"], tuple(item.get("size") or ()), item.get("radius"), item.get("height"), spacing)
    if key in _ENV_SAMPLES:
        return _ENV_SAMPLES[key]
    t = item["type"]
    if t in ("box", "tapered_box"):
        h = [x / 2.0 for x in item["size"]]
    elif t == "cylinder":
        h = [item["radius"], item["radius"], item["height"] / 2.0]
    else:
        h = [x / 2.0 for x in item["size"]] if item.get("size") else [item["radius"]] * 3
    steps = [max(2, int(math.ceil(2 * h[i] / spacing)) + 1) for i in range(3)]
    axes = [[-h[i] + 2 * h[i] * k / (steps[i] - 1) for k in range(steps[i])] for i in range(3)]
    pts = []
    for i in range(3):
        for v in (-h[i], h[i]):
            a, b = [k for k in range(3) if k != i]
            for x in axes[a]:
                for y in axes[b]:
                    q = [0.0, 0.0, 0.0]
                    q[i], q[a], q[b] = v, x, y
                    if t == "sphere":
                        # (v0.7 R12) project the box-face point radially onto the ellipsoid: before R12 only the
                        # box's tangent points were kept, and none when the grid missed the face centres (an empty
                        # list, which crashed the reverse test)
                        n_ = math.sqrt(sum((q[k] / h[k]) ** 2 for k in range(3)))
                        if n_ <= 0.0:
                            continue
                        q = [q[k] / n_ for k in range(3)]
                    elif t == "cylinder" and depth_local(item, q) < -1e-9:
                        continue
                    pts.append(tuple(round(c, 9) for c in q) if t == "sphere" else tuple(q))
    if t == "sphere":
        pts = list(dict.fromkeys(pts))
    _ENV_SAMPLES[key] = pts
    return pts


def _radius(item) -> float:
    t = item["type"]
    if t in ("box", "tapered_box"):
        ts = item.get("top_scale") or [1.0, 1.0]
        sx, sy, sz = (s / 2.0 for s in item["size"])
        return math.sqrt((sx * max(1.0, ts[0])) ** 2 + (sy * max(1.0, ts[1])) ** 2 + sz ** 2)
    if t == "cylinder":
        return math.hypot(item["radius"], item["height"] / 2.0)
    if t == "sphere":
        return max(item["size"]) / 2.0 if item.get("size") else item["radius"]
    return 0.0


def check(plan: dict, spec: dict, *, contacts: list | None = None, tolerance_m: float = TOLERANCE_M,
          frame_start: int = 1, characters: bool = True, frames=None, spacing: float = 0.03) -> dict:
    """Collision report of a plan. `contacts`: resolved contact entries (contacts.resolve) or contact-document
    entries ({id, character, proxy, object, frames}) whose frames are SOURCE frames."""
    from .sceneplan import one_shot
    plan = one_shot(plan)                     # (v0.8 R4A) a plan without a shot list was read as 0 frames, without a word
    chars = {c["root"]: c for c in plan["characters"]}
    models = {r: K.model_for(spec, c) for r, c in chars.items()}
    solids = shot_solids(plan)
    contacts = [dict(c, id=c.get("id") or c.get("contact_id")) for c in (contacts or [])]
    hits = {}                                 # (root, part, object, class) -> {frame: depth}
    touched = {}
    for s in plan.get("shots") or []:
        lo, hi = s["frames"]
        roots = [r for r in s.get("characters") or [] if r in chars]
        floorish = {e["name"] for e, _, g in solids.get(s["id"], []) if "floor" in e["name"].lower()}
        here = [(e, inv, g, K.inverse(inv)[1], _radius(e)) for e, inv, g in solids.get(s["id"], [])]
        for f in range(lo, hi + 1):
            src = f - frame_start
            if frames is not None and src not in frames:
                continue
            worlds = {r: K.character_pose(chars[r], f, models[r]) for r in roots}
            pts = {r: {p: [K.apply(worlds[r][p], q) for q in sample_points(models[r], p, spacing)] for p in PARTS}
                   for r in roots}
            for r in roots:
                post = (chars[r].get("posture") or "")
                for p in PARTS:
                    cen = [sum(c[i] for c in pts[r][p]) / len(pts[r][p]) for i in range(3)]
                    rad = max(math.dist(cen, c) for c in pts[r][p])
                    for e, inv, g, ec, er in here:
                        if math.dist(cen, ec) > rad + er + tolerance_m:
                            continue
                        d = max(depth_local(e, K.apply(inv, q)) for q in pts[r][p])
                        if er <= SMALL_SOLID_M and env_sample_points(e):   # the reverse test for thin / small solids
                            tf_e = K.inverse(inv)
                            vol, pinv = _part_volume(models[r], p), K.inverse(worlds[r][p])
                            d = max(d, max(_depth_in_part(vol, K.apply(pinv, K.apply(tf_e, q)))
                                           for q in env_sample_points(e)))
                        if d <= 0.0:
                            if d > -tolerance_m:
                                touched.setdefault((r, p, e["name"]), set()).add(src)
                            continue
                        cid = _intended(contacts, r, p, g, e["name"], src)
                        if cid is None and e["name"] in floorish and p.endswith("_shin") and post != "seated":
                            cid = "floor"
                        cls = ("intended_contact" if cid and d <= tolerance_m else
                               "numerical_tolerance" if d <= tolerance_m else "penetration")
                        rec = hits.setdefault((r, p, e["name"], g, cls, cid), {})
                        rec[src] = max(rec.get(src, 0.0), d)
                if not characters:
                    continue
                inv_parts = {}
                for o in roots:
                    if o == r:
                        continue
                    for op in PARTS:
                        key = (o, op)
                        if key not in inv_parts:
                            inv_parts[key] = (K.inverse(worlds[o][op]), _part_volume(models[o], op))
                        inv, vol = inv_parts[key]
                        for p in PARTS:
                            d = max(_depth_in_part(vol, K.apply(inv, q)) for q in pts[r][p])
                            if d <= 0.0:
                                continue
                            cls = "numerical_tolerance" if d <= tolerance_m else "penetration"
                            rec = hits.setdefault((r, p, f"{o}:{op}", o, cls, None), {})
                            rec[src] = max(rec.get(src, 0.0), d)
    events = []
    for (r, p, obj, g, cls, cid), per in sorted(hits.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        fs = sorted(per)
        runs = []
        for f in fs:
            if runs and f == runs[-1][1] + 1:
                runs[-1][1] = f
            else:
                runs.append([f, f])
        for a, b in runs:
            events.append({"character": r, "part": p, "object": obj, "group": g, "class": cls, "contact": cid,
                           "source_frames": [a, b], "frames": b - a + 1,
                           "max_depth_m": round(max(per[f] for f in range(a, b + 1)), 4),
                           "between_characters": ":" in obj})
    summary = {}
    for ev in events:
        k = ev["class"]
        s_ = summary.setdefault(k, {"events": 0, "frames": set(), "max_depth_m": 0.0})
        s_["events"] += 1
        s_["frames"].update(range(ev["source_frames"][0], ev["source_frames"][1] + 1))
        s_["max_depth_m"] = max(s_["max_depth_m"], ev["max_depth_m"])
    pen = [e for e in events if e["class"] == "penetration"]
    return {"schema": SCHEMA, "tolerance_m": tolerance_m,
            "tolerance_note": "provisional diagnostic value (R9), not an official workbench rule",
            "summary": {k: {"events": v["events"], "frames": len(v["frames"]), "max_depth_m": round(v["max_depth_m"], 4)}
                        for k, v in sorted(summary.items())},
            "penetrations": len(pen), "max_penetration_m": round(max((e["max_depth_m"] for e in pen), default=0.0), 4),
            "events": events,
            "touching": [{"character": r, "part": p, "object": o, "frames": len(v)} for (r, p, o), v in
                         sorted(touched.items())]}
