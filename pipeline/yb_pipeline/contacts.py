"""(v0.7 R10-A) Character-to-object contact constraints: spec, resolution against a plan's environment, evaluation.

A contact document (`yb.contact-constraints/1`) names, per contact:
    character + proxy      a point of a rigid L2 part: the part's distal end ("end"), the lowest point of its distal
                           section ("end_underside"), or a VIRTUAL tip beyond the end ("tip", `tip_m` metres along
                           the part; e.g. a hand-tip proxy beyond the forearm). The supplied character geometry is
                           never changed: a proxy is only a point computed from the part's transform
    object + surface       an environment box of the plan (`top_front_edge`: origin on the front top edge, axes
                           along the edge, across (+ = onto the top, away from the front face) and up; `top`: the
                           top face's centre, same axes)
    frames, onset, release the source-frame interval in which the contact is ENFORCED; onset / release are the
                           observed first frame with and first frame without contact (metadata + evaluation)
    tolerance              allowed ranges of the proxy in the surface frame: `up_m`, `across_m`, `along_margin_m`
    confidence, status     0 < confidence <= 1 (scales the solver's sigma); observed | assumed | estimated |
                           user_confirmed (a person checked it) | measured
    no_penetration         the whole part must stay out of the object's box (solver term + evaluation)
    manual                 manual corrections: [{frames, exclude | tolerance | confidence, note}] (a person's override;
                           applied in order; `exclude` removes frames from enforcement)

`resolve` turns the document into world-space solver entries (contact type "surface") through one plan's
environment; `corrections` wraps them as a `yb.reconstruction-corrections/1` document (kind "contact"), so a fit or a
partial refit uses them like any other correction and the record stores them. `evaluate` measures a plan against
the resolved contacts on every frame. Nothing here reads an image or changes an environment.
"""
from __future__ import annotations

import math

from . import kinematics as K
from .basemodel import PARTS
from .errors import ValidationError

SCHEMA = "yb.contact-constraints/1"
EVAL_SCHEMA = "yb.contact-evaluation/1"
PROXY_POINTS = ("end", "end_underside", "tip")
SURFACES = ("top_front_edge", "top")
STATUSES = ("observed", "assumed", "estimated", "user_confirmed", "measured")
DEFAULT_TOLERANCE = {"up_m": [0.0, 0.05], "across_m": [-0.05, 0.05], "along_margin_m": 0.0}
DEFAULT_SIGMA_M = 0.01
PENETRATION_TOLERANCE_M = 0.005        # R9's provisional diagnostic tolerance; not an official rule
NUMERIC_TOLERANCE_M = 0.002            # evaluation only: a fitted proxy that sits on a tolerance bound ends up a
                                       # fraction of a millimetre on either side of it (hinge optimum); counted as
                                       # inside. Diagnostic, provisional; not an official rule
DISTAL_FRACTION = 0.25                 # "end_underside": hull points in the distal quarter of the part
# onset / release `transition` frames: the contact is still enforced, but softly (the part may start to lift)
TRANSITION_UP_EXTRA_M = 0.10
TRANSITION_CONFIDENCE_FACTOR = 0.5
LIMB_PARTS = tuple(p for p in PARTS if p not in ("torso", "head"))


# ---------------------------------------------------------------- validation

def _num(problems, where, v, lo, hi):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not lo <= v <= hi:
        problems.append(f"{where}: must be a number in [{lo}, {hi}]")
        return None
    return float(v)


def _range(problems, where, v, lo, hi):
    if not (isinstance(v, list) and len(v) == 2):
        problems.append(f"{where}: must be [low, high]")
        return None
    a, b = _num(problems, f"{where}[0]", v[0], lo, hi), _num(problems, f"{where}[1]", v[1], lo, hi)
    if a is not None and b is not None and a > b:
        problems.append(f"{where}: low > high")
        return None
    return None if a is None or b is None else [a, b]


def _frames(problems, where, v):
    if not (isinstance(v, list) and len(v) == 2 and all(isinstance(x, int) and not isinstance(x, bool) and x >= 0
                                                       for x in v) and v[0] <= v[1]):
        problems.append(f"{where}: must be [first, last] source frames (integers, first <= last)")
        return None
    return [v[0], v[1]]


def validate(doc) -> dict:
    """Validate a contact document; returns a normalised copy (defaults filled). Raises ValidationError listing
    every problem."""
    p = []
    if not isinstance(doc, dict):
        raise ValidationError("Invalid contacts: the document must be an object", code="invalid_contacts")
    allowed = {"schema", "task_id", "author", "note", "contacts", "created_at"}
    for k in doc:
        if k not in allowed:
            p.append(f"{k}: unknown key")
    if doc.get("schema") != SCHEMA:
        p.append(f"schema: must be {SCHEMA!r}")
    for k in ("task_id", "author"):
        if not isinstance(doc.get(k), str) or not doc.get(k).strip():
            p.append(f"{k}: must be a non-empty string")
    items = doc.get("contacts")
    if not isinstance(items, list) or not items:
        p.append("contacts: must be a non-empty list")
        items = []
    out = {"schema": SCHEMA, "task_id": doc.get("task_id"), "author": doc.get("author"), "note": doc.get("note"),
           "contacts": []}
    ids = set()
    keys = {"id", "character", "segment", "proxy", "object", "surface", "frames", "onset", "release", "tolerance",
            "confidence", "status", "no_penetration", "sigma_m", "evidence", "note", "manual"}
    for i, c in enumerate(items):
        w = f"contacts[{i}]"
        if not isinstance(c, dict):
            p.append(f"{w}: must be an object")
            continue
        for k in c:
            if k not in keys:
                p.append(f"{w}.{k}: unknown key")
        for k in ("id", "character", "object", "frames", "status", "proxy"):
            if k not in c:
                p.append(f"{w}.{k}: required")
        cid = c.get("id")
        if not (isinstance(cid, str) and 0 < len(cid) <= 32 and cid.replace("_", "").replace("-", "").isalnum()):
            p.append(f"{w}.id: 1-32 letters, digits, '-' or '_'")
        elif cid in ids:
            p.append(f"{w}.id: {cid!r} is used twice")
        ids.add(cid)
        if not (isinstance(c.get("character"), str) and c["character"].startswith("P") and
                c["character"].endswith("_root")):
            p.append(f"{w}.character: must be a character root (P01_root, ...)")
        if not isinstance(c.get("object"), str) or not c.get("object"):
            p.append(f"{w}.object: must name an environment object of the plan")
        if c.get("status") not in STATUSES:
            p.append(f"{w}.status: must be one of {STATUSES}")
        surface = c.get("surface", "top_front_edge")
        if surface not in SURFACES:
            p.append(f"{w}.surface: must be one of {SURFACES}")
        prx = c.get("proxy") if isinstance(c.get("proxy"), dict) else {}
        if "proxy" in c and not isinstance(c.get("proxy"), dict):
            p.append(f"{w}.proxy: must be an object {{part, point[, tip_m]}}")
        for k in prx:
            if k not in ("part", "point", "tip_m"):
                p.append(f"{w}.proxy.{k}: unknown key")
        if prx.get("part") not in LIMB_PARTS:
            p.append(f"{w}.proxy.part: must be one of {LIMB_PARTS}")
        if prx.get("point") not in PROXY_POINTS:
            p.append(f"{w}.proxy.point: must be one of {PROXY_POINTS}")
        tip = None
        if prx.get("point") == "tip":
            tip = _num(p, f"{w}.proxy.tip_m", prx.get("tip_m"), 0.01, 0.40)
        elif "tip_m" in prx:
            p.append(f"{w}.proxy.tip_m: only for point 'tip'")
        frames = _frames(p, f"{w}.frames", c.get("frames"))
        tol = dict(DEFAULT_TOLERANCE)
        t_in = c.get("tolerance", {})
        if not isinstance(t_in, dict):
            p.append(f"{w}.tolerance: must be an object")
            t_in = {}
        for k in t_in:
            if k not in DEFAULT_TOLERANCE:
                p.append(f"{w}.tolerance.{k}: unknown key")
        if "up_m" in t_in:
            tol["up_m"] = _range(p, f"{w}.tolerance.up_m", t_in["up_m"], -0.5, 0.5)
        if "across_m" in t_in:
            tol["across_m"] = _range(p, f"{w}.tolerance.across_m", t_in["across_m"], -1.0, 1.0)
        if "along_margin_m" in t_in:
            tol["along_margin_m"] = _num(p, f"{w}.tolerance.along_margin_m", t_in["along_margin_m"], -0.5, 0.5)
        conf = _num(p, f"{w}.confidence", c.get("confidence", 1.0), 0.05, 1.0)
        sigma = _num(p, f"{w}.sigma_m", c.get("sigma_m", DEFAULT_SIGMA_M), 0.001, 0.2)
        events = {}
        for ev in ("onset", "release"):
            e = c.get(ev)
            if e is None:
                events[ev] = None
                continue
            if not (isinstance(e, dict) and isinstance(e.get("frame"), int) and not isinstance(e.get("frame"), bool)
                    and e.get("status") in STATUSES and set(e) <= {"frame", "status", "note", "transition"}):
                p.append(f"{w}.{ev}: must be {{frame (source), status{STATUSES}[, transition [first, last]][, note]}}")
                events[ev] = None
                continue
            events[ev] = {"frame": e["frame"], "status": e["status"], "note": e.get("note")}
            if "transition" in e:
                tr = _frames(p, f"{w}.{ev}.transition", e["transition"])
                if tr and frames and (tr[0] < frames[0] or tr[1] > frames[1]):
                    p.append(f"{w}.{ev}.transition: must lie inside the contact interval {frames}")
                elif tr and ev == "release" and tr[1] >= e["frame"]:
                    p.append(f"{w}.release.transition: must end before the release frame")
                elif tr and ev == "onset" and tr[0] < e["frame"]:
                    p.append(f"{w}.onset.transition: must start at or after the onset frame")
                events[ev]["transition"] = tr
        if frames and events.get("onset") and events["onset"]["frame"] > frames[1]:
            p.append(f"{w}.onset: after the contact interval")
        if frames and events.get("release") and events["release"]["frame"] <= frames[0]:
            p.append(f"{w}.release: must come after the first contact frame")
        manual = []
        for j, m in enumerate(c.get("manual") or []):
            ww = f"{w}.manual[{j}]"
            if not isinstance(m, dict):
                p.append(f"{ww}: must be an object")
                continue
            for k in m:
                if k not in ("frames", "exclude", "tolerance", "confidence", "note", "by"):
                    p.append(f"{ww}.{k}: unknown key")
            mf = _frames(p, f"{ww}.frames", m.get("frames"))
            if not isinstance(m.get("note"), str) or not m["note"].strip():
                p.append(f"{ww}.note: a manual correction must say why")
            mm = {"frames": mf, "exclude": bool(m.get("exclude", False)), "note": m.get("note"), "by": m.get("by")}
            if "tolerance" in m:
                mt = m["tolerance"] if isinstance(m["tolerance"], dict) else {}
                mm["tolerance"] = {}
                for k, v in mt.items():
                    if k == "along_margin_m":
                        mm["tolerance"][k] = _num(p, f"{ww}.tolerance.{k}", v, -0.5, 0.5)
                    elif k in ("up_m", "across_m"):
                        mm["tolerance"][k] = _range(p, f"{ww}.tolerance.{k}", v, -1.0, 1.0)
                    else:
                        p.append(f"{ww}.tolerance.{k}: unknown key")
            if "confidence" in m:
                mm["confidence"] = _num(p, f"{ww}.confidence", m["confidence"], 0.05, 1.0)
            if mf and frames and (mf[0] < frames[0] or mf[1] > frames[1]):
                p.append(f"{ww}.frames: outside the contact interval {frames}")
            manual.append(mm)
        npn = c.get("no_penetration", True)
        if not isinstance(npn, bool):
            p.append(f"{w}.no_penetration: must be true or false")
        seg = c.get("segment")
        if seg is not None and not (isinstance(seg, str) and seg.isalpha() and seg.isupper()):
            p.append(f"{w}.segment: a shot segment id (A, B, ...)")
        out["contacts"].append({
            "id": cid, "character": c.get("character"), "segment": seg,
            "proxy": {"part": prx.get("part"), "point": prx.get("point"), **({"tip_m": tip} if tip else {})},
            "object": c.get("object"), "surface": surface, "frames": frames, "onset": events.get("onset"),
            "release": events.get("release"), "tolerance": tol, "confidence": conf, "sigma_m": sigma,
            "status": c.get("status"), "no_penetration": npn, "evidence": c.get("evidence"), "note": c.get("note"),
            "manual": manual})
    if p:
        raise ValidationError("Invalid contacts: " + "; ".join(p), code="invalid_contacts", detail={"problems": p})
    return out


# ---------------------------------------------------------------- geometry

def _sub(a, b):
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _unit(v):
    n = math.sqrt(_dot(v, v)) or 1.0
    return [x / n for x in v]


def _world_tf(item, by):
    from .envplace import world_transform
    return world_transform(item, by)


def surface_frame(item: dict, by: dict, surface: str) -> dict:
    """World frame of a box's contact surface: origin, axes (along, across, up), length along, the solid."""
    if item.get("type") != "box":
        raise ValidationError(f"Contact object {item.get('name')!r} is a {item.get('type')}: contact surfaces are "
                              "defined on boxes", code="invalid_contacts")
    tf = _world_tf(item, by)
    sx, sy, sz = (s / 2.0 for s in item["size"])
    r = tf[0]
    cols = [[r[0], r[3], r[6]], [r[1], r[4], r[7]], [r[2], r[5], r[8]]]     # local x, y, z in world
    ex, ey, ez = (_unit(c) for c in cols)
    if surface == "top_front_edge":
        origin = list(K.apply(tf, (-sx, -sy, sz)))
    else:                                                                  # "top": centre of the top face
        origin = list(K.apply(tf, (-sx, 0.0, sz)))
    centre = list(K.apply(tf, (0.0, 0.0, 0.0)))
    return {"origin": [round(x, 6) for x in origin], "axes": [[round(x, 6) for x in a] for a in (ex, ey, ez)],
            "length_m": round(2 * sx, 6),
            "solid": {"centre": [round(x, 6) for x in centre], "axes": [[round(x, 6) for x in a] for a in (ex, ey, ez)],
                      "half": [round(sx, 6), round(sy, 6), round(sz, 6)]}}


def proxy_local_points(model: K.Model, proxy: dict) -> list:
    """Points of the proxy in the part's local frame (the part's segment runs along local +y)."""
    part = proxy["part"]
    lo, hi = model.bbox[part]
    end = float(hi[1])
    if proxy["point"] == "end":
        return [(0.0, end, 0.0)]
    if proxy["point"] == "tip":
        return [(0.0, end + float(proxy["tip_m"]) * model.scale, 0.0)]
    cut = end - DISTAL_FRACTION * (end - float(lo[1]))
    pts = [tuple(q) for q in model.hull[part] if q[1] >= cut]
    return pts or [tuple(q) for q in model.hull[part]]


def surface_coords(point, entry) -> tuple:
    """(along, across, up) of a world point in a resolved entry's surface frame."""
    d = _sub(point, entry["region"]["origin"])
    ax = entry["region"]["axes"]
    return (_dot(d, ax[0]), _dot(d, ax[1]), _dot(d, ax[2]))


def penetration_depth(point, solid) -> float:
    """Depth of a world point inside an oriented box (> 0 inside, <= 0 outside)."""
    d = _sub(point, solid["centre"])
    return min(solid["half"][i] - abs(_dot(d, solid["axes"][i])) for i in range(3))


def proxy_coords(model: K.Model, world: dict, entry: dict) -> tuple:
    """The proxy point that decides the contact: for several points, the lowest along the surface's up axis."""
    tf = world[entry["proxy"]["part"]]
    best = None
    for q in proxy_local_points(model, entry["proxy"]):
        c = surface_coords(K.apply(tf, q), entry)
        if best is None or c[2] < best[2]:
            best = c
    return best


def bounds_of(entry: dict) -> list:
    """[(lo, hi)] for along, across, up."""
    b = entry["region"]["bounds"]
    return [tuple(b["along"]), tuple(b["across"]), tuple(b["up"])]


def excess(c, bounds) -> list:
    return [min(0.0, c[k] - bounds[k][0]) + max(0.0, c[k] - bounds[k][1]) for k in range(3)]


# ---------------------------------------------------------------- resolution

def _effective(c: dict, frame: int):
    """Tolerance, confidence and enforcement of a contact on one source frame after manual corrections."""
    tol, conf, on = dict(c["tolerance"]), c["confidence"], c["frames"][0] <= frame <= c["frames"][1]
    for ev in ("onset", "release"):
        tr = (c.get(ev) or {}).get("transition")
        if tr and tr[0] <= frame <= tr[1]:
            tol["up_m"] = [tol["up_m"][0], tol["up_m"][1] + TRANSITION_UP_EXTRA_M]
            conf = conf * TRANSITION_CONFIDENCE_FACTOR
    for m in c["manual"]:
        if m["frames"][0] <= frame <= m["frames"][1]:
            if m["exclude"]:
                on = False
            tol.update(m.get("tolerance") or {})
            if m.get("confidence") is not None:
                conf = m["confidence"]
    return on, tol, conf


def _runs(frames):
    out = []
    for f in sorted(frames):
        if out and f == out[-1][1] + 1:
            out[-1][1] = f
        else:
            out.append([f, f])
    return out


def resolve(doc: dict, plan: dict, *, environment_sha256: str | None = None) -> list[dict]:
    """World-space solver entries (contact type "surface") of a validated contact document through a plan's
    environment. Manual corrections split the interval into runs of equal tolerance / confidence."""
    by = {e["name"]: e for e in plan.get("environment") or []}
    roots = {c["root"] for c in plan.get("characters") or []}
    out = []
    for c in doc["contacts"]:
        if c["object"] not in by:
            raise ValidationError(f"Contact {c['id']}: the plan has no environment object {c['object']!r}",
                                  code="invalid_contacts")
        if roots and c["character"] not in roots:
            raise ValidationError(f"Contact {c['id']}: the plan has no character {c['character']}",
                                  code="invalid_contacts")
        fr = surface_frame(by[c["object"]], by, c["surface"])
        groups = {}
        for f in range(c["frames"][0], c["frames"][1] + 1):
            on, tol, conf = _effective(c, f)
            if on:
                key = (tuple(tol["up_m"]), tuple(tol["across_m"]), tol["along_margin_m"], conf)
                groups.setdefault(key, []).append(f)
        mine = []
        for (up, across, margin, conf), frames in sorted(groups.items(), key=lambda kv: kv[1][0]):
            for a, b in _runs(frames):
                mine.append({
                    "type": "surface", "frames": [a, b], "status": c["status"], "contact_id": c["id"],
                    "character": c["character"], "object": c["object"], "surface": c["surface"],
                    "proxy": dict(c["proxy"]), "confidence": conf, "sigma_m": c["sigma_m"],
                    "region": {"origin": fr["origin"], "axes": fr["axes"],
                               "bounds": {"along": [-margin, fr["length_m"] + margin], "across": list(across),
                                          "up": list(up)}},
                    "solid": fr["solid"] if c["no_penetration"] else None,
                    "environment_sha256": environment_sha256,
                    "note": f"contact {c['id']} ({c['status']}): {c['proxy']['part']} {c['proxy']['point']} on "
                            f"{c['object']} {c['surface']}" + (f"; {c['note']}" if c.get("note") else "")})
        out += sorted(mine, key=lambda r: r["frames"][0])
    return out


def corrections(doc: dict, resolved: list[dict], *, author: str, segment: str | None = None,
                note: str | None = None) -> dict:
    """A `yb.reconstruction-corrections/1` document carrying the resolved contacts (kind "contact", type
    "surface"); its status is the contact's (observed -> estimated: the solver's statuses)."""
    st = {"observed": "estimated", "assumed": "assumed", "estimated": "estimated",
          "user_confirmed": "user_confirmed", "measured": "measured"}
    entries = []
    for r in resolved:
        e = {"kind": "contact", "character": r["character"], "type": "surface", "frames": r["frames"],
             "status": st[r["status"]], "note": r["note"],
             "surface_contact": {k: r[k] for k in ("contact_id", "object", "surface", "proxy", "confidence",
                                                   "sigma_m", "region", "solid", "environment_sha256")}}
        if segment:
            e["segment"] = segment
        entries.append(e)
    out = {"schema": "yb.reconstruction-corrections/1", "task_id": doc["task_id"], "author": author,
           "note": note or f"contacts of {doc['author']} resolved through a plan's environment", "entries": entries}
    if segment:
        out["segment"] = segment
    return out


def validate_surface_contact(problems: list, where: str, sc) -> dict | None:
    """Structure of a resolved `surface_contact` block (used by reconschema)."""
    if not isinstance(sc, dict):
        problems.append(f"{where}: a surface contact needs its resolved surface_contact block")
        return None
    for k in ("proxy", "region", "confidence", "sigma_m"):
        if k not in sc:
            problems.append(f"{where}.{k}: required")
    prx = sc.get("proxy") or {}
    if prx.get("part") not in LIMB_PARTS or prx.get("point") not in PROXY_POINTS:
        problems.append(f"{where}.proxy: part in {LIMB_PARTS}, point in {PROXY_POINTS}")
    if prx.get("point") == "tip":
        _num(problems, f"{where}.proxy.tip_m", prx.get("tip_m"), 0.01, 0.40)
    reg = sc.get("region") or {}
    vecs = [reg.get("origin")] + list(reg.get("axes") or [])
    if len(vecs) != 4 or not all(isinstance(v, list) and len(v) == 3 and all(
            isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in v) for v in vecs):
        problems.append(f"{where}.region: origin and three axes (3-vectors)")
    b = reg.get("bounds") or {}
    for k in ("along", "across", "up"):
        _range(problems, f"{where}.region.bounds.{k}", b.get(k), -50.0, 50.0)
    _num(problems, f"{where}.confidence", sc.get("confidence"), 0.05, 1.0)
    _num(problems, f"{where}.sigma_m", sc.get("sigma_m"), 0.001, 0.2)
    sol = sc.get("solid")
    if sol is not None:
        if not (isinstance(sol, dict) and isinstance(sol.get("half"), list) and len(sol["half"]) == 3
                and isinstance(sol.get("centre"), list) and isinstance(sol.get("axes"), list)):
            problems.append(f"{where}.solid: centre, axes, half")
    return sc


# ---------------------------------------------------------------- evaluation

def evaluate(plan: dict, doc: dict, resolved: list[dict], spec: dict, *, frame_start: int = 1,
             extra_frames: int = 6, numeric_tolerance_m: float = NUMERIC_TOLERANCE_M) -> dict:
    """Per-frame contact measurement of a plan (validate_plan output) against a validated document and its
    resolved entries. Frames: the contact interval +- `extra_frames` (inside the character's shot). A frame is
    `contact` when the proxy is inside the tolerance box and the part does not penetrate beyond
    PENETRATION_TOLERANCE_M, `penetrating` when it does, `near` within 0.03 m of the box, else `separated`.
    "Inside" allows `numeric_tolerance_m` (NUMERIC_TOLERANCE_M) outside the box; `outside_m` is reported unrounded
    by that slack."""
    chars = {c["root"]: c for c in plan["characters"]}
    shot_of = {}
    for s in plan.get("shots") or []:
        for r in s.get("characters") or []:
            shot_of[r] = s["source_frames"]
    out = {"schema": EVAL_SCHEMA, "contacts": []}
    by_id = {}
    for r in resolved:
        by_id.setdefault(r["contact_id"], r)
    for c in doc["contacts"]:
        r = by_id.get(c["id"])
        if r is None:                                   # fully excluded by manual corrections: geometry still needed
            raise ValidationError(f"Contact {c['id']} has no resolved entry", code="invalid_contacts")
        ch = chars[c["character"]]
        model = K.model_for(spec, ch)
        lo_s, hi_s = shot_of.get(c["character"], [c["frames"][0], c["frames"][1]])
        a, b = max(lo_s, c["frames"][0] - extra_frames), min(hi_s, c["frames"][1] + extra_frames)
        from .collisions import sample_points
        hull_local = sample_points(model, c["proxy"]["part"])
        rows = []
        for f in range(a, b + 1):
            w = K.character_pose(ch, f + frame_start, model)
            on, tol, conf = _effective(c, f)
            bounds = [(-tol["along_margin_m"], _length(r) + tol["along_margin_m"]),
                      tuple(tol["across_m"]), tuple(tol["up_m"])]
            pc = proxy_coords(model, w, r)
            ex = excess(pc, bounds)
            dist = math.sqrt(sum(x * x for x in ex))
            depth = 0.0
            sol = r.get("solid") or surface_frame_solid(plan, c)        # measured even when not enforced
            tf = w[c["proxy"]["part"]]
            depth = max(0.0, max(penetration_depth(K.apply(tf, q), sol) for q in hull_local))
            if depth > PENETRATION_TOLERANCE_M:
                state = "penetrating"
            elif dist <= numeric_tolerance_m:
                state = "contact"
            elif dist <= 0.03:
                state = "near"
            else:
                state = "separated"
            wrist = K.apply(w[c["proxy"]["part"]], (0.0, float(model.bbox[c["proxy"]["part"]][1][1]), 0.0))
            rows.append({"source_frame": f, "enforced": on, "along_m": round(pc[0], 4), "across_m": round(pc[1], 4),
                         "up_m": round(pc[2], 4), "outside_m": round(dist, 4), "penetration_m": round(depth, 4),
                         "state": state, "end_up_m": round(surface_coords(wrist, r)[2], 4)})
        enforced = [x for x in rows if x["enforced"]]
        inside = [x for x in enforced if x["state"] == "contact"]
        cont = [x["source_frame"] for x in rows if x["state"] == "contact"]
        runs = _runs(cont)
        longest = max((q[1] - q[0] + 1 for q in runs), default=0)
        al = [x["along_m"] for x in enforced]
        steps = [math.dist((p["along_m"], p["across_m"], p["up_m"]), (q["along_m"], q["across_m"], q["up_m"]))
                 for p, q in zip(enforced, enforced[1:])]
        onset = c["onset"]["frame"] if c.get("onset") else None
        release = c["release"]["frame"] if c.get("release") else None
        det_on = cont[0] if cont else None
        det_off = None
        if cont:
            after = [x["source_frame"] for x in rows if x["source_frame"] > runs[-1][1]]
            det_off = after[0] if after else None
        srt = sorted(x["outside_m"] for x in enforced)
        out["contacts"].append({
            "id": c["id"], "character": c["character"], "object": c["object"], "proxy": c["proxy"],
            "interval": c["frames"], "frames_measured": [a, b], "numeric_tolerance_m": numeric_tolerance_m,
            "enforced_frames": len(enforced),
            "frames_in_tolerance": len(inside), "fraction_in_tolerance": round(len(inside) / len(enforced), 3)
            if enforced else None,
            "outside_m_median": round(srt[len(srt) // 2], 4) if srt else None,
            "outside_m_max": round(srt[-1], 4) if srt else None,
            "max_penetration_m": round(max((x["penetration_m"] for x in rows), default=0.0), 4),
            "penetrating_frames": [x["source_frame"] for x in rows if x["state"] == "penetrating"],
            "longest_contact_run": longest, "contact_runs": runs,
            "slip_along_m": round(max(al) - min(al), 4) if al else None,
            "step_m_p90": round(sorted(steps)[int(0.9 * (len(steps) - 1))], 4) if steps else None,
            "step_m_max": round(max(steps), 4) if steps else None,
            "onset": {"declared": onset, "measured": det_on}, "release": {"declared": release, "measured": det_off},
            "frames": rows})
    return out


def _length(r):
    b = r["region"]["bounds"]["along"]
    return b[1] + b[0]          # bounds are [-margin, L + margin]


def surface_frame_solid(plan, c):
    by = {e["name"]: e for e in plan.get("environment") or []}
    return surface_frame(by[c["object"]], by, c["surface"])["solid"]
