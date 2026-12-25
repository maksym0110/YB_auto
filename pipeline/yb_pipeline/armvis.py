"""(v0.8 R3A) How much of a model arm the camera sees past the model's own torso, cheaply and smoothly, for the solver, and the
independent check of a finished plan against the picture evidence (armevidence.py). Stdlib only.

`shares` samples each arm segment across its projected width: the torso's projected outline cuts the width, and the depth order there
(torso surface against arm surface) decides whether that cut hides the arm or carries it. hidden + on_top <= 1 per sample.
`check` casts coarse rays against every part of every character and the set for exact occlusion on the frames asked for."""
from __future__ import annotations

import math

from . import kinematics as K

SAMPLES = {"upper_arm": (0.35, 0.65, 0.95), "forearm": (0.2, 0.5, 0.8)}
ORDER_M = 0.02                               # depth difference over which "behind" turns into "in front"
FINDING = {"share_gap": 0.45, "min_confidence": 0.4, "min_run": 3}


def _corners(lo, hi):
    return [(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]


def hull(pts):
    pts = sorted(set(pts))
    if len(pts) < 3:
        return pts

    def half(it):
        h = []
        for p in it:
            while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) <= 0:
                h.pop()
            h.append(p)
        return h
    a, b = half(pts), half(reversed(pts))
    return a[:-1] + b[:-1]


def cut(poly, q, n, h):
    """The part [t0, t1] of the line q + t n, |t| <= h, inside a convex polygon (counter-clockwise), or None."""
    t0, t1 = -h, h
    for i, (x1, y1) in enumerate(poly):
        x2, y2 = poly[(i + 1) % len(poly)]
        ex, ey = x2 - x1, y2 - y1
        d = ex * (q[1] - y1) - ey * (q[0] - x1)       # >= 0 inside
        g = ex * n[1] - ey * n[0]
        if abs(g) < 1e-12:
            if d < 0:
                return None
        elif g > 0:
            t0 = max(t0, -d / g)
        else:
            t1 = min(t1, -d / g)
        if t0 >= t1:
            return None
    return t0, t1


class TorsoView:
    """The torso block as the camera sees it: outline (pixels) and front surface depth along a ray."""

    def __init__(self, model, cam_torso, project, k):
        lo, hi = model.bbox["torso"]
        pts = [project(K.apply(cam_torso, c)) for c in _corners(lo, hi)]
        self.poly = hull([(p[0], p[1]) for p in pts]) if min(p[2] for p in pts) > 0.05 else []
        self.lo, self.hi, self.k = lo, hi, k
        self.inv = K.inverse(cam_torso)

    def depth(self, u, v):
        """Distance along the view axis to the block's front at a pixel (None when the ray misses)."""
        k = self.k
        d = ((u - k["cx"]) / k["fx"], -(v - k["cy"]) / k["fy"], -1.0)
        o, q = K.apply(self.inv, (0.0, 0.0, 0.0)), K.mat3_vec(self.inv[0], d)
        t0, t1 = 0.0, 1e9
        for i in range(3):
            if abs(q[i]) < 1e-12:
                if not self.lo[i] <= o[i] <= self.hi[i]:
                    return None
                continue
            a, b = sorted(((self.lo[i] - o[i]) / q[i], (self.hi[i] - o[i]) / q[i]))
            t0, t1 = max(t0, a), min(t1, b)
        return t0 if t0 < t1 else None


def shares(model, cam_part, part: str, torso: TorsoView, project, f: float) -> list:
    """[(hidden, on_top)] per sample of one arm segment: shares of its projected width behind / in front of the torso."""
    lo, hi = model.bbox[part]
    half = ((hi[0] - lo[0]) + (hi[2] - lo[2])) / 4
    a, b = project(K.apply(cam_part, (0.0, 0.0, 0.0))), project(K.apply(cam_part, (0.0, hi[1], 0.0)))
    dx, dy = b[0] - a[0], b[1] - a[1]
    ln = math.hypot(dx, dy)
    n = (-dy / ln, dx / ln) if ln > 1e-6 else (1.0, 0.0)
    out = []
    for s in SAMPLES[part.split("_", 1)[1]]:
        q = project(K.apply(cam_part, (0.0, hi[1] * s, 0.0)))
        if q[2] <= 0.05 or not torso.poly:
            out.append((0.0, 0.0))
            continue
        h = f * half / q[2]
        c = cut(torso.poly, q, n, h)
        if not c:
            out.append((0.0, 0.0))
            continue
        share, tm = (c[1] - c[0]) / (2 * h), (c[0] + c[1]) / 2
        zt = torso.depth(q[0] + n[0] * tm, q[1] + n[1] * tm)
        if zt is None:
            out.append((0.0, 0.0))
            continue
        behind = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, (q[2] - half - zt) / ORDER_M))))
        out.append((share * behind, share * (1.0 - behind)))
    return out


def costs(ev: dict, sh: list, sigma: float) -> list:
    """Residuals of one segment against its evidence. visible: the arm may not be hidden more than the picture shows, and an arm seen
    against the background may not lie wholly on the torso; hidden: it may not lie on top of the torso. No evidence: zeros. An arm
    that shows as much as the picture does costs nothing more or less for showing more."""
    c, st = ev.get("confidence", 0.0), ev.get("state")
    out, at = [], ev.get("visible_at")                 # (v0.8 R3A.1) [visible share, confidence] in several places along the segment
    for i, (hid, top) in enumerate(sh):
        r = 0.0
        if c > 0 and st == "visible":
            if at:
                share, q = at[round(i * (len(at) - 1) / (len(sh) - 1))]
                r = 0.0 if share is None else q * max(0.0, hid - (1.0 - share))
            else:
                r = max(0.0, hid - (1.0 - ev.get("visible_share", 0.7)))
            if ev.get("relation") in ("beside", "apart"):
                r = max(r, max(0.0, top - 0.6))
        elif c > 0 and st == "hidden":
            r = 0.5 * top
        out.append(c * r / sigma)
    return out


# ---------------------------------------------------------------- independent check of a finished plan

def segment_view(sc, root: str, part: str, factor: float = 8.0) -> dict:
    """Rays over one arm segment of `occlusion.Scene` sc: cells of the segment inside the picture, visible cells, what covers the rest
    ({name: cells}; own parts by part name), cells outside the picture."""
    from .projection import project
    m, w, ras = sc.models[root], sc.worlds[root], sc.raster
    pts = project(sc.cam, ras, [K.apply(w[part], c) for c in _corners(*m.bbox[part])], sc.k)
    if any(p is None for p in pts):
        return {"cells": 0, "visible": 0, "covered_by": {}, "outside": 0, "area_px": 0.0}
    poly = hull([(p[0], p[1]) for p in pts])
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    step = max(1.5, min(factor, (max(xs) - min(xs)) / 6, (max(ys) - min(ys)) / 6))
    cells = visible = outside = 0
    cover = {}
    v = min(ys) + step / 2
    while v < max(ys):
        u = min(xs) + step / 2
        while u < max(xs):
            hits = sc.cast(u, v) if 0 <= u < ras.width and 0 <= v < ras.height else None
            if hits is None:
                outside += cut(poly, (u, v), (1.0, 0.0), 1e-3) is not None
            elif any(h[2] == f"{root}:{part}" for h in hits):
                cells += 1
                first = hits[0][2]
                if first in (f"{root}:{part}", f"{root}:{SAME[part.split('_', 1)[1]].replace('*', part.split('_')[0])}"):
                    visible += 1                                   # the other half of the same arm in front is still the arm
                else:
                    name = first.split(":")[1] if first.startswith(root + ":") else first
                    cover[name] = cover.get(name, 0) + 1
            u += step
        v += step
    return {"cells": cells, "visible": visible, "covered_by": cover, "outside": outside, "area_px": round(visible * step * step, 1)}


SAME = {"upper_arm": "*_forearm", "forearm": "*_upper_arm"}


def judge(ev: dict | None, view: dict) -> tuple:
    """(class, why): A natural occlusion agrees | V visible agrees | B hidden although the picture shows the arm | C drawn in front
    although the picture shows it apart from or behind the body | D outside the picture | E not enough evidence."""
    n = view["cells"]
    if n == 0 or view["outside"] > n:
        return "D", "the model's segment is mostly outside the picture"
    share, st, c = view["visible"] / n, (ev or {}).get("state", "insufficient"), (ev or {}).get("confidence", 0.0)
    if st == "out_of_frame":
        return "D", "the detected joint is at the picture's edge"
    if c < FINDING["min_confidence"] or st not in ("visible", "hidden"):
        return "E", (ev or {}).get("why") or "low confidence"
    if st == "hidden":
        return ("A", "hidden in both") if share < 0.6 else ("C", "drawn visible although the arm is not detected")
    want = ev.get("visible_share", 0.7)
    if share < want - FINDING["share_gap"]:
        return "B", f"{100 * share:.0f} % of the model's segment is visible, the picture shows about {100 * want:.0f} %"
    return ("A", "partly covered in both") if share < 0.8 else ("V", "visible in both")


def check(plan: dict, spec: dict, evidence: dict, mapping: dict, frames, *, factor: float = 8.0) -> dict:
    """`yb.arm-visibility/1`: per character, arm segment and source frame the model's visible share, its occluders, the picture's
    evidence and the class of `judge`. `mapping` = {root: track_id}; `frames` = Blender frames; source frame = Blender - frame_start."""
    from .occlusion import Scene, shot_solids
    start = plan.get("scene", {}).get("frame_start", 1)
    solids, out = shot_solids(plan), {}
    for bf in frames:
        sc, src = Scene(plan, spec, bf, solids=solids), bf - start
        for root in sc.roots:
            segs = (evidence.get("tracks") or {}).get(mapping.get(root)) or {}
            for part in ("left_upper_arm", "left_forearm", "right_upper_arm", "right_forearm"):
                ev = (segs.get(part) or {}).get(str(src))
                view = segment_view(sc, root, part, factor)
                k, why = judge(ev, view)
                out.setdefault(root, {}).setdefault(part, {})[src] = {
                    "class": k, "why": why, "model_visible_share": round(view["visible"] / view["cells"], 3) if view["cells"] else None,
                    "model_visible_area_px": view["area_px"], "covered_by": view["covered_by"],
                    "picture": {q: ev.get(q) for q in ("state", "relation", "confidence", "visible_share")} if ev else None}
    rows = []
    for root, segs in out.items():
        for part, per in segs.items():
            for k, name in (("B", "arm_hidden_although_visible_in_picture"), ("C", "arm_in_front_although_not_in_picture")):
                run = sorted(f for f, e in per.items() if e["class"] == k)
                if len(run) >= min(FINDING["min_run"], len(per)):
                    rows.append({"character": root, "part": part, "finding": name, "source_frames": run,
                                 "worst": min(run, key=lambda f: per[f]["model_visible_share"] or 0.0)})
    counts = {r: {p: {k: sum(e["class"] == k for e in per.values()) for k in "VABCDE"} for p, per in segs.items()} for r, segs in out.items()}
    return {"schema": "yb.arm-visibility/1", "rule": FINDING, "frames": len(list(frames)), "counts": counts, "findings": rows, "segments": out}
