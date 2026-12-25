"""(v0.8 R4B) More detectors of `yb inspect` (visualinspect.py): the finished scene against the person masks and detected points of the source, per
person and per body part; who and what covers whom; what a wrong place could come from; limbs that stand still or fall into a resting pose. Stdlib
only, reads only, same rules as visualinspect: nothing of the solver's own opinion, a missing measurement is never a pass.

Evidence of the picture is one of     visible | covered by another person | insufficient
and never "hidden" because a point is missing: a detector loses points for many reasons.
A comparison is one of                agrees | confirmed mismatch | probable mismatch | ambiguous depth | insufficient evidence
`confirmed` needs two independent facts of the picture (points AND person mask) on several samples, or an arm measured on its sleeve edges. One
camera never gives the depth of a limb: where only depth could decide, the answer is `ambiguous depth`."""
from __future__ import annotations

import math

from . import kinematics as K
from . import projection as P
from .basemodel import PARTS
from . import visualinspect as VI

CELL = 16
LIMITS = {
    "gone_share": 0.10, "gone_cells": 40, "place_share": 0.12, "outline_iou": 0.35, "crop_share": 0.08,
    "line_inside": 0.7, "covered": 0.5, "own_cover": 0.6, "samples": 3, "part_cells": 4,
    "swap_away": 0.08, "swap_gain": 0.5, "swap_s": 0.25,
    "frozen_move": 0.09, "frozen_share": 0.35, "frozen_s": 0.5,
    "rest_deg": 12.0, "rest_off_deg": 35.0, "rest_s": 0.35,
    "accel_m_s2": {"wrist": 120.0, "ankle": 120.0, "head": 60.0, "torso": 40.0},
    "width_gap": 1.35, "seat_gap_m": 0.10,
}


def raster(plan, spec, frame, start, observed) -> dict:
    """One frame of the scene on a coarse grid: per person and body part the cells inside the picture, the visible ones and what covers the rest."""
    from . import occlusion as OC
    sc, src = OC.Scene(plan, spec, frame), frame - start
    W, H, off = sc.raster.width, sc.raster.height, CELL // 2
    gw, gh = W // CELL, H // CELL
    rects = {r: sc.character_rect(r) for r in sc.roots}
    out = {r: {"full": set(), "visible": set(), "hidden_by": {}, "cover": {}, "parts": {p: [0, 0, {}] for p in PARTS}} for r in sc.roots}
    box = lambda q: (max(0, int(q[0] // CELL) - 1), min(gw - 1, int(q[2] // CELL) + 1), max(0, int(q[1] // CELL) - 1), min(gh - 1, int(q[3] // CELL) + 1))
    boxes = {r: box(q) for r, q in rects.items() if q}
    if boxes:
        c0, c1, r0, r1 = min(b[0] for b in boxes.values()), max(b[1] for b in boxes.values()), min(b[2] for b in boxes.values()), max(b[3] for b in boxes.values())
        near = []
        for e, inv, g in sc.solids:
            sr = sc.solid_rect(e, inv)
            if sr and not (sr[2] < c0 * CELL or sr[0] > (c1 + 1) * CELL or sr[3] < r0 * CELL or sr[1] > (r1 + 1) * CELL):
                near.append((e, inv, g))
        for gr in range(r0, r1 + 1):
            for gc in range(c0, c1 + 1):
                who = [r for r, b in boxes.items() if b[0] <= gc <= b[1] and b[2] <= gr <= b[3]]
                if not who:
                    continue
                hits = sc.cast(gc * CELL + off, gr * CELL + off, roots=who, solids=near)
                people = {}
                for _, kind, name in hits:
                    if kind == "character":
                        r, p = name.split(":")
                        people.setdefault(r, []).append(p)
                if not people:
                    continue
                _, kind, name = hits[0]
                top, part = name.split(":") if kind == "character" else (None, None)
                label = top if top else name.split("__")[0]
                for r, parts in people.items():
                    o = out[r]
                    o["full"].add((gr, gc))
                    if top == r:
                        o["visible"].add((gr, gc))
                    else:
                        o["hidden_by"][label] = o["hidden_by"].get(label, 0) + 1
                        o["cover"].setdefault(label, set()).add((gr, gc))
                    for p in parts:
                        q = o["parts"][p]
                        q[0] += 1
                        if top == r and part == p:
                            q[1] += 1
                        else:
                            n = part if top == r else label
                            q[2][n] = q[2].get(n, 0) + 1
    people = {}
    for r, o in out.items():
        ob = set(map(tuple, (observed.get(r) or {}).get(src) or ()))
        rest = {c for q, per in observed.items() if q != r for c in map(tuple, per.get(src) or ())}
        vis, wrong = o["visible"], {}
        for name, cells in o["cover"].items():
            own = cells & (ob - rest)
            if own:
                wrong[name] = {"cells": len(own), "covered": len(cells), "observed": max(1, len(ob))}
        mid = lambda s: [sum(c[i] for c in s) / len(s) * CELL + off for i in (1, 0)] if s else None
        ends = lambda s: [min(c[1] for c in s), min(c[0] for c in s), max(c[1] for c in s), max(c[0] for c in s)] if s else None
        people[r] = {"full": len(o["full"]), "visible": len(vis), "observed": len(ob), "iou": round(len(vis & ob) / max(1, len(vis | ob)), 3), "hidden_by": o["hidden_by"], "wrongly_covered": wrong,
                     "parts": {p: {"full": q[0], "visible": q[1], "covered_by": q[2]} for p, q in o["parts"].items()}, "middle_scene": mid(vis), "middle_seen": mid(ob),
                     "rect_scene": [round(v, 1) for v in rects[r]] if rects[r] else None, "cells_seen": ends(ob), "grid": [gw, gh]}
    return {"frame": src, "people": people}


def _lasting(per: dict, rows: list, t) -> bool:
    """Enough samples in a row: three, or every sample of a short shot."""
    return len(per) >= min(LIMITS["samples"], len(rows))


# ---------------------------------------------------------------- persons

def character(rep, t, rows, observed):
    L, H = LIMITS, t.height_px
    rows = [r for r in rows if t.root in r["people"] and r["people"][t.root]["observed"]]
    if not rows:
        return rep.skip("character_visibility", "no person mask of this person in the source", t.root)
    gap = max(1, max((b["frame"] - a["frame"] for a, b in zip(rows, rows[1:])), default=1))
    gone, away, shape, cut, ends = {}, {}, {}, {}, {}
    for r in rows:
        f, p = r["frame"], r["people"][t.root]
        if p["observed"] >= L["gone_cells"] and p["visible"] < L["gone_share"] * p["observed"]:
            gone[f] = 1.0 - p["visible"] / p["observed"]
            continue
        if p["middle_scene"]:
            d = math.dist(p["middle_scene"], p["middle_seen"]) / H
            if d > L["place_share"]:
                away[f] = d
        if p["iou"] < L["outline_iou"] and p["visible"] >= 0.98 * p["full"]:            # a covered person is the finding `occlusion`
            shape[f] = 1.0 - p["iou"]
        q, s, (gw, gh) = p["rect_scene"], p["cells_seen"], p["grid"]
        if q and s:
            over = {"left": -q[0], "top": -q[1], "right": q[2] - t.raster.width, "bottom": q[3] - t.raster.height}
            seen = {"left": s[0] <= 1, "top": s[1] <= 1, "right": s[2] >= gw - 2, "bottom": s[3] >= gh - 2}
            clear = {"left": s[0], "top": s[1], "right": gw - 1 - s[2], "bottom": gh - 1 - s[3]}
            hit = [e for e in over if over[e] > L["crop_share"] * H and clear[e] >= 3]
            if hit and not p["hidden_by"]:
                cut[f] = (max(over[e] for e in hit) / H, hit)
            hit = [e for e in over if seen[e] and -over[e] > L["crop_share"] * H]
            if hit:
                ends[f] = (max(-over[e] for e in hit) / H, hit)
    if gone:
        rep.add("character_visibility", t, None, gone, gap=gap, severity="blocking" if _lasting(gone, rows, t) else "review", confidence="person masks, coarse grid", order="confirmed mismatch",
                evidence=lambda a, b, w: {"note": "the picture shows this person, the scene does not", "visible_in_scene_against_picture": round(1.0 - gone[w], 2)}, threshold={"share": L["gone_share"]},
                action="find out why the person is not visible: place, camera, an object in front, visibility keys", auto="trial")
    for per, note, key, thr, act in ((away, "stands elsewhere in the picture", "away_share_of_height", L["place_share"], "move the person to where the source shows it"),
                                     (shape, "the outline has another shape or size than in the picture", "outline_mismatch", 1 - L["outline_iou"], "compare size and pose with the source")):
        if per and _lasting(per, rows, t):
            rep.add("character_visibility", t, None, per, gap=gap, confidence="person masks, coarse grid", evidence=lambda a, b, w, per=per, note=note, key=key: {"note": note, key: round(per[w], 2)},
                    threshold={key: thr}, action=act, auto="trial")
    for per, note in ((cut, "the scene's camera cuts the person at an edge where the picture does not"), (ends, "the picture cuts the person at an edge, the scene's person ends before it")):
        if per and _lasting(per, rows, t):
            rep.add("character_visibility", t, None, {f: v[0] for f, v in per.items()}, gap=gap, confidence="person masks, coarse grid",
                    evidence=lambda a, b, w, per=per, note=note: {"note": note, "edges": ", ".join(per[w][1]), "share_of_height": round(per[w][0], 2)}, threshold={"share_of_height": L["crop_share"]},
                    action="check distance, height and camera", auto="trial")
    v = sorted(r["people"][t.root]["iou"] for r in rows)
    m = sorted(math.dist(r["people"][t.root]["middle_scene"], r["people"][t.root]["middle_seen"]) for r in rows if r["people"][t.root]["middle_scene"])
    rep.done("character_visibility", t.root, sampled_frames=len(rows), of=len(t.frames), outline_iou_median=v[len(v) // 2], place_px_median=round(m[len(m) // 2], 1) if m else None)


def _line(t, d, part):
    """The middle line of a body part between detected points, or None: then the picture says nothing about it here."""
    if part == "head":
        q = [d[n][:2] for n in ("nose", "left_eye", "right_eye", "left_ear", "right_ear") if n in d]
        return q if len(q) >= 3 else None
    if part == "torso":
        a, b, c, e = (d.get(n) for n in ("left_shoulder", "right_shoulder", "left_hip", "right_hip"))
        if not a or not b:
            return None
        top = [(a[i] + b[i]) / 2 for i in (0, 1)]
        low = [(c[i] + e[i]) / 2 for i in (0, 1)] if c and e else [top[0], min(t.raster.height - 1.0, top[1] + 0.12 * t.height_px)]
        return [[top[i] + k / 6 * (low[i] - top[i]) for i in (0, 1)] for k in range(1, 7)]
    s, seg = part.split("_", 1)
    a, b = (d.get(f"{s}_{j}") for j in VI.SEGMENTS[seg])
    return [[a[i] + k / 8 * (b[i] - a[i]) for i in (0, 1)] for k in range(1, 8)] if a and b else None


def _between_cells(t, f, part) -> bool:
    """The middle of a part of the scene lies inside the picture although no sampled point hits it: thinner than the grid, not outside."""
    lo, hi = t.model.bbox[part]
    uv = t.pixel(f, K.apply(t.world[f][part], tuple((a + b) / 2 for a, b in zip(lo, hi))))
    return uv is not None and 0 <= uv[0] < t.raster.width and 0 <= uv[1] < t.raster.height


def parts(rep, t, rows, observed, arms) -> dict:
    """Every body part apart: does the scene show it where and as far as the picture does?"""
    L, own = LIMITS, observed.get(t.root) or {}
    table = {p: {"agrees": 0, "confirmed_mismatch": 0, "probable_mismatch": 0, "ambiguous_depth": 0, "insufficient": 0} for p in PARTS}
    rows = [r for r in rows if t.root in r["people"]]
    if not rows or not own:
        rep.skip("part_visibility", "no person mask of this person in the source", t.root)
        return table
    gap = max(1, max((b["frame"] - a["frame"] for a, b in zip(rows, rows[1:])), default=1))
    bad = {}
    for r in rows:
        f = r["frame"]
        ob = set(map(tuple, own.get(f) or ()))
        rest = {c for q, per in observed.items() if q != t.root for c in map(tuple, per.get(f) or ())} - ob
        grown = {(a + i, b + j) for a, b in ob for i in (-1, 0, 1) for j in (-1, 0, 1)}
        for part in PARTS:
            q = _line(t, t.seen.get(f) or {}, part)
            pts = [(int(v // CELL), int(u // CELL)) for u, v in q or () if 0 <= u < t.raster.width and 0 <= v < t.raster.height]
            if not ob or len(pts) < 3:
                table[part]["insufficient"] += 1
                continue
            inside, other = sum(c in grown for c in pts) / len(pts), sum(c in rest for c in pts) / len(pts)
            m = r["people"][t.root]["parts"][part]
            foreign = {k: v for k, v in m["covered_by"].items() if k not in PARTS}
            k_out, k_own = sum(foreign.values()) / max(1, m["full"]), sum(v for k, v in m["covered_by"].items() if k in PARTS) / max(1, m["full"])
            if inside >= L["line_inside"]:
                if m["full"] < L["part_cells"]:
                    if (part in ("head", "torso") or m["full"] == 0) and not _between_cells(t, f, part):
                        table[part]["confirmed_mismatch"] += 1
                        bad.setdefault((part, "seen in the picture, outside the picture or tiny in the scene", "confirmed"), {})[f] = (1.0, "the edge of the picture")
                    else:
                        table[part]["insufficient"] += 1
                elif k_out >= L["covered"]:
                    table[part]["confirmed_mismatch"] += 1
                    bad.setdefault((part, "seen in the picture, covered in the scene", "confirmed"), {})[f] = (k_out, max(foreign, key=foreign.get))
                elif k_own >= L["own_cover"]:
                    e = ((arms or {}).get(part) or {}).get(f) if "arm" in part else None       # measured on the sleeve's edges: the detector arm_visibility
                    k = "agrees" if e and e["class"] in ("V", "A") else "confirmed_mismatch" if e and e["class"] == "B" else "ambiguous_depth"
                    table[part][k] += 1
                else:
                    table[part]["agrees"] += 1
            elif other >= L["covered"] and inside < 0.3:
                if m["full"] >= L["part_cells"] and m["visible"] / m["full"] >= 0.7:
                    table[part]["probable_mismatch"] += 1
                    bad.setdefault((part, "covered by another person in the picture, visible in the scene", "probable"), {})[f] = (m["visible"] / m["full"], "nothing")
                else:
                    table[part]["agrees"] += 1
            else:
                table[part]["insufficient"] += 1
    for (part, note, kind), per in bad.items():
        if _lasting(per, rows, t):
            rep.add("part_visibility", t, part, {f: v[0] for f, v in per.items()}, gap=gap, confidence="detected points and person masks", order=f"{kind} mismatch",
                    evidence=lambda a, b, w, per=per, note=note: {"note": note, "covered_by": per[w][1], "share": round(per[w][0], 2), "samples": len(per)},
                    threshold={"share": L["covered"], "samples": L["samples"]}, action="bring this part into view as in the source", auto="trial")
    rep.done("part_visibility", t.root, sampled_frames=len(rows), of=len(t.frames), parts_with_evidence=sorted(p for p, v in table.items() if sum(v.values()) > v["insufficient"]),
             parts_without=sorted(p for p, v in table.items() if sum(v.values()) == v["insufficient"]))
    return table


def sides(rep, t):
    """Left and right exchanged: the scene's left joint lies where the picture has the right one and the other way round."""
    L, H = LIMITS, t.height_px
    n = max(1, round(L["swap_s"] * rep.fps))
    if not t.seen:
        return rep.skip("side_assignment", "no detected points", t.root)
    seen = 0
    for j in ("elbow", "wrist", "knee", "ankle"):
        per = {}
        for f, d in t.seen.items():
            a, b = d.get(f"left_{j}"), d.get(f"right_{j}")
            u, v = t.pixel(f, t.joint(f, f"left_{j}")), t.pixel(f, t.joint(f, f"right_{j}"))
            if not (a and b and u and v):
                continue
            seen += 1
            straight, crossed = math.dist(u, a[:2]) + math.dist(v, b[:2]), math.dist(u, b[:2]) + math.dist(v, a[:2])
            if straight > 2 * L["swap_away"] * H and crossed < L["swap_gain"] * straight:
                per[f] = straight / 2 / H
        for a, b in VI.runs(per, 1):
            if b - a + 1 >= min(n, len(t.frames)):
                rep.add("side_assignment", t, f"left_{j}", {f: per[f] for f in range(a, b + 1) if f in per}, other=f"right_{j}", confidence="detected points",
                        evidence=lambda p, q, w: {"note": f"left and right {j} look exchanged", "away_share_of_height": round(per[w], 2)}, threshold={"share_of_height": L["swap_away"]},
                        action="exchange the two sides, or turn the body", auto="trial")
    if seen:
        rep.done("side_assignment", t.root, joint_frames=seen)
    else:
        rep.skip("side_assignment", "left and right of a joint are never detected together", t.root)


# ---------------------------------------------------------------- directions, in degrees and in pixels, never mixed

def _med(v):
    v = sorted(v)
    return v[len(v) // 2] if v else None


def shoulder_bound(t, f) -> dict | None:
    """What the shoulder line alone allows. An end of the line that lies on another person's outline is only the last visible point: the real
    line is at least this long, so the body is turned away from the camera by at most this angle. The size comes from the face, not from the scene."""
    from . import headpose as HP
    d = t.seen.get(f) or {}
    a, b = d.get("left_shoulder"), d.get("right_shoulder")
    face = {n: (*d[n][:2], 1.0) for n in HP.FACE if n in d}
    if not a or not b or len(face) < 4:
        return None
    e = HP.estimate(face, t.cam[f], t.raster, None)
    if not e or e["scale"] <= 0:
        return None
    full = 0.97 * 2 * abs(t.model.offsets["left_upper_arm"][0]) * e["scale"]
    seen = math.dist(a[:2], b[:2])
    r = min(1.0, seen / full)
    return {"seen_px": round(seen), "facing_px": round(full), "largest_turn_deg": round(math.degrees(math.acos(r))), "view_yaw_face": round(e["view_yaw"], 1), "face_sd": round(e["view_yaw_sd"], 1)}


def direction_limit(rep, t, base) -> None:
    """Where the direction of the body cannot be estimated: does the scene's at least fit the shoulders, and which directions would?"""
    bad, open_, n = {}, {}, 0
    for f in t.frames if len(t.frames) < 4 else t.frames[:: max(1, round(0.25 * rep.fps))]:
        q = shoulder_bound(t, f)
        if not q:
            continue
        n += 1
        r = t.world[f]["torso"][0]
        view = VI._wrap(math.degrees(math.atan2(r[3], r[0])) - base(f))
        cos = abs(math.cos(math.radians(view)))
        q["scene_turn_deg"] = round(view)
        if q["seen_px"] > LIMITS["width_gap"] * max(cos, 0.05) * q["facing_px"]:
            bad[f] = q
        else:
            open_[f] = q
    if not n:
        return
    ev = lambda per: lambda a, b, w: {"scene_turn_from_camera_deg": per[w]["scene_turn_deg"], "picture_allows_deg": f"-{per[w]['largest_turn_deg']} to {per[w]['largest_turn_deg']}",
                                      "two_directions": f"{-per[w]['largest_turn_deg']} or {per[w]['largest_turn_deg']} if both shoulders are fully seen", "shoulders_px": per[w]["seen_px"],
                                      "facing_would_be_px": per[w]["facing_px"], "face_turn_deg": per[w]["view_yaw_face"], **_beside(rep, t, w)}
    if bad:
        rep.add("body_direction", t, "torso", {f: abs(q["scene_turn_deg"]) for f, q in bad.items()}, gap=round(0.3 * rep.fps) + 1, confidence="shoulder line and size of the face",
                evidence=ev(bad), threshold={"times_wider_than_the_scene_allows": LIMITS["width_gap"]}, action="turn the body towards the camera; the picture shows more of the shoulders than this direction can", auto="trial")
    if open_:
        rep.add("body_direction", t, "torso", {f: 1.0 for f in open_}, gap=round(0.3 * rep.fps) + 1, confidence="ambiguous", evidence=ev(open_), threshold=None,
                action="say which of the possible directions is right; the people beside may help")
    rep._mark("body_direction", "partly_checked", t.root, {"frames": n, "reason": "only a limit from the shoulders and the size of the face; the direction itself is not known"})


def _beside(rep, t, f) -> dict:
    """Directions of the other people in the shot: context for a person, no evidence."""
    out = {}
    for u in getattr(rep, "tracks", ()):
        if u is not t and u.shot == t.shot and f in u.world:
            r = u.world[f]["torso"][0]
            out[u.root] = round(math.degrees(math.atan2(r[3], r[0])))
    r = t.world[f]["torso"][0]
    return {"world_deg_here": round(math.degrees(math.atan2(r[3], r[0]))), "world_deg_of_people_beside": out} if out else {}


def measurements(t, heads: dict) -> dict:
    """Four numbers that must not stand for each other: face points in pixels, head angle in degrees, body points in pixels, body angle with its doubt."""
    from . import headpose as HP
    face, body, px = [], [], t.height_px
    for f, d in t.seen.items():
        for n, q in d.items():
            uv = t.pixel(f, t.joint(f, n)) if n in t.model.landmarks else None
            if uv:
                (face if n in HP.FACE else body).append(math.dist(uv, q[:2]))
    per = {int(f): e for f, e in (((t.mapping or {}).get("heading") or {}).get("frames") or {}).items() if int(f) in t.world}
    turn = {f: VI._wrap(math.degrees(math.atan2(t.world[f]["torso"][0][3], t.world[f]["torso"][0][0])) - e["heading"]) for f, e in per.items()}
    lean, rel = [], []
    for f in t.frames:
        r = t.world[f]["torso"][0]
        h = math.atan2(r[3], r[0])
        lean.append(math.degrees(math.atan2(r[1] * math.sin(h) - r[4] * math.cos(h), r[7])))
        rel.append(VI._wrap(HP.world_angles(t.world[f]["head"][0])[0] - math.degrees(h)))
    r1 = lambda v: None if v is None else round(v, 1)
    return {"face_points_px": {"median": r1(_med(face)), "share_of_height": round(_med(face) / px, 4) if face else None, "points": len(face),
                               "note": "L2's head is a sphere without a face: these pixels do not say that the head is turned wrongly"},
            "head_direction_deg": {k: {"error_median": r1(_med([abs(q["off"]) for q in v.values()])), "uncertainty_median": r1(_med([q["sd"] for q in v.values()])), "frames": len(v)} for k, v in heads.items()} or None,
            "body_points_px": {"median": r1(_med(body)), "share_of_height": round(_med(body) / px, 4) if body else None, "points": len(body)},
            "body_direction_deg": {"difference_median": r1(_med([abs(v) for v in turn.values()])), "uncertainty_median": r1(_med([e["sd"] for e in per.values()])),
                                   "frames_with_two_directions": sum(e["share"] < 0.75 for e in per.values()), "frames": len(per)} if per else None,
            "torso_lean_deg": {"median": r1(_med(lean)), "min": r1(min(lean)), "max": r1(max(lean)), "note": "of the scene; the picture alone does not give the lean towards or away from the camera"},
            "head_against_body_deg": {"median": r1(_med(rel)), "max": r1(max(map(abs, rel)))}, "gaze": "not measured: L2 has no eyes that move; the head's direction is not the gaze"}


# ---------------------------------------------------------------- place on the floor

def placement(rep, tracks, plan, start):
    """For everybody who floats, sinks or stands beside the feet: which one assumption, changed alone, would put it right, and what is known about it."""
    by = {}
    for r in rep.rows:
        if r["detector"] in ("floating", "floor_penetration") or r["detector"] == "limb_configuration" and r["part"] == "feet":
            if r["severity"] != "info":
                by.setdefault(r["character"], []).append(r)
    for t in tracks:
        for r in by.get(t.root, []):
            r["evidence"]["causes"] = causes(t, tracks, r)
        seat(rep, t, plan, start)


def causes(t, tracks, r) -> list:
    """Every reading of a wrong height that leaves the person's picture as it is, with what it asks for. None is proven by one camera."""
    f, out = r["worst_frame"], []
    low, p = min(((c[2], c) for q in ("left_shin", "right_shin") for c in t.model.box_corners(t.world[f], q)), key=lambda v: v[0])
    cam, off = t.cam[f].location, low - t.floor
    feet = any(n.endswith("ankle") for n in t.seen.get(f) or {})
    if r["detector"] != "limb_configuration" and abs(cam[2] - low) > 0.2:
        k = (t.floor - cam[2]) / (low - cam[2])                                      # the same line of sight, met at the floor
        h = float(t.ch.get("height_m") or 1.70)
        out.append({"cause": "distance and body height", "asks_for": f"distance x {k:.2f} and body height {h:.2f} -> {h * k:.2f} m", "keeps": "the picture of this person", "plausible": bool(1.45 <= h * k <= 2.0),
                    "known": "the body height is assumed, not measured"})
        d = math.hypot(p[0] - cam[0], p[1] - cam[1])
        out.append({"cause": "tilt of the camera", "asks_for": f"{abs(math.degrees(math.atan2(off, d))):.1f} deg {'down' if off > 0 else 'up'} for everybody in the shot", "keeps": "body heights",
                    "plausible": abs(math.degrees(math.atan2(off, d))) <= 5.0, "known": "tilt, height and lens of the camera are assumed unless a calibration measured them"})
        levels = {u.root: round(min(u.model.lowest_point(u.world[g]) for g in u.frames[:1]) - u.floor, 3) for u in tracks if u.shot == t.shot and u is not t}
        if levels:
            same = [v for v in levels.values() if abs(v - off) < 0.03]
            out.append({"cause": "height of the floor", "asks_for": f"floor {100 * off:+.0f} cm", "keeps": "every body", "plausible": len(same) == len(levels), "known": f"the others stand at {levels} m over the same floor"
                        + ("" if same else ": they would then be wrong")})
        out.append({"cause": "bent or unseen legs", "asks_for": f"soles {'lower' if off > 0 else 'higher'} by {100 * abs(off):.0f} cm", "keeps": "the upper body", "plausible": not feet and off < 0, "known": "the feet are detected" if feet
                    else "the feet are not seen: their place is an assumption"})
    else:
        out.append({"cause": "lean of the body", "asks_for": "a more upright body with the hips over the feet", "keeps": "the feet", "plausible": True, "known": "the lean towards or away from the camera is not visible to one camera"})
        out.append({"cause": "place of the feet", "asks_for": "feet under the hips", "keeps": "the upper body", "plausible": not feet, "known": "the feet are detected" if feet else "the feet are not seen"})
    return sorted(out, key=lambda e: not e["plausible"])


def seat(rep, t, plan, start):
    I, half = VI.PF.INDEX, len(t.frames) // 2
    f = t.frames[half]
    sits = t.model.standing - t.x[f][3] > 0.25 and min(t.x[f][I["left_thigh.x"]], t.x[f][I["right_thigh.x"]]) > 50
    if not sits:
        return rep.none("seat_contact", "nobody sits here", t.root)
    from .collisions import shot_solids
    solids = shot_solids(plan).get(t.shot, [])
    if not solids:
        return rep.skip("seat_contact", "the scene has no furniture to sit on", t.root)
    lo, hi = t.model.bbox["torso"]
    base = K.apply(t.world[f]["torso"], ((lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2))
    gap = min((_over(e, inv, base) for e, inv, *_ in solids), default=9.0)
    if gap > LIMITS["seat_gap_m"]:
        rep.add("seat_contact", t, "torso", [t.frames[0], t.frames[-1]], worst=f, gap=len(t.frames), evidence={"note": "sits, and nothing is under the body", "nearest_cm": round(100 * gap, 1)},
                threshold={"cm": 100 * LIMITS["seat_gap_m"]}, action="put the seat under the body, or the body on the seat", auto="trial")
    rep.done("seat_contact", t.root, frame=f)


def _over(e, inv, p) -> float:
    """Distance of a point from an object's box (0 inside), m."""
    q = K.apply(inv, p)
    s = [v / 2 for v in e["size"]] if e.get("size") else [e["radius"], e["radius"], e.get("height", 2 * e["radius"]) / 2]
    return math.sqrt(sum(max(0.0, abs(q[i]) - s[i]) ** 2 for i in range(3)))


# ---------------------------------------------------------------- movement

def movement(rep, tracks):
    L, fps = LIMITS, rep.fps
    for t in tracks:
        if len(t.frames) < 12:
            for d in ("frozen_limb", "resting_pose", "acceleration"):
                (rep.none if len(t.frames) < 2 else rep.skip)(d, "one picture has no movement" if len(t.frames) < 2 else "fewer than 12 frames", t.root)
            continue
        frozen(rep, t)
        resting(rep, t)
        fast(rep, t)


def frozen(rep, t):
    """The picture moves a hand or foot against its shoulder or hip, the scene hardly does."""
    L, H, n = LIMITS, t.height_px, max(4, round(LIMITS["frozen_s"] * rep.fps))
    seen = 0
    for s in ("left", "right"):
        for root, tip, part in (("shoulder", "wrist", "forearm"), ("shoulder", "elbow", "upper_arm"), ("hip", "ankle", "shin"), ("hip", "knee", "thigh")):
            a, b = {}, {}
            for f, d in t.seen.items():
                if f"{s}_{tip}" in d and f"{s}_{root}" in d:
                    p, q = t.pixel(f, t.joint(f, f"{s}_{tip}")), t.pixel(f, t.joint(f, f"{s}_{root}"))
                    if p and q:
                        a[f], b[f] = [p[i] - q[i] for i in (0, 1)], [d[f"{s}_{tip}"][i] - d[f"{s}_{root}"][i] for i in (0, 1)]
            per = {}
            for f in b:
                w = [g for g in range(f, f + n) if g in b]
                if len(w) < 0.7 * n:
                    continue
                seen += 1
                k = max(1, len(w) // 5)
                mean = lambda src, part_: [sum(src[g][i] for g in part_) / len(part_) for i in (0, 1)]                  # ends of the window averaged: one wrong point is no movement
                moved = math.dist(mean(b, w[:k]), mean(b, w[-k:]))
                scene = max(math.dist(mean(a, w[:k]), mean(a, w[-k:])), max(math.dist(a[w[0]], a[g]) for g in w))
                if moved > L["frozen_move"] * H and scene < L["frozen_share"] * moved:
                    per[f + n // 2] = moved / H
            for x, y in VI.runs(per, 2):
                if y - x + 1 >= max(2, n // 4):
                    rep.add("frozen_limb", t, f"{s}_{part}", {f: per[f] for f in range(x, y + 1) if f in per}, gap=2, confidence="detected points",
                            evidence=lambda p, q, w: {"note": f"the {s} {tip} travels in the picture and hardly in the scene", "travel_share_of_height": round(per[w], 2)},
                            threshold={"travel_share_of_height": L["frozen_move"], "scene_share": L["frozen_share"], "s": L["frozen_s"]}, action="let the limb follow the source here", auto="trial")
    if seen:
        rep.done("frozen_limb", t.root, windows=seen)
    else:
        rep.skip("frozen_limb", "no limb is detected long enough", t.root)


def resting(rep, t):
    """An arm that hangs in the scene while the picture shows it pointing elsewhere: a prior took over."""
    L, n, seen = LIMITS, max(2, round(LIMITS["rest_s"] * rep.fps)), 0
    for s in ("left", "right"):
        per = {}
        for f in t.frames:
            det = [t.detected(f, f"{s}_{p}") for p in ("upper_arm", "forearm")]
            if not any(det):
                continue
            seen += 1
            if any(math.degrees(math.acos(max(-1.0, min(1.0, -t.direction(f, f"{s}_{p}")[2])))) > L["rest_deg"] for p in ("upper_arm", "forearm")):
                continue
            off = [VI._angle((*q, 0.0), (*t.drawn(f, f"{s}_{p}"), 0.0)) for p, q in zip(("upper_arm", "forearm"), det) if q and math.hypot(*q) > 0.05 * t.height_px and t.drawn(f, f"{s}_{p}")]
            if off and max(off) > L["rest_off_deg"]:
                per[f] = max(off)
        for a, b in VI.runs(per, 1):
            if b - a + 1 >= n:
                rep.add("resting_pose", t, f"{s}_forearm", {f: per[f] for f in range(a, b + 1) if f in per}, confidence="detected points",
                        evidence=lambda p, q, w: {"note": "the arm hangs in the scene, the picture shows it pointing elsewhere", "off_deg_in_the_picture": round(per[w], 1)},
                        threshold={"deg": L["rest_off_deg"], "s": L["rest_s"]}, action="follow the detected arm instead of the resting pose", auto="trial")
    if seen:
        rep.done("resting_pose", t.root, arm_frames=seen)
    else:
        rep.skip("resting_pose", "no arm segment is detected", t.root)


def fast(rep, t):
    """Joints that speed up or stop faster than people do; harmless where the source does the same."""
    L, fps = LIMITS, rep.fps
    w = max(1, round(0.08 * fps))
    pts = {**{f"{s}_{j}": ("limb", j) for s in ("left", "right") for j in ("wrist", "ankle")}, "head": ("part", "head"), "torso": ("part", "torso")}
    for name, (kind, j) in pts.items():
        at = {f: t.joint(f, name) if kind == "limb" else K.apply(t.world[f][j], (0.0, 0.0, 0.0)) for f in t.frames}
        acc = {f: math.hypot(*(at[f - 1][i] - 2 * at[f][i] + at[f + 1][i] for i in range(3))) * fps * fps for f in t.frames[1:-1]}
        lim = L["accel_m_s2"][j]
        over = {f: v for f, v in acc.items() if v > lim}
        part = f"{name.split('_')[0]}_{'forearm' if j == 'wrist' else 'shin'}" if kind == "limb" else j
        for a, b in VI.runs(over, 2):
            m = max((VI.movement(t, part, f, w) for f in range(max(a, t.frames[1]), b + 1)), key=lambda q: q["state"] == "supported")
            ok = m["state"] == "supported"
            rep.add("acceleration", t, part, {f: over[f] for f in range(a, b + 1) if f in over}, gap=2, severity="info" if ok else "review", confidence="detected points" if m["state"] != "unseen" else "not visible in the source",
                    evidence=lambda p, q, x: {"m_s2": round(over[x]), "source": m, **({"note": "fast, and the source moves as well"} if ok else {})}, threshold={"m_s2": lim},
                    action="none: a genuine movement" if ok else "smooth or refit this movement", auto="none" if ok else "trial")
    rep.done("acceleration", t.root, frames=len(t.frames))
