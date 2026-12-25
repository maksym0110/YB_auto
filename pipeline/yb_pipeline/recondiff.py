"""(v0.8 R1) What changed between two reconstructions: per character, frame and body part, in degrees, centimetres,
pixels and shares of the figure's height. Input: two scene plans (validate_plan output) with the same characters, shots
and source raster; a plan is what Blender builds, so records and spliced or hand-made plans compare the same way.

It MEASURES a difference. It does not say which side is right: neither input is treated as ground truth.

Angles    rotation differences are geodesic angles from unit quaternions (q and -q are the same rotation), never
          differences of Euler angles. `world_deg` = the part in the world, `relative_deg` = against its parent joint,
          `axis_deg` = change of a limb's long axis (its direction), so a pure roll about the axis shows as world_deg
          without axis_deg. Heading / pitch / roll of torso and head come from landmarks: heading 0 = facing the -Y
          side, positive = towards +X; pitch positive = leaning forward; roll positive = leaning to the own left side.
Pixels    total = pose + camera: `pose_px` moves the landmark with the BEFORE camera fixed, `camera_px` is the rest.
Intervals runs of frames whose difference exceeds a REPORTING level (REPORT_LEVELS: ours, for readability, no
          quality limit and no workbench rule). Each run names the corrections declared for that character and those
          frames on the way from BEFORE to AFTER; `undeclared` runs are changes nobody declared (solver, stabilizer or
          a side effect) and deserve a look.
Self-collision, collision with others / the set, contacts, detections and part masks are reported for both sides."""
from __future__ import annotations

import math

from . import collisions as CO
from . import kinematics as K
from . import motionquality as MQ
from . import projection as P
from . import selfcollision as SC
from .basemodel import PARTS
from .errors import ValidationError

SCHEMA = "yb.reconstruction-diff/1"
LIMBS = tuple(p for p in PARTS if p not in ("torso", "head"))
POINTS = ("nose", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
          "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle")
REPORT_LEVELS = {"deg": 5.0, "cm": 2.0, "px": 10.0}


def quaternion_angle(ra, rb) -> float:
    """Angle (deg, 0..180) between two rotations; the sign of a quaternion does not matter."""
    c = abs(sum(a * b for a, b in zip(MQ.quat(ra), MQ.quat(rb))))
    return math.degrees(2.0 * math.acos(min(1.0, c)))


def wrap(d: float) -> float:
    return (d + 180.0) % 360.0 - 180.0


def _mid(a, b):
    return [(x + y) / 2 for x, y in zip(a, b)]


def _orient(front, up) -> dict:
    """Heading / pitch / roll (deg) of a front and an up vector."""
    h = math.atan2(front[0], -front[1])
    fwd, left = (math.sin(h), -math.cos(h)), (math.cos(h), math.sin(h))
    return {"heading": math.degrees(h), "pitch": math.degrees(math.atan2(up[0] * fwd[0] + up[1] * fwd[1], up[2])),
            "roll": math.degrees(math.atan2(up[0] * left[0] + up[1] * left[1], up[2]))}


def state(ch: dict, model: K.Model, frame: int) -> dict:
    """Everything of one character on one Blender frame that does not need the other side."""
    w = K.character_pose(ch, frame, model)
    lm = model.landmarks_world(w)
    sm, hm = _mid(lm["left_shoulder"], lm["right_shoulder"]), _mid(lm["left_hip"], lm["right_hip"])
    up = [a - b for a, b in zip(sm, hm)]
    s = [a - b for a, b in zip(lm["left_shoulder"], lm["right_shoulder"])]
    hr = w["head"][0]
    return {"world": w, "points": {n: lm[n] for n in POINTS},
            "root": K.sample(K.channel(ch["root_keys"], "location"), frame, ch["interpolation"], (0.0, 0.0, 0.0)),
            "root_yaw": K.sample(K.channel(ch["root_keys"], "rotation_deg"), frame, ch["interpolation"],
                                 (0.0, 0.0, 0.0))[2],
            "torso": _orient(K.mat3_vec(w["torso"][0], (0.0, 0.0, 1.0)), up),
            "head": _orient(K.mat3_vec(hr, (0.0, 0.0, 1.0)), K.mat3_vec(hr, (0.0, 1.0, 0.0))),
            "shoulder_line": math.degrees(math.atan2(s[1], s[0])),
            "elbow_flexion": {x: SC._angle(SC._col(w[f"{x}_upper_arm"], 1), SC._col(w[f"{x}_forearm"], 1))
                              for x in SC.SIDES},
            "sole_cm": {x: 100 * min(q[2] for q in model.hull_points(w, f"{x}_shin")) for x in SC.SIDES}}


def _uv(cam, raster, pts):
    return [tuple(q[:2]) if q else None for q in P.project(cam, raster, pts)]


def frame_diff(a: dict, b: dict, cam_a, cam_b, raster) -> dict:
    """AFTER minus BEFORE of one character on one frame."""
    rot = {}
    for p in PARTS:
        ra, rb = a["world"][p][0], b["world"][p][0]
        par = K.PARENT.get(p)
        r = {"world_deg": quaternion_angle(ra, rb)}
        r["relative_deg"] = r["world_deg"] if par is None else quaternion_angle(
            K.mat3_mul(K.mat3_t(a["world"][par][0]), ra), K.mat3_mul(K.mat3_t(b["world"][par][0]), rb))
        if p in LIMBS:
            r["axis_deg"] = SC._angle(SC._col(a["world"][p], 1), SC._col(b["world"][p], 1))
        rot[p] = r
    names = list(POINTS)
    pa, pb = [a["points"][n] for n in names], [b["points"][n] for n in names]
    u0, u1, u2 = _uv(cam_a, raster, pa), _uv(cam_a, raster, pb), _uv(cam_b, raster, pb)
    pts = {}
    for i, n in enumerate(names):
        e = {"cm": 100 * math.dist(pa[i], pb[i])}
        if u0[i] and u1[i] and u2[i]:
            e.update(px=math.dist(u0[i], u2[i]), pose_px=math.dist(u0[i], u1[i]), camera_px=math.dist(u1[i], u2[i]))
        pts[n] = e
    return {"root_cm": 100 * math.dist(a["root"], b["root"]), "root_yaw_deg": wrap(b["root_yaw"] - a["root_yaw"]),
            "torso_deg": {k: wrap(b["torso"][k] - a["torso"][k]) for k in ("heading", "pitch", "roll")},
            "head_deg": {k: wrap(b["head"][k] - a["head"][k]) for k in ("heading", "pitch", "roll")},
            "shoulder_line_deg": wrap(b["shoulder_line"] - a["shoulder_line"]),
            "elbow_flexion_deg": {s: b["elbow_flexion"][s] - a["elbow_flexion"][s] for s in SC.SIDES},
            "sole_cm": {s: b["sole_cm"][s] - a["sole_cm"][s] for s in SC.SIDES}, "rotation": rot, "points": pts}


def channels(d: dict) -> dict:
    """The reported channels of one frame: name -> (unit, signed or absolute value)."""
    out = {"root position": ("cm", d["root_cm"]), "root yaw": ("deg", d["root_yaw_deg"]),
           "shoulder line": ("deg", d["shoulder_line_deg"])}
    for part in ("torso", "head"):
        for k, v in d[f"{part}_deg"].items():
            out[f"{part} {k}"] = ("deg", v)
    for s, v in d["elbow_flexion_deg"].items():
        out[f"{s} elbow bend"] = ("deg", v)
    for p in LIMBS:
        out[f"{p} direction"] = ("deg", d["rotation"][p]["axis_deg"])
        out[f"{p} rotation"] = ("deg", d["rotation"][p]["world_deg"])
    for n in ("left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_ankle", "right_ankle"):
        out[f"{n} position"] = ("cm", d["points"][n]["cm"])
        if "px" in d["points"][n]:
            out[f"{n} picture (pose)"] = ("px", d["points"][n]["pose_px"])
            out[f"{n} picture (camera)"] = ("px", d["points"][n]["camera_px"])
    return out


def intervals(series: dict, levels: dict | None = None, declared=None) -> list:
    """{frame: channels} -> runs over the reporting level, largest first within a channel. `declared(frame)` -> the
    corrections that cover the frame."""
    lv = {**REPORT_LEVELS, **(levels or {})}
    out = []
    names = sorted({n for c in series.values() for n in c})
    for n in names:
        runs = []
        for f in sorted(series):
            if n not in series[f] or abs(series[f][n][1]) < lv[series[f][n][0]]:
                continue
            if runs and f == runs[-1][-1] + 1:
                runs[-1].append(f)
            else:
                runs.append([f])
        for fs in runs:
            v = [series[f][n][1] for f in fs]
            k = max(range(len(v)), key=lambda i: abs(v[i]))
            cov = [declared(f) for f in fs] if declared else []
            hit = [c for c in cov if c]
            out.append({"channel": n, "unit": series[fs[0]][n][0], "source_frames": [fs[0], fs[-1]], "frames": len(fs),
                        "peak": round(v[k], 2), "peak_frame": fs[k], "mean_abs": round(sum(map(abs, v)) / len(v), 2),
                        "declared_frames": len(hit),
                        "corrections": sorted({f"{e['document']} ({e['kind']}, {e['status']})" for c in hit for e in c}),
                        "undeclared": not hit})
    return out


def _motion(points: dict, fps: float) -> dict:
    """Speed and acceleration of a point series {frame: xyz} in cm per frame / frame^2."""
    fs = sorted(points)
    sp = [100 * math.dist(points[a], points[b]) for a, b in zip(fs, fs[1:]) if b == a + 1]
    ac = [100 * math.dist([x + z for x, z in zip(points[a], points[c])], [2 * y for y in points[b]])
          for a, b, c in zip(fs, fs[1:], fs[2:]) if c == a + 2]

    def q(v):
        s = sorted(v)
        return {"median": round(s[len(s) // 2], 3), "p95": round(s[int(0.95 * (len(s) - 1))], 3),
                "max": round(s[-1], 3)} if s else None
    return {"speed_cm_per_frame": q(sp), "acceleration_cm_per_frame2": q(ac)}


def part_cells(plan: dict, spec: dict, frame: int, *, factor: int = 16) -> dict:
    """In-memory part-ID picture of one frame (no Blender): {cell: [(root, part), ...] nearest first}. Characters
    only: what furniture hides is `yb occlusion check`'s job."""
    from .occlusion import Scene
    sc = Scene(plan, spec, frame, solids={})
    out = {}
    for r in sc.roots:
        rect = sc.character_rect(r)
        if rect is None:
            continue
        c0, c1 = max(0, int(rect[0] // factor)), min(sc.raster.width // factor - 1, int(rect[2] // factor))
        r0, r1 = max(0, int(rect[1] // factor)), min(sc.raster.height // factor - 1, int(rect[3] // factor))
        for gr in range(r0, r1 + 1):
            for gc in range(c0, c1 + 1):
                if (gr, gc) not in out:
                    hits = sc.cast(gc * factor + factor // 2, gr * factor + factor // 2, solids=[])
                    if hits:
                        out[(gr, gc)] = [tuple(h[2].split(":")) for h in hits]
    return out


def mask_diff(ca: dict, cb: dict, root: str) -> dict:
    """Outline overlap, visible share of every part and front / behind changes of one character."""
    a = {c for c, h in ca.items() if h[0][0] == root}
    b = {c for c, h in cb.items() if h[0][0] == root}

    def shares(cells):
        out = {}
        for p in PARTS:
            full = [c for c, h in cells.items() if (root, p) in h]
            out[p] = round(sum(cells[c][0] == (root, p) for c in full) / len(full), 3) if full else None
        return out

    def order(cells):
        n = {}
        for h in cells.values():
            for q in h[1:]:
                if h[0] != q and root in (h[0][0], q[0]):
                    n[(h[0], q)] = n.get((h[0], q), 0) + 1
        return n
    oa, ob = order(ca), order(cb)
    flips = []
    for x, y in {tuple(sorted(k)) for k in (*oa, *ob)}:
        da, db = oa.get((x, y), 0) - oa.get((y, x), 0), ob.get((x, y), 0) - ob.get((y, x), 0)
        if da * db < 0:
            f, g = (x, y) if da > 0 else (y, x)
            flips.append({"before_in_front": ":".join(f), "after_in_front": ":".join(g)})
    return {"outline_iou": round(len(a & b) / len(a | b), 3) if a | b else None,
            "visible_share_before": shares(ca), "visible_share_after": shares(cb), "order_changes": flips}


def _side_summary(rep: dict, root: str) -> dict:
    ev = [e for e in rep["events"] if e["character"] == root and e["class"] == "penetration"]
    fr = {f for e in ev for f in range(e["source_frames"][0], e["source_frames"][1] + 1)}
    return {"frames": len(fr), "max_cm": round(100 * max((e["max_depth_m"] for e in ev), default=0.0), 2),
            "events": [{"part": e["part"], "with": e.get("other_part") or e.get("object"),
                        "source_frames": e["source_frames"], "max_cm": round(100 * e["max_depth_m"], 2)} for e in ev]}


def _check_pair(a: dict, b: dict):
    p = []
    ra, rb = {c["root"] for c in a["characters"]}, {c["root"] for c in b["characters"]}
    if not ra & rb:
        p.append(f"no common character ({sorted(ra)} / {sorted(rb)})")
    if [s["frames"] for s in a.get("shots") or []] != [s["frames"] for s in b.get("shots") or []]:
        p.append("the shots cover different frames")
    if not a.get("shots"):
        p.append("the plans have no shots")
    if tuple(a["source"][k] for k in ("width", "height")) != tuple(b["source"][k] for k in ("width", "height")):
        p.append("the source rasters differ")
    if p:
        raise ValidationError("The two sides cannot be compared: " + "; ".join(p), code="incompatible")
    return ra & rb


def diff(before: dict, after: dict, spec: dict, *, characters=None, frames=None, frame_start: int = 1,
         fps: float = 24.0, levels: dict | None = None, declared: list | None = None, detections: dict | None = None,
         contacts: dict | None = None, collisions: bool = True, mask_step: int = 0, per_frame: bool = True) -> dict:
    """`declared`: [{character, frames [a, b], kind, status, document}] on the way from BEFORE to AFTER (source
    frames). `detections`: {root: {source frame: {landmark: (u, v, score)}}}. `contacts`: a validated contact
    document. `mask_step` N: part pictures on every Nth frame (0 = none)."""
    common = _check_pair(before, after)
    sides = {"before": before, "after": after}
    ch = {k: {c["root"]: c for c in v["characters"]} for k, v in sides.items()}
    raster = P.plan_raster(before)
    keep = None if frames is None else set(frames)
    out = {"schema": SCHEMA, "report_levels": {**REPORT_LEVELS, **(levels or {})},
           "note": "a difference, not a verdict: neither side is ground truth; report levels are not quality limits",
           "characters": {}, "camera": {}, "pairs": []}
    cams = {}
    only = sorted(r for r in common if not characters or r in characters)
    self_ = {k: SC.check(v, spec, characters=only, frames=keep, frame_start=frame_start, fps=fps)
             for k, v in sides.items()}
    coll = {k: CO.check(v, spec, contacts=(contacts or {}).get("contacts"), frames=keep, frame_start=frame_start)
            for k, v in sides.items()} if collisions else None
    states = {}
    for s in before["shots"]:
        lo, hi = s["frames"]
        fs = [f for f in range(lo, hi + 1) if keep is None or f - frame_start in keep]
        if not fs:
            continue
        move = []
        for f in fs:
            cams[f] = tuple(P.plan_camera(v, f) for v in sides.values())
            x, y = cams[f]
            rx, ry = (P.camera_transform(c)[0] for c in (x, y))
            move.append((100 * math.dist(x.location, y.location), quaternion_angle(rx, ry), abs(x.lens - y.lens)))
        out["camera"][s["id"]] = {"max_position_cm": round(max(m[0] for m in move), 3),
                                  "max_rotation_deg": round(max(m[1] for m in move), 3),
                                  "max_lens_mm": round(max(m[2] for m in move), 3),
                                  "changed": any(m[0] > 0.01 or m[1] > 0.005 or m[2] > 0.001 for m in move)}
        roots = [r for r in s.get("characters") or [] if r in only]
        for r in roots:
            m = {k: K.model_for(spec, ch[k][r]) for k in sides}
            st = {k: {f: state(ch[k][r], m[k], f) for f in fs} for k in sides}
            states[(s["id"], r)] = st
            dd = {f - frame_start: frame_diff(st["before"][f], st["after"][f], *cams[f], raster) for f in fs}
            mine = [e for e in declared or [] if e["character"] in (r, None)]

            def cover(f, mine=mine):
                return [e for e in mine if e["frames"][0] <= f <= e["frames"][1]]
            stature = 100 * (m["before"].height if hasattr(m["before"], "height") else
                             (ch["before"][r].get("height_m") or 1.70))
            changed = [f for f, d in dd.items() if any(abs(v) > (0.05 if u == "deg" else 0.05 if u == "cm" else 0.5)
                                                       for u, v in channels(d).values())]
            res = {"shot": s["id"], "source_frames": [fs[0] - frame_start, fs[-1] - frame_start],
                   "frames_changed": len(changed), "changed_range": [changed[0], changed[-1]] if changed else None,
                   "changed_without_declared_correction": [f for f in changed if not cover(f)],
                   "intervals": intervals({f: channels(d) for f, d in dd.items()}, levels, cover),
                   "largest_wrist_move_share_of_height": round(max(d["points"][f"{x}_wrist"]["cm"] for d in dd.values()
                                                                   for x in SC.SIDES) / stature, 3),
                   "motion": {k: {n: _motion({f: st[k][f]["points"][n] for f in fs}, fps)
                                  for n in ("left_wrist", "right_wrist", "left_elbow", "right_elbow")}
                              for k in sides} if len(fs) > 2 else None,
                   "self_collision": {k: _side_summary(self_[k], r) for k in sides},
                   "pose_cues": {k: [c for c in self_[k]["cues"] if c["character"] == r] for k in sides}}
            if coll:
                res["collision"] = {k: _side_summary(coll[k], r) for k in sides}
            det = (detections or {}).get(r)
            if det:
                err = {k: {} for k in sides}
                for i, k in enumerate(sides):
                    for f in fs:
                        for n, d in (det.get(f - frame_start) or {}).items():
                            if n in POINTS:
                                q = _uv(cams[f][i], raster, [st[k][f]["points"][n]])[0]
                                if q:
                                    err[k].setdefault(n, []).append(math.dist(q, d[:2]))
                res["detection_error_px_median"] = {n: [round(sorted(err[k][n])[len(err[k][n]) // 2], 1) if n in err[k]
                                                        else None for k in sides] for n in POINTS
                                                    if n in err["before"]}
            if mask_step:
                res["masks"] = {}
            if per_frame:
                res["per_frame"] = {str(f): {"diff": _round(d), "before": _values(st["before"][f + frame_start]),
                                             "after": _values(st["after"][f + frame_start])} for f, d in dd.items()}
            out["characters"].setdefault(r, []).append(res)
        for i, r in enumerate(roots):
            for o in roots[i + 1:]:
                gap = {k: [_gap(states[(s["id"], r)][k][f], states[(s["id"], o)][k][f], spec, ch[k][r], ch[k][o])
                           for f in fs[:: max(1, len(fs) // 24)]] for k in sides}
                out["pairs"].append({"shot": s["id"], "characters": [r, o],
                                     **{f"min_gap_cm_{k}": round(min(v), 1) for k, v in gap.items()},
                                     "note": "between outline points on up to 24 frames; 0 or less is a collision's job"})
        if mask_step:
            for f in fs[::mask_step]:
                ca, cb = part_cells(before, spec, f), part_cells(after, spec, f)
                for r in roots:
                    next(x for x in out["characters"][r] if x["shot"] == s["id"])["masks"][str(f - frame_start)] = \
                        mask_diff(ca, cb, r)
    if contacts:
        from . import contacts as C
        out["contacts"] = {}
        for k, v in sides.items():
            try:
                ev = C.evaluate(v, contacts, C.resolve(contacts, v), spec, frame_start=frame_start)
                out["contacts"][k] = [{x: c.get(x) for x in ("id", "summary")} for c in ev["contacts"]]
            except (ValidationError, KeyError) as exc:       # e.g. a record's plan without the contact's object
                out["contacts"][k] = {"not_measured": str(exc)[:200]}
    return out


def _gap(a, b, spec, ca, cb) -> float:
    pa = [q for p in PARTS for q in K.model_for(spec, ca).hull_points(a["world"], p)]
    pb = [q for p in PARTS for q in K.model_for(spec, cb).hull_points(b["world"], p)]
    return 100 * min(math.dist(x, y) for x in pa for y in pb)


def _values(s: dict) -> dict:
    return {"torso": {k: round(v, 2) for k, v in s["torso"].items()},
            "head": {k: round(v, 2) for k, v in s["head"].items()}, "root_m": [round(v, 4) for v in s["root"]],
            "elbow_flexion": {k: round(v, 1) for k, v in s["elbow_flexion"].items()},
            "sole_cm": {k: round(v, 2) for k, v in s["sole_cm"].items()}}


def _round(d):
    if isinstance(d, dict):
        return {k: _round(v) for k, v in d.items()}
    return round(d, 2) if isinstance(d, float) else d


def declared_changes(load, after_id: str, before_id: str | None) -> tuple[list, list]:
    """Corrections and stages on the way from BEFORE to AFTER. `load(id)` -> (reconstruction.json, [correction
    documents as (name, doc)]) or None. Walks refit base / stabilizer input / inheritance base backwards.
    -> (declared [{character, frames, kind, status, document, record}], lineage [{record, step}])"""
    out, line, seen, rid = [], [], set(), after_id
    while rid and rid not in seen and rid != before_id:
        seen.add(rid)
        got = load(rid)
        if got is None:
            line.append({"record": rid, "step": "record not found"})
            break
        rec, docs = got
        for name, doc in docs:
            for e in doc.get("entries") or []:
                fr = e.get("frames") or ([e["frame"], e["frame"]] if e.get("frame") is not None else [0, 10 ** 9])
                out.append({"character": e.get("character"), "frames": [fr[0], fr[-1]], "kind": e.get("kind"),
                            "status": e.get("status") or "not stated", "document": name, "record": rid})
        stab = rec.get("stabilization")
        refit = rec.get("partial_refit") or {}
        inp = ((stab or {}).get("input") or {}).get("id")
        base = (rec.get("inheritance") or {}).get("base")
        # an inherited stabilization block belongs to an ancestor: the refit base is then the direct parent
        parent = inp if inp and inp != rid and not docs else refit.get("from") or base
        line.append({"record": rid, "step": ("stabilize " + str((stab or {}).get("profile")) if parent == inp and inp
                                             else "refit" if refit.get("from") else "fit"),
                     "overrides": (stab or {}).get("overrides") if parent == inp and inp else None,
                     "corrections": [n for n, _ in docs], "from": parent})
        rid = parent
    line.append({"record": rid, "step": "BEFORE" if rid and rid == before_id else
                 "end of the recorded chain: BEFORE is not an ancestor of AFTER"})
    return out, line
