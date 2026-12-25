"""(v0.8 R2-D) Own-body guard AFTER stabilization. A stabilizer smooths every channel on its own and never asks whether the
smoothed arm still passes outside the body. This step measures all 45 part pairs of the smoothed poses and, where an arm is
more than the tolerance inside the body, moves that arm by a small, bounded, temporally smooth amount:

    swivel    the arm turns about the line shoulder -> arm end: the hand stays exactly where it is, only the elbow moves
    swing     a turn of the whole arm about one fixed axis of the torso's frame (not used while the arm has a declared contact)

One correction per interval, the one that moves elbow and arm end least; its angle follows a smooth envelope over the
interval, so no frame-to-frame jump and no solver noise comes back. A leg or head penetration is reported, never
corrected (feet are planted, the head follows the face). (v0.8 R4C, profile v0.8r4c) The one exception: two legs that the
SMOOTHING pushed into each other get the angles back they had before it, eased in and out; nothing new is invented. What stays inside after the bounded correction is reported as
unresolved; nothing is hidden. The torso, root, legs, head, camera, other characters and the shot cut are never touched."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

from . import kinematics as K
from . import posefit as PF
from . import selfcollision as SC

VERSION = "yb.self-guard/1"
MAX_DEG = 10.0          # largest turn of an arm; more than this is a reconstruction problem, not a smoothing problem
STEP_DEG = 0.5
REACH = 4               # frames the envelope starts before and ends after the frames that need it
AIM_M = SC.TOLERANCE_M - 0.0005
FAST_M = 0.03           # an arm end that moves farther than this in one frame is tested between the frames too


def module_sha256() -> str:
    h = hashlib.sha256()
    for n in ("selfguard.py", "selfcollision.py"):
        h.update(n.encode() + b"\0" + (Path(__file__).with_name(n)).read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()


def _rot(axis, deg):
    a, (x, y, z) = math.radians(deg), axis
    c, s, t = math.cos(a), math.sin(a), 1 - math.cos(a)
    return (t * x * x + c, t * x * y - s * z, t * x * z + s * y, t * x * y + s * z, t * y * y + c, t * y * z - s * x,
            t * x * z - s * y, t * y * z + s * x, t * z * z + c)


def _unit(v):
    n = math.sqrt(sum(c * c for c in v))
    return tuple(c / n for c in v) if n > 1e-9 else None


def _in_torso(model, w, part, p):
    return K.apply(K.inverse(w["torso"]), K.apply(w[part], p))


def _turned(x, side, axis, deg):
    """x with the arm turned about `axis` (torso frame, through the shoulder)."""
    from .stabilize import _euler_near
    i = [PF.INDEX[f"{side}_upper_arm.{a}"] for a in "xyz"]
    rest = K.rotation(K.REST_LIMB_ON_TORSO)[0]
    ref = [x[k] for k in i]
    r = K.mat3_mul(K.mat3_t(rest), K.mat3_mul(_rot(axis, deg), K.mat3_mul(rest, K.euler_xyz(ref))))
    out = list(x)
    for k, v in zip(i, _euler_near(r, ref)):
        out[k] = v
    return out


def _measure(model, x, only=None):
    return {q: d for q, d in SC.depths(model, model.world_transforms(*PF.to_pose(x, 0.0)), only).items()}


def _side(pair):
    for p in pair:
        if p.endswith(("forearm", "upper_arm")):
            return p.split("_")[0]
    return None


def _axes_at(model, x, side):
    """{name: axis in the torso's frame} for one pose."""
    w = model.world_transforms(*PF.to_pose(x, 0.0))
    s = _in_torso(model, w, f"{side}_upper_arm", (0.0, 0.0, 0.0))
    e = _in_torso(model, w, f"{side}_forearm", (0.0, 0.0, 0.0))
    h = _in_torso(model, w, f"{side}_forearm", (0.0, model.bbox[f"{side}_forearm"][1][1], 0.0))
    return _unit([b - a for a, b in zip(s, h)]), _unit([b - a for a, b in zip(s, e)]), (e, h)


def _need(model, x, side, axis, only):
    """Smallest turn that brings every pair of the arm to the aim, or None."""
    k = int(MAX_DEG / STEP_DEG)
    for i in range(1, k + 1):
        if max(_measure(model, _turned(x, side, axis, i * STEP_DEG), only).values(), default=0.0) <= AIM_M:
            return i * STEP_DEG
    return None


def _envelope(need: dict, frames: list) -> dict:
    """Smooth curve >= need: running maximum over +-REACH, then a raised-cosine mean over the same span. At the first and last
    frame of a shot the curve may stay up (there is nothing on the other side of a cut)."""
    v = [need.get(f, 0.0) for f in frames]
    n = len(v)
    top = [max(v[max(0, i - REACH):i + REACH + 1]) for i in range(n)]
    out = {}
    for i, f in enumerate(frames):
        ws = [(1 + math.cos(math.pi * d / (REACH + 1)), top[i + d]) for d in range(-REACH, REACH + 1) if 0 <= i + d < n]
        out[f] = sum(w * t for w, t in ws) / sum(w for w, _ in ws)
    return out


def _apply(model, out, side, axis, sign, env, lim, tol):
    """({frame: x}, [elbow shift, arm end shift]) of one correction, or None where it leaves the joint limits or makes any
    pair on any frame worse than it was."""
    trial, shift = {}, [0.0, 0.0]
    for f, g in env.items():
        if g < 1e-6:
            continue
        ax = axis or _axes_at(model, out[f], side)[0]
        x = _turned(out[f], side, tuple(sign * c for c in ax), g)
        for a, (lo, hi) in zip("xyz", lim or ()):
            v, v0 = x[PF.INDEX[f"{side}_upper_arm.{a}"]], out[f][PF.INDEX[f"{side}_upper_arm.{a}"]]
            if not min(lo, v0) - 1e-6 <= v <= max(hi, v0) + 1e-6:
                return None
        if max(_measure(model, x).values(), default=0.0) > \
                max(tol, max(_measure(model, out[f]).values(), default=0.0)) + 1e-6:
            return None
        e0, h0 = _axes_at(model, out[f], side)[2]
        e1, h1 = _axes_at(model, x, side)[2]
        shift = [max(shift[0], math.dist(e0, e1)), max(shift[1], math.dist(h0, h1))]
        trial[f] = x
    return (trial, shift) if trial else None


def _between(model, a, b, side_ok) -> dict:
    """{side: [deepest pose, depth]} of the poses a renderer draws between two frames, for arms that move far in one frame."""
    res = {}
    ends = [_axes_at(model, x, s)[2][1] for x in (a, b) for s in ("left", "right")]
    fast = {s for i, s in enumerate(("left", "right")) if s in side_ok and math.dist(ends[i], ends[i + 2]) > FAST_M}
    for k in (0.25, 0.5, 0.75) if fast else ():
        x = [u + (v - u) * k for u, v in zip(a, b)]
        for q, d in _measure(model, x).items():
            if d > SC.TOLERANCE_M and _side(q) in fast and d > res.get(_side(q), (None, 0.0))[1]:
                res[_side(q)] = [x, d]
    return res


LEG = tuple(f"{s}_{p}" for s in ("left", "right") for p in ("thigh", "shin"))
LEG_I = tuple(i for n, i in PF.INDEX.items() if n.split(".")[0] in LEG)


def _legs_back(model, out, before, frames, rep):
    """(v0.8 R4C) Legs hang on the same torso block, so how deep one leg is in the other depends on their own angles only: the angles from before the
    smoothing bring back exactly the clearance the solver had. `_envelope` eases them in over REACH frames."""
    pairs = [q for q in SC.pairs() if q[0] in LEG and q[1] in LEG]
    deep = lambda x: max(_measure(model, x, pairs).values(), default=0.0)
    start = {f: list(out[f]) for f in frames}
    need, first = {}, {}
    for _ in range(6):
        for f in frames:
            d = deep(out[f])
            if d > SC.TOLERANCE_M and need.get(f, 0.0) < 1.0:
                first.setdefault(f, d)
                if deep(before[f]) < first[f]:
                    need[f] = 1.0
        env = _envelope(need, frames) if need else {}
        new = {f: [b + (a - b) * env.get(f, 0.0) if i in LEG_I else b for i, (a, b) in enumerate(zip(before[f], start[f]))] for f in frames}
        if all(new[f] == out[f] for f in frames):
            break
        out.update(new)
    if first:
        rep["legs"] = {"frames": sorted(first), "max_m": round(max(first.values()), 4), "back_to_before_smoothing": sorted(need),
                       "max_after_m": round(max(deep(out[f]) for f in frames), 4)}


def _guard_between(model, out, frames, rep, limits, contact_parts):
    """(v0.8 R3A.1) Clean frames do not make a clean movement: an arm that travels far in one frame can pass through the body
    between two of them. Both frames then get the small turn that clears the pose in between, with the same envelope and limits."""
    log = []
    for _ in range(4):
        hit = {}
        for a, b in zip(frames, frames[1:]):
            for side, (x, d) in _between(model, out[a], out[b], ("left", "right")).items():
                hit.setdefault(side, []).append((d, a, b, x))
        moved = False
        for side, hs in sorted(hit.items()):
            d, a, b, x = max(hs, key=lambda h: h[0])
            only = [q for q in SC.pairs() if any(p.startswith(side) and "arm" in p for p in q)]
            touch = any(p.startswith(side) and "arm" in p for f in range(a - REACH, b + REACH + 1) for p in (contact_parts or {}).get(f, ()))
            found = []
            for name, axis, sign in _options(model, x, side, touch):
                ax = axis or _axes_at(model, x, side)[0]
                g = _need(model, x, side, tuple(sign * c for c in ax), only) if ax else None
                if g:
                    e0, h0 = _axes_at(model, x, side)[2]
                    e1, h1 = _axes_at(model, _turned(x, side, tuple(sign * c for c in ax), g), side)[2]
                    found.append((math.dist(e0, e1) + 2 * math.dist(h0, h1), name, axis, sign, g))
            for _, name, axis, sign, g in sorted(found, key=lambda q: q[0]):
                trial = _apply(model, out, side, axis, sign, _envelope({a: g, b: g}, frames), (limits or {}).get(f"{side}_upper_arm"), SC.TOLERANCE_M)
                if trial is None:
                    continue
                new = {**out, **trial[0]}
                left = _between(model, new[a], new[b], (side,)).get(side, [None, 0.0])[1]
                if left < d - 0.0005:
                    out.update(trial[0])
                    moved = True
                    log.append({"limb": f"{side}_arm", "kind": name, "between_source_frames": [a, b], "turn_deg": g, "depth_before_m": round(d, 4),
                                "depth_after_m": round(left, 4)})
                    break
        if not moved:
            break
    rest = [{"between_source_frames": [a, b], "limb": f"{side}_arm", "depth_m": round(d, 4)} for a, b in zip(frames, frames[1:])
            for side, (_, d) in _between(model, out[a], out[b], ("left", "right")).items()]
    rep["between_frames"] = {"corrections": log, "unresolved": rest}


def _options(model, x, side, touch) -> list:
    """(name, axis in the torso's frame or None = the line to the hand, sign) of the turns allowed for an arm in pose x."""
    ua, options = _axes_at(model, x, side)[1], [("swivel +", None, 1.0), ("swivel -", None, -1.0)]
    if not touch and ua:
        u = _unit([ua[1], -ua[0], 0.0]) or (1.0, 0.0, 0.0)
        v = (ua[1] * u[2] - ua[2] * u[1], ua[2] * u[0] - ua[0] * u[2], ua[0] * u[1] - ua[1] * u[0])
        for k in range(12):
            c, s_ = math.cos(math.pi * k / 6), math.sin(math.pi * k / 6)
            options.append((f"swing {30 * k}", _unit([c * a + s_ * b for a, b in zip(u, v)]), 1.0))
    return options


def guard_track(model, xs: dict, *, limits: dict | None = None, contact_parts: dict | None = None,
                before: dict | None = None, between: bool = False, legs: bool = False) -> dict:
    """xs {source frame: x} of ONE shot. contact_parts {frame: set of parts with a declared contact}. before: the poses the
    stabilizer started from (only for the report). Returns {"x", "changed", "report"}."""
    frames = sorted(xs)
    out = {f: list(xs[f]) for f in frames}
    tol = SC.TOLERANCE_M

    def bad_of(poses):
        res = {}
        for f in frames:
            d = {q: v for q, v in _measure(model, poses[f]).items() if v > tol}
            if d:
                res[f] = d
        return res

    def summary(b):
        return {"frames": len(b), "max_m": round(max((max(d.values()) for d in b.values()), default=0.0), 4),
                "pairs": sorted({" / ".join(q) for d in b.values() for q in d})}
    first = bad_of(out)
    rep = {"version": VERSION, "tolerance_m": tol, "pairs_tested": len(SC.pairs()), "after_stabilization": summary(first),
           "corrections": [], "unresolved": []}
    if before is not None:
        rep["before_stabilization"] = summary(bad_of(before))
    bad = first
    for _ in range(3):
        todo = {}
        for f, d in bad.items():
            for q in d:
                s = _side(q)
                if s:
                    todo.setdefault(s, set()).add(f)
        if not todo:
            break
        moved = False
        for side, fs in sorted(todo.items()):
            only = [q for q in SC.pairs() if any(p.startswith(side) and "arm" in p for p in q)]
            fs, runs = sorted(fs), []
            for f in fs:
                if runs and f - runs[-1][-1] <= 2 * REACH:
                    runs[-1].append(f)
                else:
                    runs.append([f])
            for run in runs:
                worst = max(run, key=lambda f: max((v for q, v in bad[f].items() if _side(q) == side), default=0.0))
                touch = any(p.startswith(side) and "arm" in p for f in range(run[0] - REACH, run[-1] + REACH + 1)
                            for p in (contact_parts or {}).get(f, ()))
                options = _options(model, out[worst], side, touch)
                found = []
                for name, axis, sign in options:
                    need, cost = {}, 0.0
                    for f in run:
                        ax = axis or _axes_at(model, out[f], side)[0]
                        ax = tuple(sign * c for c in ax) if ax else None
                        g = _need(model, out[f], side, ax, only) if ax else None
                        if g is None:
                            need = None
                            break
                        need[f] = g
                        e0, h0 = _axes_at(model, out[f], side)[2]
                        e1, h1 = _axes_at(model, _turned(out[f], side, ax, g), side)[2]
                        cost = max(cost, math.dist(e0, e1) + 2 * math.dist(h0, h1))
                    if need:
                        found.append((cost, name, axis, sign, need))
                for _, name, axis, sign, need in sorted(found, key=lambda q: q[0]):
                    env = _envelope(need, frames)
                    trial = _apply(model, out, side, axis, sign, env, (limits or {}).get(f"{side}_upper_arm"), tol)
                    if trial is None:
                        continue
                    trial, shift = trial
                    out.update(trial)
                    moved = True
                    rep["corrections"].append({
                        "limb": f"{side}_arm", "kind": name, "needed_frames": [run[0], run[-1]],
                        "source_frames": [min(trial), max(trial)], "max_turn_deg": round(max(env[f] for f in trial), 2),
                        "max_turn_change_per_frame_deg": round(max((abs(env[b] - env[a]) for a, b in
                                                                    zip(frames, frames[1:])), default=0.0), 2),
                        "max_elbow_shift_m": round(shift[0], 4), "max_arm_end_shift_m": round(shift[1], 4)})
                    break
        bad = bad_of(out)
        if not bad or not moved:
            break
    if between:
        _guard_between(model, out, frames, rep, limits, contact_parts)
        bad = bad_of(out)
    if legs and before is not None:
        _legs_back(model, out, before, frames, rep)
        bad = bad_of(out)
    rep["final"] = summary(bad)
    for f in sorted(bad):
        for q, d in bad[f].items():
            rep["unresolved"].append({"frame": f, "part": q[0], "other_part": q[1], "depth_m": round(d, 4)})
    return {"x": out, "changed": any(out[f] != list(xs[f]) for f in frames), "report": rep}


def wanted(constraints: dict | None) -> bool:
    """On where the record's own solver settings ask for own-body non-penetration (profile v0.8r2); never for older records."""
    c = constraints or {}
    docs = [c, *(c.get("shots") or [])]
    return any((d.get("solver") or {}).get("self_collision") or (d.get("solver") or {}).get("profile") in ("v0.8r2", "v0.8r3a", "v0.8r3a1", "v0.8r3b", "v0.8r4a", "v0.8r4c") for d in docs)


def _spreads(constraints: dict | None) -> bool:
    """(v0.8 R3A.1) the pose between two frames is guarded as well"""
    docs = [constraints or {}, *((constraints or {}).get("shots") or [])]
    return any((d.get("solver") or {}).get("self_repair_spread") or (d.get("solver") or {}).get("profile") in ("v0.8r3a1", "v0.8r3b", "v0.8r4a", "v0.8r4c") for d in docs)


def _legs(constraints: dict | None) -> bool:
    """(v0.8 R4C) legs the smoothing pushed into each other get their angles back"""
    docs = [constraints or {}, *((constraints or {}).get("shots") or [])]
    return any((d.get("solver") or {}).get("profile") == "v0.8r4c" for d in docs)


def guard_record(record: dict, plan: dict, constraints: dict, spec: dict, *, characters=None, frame_start: int = 1) -> dict:
    """In place on a stabilized record and its plan (both new documents of the stabilizer). {segment: {root: report}}."""
    from . import motionquality as MQ
    from . import stabilize as ST
    from .basemodel import PARTS
    shots = {s.get("segment"): s for s in (constraints or {}).get("shots") or []}
    by_root = {c["root"]: c for c in plan["characters"]}
    out = {}
    for seg in record.get("segments") or []:
        sr = seg.get("solver_result") or {}
        for ch in sr.get("characters") or []:
            root = ch["character"]
            if characters and root not in characters:
                continue
            model = MQ.model_of(spec, ch)
            rows = {d["frame"]: d for d in ch["per_frame"]}
            xs = {f: MQ.vector(d["x"]) for f, d in rows.items()}
            before = {f: MQ.vector((d.get("stabilized") or {}).get("from_x") or d["x"]) for f, d in rows.items()}
            touch = {}
            for part, fs, _ in ST.contact_events(shots.get(seg["id"]), root, sorted(xs))[1]:
                for f in fs:
                    touch.setdefault(f, set()).add(part)
            res = guard_track(model, xs, limits=ST._limits_for(shots.get(seg["id"]), root), contact_parts=touch, before=before,
                              between=_spreads(constraints), legs=_legs(constraints))
            rep = res["report"]
            out.setdefault(seg["id"], {})[root] = rep
            sync_flags(ch, rep)
            if not res["changed"]:
                continue
            for f, d in rows.items():
                if res["x"][f] != xs[f]:
                    d.setdefault("stabilized", {"from_x": d["x"]})["self_guard"] = True
                    d["x"] = MQ.x_dict(res["x"][f])
            pc = by_root.get(root)
            if pc is None:
                continue
            lo, hi = (v + frame_start for v in seg["source_frames"])
            rk, pk = ST.plan_character_keys({f: MQ.vector(MQ.x_dict(v)) for f, v in res["x"].items()},
                                            sr.get("floor_z") or 0.0, frame_start)
            pc["root_keys"] = sorted([k for k in pc["root_keys"] if not lo <= k["frame"] <= hi] + rk, key=lambda q: q["frame"])
            for p in PARTS:
                pc["part_keys"][p] = sorted([k for k in pc["part_keys"].get(p, []) if not lo <= k["frame"] <= hi] + pk[p],
                                            key=lambda q: q["frame"])
    return out


def sync_flags(ch: dict, rep: dict) -> None:
    """The record's own warning about penetration describes the final poses: replaced by this measurement, never dropped."""
    old = [q for q in ch.get("flags") or [] if q.get("flag") == "self_penetration_unresolved"]
    ch["flags"] = [q for q in ch.get("flags") or [] if q not in old]
    if rep["unresolved"]:
        fs = sorted({q["frame"] for q in rep["unresolved"]})
        ch["flags"].append({"frame": None, "flag": "self_penetration_unresolved", "frames": fs,
                            "detail": f"{len(fs)} frame(s) with a part inside the own body after stabilization, up to "
                                      f"{1000 * rep['final']['max_m']:.1f} mm"})
    elif old:
        ch.setdefault("retired_flags", []).extend({**q, "reason": "measured again after stabilization: none left"} for q in old)
