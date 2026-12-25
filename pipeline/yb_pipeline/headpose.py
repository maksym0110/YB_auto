"""(v0.8 R3B-C) Head direction from the five detected face points, judged on its own: yaw, pitch and roll apart, each with its
uncertainty. Stdlib only, no new detector.

Why not the fit of the body. L2's head is a sphere of 0.129 m whose "nose" is no further out than its eyes, so inside the body fit a
turned or raised head is under- or over-turned, and a head that sits a little beside L2's reads as a turn. Here only the SHAPE of the
face points counts: for every yaw and pitch of a grid the best size, place and roll of an average adult face in the picture follow in
closed form, and what is left over is the error. The size may differ from the body's scale by `SCALE_SD`; the points of a real face may
lie `POINT_M` away from the average one. Weak priors: a head is held level (world), not a fact about any frame.

What it can say. The direction of the HEAD. L2 has no eyes that move, and a gaze to the side of a still head is not seen here. Five points
of an unknown face leave a bias of several degrees (`FLOOR_SD`), most in pitch; hidden points widen the answer, and fewer than three
give none (`assumed`)."""
from __future__ import annotations

import math

from . import kinematics as K
from . import posefit as PF
from .projection import intrinsics

FACE = ("nose", "left_eye", "right_eye", "left_ear", "right_ear")
TEMPLATE = {"nose": (0.0, -0.025, 0.105), "left_eye": (0.031, 0.015, 0.085), "right_eye": (-0.031, 0.015, 0.085),
            "left_ear": (0.072, -0.010, -0.010), "right_ear": (-0.072, -0.010, -0.010)}       # m, adult; x = own left, y = up, z = front
POINT_M = 0.009
SCALE_SD = 0.12
LEVEL_PITCH = (4.0, 16.0)         # mean, sd (deg) of a head's pitch in the world, down positive
LEVEL_ROLL_SD = 10.0
FLOOR_SD = {"yaw": 5.0, "pitch": 7.0, "roll": 4.0}
YAWS = tuple(range(-180, 180, 5))
SEEN_TO = {"nose": 100, "eye": 65, "ear": 25}        # deg the head may turn away from a point's side before the head itself hides it
HIDDEN_SD = 2.5                   # a detector still marks hidden points, near the visible outline: x this error
SAME_EAR_M = 0.03                 # both ears on one spot (S01, A21): the detector marked the near ear twice, the far one is left out
NECK_YAW_SD = 40.0                # deg, head against torso; with a stop at 75
PITCHES = tuple(range(-50, 51, 5))
MIN_POINTS = 3


def _rel(yaw, pitch, roll=0.0):
    """Head axes (left, up, front) in the view frame (right, up, towards the camera); 0, 0, 0 = facing the camera."""
    y, p, r = (math.radians(v) for v in (yaw, pitch, roll))
    ry = (math.cos(y), 0.0, math.sin(y), 0.0, 1.0, 0.0, -math.sin(y), 0.0, math.cos(y))
    return K.mat3_mul(K.rot_z(r), K.mat3_mul(ry, K.rot_x(p)))


def _hidden(n, yaw) -> bool:
    side = 1.0 if n.startswith("left") else -1.0
    # yaw + = the face turns to the right of the picture: the own left side (right in the picture) turns away
    return abs(yaw) > SEEN_TO["nose"] if n == "nose" else (side * yaw > SEEN_TO[n.split("_")[1]] or -side * yaw > 180 - 20)


_GRID = [(yw, p, {n: K.mat3_vec(_rel(yw, p), q)[:2] for n, q in TEMPLATE.items()}, {n: _hidden(n, yw) for n in TEMPLATE})
         for yw in YAWS for p in PITCHES]


def view_rotation(cam, raster, u, v, k=None):
    """World rotation of the view frame of one pixel: x right, y up, z from the subject to the camera."""
    k = k or intrinsics(cam, raster)
    z = [-(u - k["cx"]) / k["fx"], (v - k["cy"]) / k["fy"], 1.0]
    n = math.sqrt(sum(c * c for c in z))
    z = [c / n for c in z]
    n = math.hypot(z[0], z[2])
    x = [z[2] / n, 0.0, -z[0] / n]
    y = [z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]]
    return K.mat3_mul(PF.camera_transform(cam)[0], (x[0], y[0], z[0], x[1], y[1], z[1], x[2], y[2], z[2]))


def world_angles(rot) -> tuple:
    """(yaw, pitch down, roll) in the world of head axes `rot`; yaw as the pipeline's root yaw (0 = facing -Y, + towards +X)."""
    f, left = (rot[2], rot[5], rot[8]), (rot[0], rot[3], rot[6])
    return (math.degrees(math.atan2(f[0], -f[1])), math.degrees(math.asin(max(-1.0, min(1.0, -f[2])))),
            math.degrees(math.asin(max(-1.0, min(1.0, left[2] / max(math.sqrt(max(0.0, 1.0 - f[2] * f[2])), 1e-6))))))


def estimate(points: dict, cam, raster, ppm: float | None, *, body_yaw: float | None = None) -> dict | None:
    """points = {face point: (u, v, weight 0..1)}; ppm = pixels per metre at the head (None: size unknown). -> yaw relative to the line of
    sight with its spread, world yaw / pitch / roll, spreads, an alternative direction when there is one, or None (too few points)."""
    obs = [(n, u, v, w) for n, (u, v, w) in points.items() if n in TEMPLATE and w > 0]
    if len(obs) < MIN_POINTS:
        return None
    at = {n: (u, v) for n, u, v, _ in obs}
    if ppm and len(obs) >= 4 and "left_ear" in at and "right_ear" in at and "nose" in at and math.dist(at["left_ear"], at["right_ear"]) < SAME_EAR_M * ppm:
        far = "left_ear" if at["nose"][0] > at["left_ear"][0] else "right_ear"
        obs = [o for o in obs if o[0] != far]
    sw = sum(w for *_, w in obs)
    mu, mv = sum(w * u for _, u, _, w in obs) / sw, sum(w * v for _, _, v, w in obs) / sw
    size = ppm or 0.0
    if not size:                                     # the spread of the points themselves; the size prior is dropped
        size = math.sqrt(sum(w * ((u - mu) ** 2 + (v - mv) ** 2) for _, u, v, w in obs) / sw) / 0.055
    sig2 = (POINT_M * size) ** 2 + 2.0 ** 2
    rv = view_rotation(cam, raster, mu, mv)
    raw = [(n, complex(u - mu, -(v - mv)), w) for n, u, v, w in obs]
    rows, lost = [], math.log(HIDDEN_SD) * 2
    for yaw, pitch, t, hid in _GRID:
        if body_yaw is None and abs(yaw) > 95:
            continue                                                      # a face from behind needs a body to say so
        pts = [(n, p, w / HIDDEN_SD ** 2 if hid[n] else w) for n, p, w in raw]
        sw_ = sum(w for *_, w in pts)
        mp = sum(w * p for _, p, w in pts) / sw_
        cx = sum(w * t[n][0] for n, _, w in pts) / sw_
        cy = sum(w * t[n][1] for n, _, w in pts) / sw_
        pts = [(n, p - mp, w) for n, p, w in pts]
        e0 = sum(w * abs(p) ** 2 for _, p, w in pts)
        xs = [(complex(t[n][0] - cx, t[n][1] - cy), p, w) for n, p, w in pts]
        d = sum(w * abs(q) ** 2 for q, _, w in xs)
        if d < 1e-9:
            continue
        a = sum(w * q.conjugate() * p for q, p, w in xs) / d              # size and roll in closed form
        s, roll = abs(a), math.degrees(math.atan2(a.imag, a.real))
        if abs(roll) > 60.0 or s <= 0:
            continue
        cost = 0.5 * max(0.0, e0 - s * s * d) / sig2 + sum(w * lost for n, _, w in raw if hid[n])
        if ppm:
            cost += 0.5 * (math.log(s / ppm) / SCALE_SD) ** 2
        w_ = world_angles(K.mat3_mul(rv, _rel(yaw, pitch, roll)))
        cost += 0.5 * ((w_[1] - LEVEL_PITCH[0]) / LEVEL_PITCH[1]) ** 2 + 0.5 * (w_[2] / LEVEL_ROLL_SD) ** 2
        if body_yaw is not None:                                          # weak: a head turns with its neck, not much beyond 75 deg
            turn = abs((w_[0] - body_yaw + 180.0) % 360.0 - 180.0)
            cost += 0.5 * (turn / NECK_YAW_SD) ** 2 + 0.5 * (max(0.0, turn - 75.0) / 8.0) ** 2
        rows.append((cost, yaw, pitch, roll, w_, s))
    if not rows:
        return None
    c0 = min(r[0] for r in rows)
    post = [(math.exp(c0 - r[0]), r) for r in rows if r[0] - c0 < 12.0]
    tot = sum(p for p, _ in post)
    best = min(rows, key=lambda r: r[0])

    def stat(get, floor):
        ref = get(best)
        d = [(p, (get(r) - ref + 180.0) % 360.0 - 180.0) for p, r in post]
        m = sum(p * v for p, v in d) / tot
        return ref + m, math.hypot(math.sqrt(max(0.0, sum(p * (v - m) ** 2 for p, v in d) / tot)), floor)
    out = {"points": sorted(n for n, *_ in obs), "fit_cost": round(best[0], 3), "scale": sum(p * r[5] for p, r in post) / tot}
    for key, get, fl in (("view_yaw", lambda r: r[1], "yaw"), ("yaw", lambda r: r[4][0], "yaw"), ("pitch", lambda r: r[4][1], "pitch"),
                         ("roll", lambda r: r[4][2], "roll")):
        m, sd = stat(get, FLOOR_SD[fl])
        out[key], out[key + "_sd"] = m, sd
    far = [r for r in rows if abs(r[1] - best[1]) >= 30 and r[0] - c0 < 2.0 and                       # another direction, about as good
           all(r[0] <= o[0] for o in rows if abs(o[1] - r[1]) <= 5 and abs(o[2] - r[2]) <= 5)]
    if far:
        r = min(far, key=lambda r: r[0])
        out["alternative"] = {"yaw": round(r[4][0], 1), "pitch": round(r[4][1], 1), "cost_difference": round(r[0] - c0, 2)}
    full = {"nose", "left_eye", "right_eye"} <= {n for n, *_ in obs}
    out["status"] = "ambiguous" if far or out["yaw_sd"] > 20 else "measured" if full and len(obs) >= 4 else "estimated"
    return out


def head_rotation(est: dict):
    """World rotation of the head axes from the estimate."""
    y, p, r = (math.radians(est[k]) for k in ("yaw", "pitch", "roll"))
    f = (math.sin(y) * math.cos(p), -math.cos(y) * math.cos(p), -math.sin(p))
    l0 = (math.cos(y), math.sin(y), 0.0)                                  # horizontal left
    u0 = (f[1] * l0[2] - f[2] * l0[1], f[2] * l0[0] - f[0] * l0[2], f[0] * l0[1] - f[1] * l0[0])
    left = [math.cos(r) * a + math.sin(r) * b for a, b in zip(l0, u0)]
    up = (f[1] * left[2] - f[2] * left[1], f[2] * left[0] - f[0] * left[2], f[0] * left[1] - f[1] * left[0])
    return (left[0], up[0], f[0], left[1], up[1], f[1], left[2], up[2], f[2])


def track(cs, sol, span, inputs) -> dict:
    """(v0.8 R3B-C) The head's angles over a shot, set after the body is solved: per frame `estimate`, then the robust zero-delay smoother of
    headtrack.py on the WORLD angles, so that a body that sways does not shake a still head and a still body does not hold back a turning
    one. Frames without a usable face follow the frames around them and, weakly, a level head in line with the torso (`assumed`).
    A frame whose head could as well be turned another way is reported and counts little."""
    from . import headtrack as HT
    s, m, ras = cs.solver, cs.model, cs.ctx["raster"]
    heading = ((getattr(cs, "mapping_doc", None) or {}).get("heading") or {}).get("frames") or {}
    frames, per, torso = [f for f in span if f in sol], {}, {}
    fw = float(s.get("face_weight", 0.5)) or 1.0
    for f in frames:
        w = m.world_transforms(*PF.to_pose(sol[f]["x"], cs.floor))
        torso[f] = w["torso"][0]
        body = math.degrees(math.atan2(torso[f][3], torso[f][0]))
        inp, cam = inputs.get(f), cs.ctx["cameras"][f]
        pts = {n: (v[0], v[1], min(1.0, v[2] / fw)) for n, v in ((inp or {}).get("kps") or {}).items() if n in FACE}
        depth = -K.apply(K.inverse(PF.camera_transform(cam)), K.apply(w["head"], (0.0, 0.0, 0.0)))[2]
        ppm = intrinsics(cam, ras)["fx"] / depth * (heading.get(str(f)) or {}).get("scale", 1.0) if depth > 0.1 else None
        per[f] = (estimate(pts, cam, ras, ppm, body_yaw=body), body)
    out = {}
    for key, level, prior in (("yaw", None, 35.0), ("pitch", LEVEL_PITCH[0], LEVEL_PITCH[1]), ("roll", 0.0, LEVEL_ROLL_SD)):
        meas, base, ref = [], [], None
        for f in frames:
            e, body = per[f]
            v = e[key] if e else None
            b = body if level is None else level
            if key == "yaw":                                               # one continuous branch
                ref = v if ref is None and v is not None else b if ref is None else ref
                b = ref + (b - ref + 180.0) % 360.0 - 180.0
                v = None if v is None else ref + (v - ref + 180.0) % 360.0 - 180.0
                ref = v if v is not None else b
            noise = None if e is None else max(2.0, math.sqrt(max(0.0, e[key + "_sd"] ** 2 - FLOOR_SD[key] ** 2))) * (4.0 if "alternative" in e else 1.0)
            meas.append(None if e is None else (v, noise))
            base.append(b)
        out[key] = HT.smooth_track(meas, base, accel_sigma=float(s.get("head_accel_sigma_deg", 4.0)), prior_sigma=3 * prior, knee=float(s.get("head_huber", 0.5)),
                                   iterations=int(s.get("head_iterations", 8)), measure_loss="cauchy", measure_knee=2.0)
    lo, hi = [cs.lo[i] for i in HT.HEAD_IDX], [cs.hi[i] for i in HT.HEAD_IDX]
    doc, status, held = {}, {}, []
    for i, f in enumerate(frames):
        e, body = per[f]
        now = {k: out[k][i] for k in out}
        st = e["status"] if e else "assumed"
        rel = K.matrix_to_euler_xyz(K.mat3_mul(K.mat3_t(torso[f]), head_rotation(now)))
        h = [min(max(v, a), b) for v, a, b in zip(rel, lo, hi)]
        if max(abs(a - b) for a, b in zip(rel, h)) > 1.0:
            held.append(f)                                                 # more than the neck allows: the body or the face is wrong
        x = list(sol[f]["x"])
        before = [x[j] for j in HT.HEAD_IDX]
        for j, v in zip(HT.HEAD_IDX, h):
            x[j] = v
        sol[f]["x"] = x
        status[st] = status.get(st, 0) + 1
        near = [g for g in range(f - 3, f + 4) if per.get(g) and per[g][0]]
        doc[str(f)] = {"status": st, **{k: round((now[k] + 180.0) % 360.0 - 180.0, 1) for k in now},
                       **{k + "_sd": round(e[k + "_sd"] if e else {"yaw": 35.0, "pitch": 16.0, "roll": 10.0}[k] if not near else 1.5 * per[near[0]][0][k + "_sd"], 1) for k in now},
                       "relative_yaw": round((now["yaw"] - body + 180.0) % 360.0 - 180.0, 1), "points": e["points"] if e else [],
                       "before_deg": [round(v, 1) for v in before], **({"alternative": e["alternative"]} if e and "alternative" in e else {})}
    return {"version": "yb.head-direction/1", "frames": doc, "status": status, "limited_by_neck": held,
            "rule": "direction of the head from the shape of the face points (yaw, pitch, roll apart), smoothed in the world; not a gaze direction"}
