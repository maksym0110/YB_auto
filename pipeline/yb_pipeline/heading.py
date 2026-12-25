"""(v0.8 R3B-A/B) Body direction of one person over a shot, from several cues that can disagree, with its uncertainty. Stdlib only.

Heading = turn of the torso (its shoulder axis) about the vertical, 0 = facing the camera along the line of sight, + = towards the right of
the picture. A shoulder line gives only |heading|, and only if this person's shoulder width is known: a narrow person facing the camera
and a broad one turned away are the same picture, and so are a turn to the left and the same turn to the right. The cues:
    shoulders   signed width of the detected shoulder line against L2's width at the solved distance = W cos(heading)
    hips        the same with both hips, wider error; one hip alone says nothing about direction and is not used
    head place  ears (or eyes) lie in front of the shoulder line: their offset grows with sin(heading); this gives the SIDE
    face        the head's own direction (headpose.py) minus an unknown neck turn; weak, a person may look sideways
W (one number per track) is estimated together with the heading: prior from measured people, never a value of a task.
A forward-backward pass over a grid of world headings joins the frames (people turn at limited speed; the camera's own turn is taken out
first). Result per frame: mean, spread, share of the answer near the mean, and the other direction when it keeps a real share. The spread
is floored: errors of these cues do not average out over a shot."""
from __future__ import annotations

import math

from . import landmarkmap as LMAP

VERSION = "yb.heading/1"
STEP = 5
GRID = tuple(range(-180, 180, STEP))
W_PRIOR, W_SD = 0.97, 0.07               # detected shoulder joints / L2's shoulder width, for adults of the same height
W_GRID = tuple(round(0.76 + 0.03 * i, 2) for i in range(15))
HIP_PRIOR, HIP_SD = 1.28, 0.18           # the same for the hips (L2's hip joints lie closer together than detected ones)
HEAD_FORWARD, HEAD_FORWARD_SD = 0.07, 0.05       # m, ears in front of the shoulder line of an upright person
HEAD_SIDE_SD = 0.045                     # m, lateral lean and neck
NECK_SD = 32.0
SIDE_LOOK_S = 0.4                        # head place and face err the same way on neighbouring frames: one independent look per this time
RATE_DEG_S, TURN_DEG_S, TURN_SHARE = 48.0, 200.0, 0.15        # spread of a body's turn from frame to frame: standing, and in a quick turn
FLOOR_SD = 6.0
SCALE_SD = {"face": 0.10, "trunk": 0.12, "body": 0.22}       # what stays unknown of size x shoulder width over a whole shot, by its source
TRUNK_M = 0.48                           # m, shoulder line to hip line of an adult of 1.70 m
SCALE_AGREE, SCALE_WINDOW = 0.15, 6      # |ln| to which body and face scale are averaged; frames of the running median


def _n(v, sd):
    return math.exp(-0.5 * (v / sd) ** 2) / sd


def _wrap(d):
    return (d + 180.0) % 360.0 - 180.0


def frame_likelihood(c: dict, w: float, side_power: float = 0.1) -> list:
    """Likelihood of each view-relative heading of GRID (unnormalised). c: cues of one frame (`cues`)."""
    out = []
    for g in GRID:
        a = math.radians(g)
        cs, sn = math.cos(a), math.sin(a)
        p = 1.0
        if c.get("shoulders") is not None:
            sd = math.hypot(0.05, c.get("noise", 0.02))
            p *= (1 + ((c["shoulders"] - w * cs) / sd) ** 2 / 3) ** -2          # Student t: far off still prefers the nearest
        if c.get("hips") is not None:
            p *= (0.95 * _n(c["hips"] - HIP_PRIOR * w / W_PRIOR * cs, math.hypot(0.16, HIP_SD * cs)) + 0.05)
        if c.get("head_side") is not None:
            sd = math.hypot(HEAD_SIDE_SD, HEAD_FORWARD_SD * sn)
            p *= (0.95 * _n(c["head_side"] - c.get("head_forward", HEAD_FORWARD) * sn, sd) * 0.05 + 0.05 * 0.2) ** side_power
        if c.get("face") is not None:
            sd = math.hypot(NECK_SD, c["face_sd"])
            p *= (0.85 * _n(_wrap(c["face"] - g), sd) * sd + 0.15 * 0.3) ** side_power
        elif c.get("face_missing"):                      # no face at all although the head is in the picture: seen from behind
            p *= (0.15 + 0.85 * (0.5 - 0.5 * cs)) ** side_power
        out.append(p)
    return out


SPEEDS = tuple(range(-240, 241, 40))      # deg/s, turning speeds of `_momentum`
ACCEL_DEG_S2, CALM_DEG_S, CALM_S = 500.0, 90.0, 0.5       # how fast a body's turn changes; most of the time it hardly turns


def _momentum(lk: list, fs: list, fps: float) -> list:
    """(v0.8 R4B) Posterior per frame when a turning body keeps turning: state = heading and turning speed. The shoulder line gives the turn away
    from the front, not its side, so a body that turns THROUGH the front and one that turns up to it and back draw the same outline. Only the second
    has to stop and start again within a few frames; without the speed as a state both cost the same, and a head that keeps facing the camera then
    decides wrongly (R3B: 61 % covered)."""
    n, dt, ns = len(GRID), 1.0 / fps, len(SPEEDS)
    p = min(0.4, 0.5 * (ACCEL_DEG_S2 * dt / (SPEEDS[1] - SPEEDS[0])) ** 2)
    calm = [math.exp(-0.5 * (v / CALM_DEG_S) ** 2 * dt / CALM_S) for v in SPEEDS]
    move = []
    for v in SPEEDS:
        k = math.floor(v * dt / STEP)
        move.append((k, v * dt / STEP - k))

    def step(a, back=False):
        def shift(q):
            out = []
            for row, (k, u) in zip(q, move):
                if back:
                    out.append([(1 - u) * row[(i + k) % n] + u * row[(i + k + 1) % n] for i in range(n)])
                else:
                    out.append([(1 - u) * row[(i - k) % n] + u * row[(i - k - 1) % n] for i in range(n)])
            return out

        def change(q):
            out = []
            for j in range(ns):
                lo, hi = q[max(0, j - 1)], q[min(ns - 1, j + 1)]
                out.append([p * a_ + (1 - 2 * p) * b_ + p * c_ for a_, b_, c_ in zip(lo, q[j], hi)])
            return out
        if back:
            return shift(change([[calm[j] * v for v in q] for j, q in enumerate(a)]))
        return [[calm[j] * v for v in q] for j, q in enumerate(change(shift(a)))]

    def norm(a):
        z = sum(map(sum, a)) or 1e-300
        return [[v / z for v in q] for q in a]
    start = [math.exp(-0.5 * (v / CALM_DEG_S) ** 2) for v in SPEEDS]
    al, a = [], None
    for i, l in enumerate(lk):
        if i == 0:
            a = [[s * v for v in l] for s in start]
        else:
            for _ in range(min(12, fs[i] - fs[i - 1])):
                a = step(a)
            a = [[u * v for u, v in zip(q, l)] for q in a]
        a = norm(a)
        al.append(a)
    out, b = [None] * len(lk), [[1.0] * n for _ in SPEEDS]
    for i in range(len(lk) - 1, -1, -1):
        post = [sum(al[i][j][g] * b[j][g] for j in range(ns)) for g in range(n)]
        z = sum(post) or 1e-300
        out[i] = [v / z for v in post]
        if i:
            b = [[u * v for u, v in zip(q, lk[i])] for q in b]
            for _ in range(min(12, fs[i] - fs[i - 1])):
                b = step(b, True)
            b = norm(b)
    return out


def track(cues: dict, base: dict, fps: float, *, momentum: bool = False) -> dict | None:
    """cues = {frame: cue dict}, base = {frame: world heading of "facing the camera" there}. -> {"width", "frames": {f: {...}}}
    momentum (v0.8 R4B, solver.heading_momentum, off by default): the direction from `_momentum` at the estimated width."""
    fs = sorted(f for f, c in cues.items() if c.get("shoulders") is not None or c.get("hips") is not None)
    if not fs:
        return None
    n = len(GRID)
    shift = {f: base[f] / STEP for f in fs}                          # world grid index = view index + shift

    def world(lik, s):                                               # view-relative likelihood read at the world grid
        k = math.floor(s)
        u = s - k
        return [(1 - u) * lik[(i - k) % n] + u * lik[(i - k - 1) % n] for i in range(n)]
    trans = []
    for a, b in zip(fs, fs[1:]):
        dt = (b - a) / fps
        sd, quick = max(2.0, RATE_DEG_S * dt), max(5.0, TURN_DEG_S * dt)
        m = min(n // 2 - 1, int(3 * quick / STEP) + 1)
        k = [(1 - TURN_SHARE) * _n(STEP * j, sd) + TURN_SHARE * _n(STEP * j, quick) for j in range(-m, m + 1)]
        t = sum(k)
        trans.append((m, [v / t for v in k]))

    def conv(p, tr):
        m, k = tr
        return [sum(k[j + m] * p[(i - j) % n] for j in range(-m, m + 1)) for i in range(n)]
    total, runs, power = 0.0, [], min(1.0, 1.0 / (SIDE_LOOK_S * fps))
    for w in W_GRID:
        lk = [world(frame_likelihood(cues[f], w, power), shift[f]) for f in fs]
        logz, al = 0.0, []
        for i, l in enumerate(lk):
            p = [v / n for v in l] if i == 0 else [a * b for a, b in zip(conv(al[-1], trans[i - 1]), l)]
            z = sum(p) or 1e-300
            logz += math.log(z)
            al.append([v / z for v in p])
        be, q = [None] * len(fs), [1.0] * n
        for i in range(len(fs) - 1, -1, -1):
            be[i] = q
            if i:
                q = conv([a * b for a, b in zip(q, lk[i])], trans[i - 1])
                z = sum(q) or 1e-300
                q = [v / z for v in q]
        # frames of one shot share their errors: the width is judged as from one independent look per second
        eff = max(1.0, (fs[-1] - fs[0]) / fps) / len(fs)
        runs.append((w, logz * eff - 0.5 * ((w - W_PRIOR) / W_SD) ** 2, al, be))
    top = max(r[1] for r in runs)
    ws = [math.exp(r[1] - top) for r in runs]
    total = sum(ws)
    mean_w = sum(a * r[0] for a, r in zip(ws, runs)) / total
    sd_w = math.sqrt(max(0.0, sum(a * (r[0] - mean_w) ** 2 for a, r in zip(ws, runs)) / total))
    out = {}
    turning = _momentum([world(frame_likelihood(cues[f], mean_w, power), shift[f]) for f in fs], fs, fps) if momentum and len(fs) > 2 else None
    for i, f in enumerate(fs):
        post = [0.0] * n
        for a, (_, _, al, be) in zip(ws, runs):
            p = [x * y for x, y in zip(al[i], be[i])]
            z = sum(p) or 1e-300
            for j in range(n):
                post[j] += a / total * p[j] / z
        if turning:
            post = turning[i]
        k = max(range(n), key=lambda j: sum(post[(j + d) % n] for d in range(-3, 4)))
        near = [(_wrap(GRID[(k + d) % n] - GRID[k]), post[(k + d) % n]) for d in range(-9, 10)]
        mass = sum(p for _, p in near)
        m = sum(v * p for v, p in near) / mass
        sd = math.sqrt(max(0.0, sum((v - m) ** 2 * p for v, p in near) / mass))
        rest = {j: post[j] for j in range(n) if abs(_wrap(GRID[j] - GRID[k])) > 45}
        view = _wrap(GRID[k] + m - base[f])
        # an error of the size is the same on every frame and cannot average out; near the front (and the back) the shoulder line hardly
        # changes with the heading, so it costs most there
        a = abs(math.radians(view))
        common = min(22.0 if cues[f].get("scale_from", "face") != "body" else 40.0, math.degrees(SCALE_SD[cues[f].get("scale_from", "face")] * abs(math.cos(a)) / max(abs(math.sin(a)), 1e-3)))
        e = {"heading": round(_wrap(GRID[k] + m), 2), "sd": round(math.hypot(sd, FLOOR_SD, common), 2), "share": round(mass, 3),
             "view_heading": round(view, 2), "scale": cues[f].get("scale", 1.0), "scale_from": cues[f].get("scale_from", "body")}
        if rest and 1 - mass > 0.15:
            j = max(rest, key=rest.get)
            e["alternative"] = {"heading": round(_wrap(GRID[j]), 1), "share": round(1 - mass, 3)}
        out[f] = e
    return {"version": VERSION, "width": round(mean_w, 4), "width_sd": round(sd_w, 4), "frames": out,
            "ambiguous_frames": [f for f, e in out.items() if e["share"] < 0.75],
            "cue_frames": {k: sum(1 for f in fs if cues[f].get(k) is not None) for k in ("shoulders", "hips", "head_side", "face")}}


def cues(cs, inputs: dict, depth: dict) -> tuple:
    """({frame: cues}, {frame: world heading of "facing the camera"}) of a CharacterSolver's track. depth = {frame: (fx, {landmark: depth m})}
    of a first solution: only the scale is taken from it, never its heading."""
    from . import headpose as HP
    from . import kinematics as K
    out, base, head, trunk = {}, {}, {}, {}
    face_of = lambda inp: {n: (v[0], v[1], min(1.0, v[2] / fw)) for n, v in inp["used"].items() if n in HP.FACE}
    m, ras = cs.model, cs.ctx["raster"]
    wsh, whi = 2 * abs(m.offsets["left_upper_arm"][0]), 2 * abs(m.offsets["left_thigh"][0])
    fw = float(cs.solver.get("face_weight", 0.5)) or 1.0
    # Scale: the body's distance in the first solution is only as good as its feet (a person walking up to the camera with hidden feet
    # was placed up to 2.3x too far away). The size of the face says the same thing without the body; where they disagree, it decides.
    for f, inp in inputs.items():
        d = depth.get(f)
        est = HP.estimate(face_of(inp), cs.ctx["cameras"][f], ras, None) if inp and d else None
        z = (d[1]["left_shoulder"] + d[1]["right_shoulder"]) / 2 if d else 0.0
        u = inp["used"] if inp else {}
        front = est and all(k in u for k in ("left_shoulder", "right_shoulder")) and u["left_shoulder"][0] > u["right_shoulder"][0]
        if front and est["status"] != "ambiguous" and len(est["points"]) >= 4 and z > 0.1:       # (a head from behind has no size here)
            head[f] = math.log(est["scale"] * z / d[0])
        four = [u.get(k) for k in ("left_shoulder", "right_shoulder", "left_hip", "right_hip")]
        if all(four) and min(q[2] for q in four) >= 0.45 and z > 0.1:
            t = math.hypot(four[0][0] + four[1][0] - four[2][0] - four[3][0], four[0][1] + four[1][1] - four[2][1] - four[3][1]) / 2
            trunk[f] = math.log(max(t, 1.0) * z / d[0] / (TRUNK_M * LMAP.figure_height(m) / 1.70))
    both = sorted(trunk[f] - head[f] for f in trunk if f in head)
    if len(both) >= 5:                                           # this person's own trunk length, where the face gives the size as well
        trunk = {f: v - both[len(both) // 2] for f, v in trunk.items()}
    for f, inp in inputs.items():
        d = depth.get(f)
        if not inp or not d:
            continue
        e, src = 0.0, "body"
        for name, vals in (("face", head), ("trunk", trunk)):
            near = sorted(vals[g] for g in range(f - SCALE_WINDOW, f + SCALE_WINDOW + 1) if g in vals)
            if len(near) >= 3:
                e, src = near[len(near) // 2], name
                break
        else:                                                    # neither near this frame: the nearest measured stretch of the shot
            vals = head or trunk
            g = min(vals, key=lambda q: abs(q - f), default=None)
            if g is not None and len(vals) >= 3:
                near = sorted(vals[q] for q in vals if abs(q - g) <= SCALE_WINDOW)
                e = near[len(near) // 2]
        kp = {n: v for n, v in inp["used"].items()}
        cam = cs.ctx["cameras"][f]
        z = (d[1]["left_shoulder"] + d[1]["right_shoulder"]) / 2
        if z < 0.1:
            continue
        c = {"scale": round(math.exp(e * (0.5 if abs(e) < SCALE_AGREE else 1.0)), 3), "scale_from": src}
        ppm = d[0] / z * c["scale"]
        ls, rs, lh, rh = (kp.get(k) for k in ("left_shoulder", "right_shoulder", "left_hip", "right_hip"))
        good = lambda a, b: a and b and min(a[2], b[2]) >= 0.45
        if good(ls, rs):
            c["shoulders"] = math.copysign(math.dist(ls[:2], rs[:2]), ls[0] - rs[0]) / (ppm * wsh)
            c["noise"] = 0.5 * cs.solver["pixel_sigma_fraction"] * inp["scale"] / (ppm * wsh)
            mid = ((ls[0] + rs[0]) / 2, (ls[1] + rs[1]) / 2)
        elif good(lh, rh):
            mid = ((lh[0] + rh[0]) / 2, (lh[1] + rh[1]) / 2)
        else:
            continue
        if good(lh, rh):
            c["hips"] = math.copysign(math.dist(lh[:2], rh[:2]), lh[0] - rh[0]) / (ppm * whi)
        rv = HP.view_rotation(cam, ras, *mid)
        base[f] = math.degrees(math.atan2(rv[2], -rv[5]))
        face = face_of(inp)
        est = HP.estimate(face, cam, ras, ppm)
        ears, eyes = [face.get(n) for n in ("left_ear", "right_ear")], [face.get(n) for n in ("left_eye", "right_eye")]
        if good(ls, rs) and (all(ears) or all(eyes)):
            q = ears if all(ears) else eyes
            c["head_side"] = ((q[0][0] + q[1][0]) / 2 - mid[0]) / ppm
            if not all(ears):
                c["head_forward"] = HEAD_FORWARD + 0.09
        if est:
            c["face"], c["face_sd"] = est["view_yaw"], est["view_yaw_sd"]
        elif not face and "head" not in inp["inferred"] and "head" not in inp["hidden"]:
            c["face_missing"] = True
        out[f] = c
    return out, base


def hip_width(cu: dict, width: float) -> tuple:
    """(hip width against L2's, frames): the hip line over the shoulder line does not depend on the heading, so it scales the shoulder width."""
    r = sorted(c["hips"] / c["shoulders"] for c in cu.values() if c.get("hips") and c.get("shoulders") and abs(c["shoulders"]) > 0.45)
    if len(r) < 12:
        return 1.0, len(r)
    return max(0.9, min(1.6, width * r[len(r) // 2])), len(r)
