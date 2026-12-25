"""(v0.8 R4C) What a walking person says about the ground, the camera's tilt and the own legs. Stdlib only.

Why. The reference clip S01 kept a straight leg 20 - 25 deg behind (or, one body direction further, 45 deg in front of) the body with its foot 20 cm in
the air. No leg depth was at fault: under the assumed tilt and floor NO standing pose of L2 met the picture, so one foot stood on a floor that was
50 px too low and the other leg was free to float to its keypoints. Which way it floated hung on a few degrees of body direction. Three measured causes,
each with its own switch:
    ground_from_walk   a person of constant height on a flat floor: the distance from the size and the distance from the feet must agree on EVERY frame.
                       Walking towards or away from the camera makes that two equations for two unknowns, tilt and camera height.
    leg_mapping        a detector marks a person's knee and ankle higher than L2's (whose ankle point is its sole): legs that look 25 % too short can
                       only be drawn by swinging them out of the picture plane. The comparison points move, L2 does not.
    walk_motion        the pull towards the key frame before it carries the distance the person's size shows; without it a walker lags (1.7 m on S01).
On ground that passed the test, `planted` names the feet that stand, and only those.

Reliability first. The ground is used only when the person's own frames agree about it (`status` consistent or corrected); otherwise nothing changes and
the reason is written down. A foot is never called planted because it is missing, on one frame, or while its place on the floor moves or lies where
no foot of this body can be."""
from __future__ import annotations

import math

from . import kinematics as K
from .projection import Camera, camera_transform, intrinsics

VERSION = "yb.walk-ground/1"
RULES = {
    "min_frames": 12, "min_range": 1.2,          # frames with the whole person; largest / smallest distance (p90 / p10)
    "spread": 0.025,                             # agreement: robust spread of the camera height, share of the body height
    "gain": 0.5,                                 # a corrected tilt must at least halve the spread
    "max_tilt_deg": 12.0, "max_sd_deg": 1.0, "independent_s": 0.25,
    "head_share": (0.02, 0.17),                  # nose below the top of the box, share of its height: a raised arm is not body height
    "smooth_s": 0.13,
    "stance_px": (0.003, 0.010), "stance_noise": 1.5, "stance_min_s": 0.21, "stance_reach": 0.60, "ease_s": 0.33, "swing_m_s": 1.5, "swing_px": 2.5,        # one floor point explains the ankle to this share of the figure's height
    "knee_prior": (0.93, 0.05), "ankle_prior": (0.855, 0.05), "share_range": (0.70, 1.0), "share_sd": 0.02,
}


def _q(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p * (len(v) - 1) + 0.5))]


def _ray(cam, k, u, v):
    return K.mat3_vec(K.euler_xyz(tuple(cam.rotation_deg)), ((u - k["cx"]) / k["fx"], -(v - k["cy"]) / k["fy"], -1.0))


def figure_height(model) -> float:
    return model.standing + model.offsets["head"][1] + model.bbox["head"][1][1]


def whole_frames(track: dict, raster) -> dict:
    """{frame: box} of the frames that show the whole upright person: detected, not cut, not covered, the head at the top of the box."""
    out = {}
    lo, hi = RULES["head_share"]
    for r in track["observations"]:
        b = r.get("box_px")
        if r.get("predicted") or not b or any(o.startswith(("truncated:", "overlaps:", "possibly_occluded_by:")) for o in r.get("occlusion") or []):
            continue
        if b[0] <= 2 or b[1] <= 2 or b[2] >= raster.width - 2 or b[3] >= raster.height - 2:
            continue
        n = (r.get("keypoints") or {}).get("nose") or {}
        if n.get("px") and n.get("status") == "detected" and not lo <= (n["px"][1] - b[1]) / max(b[3] - b[1], 1.0) <= hi:
            continue
        out[r["frame"]] = b
    return out


def reading(cam, raster, box, height: float) -> tuple | None:
    """(distance on the ground, camera height over the feet, ground point) of a person of this height in this box."""
    k, u = intrinsics(cam, raster), (box[0] + box[2]) / 2
    a, z = _ray(cam, k, u, box[1]), _ray(cam, k, u, box[3])
    na, nz = math.hypot(a[0], a[1]), math.hypot(z[0], z[1])
    if min(na, nz) < 1e-6 or a[2] / na - z[2] / nz < 1e-4:
        return None
    d = height / (a[2] / na - z[2] / nz)
    return d, -z[2] / nz * d, (cam.location[0] + z[0] / nz * d, cam.location[1] + z[1] / nz * d)


def tilted(cams: dict, deg: float) -> dict:
    """The camera track with its first orientation turned about its own horizontal axis; the measured turns between frames stay as they are."""
    if not deg:
        return cams
    r0 = K.euler_xyz(tuple(cams[min(cams)].rotation_deg))
    e, back = K.mat3_mul(r0, K.rot_x(math.radians(deg))), K.mat3_t(r0)
    out = {}
    for f, c in cams.items():
        r = K.matrix_to_euler_xyz(K.mat3_mul(e, K.mat3_mul(back, K.euler_xyz(tuple(c.rotation_deg)))))
        out[f] = Camera(**{**c.__dict__, "rotation_deg": tuple(r)})
    return out


def _spread(v) -> tuple:
    """(robust standard deviation, median); a drift from one end of the shot to the other counts as much as scatter."""
    m = _q(v, 0.5)
    return max(1.4826 * _q([abs(x - m) for x in v], 0.5), (_q(v, 0.9) - _q(v, 0.1)) / 2.563), m


def ground(track: dict, cams: dict, raster, model, fps: float) -> dict:
    """Do the distances from size and from the feet agree, and under which tilt? Changes nothing."""
    R, h = RULES, figure_height(model)
    boxes = {f: b for f, b in whole_frames(track, raster).items() if f in cams}
    doc = {"version": VERSION, "track_id": track.get("track_id"), "frames": len(boxes), "status": "insufficient", "tilt_deg": 0.0}
    if len(boxes) < R["min_frames"]:
        return {**doc, "why": f"the whole person is seen on {len(boxes)} frames; {R['min_frames']} are needed"}

    def at(deg):
        c = tilted({f: cams[f] for f in {min(cams), *boxes}}, deg)
        got = [reading(c[f], raster, b, h) for f, b in boxes.items()]
        return [g for g in got if g]
    now = at(0.0)
    d = [g[0] for g in now]
    if len(now) < R["min_frames"] or _q(d, 0.9) < R["min_range"] * _q(d, 0.1):
        return {**doc, "why": "the person does not come closer or go away enough: size and feet cannot be told apart from the tilt"}
    s0, m0 = _spread([g[1] for g in now])
    n = int(R["max_tilt_deg"] / 0.5)
    best = min(((_spread([g[1] for g in at(i * 0.5)])[0], i * 0.5) for i in range(-n, n + 1)), key=lambda t: (t[0], abs(t[1])))
    for step in (0.25, 0.1):
        best = min([best] + [(_spread([g[1] for g in at(best[1] + q)])[0], best[1] + q) for q in (-step, step)])
    s1, tilt = best
    got = at(tilt)
    mean = sum(g[0] for g in got) / len(got)
    free = max(1.0, len(got) / max(1.0, R["independent_s"] * fps))
    sd = math.degrees(max(s1, 0.005) / max(1e-6, math.sqrt(sum((g[0] - mean) ** 2 for g in got) / len(got) * free)))
    doc.update(spread_m=round(s0, 4), spread_best_m=round(s1, 4), best_tilt_deg=round(tilt, 2), tilt_sd_deg=round(sd, 2), distance_m=[round(min(d), 2), round(max(d), 2)], limit_m=round(R["spread"] * h, 4))
    if s0 <= R["spread"] * h:
        return {**doc, "status": "consistent", "camera_height_m": round(m0, 4)}
    if s1 <= R["spread"] * h and s1 <= R["gain"] * s0 and sd <= R["max_sd_deg"] and abs(tilt) < R["max_tilt_deg"]:
        return {**doc, "status": "corrected", "tilt_deg": round(tilt, 2), "camera_height_m": round(_spread([g[1] for g in got])[1], 4)}
    return {**doc, "status": "inconsistent", "why": "no tilt makes the person's size and feet agree about one flat floor: this ground is not evidence"}


def for_shot(tracks: list, cams: dict, raster, models: list, fps: float) -> dict:
    """The reading of the shot: of all persons whose ground can be used the one that fixes the tilt best; two that disagree cancel each other."""
    docs = [ground(t, cams, raster, m, fps) for t, m in zip(tracks, models)]
    good = sorted((d for d in docs if d["status"] in ("consistent", "corrected")), key=lambda d: d["tilt_sd_deg"])
    out = dict(good[0]) if good else dict(docs[0]) if docs else {"version": VERSION, "status": "insufficient", "tilt_deg": 0.0, "why": "nobody selected"}
    if len(good) > 1 and any(abs(d["best_tilt_deg"] - out["best_tilt_deg"]) > 2.0 + 2.0 * math.hypot(d["tilt_sd_deg"], out["tilt_sd_deg"]) for d in good[1:]):
        out.update(status="inconsistent", tilt_deg=0.0, why="two people ask for different grounds")
    return {**out, "persons": docs}


def path(track: dict, cams: dict, raster, model, fps: float) -> dict:
    """{frame: (x, y)}: where the person's size puts the person, smoothed; only frames that show the whole person."""
    h, half = figure_height(model), max(1, round(RULES["smooth_s"] * fps))
    raw = {f: g[2] for f, b in whole_frames(track, raster).items() if f in cams for g in [reading(cams[f], raster, b, h)] if g}
    mid = {}
    for f in raw:
        near = [raw[g] for g in range(f - half, f + half + 1) if g in raw]
        if len(near) >= 2:
            mid[f] = tuple(_q([p[i] for p in near], 0.5) for i in (0, 1))
    return {f: tuple(sum(p[i] for p in v) / len(v) for i in (0, 1)) for f in mid for v in [[mid[g] for g in range(f - half, f + half + 1) if g in mid]]}


def leg_shares(track: dict, cams: dict, raster, model, fps: float) -> dict:
    """Where this person's detected knee and ankle lie on L2's thigh and shin, once per track. A segment looks at most as long as it is, and an upright
    walker shows each segment at full length once per step: the long end of the projections (p90) measures it; the anthropometric share is the prior."""
    R, h = RULES, figure_height(model)
    lt, ls = math.dist((0, 0, 0), model.offsets["left_shin"]), abs(model.landmarks["left_ankle"][1][1])
    rows, got = {r["frame"]: r for r in track["observations"]}, {"thigh": {"left": [], "right": []}, "shin": {"left": [], "right": []}}
    for f, b in whole_frames(track, raster).items():
        g = reading(cams[f], raster, b, h) if f in cams else None
        if not g:
            continue
        kp, inv, k = rows[f].get("keypoints") or {}, K.inverse(camera_transform(cams[f])), intrinsics(cams[f], raster)
        depth = -K.apply(inv, (g[2][0], g[2][1], cams[f].location[2]))[2]
        for s in ("left", "right"):
            p = [(kp.get(f"{s}_{n}") or {}) for n in ("hip", "knee", "ankle")]
            if depth > 0.1 and all(q.get("px") and q.get("status") == "detected" for q in p):
                got["thigh"][s].append(math.dist(p[0]["px"], p[1]["px"]) * depth / k["fx"] / lt)
                got["shin"][s].append(math.dist(p[1]["px"], p[2]["px"]) * depth / k["fx"] / ls)
    doc = {"version": VERSION, "status": "existing_mapping", "knee_share": 1.0, "ankle_share": 1.0, "segments": {}}
    for seg, name, prior in (("thigh", "knee_share", R["knee_prior"]), ("shin", "ankle_share", R["ankle_prior"])):
        v = {s: q for s, q in got[seg].items() if len(q) >= R["min_frames"]}
        if len(v) < 2:
            return {**doc, "why": "too few frames with both whole legs"}
        top = [_q(q, 0.9) for q in v.values()]
        doc["segments"][seg] = {"frames": min(map(len, v.values())), "longest": [round(t, 3) for t in top], "median": [round(_q(q, 0.5), 3) for q in v.values()]}
        sd = math.hypot(R["share_sd"], abs(top[0] - top[1]) / 2)
        m = (sum(top) / 2 / sd ** 2 + prior[0] / prior[1] ** 2) / (1 / sd ** 2 + 1 / prior[1] ** 2)
        if not R["share_range"][0] - sd <= m:
            return {**doc, "knee_share": 1.0, "ankle_share": 1.0, "why": f"the {seg} looks shorter than any likely one: it may point at the camera all the time"}
        doc[name] = round(min(R["share_range"][1], max(R["share_range"][0], m)), 4)
    return {**doc, "status": "estimated"}


def apply_legs(landmarks: dict, model, doc: dict) -> dict:
    """Landmarks with the knee on L2's thigh and the ankle on its shin at this person's shares. The model's geometry is untouched."""
    out = dict(landmarks)
    if doc.get("status") == "estimated":
        for s in ("left", "right"):
            o = model.offsets[f"{s}_shin"]
            out[f"{s}_knee"] = (f"{s}_thigh", tuple(c * doc["knee_share"] for c in o))
            part, q = model.landmarks[f"{s}_ankle"]
            out[f"{s}_ankle"] = (part, (q[0], q[1] * doc["ankle_share"], q[2]))
    return out


def planted(track: dict, cams: dict, raster, model, floor: float, where: dict, fps: float) -> dict:
    """{frame: {side: (x, y)}}: feet that stand, and the one place on the floor where each stands. The detected ankle's line of sight meets the plane at
    the height where this person's lower ankle is seen (median over the shot). A foot stands over a run of frames when ONE point of that plane explains
    its detected ankle on every frame of the run, to the noise of that ankle's own track, without a drift, within a stride of the body,
    for at least `stance_min_s`. Tested in pixels, because one pixel can be 3 cm of depth; where a
    swinging foot would not leave its pixels fast enough (a small or distant person), nothing is said. A run needs a detection on every frame: a foot that is
    hidden, or still for a moment, is not standing. Use only on ground that passed `ground`."""
    R, rows = RULES, {r["frame"]: r for r in track["observations"] if not r.get("predicted")}
    least, out = max(4, round(R["stance_min_s"] * fps)), {}
    uv = {s: {f: q["px"][:2] for f, r in rows.items() for q in [(r.get("keypoints") or {}).get(f"{s}_ankle") or {}] if f in cams and f in where and q.get("px") and q.get("status") == "detected"} for s in ("left", "right")}
    up = []
    for f, b in whole_frames(track, raster).items():
        if f in uv["left"] and f in uv["right"]:
            d = math.dist(where[f], cams[f].location[:2])
            up.append((b[3] - max(uv["left"][f][1], uv["right"][f][1])) * d / intrinsics(cams[f], raster)["fy"])
    if len(up) < least:
        return {}
    z = floor + min(0.16, max(0.03, _q(up, 0.5)))
    inv = {f: K.inverse(camera_transform(cams[f])) for f in where if f in cams}
    k = {f: intrinsics(cams[f], raster) for f in inv}
    h = figure_height(model)
    size = {f: h * k[f]["fy"] / max(0.3, math.dist(where[f], cams[f].location[:2])) for f in inv}
    for s, det in uv.items():
        g, tol = {}, {}
        jit = [abs(det[f - 1][i] - 2 * det[f][i] + det[f + 1][i]) / size[f] / 1.652 for f in det if f - 1 in det and f + 1 in det for i in (0, 1)]
        if len(jit) < 2 * least:
            continue
        share = min(R["stance_px"][1], max(R["stance_px"][0], R["stance_noise"] * _q(jit, 0.5)))          # this ankle's own detection noise

        def off(f, at):
            c = K.apply(inv[f], (at[0], at[1], z))
            return (k[f]["cx"] - k[f]["fx"] * c[0] / c[2] - det[f][0], k[f]["cy"] + k[f]["fy"] * c[1] / c[2] - det[f][1]) if c[2] < 0 else (1e9, 1e9)

        for f, p in det.items():
            c, d = cams[f], _ray(cams[f], k[f], *p)
            t = (z - c.location[2]) / d[2] if abs(d[2]) > 1e-6 else -1.0
            if t > 0:
                q = (c.location[0] + t * d[0], c.location[1] + t * d[1])
                px, far = share * size[f], math.dist(q, c.location[:2]) or 1.0
                away = [q[i] + (q[i] - c.location[i]) / far * R["swing_m_s"] * R["stance_min_s"] for i in (0, 1)]
                seen = math.dist(off(f, q), off(f, away))              # how far a swinging foot would go in the picture in the time a run needs
                if math.dist(q, where[f]) <= R["stance_reach"] and seen >= R["swing_px"] * px:
                    g[f], tol[f] = q, px

        def fits(run):
            at = tuple(_q([g[f][i] for f in run], 0.5) for i in (0, 1))
            e = [tuple(v / tol[f] for v in off(f, at)) for f in run]
            mid = (len(run) - 1) / 2
            den = sum((i - mid) ** 2 for i in range(len(run)))
            drift = math.hypot(*(sum((i - mid) * q[j] for i, q in enumerate(e)) / den * (len(run) - 1) for j in (0, 1)))
            return at if max(math.hypot(*q) for q in e) <= 2.0 and _q([math.hypot(*q) for q in e], 0.5) <= 1.0 and drift <= 1.5 else None
        runs, fs = [], sorted(g)
        for i, a in enumerate(fs):                       # the longest run from every start
            best, run = None, [a]
            for f in fs[i + 1:]:
                if f != run[-1] + 1:
                    break
                run.append(f)
                if len(run) >= least:
                    at = fits(run)
                    if at is None:
                        break
                    best = (len(run), run[0], run[-1], at)
            if best:
                runs.append(best)
        taken = set()
        for n, a, b, at in sorted(runs, key=lambda r: (-r[0], r[1])):
            if not any(f in taken for f in range(a, b + 1)):
                taken.update(range(a - 1, b + 2))
                for f in range(a, b + 1):
                    out.setdefault(f, {})[s] = at
    return out


def holds(stand: dict, fps: float) -> dict:
    """{frame: {side: (x, y, share, standing)}}: the hold on a standing foot, eased in before the run and out after it. Switched on at once it makes the very
    jump it is there to prevent (27 - 30 deg on S01). Outside the run only the place is held, weakly; the height of a foot in the air is its own."""
    n, out = max(2, round(RULES["ease_s"] * fps)), {}
    for s in ("left", "right"):
        fs = sorted(f for f in stand if s in stand[f])
        runs = []
        for f in fs:
            if runs and f == runs[-1][-1] + 1 and stand[f][s] == stand[f - 1][s]:
                runs[-1].append(f)
            else:
                runs.append([f])
        for r in runs:
            for f in range(r[0] - n, r[-1] + n + 1):
                k = min(f - r[0], r[-1] - f)                          # < 0 outside the run
                u = min(1.0, (k + n + 1) / (n + 2))
                w = u * u * (3.0 - 2.0 * u)
                old = out.get(f, {}).get(s)
                if old is None or w > old[2]:
                    out.setdefault(f, {})[s] = (*stand[f if k >= 0 else r[0]][s], round(w, 4), k >= 0)
    return out
