"""(v0.7 R12.1-B) Temporal motion-quality diagnostics of solved characters. Stdlib only.

Everything here MEASURES; nothing changes a pose. Definitions (MOTION_STABILIZATION_SPEC.md §3):

  frames        source frames n of one shot segment (a scene plan's Blender frame is n + frame_start); every
                measure is computed inside one segment only, never across a shot boundary.
  fps           the clip's frame rate; rates are given per second (deg/s, deg/s^2, deg/s^3, m/s) so clips of other
                frame rates compare; the local window is HF_WINDOW_S seconds (half-width k = round(HF_WINDOW_S*fps),
                at least 2; k = 3 at 24 fps).
  increment     u_f = log(R_f R_{f-1}^T): the rotation (deg, vector) from frame f-1 to f, in the parent's frame for a
                relative rotation and in the world for a world rotation.
  speed         |u_f| * fps (deg/s).    acceleration  |u_{f+1} - u_f| * fps^2.    jerk  |u_{f+1} - 2u_f + u_{f-1}| * fps^3.
  hf            high-frequency residual: the distance (deg) of R_f from the quadratic least-squares fit (Savitzky-Golay)
                through the rotation vectors log(R_f^T R_{f+j}), j = -k..k. Zero for any motion that is quadratic over the
                window; white noise of std s per axis gives about s*sqrt(1 - c0) per axis (c0 = the centre weight).
                The same residual of a 2D point (px) or a 3D point (mm) is its `hf`.
  reversal      a frame where the increment turns back (u_f . u_{f+1} < 0) while both exceed REVERSAL_DEG_S / fps.
  image hf      per part: the median hf (px) of the part's 8 box corners projected through the frame's camera (only
                corners inside the picture over the whole window; at least 4 of 8, else the part is not in view),
                divided by the figure's projected height (per mille, "permille_h"): what a viewer sees vibrate,
                independent of resolution and figure size. Camera motion is common to every point and is quadratic over
                the window for a smooth camera; it is reported separately (`camera`).
  support       per part and frame, from the DETECTIONS (SUPPORT_KEYPOINTS): for each keypoint the part moves, the
                low-passed 2D speed of that keypoint relative to its anchor (fraction of the figure height per second)
                divided by the noise of the same relative series (robust hf); the part's ratio is the largest over its
                keypoints. The body centre (`centre`: shoulders and hips) is measured against a static world point
                projected through the frame's camera, so camera motion is not counted. A ratio >= SUPPORT_RATIO is
                `supported` motion; a model hf without it is `unsupported_oscillation`.
  instability   per frame: the largest unsupported image hf of any part (permille_h); intervals are runs above
                INTERVAL_PERMILLE (or 2 x the shot's median, whichever is larger), ranked by their integral.

These are diagnostics, not acceptance thresholds: no gate in assess / select / qc / release uses them."""
from __future__ import annotations

import math

from . import kinematics as K
from . import posefit as PF
from .basemodel import PARTS

VERSION = "yb.motion-quality/1"
HF_WINDOW_S = 0.125
REVERSAL_DEG_S = 6.0
INTERVAL_PERMILLE = 1.5
SUPPORT_RATIO = 3.0
REST_DEG_S = 12.0
REST_MIN_S = 0.5
LOCAL_NOISE_S = 0.5          # half window of the local keypoint noise (support ratio, guard)
LOCAL_NOISE_CAP = 3.0        # local noise <= this x the series' global noise
NOISE_QUANTILE = 0.25        # keypoint noise from the lower quartile of the residual norms (R12.1): genuine motion
RAYLEIGH_MEDIAN_OVER_Q25 = 1.5523   # leaves large residuals only near its accelerations, noise leaves them everywhere;
                                    # x this factor = the median-based value for pure 2D Gaussian noise
VISUAL_PARTS = PARTS
_SH = ("left_shoulder", "right_shoulder")
_HIPS = ("left_hip", "right_hip")
# per part: [(keypoint, anchor keypoints)]: the part moves when a keypoint of its own or of a part it carries moves
# relative to its parent's anchor (an upper arm carries the wrist: its twist moves the wrist, not the elbow)
SUPPORT_KEYPOINTS = {
    "torso": [("left_shoulder", _HIPS), ("right_shoulder", _HIPS)],
    "head": [(n, _SH) for n in ("nose", "left_eye", "right_eye", "left_ear", "right_ear")],
    "left_upper_arm": [("left_elbow", ("left_shoulder",)), ("left_wrist", ("left_shoulder",))],
    "right_upper_arm": [("right_elbow", ("right_shoulder",)), ("right_wrist", ("right_shoulder",))],
    "left_forearm": [("left_wrist", ("left_elbow",))],
    "right_forearm": [("right_wrist", ("right_elbow",))],
    "left_thigh": [("left_knee", ("left_hip",)), ("left_ankle", ("left_hip",))],
    "right_thigh": [("right_knee", ("right_hip",)), ("right_ankle", ("right_hip",))],
    "left_shin": [("left_ankle", ("left_knee",))],
    "right_shin": [("right_ankle", ("right_knee",))],
}


# ---------------------------------------------------------------- small vector / rotation helpers

def vsub(a, b):
    return [x - y for x, y in zip(a, b)]


def vadd(a, b):
    return [x + y for x, y in zip(a, b)]


def vscale(a, s):
    return [x * s for x in a]


def vnorm(a):
    return math.sqrt(sum(x * x for x in a))


def vdot(a, b):
    return sum(x * y for x, y in zip(a, b))


def log_rot(r) -> list:
    """Rotation vector (deg) of a row-major 3x3 rotation."""
    tr = max(-1.0, min(1.0, (r[0] + r[4] + r[8] - 1.0) / 2.0))
    a = math.acos(tr)
    if a < 1e-9:
        return [0.0, 0.0, 0.0]
    if a > math.pi - 1e-5:                      # axis from the symmetric part
        xx, yy, zz = (r[0] + 1) / 2, (r[4] + 1) / 2, (r[8] + 1) / 2
        ax = [math.sqrt(max(0.0, xx)), math.sqrt(max(0.0, yy)), math.sqrt(max(0.0, zz))]
        i = max(range(3), key=lambda j: ax[j])
        if i == 0:
            ax[1], ax[2] = math.copysign(ax[1], r[1] + r[3]), math.copysign(ax[2], r[2] + r[6])
        elif i == 1:
            ax[0], ax[2] = math.copysign(ax[0], r[1] + r[3]), math.copysign(ax[2], r[5] + r[7])
        else:
            ax[0], ax[1] = math.copysign(ax[0], r[2] + r[6]), math.copysign(ax[1], r[5] + r[7])
        n = vnorm(ax) or 1.0
        return [math.degrees(a) * c / n for c in ax]
    s = math.degrees(a) / (2.0 * math.sin(a))
    return [(r[7] - r[5]) * s, (r[2] - r[6]) * s, (r[3] - r[1]) * s]


def exp_rot(v) -> tuple:
    """Row-major rotation of a rotation vector (deg) (Rodrigues)."""
    a = math.radians(vnorm(v))
    if a < 1e-12:
        return (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    x, y, z = (math.radians(c) / a for c in v)
    c, s = math.cos(a), math.sin(a)
    t = 1.0 - c
    return (t * x * x + c, t * x * y - s * z, t * x * z + s * y,
            t * x * y + s * z, t * y * y + c, t * y * z - s * x,
            t * x * z - s * y, t * y * z + s * x, t * z * z + c)


def quat(r) -> tuple:
    """(w, x, y, z) of a row-major rotation (w >= 0 branch)."""
    tr = r[0] + r[4] + r[8]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = (0.25 * s, (r[7] - r[5]) / s, (r[2] - r[6]) / s, (r[3] - r[1]) / s)
    elif r[0] > r[4] and r[0] > r[8]:
        s = math.sqrt(1.0 + r[0] - r[4] - r[8]) * 2
        q = ((r[7] - r[5]) / s, 0.25 * s, (r[1] + r[3]) / s, (r[2] + r[6]) / s)
    elif r[4] > r[8]:
        s = math.sqrt(1.0 + r[4] - r[0] - r[8]) * 2
        q = ((r[2] - r[6]) / s, (r[1] + r[3]) / s, 0.25 * s, (r[5] + r[7]) / s)
    else:
        s = math.sqrt(1.0 + r[8] - r[0] - r[4]) * 2
        q = ((r[3] - r[1]) / s, (r[2] + r[6]) / s, (r[5] + r[7]) / s, 0.25 * s)
    return q if q[0] >= 0 else tuple(-c for c in q)


def quantile(v, p):
    v = sorted(a for a in v if a is not None)
    if not v:
        return None
    i = p * (len(v) - 1)
    lo = int(math.floor(i))
    hi = min(len(v) - 1, lo + 1)
    return v[lo] + (v[hi] - v[lo]) * (i - lo)


def stats(v) -> dict:
    v = [a for a in v if a is not None]
    if not v:
        return {"n": 0, "median": None, "p90": None, "p95": None, "max": None}
    r = lambda a: round(a, 4)
    return {"n": len(v), "median": r(quantile(v, 0.5)), "p90": r(quantile(v, 0.9)), "p95": r(quantile(v, 0.95)),
            "max": r(max(v))}


def half_window(fps: float) -> int:
    return max(2, int(round(HF_WINDOW_S * fps)))


def sg_weights(k: int) -> list:
    """Centre weights of the quadratic Savitzky-Golay fit over j = -k..k."""
    d = (2 * k + 3) * (2 * k + 1) * (2 * k - 1)
    return [(3 * (3 * k * k + 3 * k - 1) - 15 * j * j) / d for j in range(-k, k + 1)]


# ---------------------------------------------------------------- pose access

def vector(d: dict) -> list:
    """Solver vector of a record's per_frame `x` (dict form) or a list."""
    if isinstance(d, (list, tuple)):
        return list(d)
    x = [0.0] * PF.N
    x[0], x[1] = d["root_xy"]
    x[2], x[3] = d["root_yaw_deg"], d["torso_z"]
    for p, axes in PF.AXES.items():
        for i, a in enumerate(axes):
            x[PF.INDEX[f"{p}.{a}"]] = d["parts"][p][i]
    return x


def x_dict(x) -> dict:
    """The record's per_frame `x` form of a solver vector (5 decimals, as the solver writes it)."""
    return {"root_xy": [round(x[0], 5), round(x[1], 5)], "root_yaw_deg": round(x[2], 4), "torso_z": round(x[3], 5),
            "parts": {p: [round(x[PF.INDEX[f"{p}.{a}"]], 4) for a in PF.AXES[p]] for p in PARTS}}


def model_of(spec: dict, ch: dict) -> K.Model:
    return K.model_for(spec, {"template_actor": ch.get("template_actor") or "actor01", "height_m": ch.get("height_m")})


def rotations(model: K.Model, x, floor: float = 0.0):
    """(world, relative, world transforms): per part rotation matrices; relative = to the parent (torso: world)."""
    w = model.world_transforms(*PF.to_pose(x, floor))
    world = {p: w[p][0] for p in w}
    rel = {p: (world[p] if K.PARENT.get(p) is None else K.mat3_mul(K.mat3_t(world[K.PARENT[p]]), world[p]))
           for p in world}
    return world, rel, w


# ---------------------------------------------------------------- series measures

def rotation_series_metrics(rs: dict, fps: float, k: int | None = None) -> dict:
    """rs: frame -> rotation. Per frame speed (deg/s), acceleration (deg/s^2), jerk (deg/s^3), hf (deg), reversal."""
    k = k or half_window(fps)
    fs = sorted(rs)
    w = sg_weights(k)
    inc = {}
    for a, b in zip(fs, fs[1:]):
        if b == a + 1:
            inc[b] = log_rot(K.mat3_mul(rs[b], K.mat3_t(rs[a])))
    speed = {f: vnorm(u) * fps for f, u in inc.items()}
    acc, jerk, rev = {}, {}, {}
    floor = REVERSAL_DEG_S / fps
    for f in inc:
        if f + 1 in inc:
            d = vsub(inc[f + 1], inc[f])
            acc[f] = vnorm(d) * fps * fps
            rev[f] = vdot(inc[f], inc[f + 1]) < 0 and vnorm(inc[f]) > floor and vnorm(inc[f + 1]) > floor
            if f - 1 in inc:
                jerk[f] = vnorm(vsub(d, vsub(inc[f], inc[f - 1]))) * fps ** 3
    hf = {}
    for f in fs:
        if all(f + j in rs for j in range(-k, k + 1)):
            rt = K.mat3_t(rs[f])
            fit = [0.0, 0.0, 0.0]
            for j in range(-k, k + 1):
                if j:
                    fit = vadd(fit, vscale(log_rot(K.mat3_mul(rt, rs[f + j])), w[j + k]))
            hf[f] = vnorm(fit)
    return {"speed": speed, "acc": acc, "jerk": jerk, "hf": hf, "reversal": rev, "increment": inc}


def point_series_metrics(ps: dict, fps: float, k: int | None = None, scale: float = 1.0) -> dict:
    """ps: frame -> point (any dimension). speed (unit/s), acceleration (unit/s^2), hf (unit); `scale` multiplies."""
    k = k or half_window(fps)
    w = sg_weights(k)
    fs = sorted(ps)
    speed = {b: vnorm(vsub(ps[b], ps[a])) * fps * scale for a, b in zip(fs, fs[1:]) if b == a + 1}
    acc = {f: vnorm(vadd(vsub(ps[f + 1], vscale(ps[f], 2.0)), ps[f - 1])) * fps * fps * scale
           for f in fs if f - 1 in ps and f + 1 in ps}
    hf = {}
    for f in fs:
        if all(f + j in ps for j in range(-k, k + 1)):
            fit = [0.0] * len(ps[f])
            for j in range(-k, k + 1):
                fit = vadd(fit, vscale(ps[f + j], w[j + k]))
            hf[f] = vnorm(vsub(ps[f], fit)) * scale
    return {"speed": speed, "acc": acc, "hf": hf}


def _local_fit(ps: dict, f: int, k: int) -> list | None:
    """Least-squares polynomial (quadratic with >= 5 samples spanning both sides, else linear with >= 3, else None)
    through the samples of ps within +-k frames of f, evaluated at f. Used where the window has gaps."""
    js = [j for j in range(-k, k + 1) if f + j in ps]
    if len(js) < 3:
        return None
    deg = 2 if (len(js) >= 5 and min(js) < 0 < max(js)) else 1
    m = deg + 1
    a = [[0.0] * m for _ in range(m)]
    dim = len(ps[f + js[0]])
    b = [[0.0] * dim for _ in range(m)]
    for j in js:
        pw = [float(j) ** e for e in range(m)]
        for r in range(m):
            for c in range(m):
                a[r][c] += pw[r] * pw[c]
            for d in range(dim):
                b[r][d] += pw[r] * ps[f + j][d]
    # solve a c = b (tiny Gauss-Jordan); the value at j = 0 is c[0]
    for i in range(m):
        piv = max(range(i, m), key=lambda r: abs(a[r][i]))
        if abs(a[piv][i]) < 1e-12:
            return None
        a[i], a[piv] = a[piv], a[i]
        b[i], b[piv] = b[piv], b[i]
        for r in range(m):
            if r != i:
                q = a[r][i] / a[i][i]
                a[r] = [x - q * y for x, y in zip(a[r], a[i])]
                b[r] = [x - q * y for x, y in zip(b[r], b[i])]
    return [b[0][d] / a[0][0] for d in range(dim)]


def smooth_points(ps: dict, fps: float, k: int | None = None) -> dict:
    """Quadratic Savitzky-Golay low-pass of a point series; where the window has gaps (missed detections), a local
    least-squares polynomial through the samples present (R12.1: the raw value there let a detector's zig-zag pass
    as motion); a sample with fewer than 3 neighbours in the window is unchanged."""
    k = k or half_window(fps)
    w = sg_weights(k)
    out = {}
    for f, p in ps.items():
        if all(f + j in ps for j in range(-k, k + 1)):
            fit = [0.0] * len(p)
            for j in range(-k, k + 1):
                fit = vadd(fit, vscale(ps[f + j], w[j + k]))
            out[f] = fit
        else:
            fit = _local_fit(ps, f, k)
            out[f] = fit if fit is not None else list(p)
    return out


def part_hf(model: K.Model, xs: dict, floor: float = 0.0, fps: float = 24.0, space: str = "relative") -> dict:
    """{part: {frame: hf deg}} of solver vectors xs (frame -> vector)."""
    rot = {f: rotations(model, x, floor)[0 if space == "world" else 1] for f, x in xs.items()}
    return {p: rotation_series_metrics({f: r[p] for f, r in rot.items()}, fps)["hf"] for p in PARTS}


def resting_drift(speed_lp: dict, inc: dict, fps: float) -> dict:
    """Runs where the low-passed speed stays below REST_DEG_S for REST_MIN_S: the raw path (deg) travelled per second
    against the net change: a still limb that wobbles has a long path and a small net change."""
    fs = sorted(speed_lp)
    runs, cur = [], []
    for f in fs:
        if speed_lp[f] < REST_DEG_S:
            if cur and f != cur[-1] + 1:
                runs.append(cur)
                cur = []
            cur.append(f)
        else:
            if cur:
                runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    runs = [r for r in runs if len(r) >= REST_MIN_S * fps]
    path = sum(vnorm(inc[f]) for r in runs for f in r if f in inc)
    net = sum(vnorm([sum(inc[f][i] for f in r if f in inc) for i in range(3)]) for r in runs)
    dur = sum(len(r) for r in runs) / fps
    return {"rest_seconds": round(dur, 3), "runs": len(runs),
            "path_deg_per_s": round(path / dur, 3) if dur else None,
            "net_deg_per_s": round(net / dur, 3) if dur else None,
            "frames": [[r[0], r[-1]] for r in runs]}


def amplitude_lag(a: dict, b: dict, fps: float, max_lag_s: float = 0.25) -> dict:
    """Compare two scalar or vector series (frame -> value) after a low-pass: amplitude ratio std(a)/std(b) of the
    detrended low-passed signals, the lag (frames, + = a later than b) with the highest correlation within
    max_lag_s, and that correlation."""
    fs = sorted(set(a) & set(b))
    if len(fs) < 8:
        return {"n": len(fs), "amplitude_ratio": None, "lag_frames": None, "correlation": None}
    av = smooth_points({f: (a[f] if isinstance(a[f], (list, tuple)) else [a[f]]) for f in fs}, fps)
    bv = smooth_points({f: (b[f] if isinstance(b[f], (list, tuple)) else [b[f]]) for f in fs}, fps)
    dim = len(av[fs[0]])
    ma = [sum(av[f][i] for f in fs) / len(fs) for i in range(dim)]
    mb = [sum(bv[f][i] for f in fs) / len(fs) for i in range(dim)]
    da = {f: vsub(av[f], ma) for f in fs}
    db = {f: vsub(bv[f], mb) for f in fs}
    sa = math.sqrt(sum(vdot(v, v) for v in da.values()) / len(fs))
    sb = math.sqrt(sum(vdot(v, v) for v in db.values()) / len(fs))
    best = (None, -2.0)
    for lag in range(-int(round(max_lag_s * fps)), int(round(max_lag_s * fps)) + 1):
        pairs = [(da[f], db[f - lag]) for f in fs if f - lag in db]
        if len(pairs) < 8:
            continue
        num = sum(vdot(x, y) for x, y in pairs)
        den = math.sqrt(sum(vdot(x, x) for x, _ in pairs) * sum(vdot(y, y) for _, y in pairs)) or 1e-12
        c = num / den
        if c > best[1]:
            best = (lag, c)
    return {"n": len(fs), "amplitude_ratio": round(sa / sb, 4) if sb > 1e-12 else None, "lag_frames": best[0],
            "lag_s": round(best[0] / fps, 4) if best[0] is not None else None, "correlation": round(best[1], 4)}


def noise_of(norms, c0: float) -> float:
    """Per-sample noise (norm, 2D points) from Savitzky-Golay residual norms: the lower quartile, scaled to the median
    of pure noise, de-biased for the fit (c0 = the centre weight). Less inflated by genuine fast motion than the
    median (R12.1 synthetic march: the median took the knee lifts for noise)."""
    v = [a for a in norms if a is not None]
    if not v:
        return 0.0
    return quantile(v, NOISE_QUANTILE) * RAYLEIGH_MEDIAN_OVER_Q25 / max(1e-9, math.sqrt(1.0 - c0))


def local_noise(hf: dict, series: dict, fps: float, global_noise: float, c0: float) -> dict:
    """Per frame noise of a detected point: noise_of() the residuals within +-LOCAL_NOISE_S (frames with a full
    window), never below the series' global noise nor above LOCAL_NOISE_CAP x it. Gappy stretches (missed
    detections) count the residual of a detection against the line through its neighbouring detections too (a
    detector that alternates between two edges of a part shows up there). A burst of genuine motion raises few of
    the window's residuals and hardly moves the lower quartile."""
    w = max(1, int(round(LOCAL_NOISE_S * fps)))
    res = dict(hf)
    fs = sorted(series)
    for a, b, c in zip(fs, fs[1:], fs[2:]):
        if b in res or not (c - a <= 4):
            continue
        # residual of b against the line through its neighbours (any spacing up to 4 frames)
        t = (b - a) / (c - a)
        pred = [series[a][i] + t * (series[c][i] - series[a][i]) for i in range(len(series[b]))]
        res[b] = vnorm(vsub(series[b], pred)) * math.sqrt(1.0 - c0) / math.sqrt(1.5)
    keys = sorted(res)
    out = {}
    for f in fs:
        vals = [res[g] for g in keys if abs(g - f) <= w]
        if len(vals) >= 3:
            ln = noise_of(vals, c0)
            out[f] = min(LOCAL_NOISE_CAP * global_noise, max(global_noise, ln))
    return out


def support_ratios(detections: dict, frames, fps: float, height_px: float, *, cameras=None, raster=None,
                   static_point=None) -> tuple:
    """({channel: {frame: ratio}}, {channel: {keypoint: noise (fraction of height)}}) from the detections; a channel
    is absent when none of its keypoints has enough detections. Channels: SUPPORT_KEYPOINTS and `centre`."""
    from . import projection as P
    k = half_window(fps)
    c0 = sg_weights(k)[k]
    frames = sorted(frames)

    def ratio(series):
        if len(series) < 2 * k + 2:
            return None, None
        m = point_series_metrics(series, fps, k)
        noise = noise_of(m["hf"].values(), c0)
        loc = local_noise(m["hf"], series, fps, noise, c0)
        lp = smooth_points(series, fps, k)
        sp = point_series_metrics(lp, fps, k)["speed"]
        return {f: v / max(loc.get(f, noise) * fps, 1e-9) for f, v in sp.items()}, noise

    out, info = {}, {}
    for ch, pairs in SUPPORT_KEYPOINTS.items():
        best = {}
        for kp, anc in pairs:
            rel = {}
            for f in frames:
                d = detections.get(f) or {}
                if kp in d and all(a in d for a in anc):
                    c = [sum(d[a][0] for a in anc) / len(anc), sum(d[a][1] for a in anc) / len(anc)]
                    rel[f] = vscale(vsub(list(d[kp][:2]), c), 1.0 / height_px)
            r, noise = ratio(rel)
            if r is None:
                continue
            info.setdefault(ch, {})[kp] = round(noise, 5)
            for f, v in r.items():
                best[f] = max(best.get(f, 0.0), v)
        if best:
            out[ch] = best
    cen = {}
    for f in frames:
        d = detections.get(f) or {}
        pts = [d[n] for n in _SH + _HIPS if n in d]
        if len(pts) == 4:
            c = [sum(q[0] for q in pts) / 4.0, sum(q[1] for q in pts) / 4.0]
            if cameras and raster is not None and static_point is not None and f in cameras:
                sp = P.project(cameras[f], raster, [static_point])[0]
                if sp is not None:
                    c = vsub(c, sp[:2])
            cen[f] = vscale(c, 1.0 / height_px)
    r, noise = ratio(cen)
    if r is not None:
        out["centre"] = r
        info["centre"] = {"shoulders+hips": round(noise, 5)}
    return out, info


# ---------------------------------------------------------------- one character in one shot

def _inside(uv, raster) -> bool:
    return 0.0 <= uv[0] <= raster.width and 0.0 <= uv[1] <= raster.height and (len(uv) < 3 or uv[2] > 0)


def _corners(model: K.Model, w: dict, part: str):
    return model.box_corners(w, part)


def analyse_track(model: K.Model, xs: dict, *, floor: float = 0.0, fps: float, cameras: dict | None = None,
                  raster=None, detections: dict | None = None, contact_frames: dict | None = None,
                  key_frames=None) -> dict:
    """Diagnostics of one character in one shot.

    xs: frame -> solver vector; cameras: frame -> projection.Camera (optional, enables the image measures);
    detections: frame -> {keypoint: (u, v, score)} of the character's track (optional, enables support and the
    source comparison); contact_frames: {part: set(frames)} where a declared contact holds (optional)."""
    from . import projection as P
    fs = sorted(xs)
    k = half_window(fps)
    out = {"frames": [fs[0], fs[-1]] if fs else None, "n_frames": len(fs), "fps": fps, "window_half_frames": k,
           "parts": {}, "root": {}, "shoulder_line": {}, "chest_band": {}, "head_relative": {}, "image": {},
           "support": {}, "per_frame": {}, "intervals": [], "contacts": {}}
    if len(fs) < 2 * k + 2:
        out["note"] = "too few frames for the temporal measures (single-frame or very short shot): nothing measured"
        return out
    W, Rl, T = {}, {}, {}
    for f in fs:
        W[f], Rl[f], T[f] = rotations(model, xs[f], floor)
    parts_m = {}
    for p in PARTS:
        mr = rotation_series_metrics({f: Rl[f][p] for f in fs}, fps, k)
        mw = rotation_series_metrics({f: W[f][p] for f in fs}, fps, k)
        spd_lp = smooth_points({f: [s] for f, s in mr["speed"].items()}, fps, k)
        parts_m[p] = (mr, mw)
        out["parts"][p] = {
            "relative": {"speed_deg_s": stats(mr["speed"].values()), "acc_deg_s2": stats(mr["acc"].values()),
                         "jerk_deg_s3": stats(mr["jerk"].values()), "hf_deg": stats(mr["hf"].values()),
                         "reversals": sum(mr["reversal"].values()),
                         "reversals_per_s": round(sum(mr["reversal"].values()) / (len(fs) / fps), 3),
                         "resting": resting_drift({f: v[0] for f, v in spd_lp.items()}, mr["increment"], fps)},
            "world": {"speed_deg_s": stats(mw["speed"].values()), "acc_deg_s2": stats(mw["acc"].values()),
                      "hf_deg": stats(mw["hf"].values())}}
    pel = {f: list(T[f]["torso"][1]) for f in fs}
    pm = point_series_metrics(pel, fps, k, scale=1.0)
    out["root"] = {"speed_m_s": stats(pm["speed"].values()), "acc_m_s2": stats(pm["acc"].values()),
                   "hf_mm": stats([v * 1000.0 for v in pm["hf"].values()]),
                   "path_m": round(sum(v / fps for v in pm["speed"].values()), 4)}
    lmw = {f: model.landmarks_world(T[f]) for f in fs}
    if all("left_shoulder" in lmw[f] and "right_shoulder" in lmw[f] for f in fs):
        sl = {}
        for f in fs:
            d = vsub(lmw[f]["right_shoulder"], lmw[f]["left_shoulder"])
            n = vnorm(d) or 1.0
            sl[f] = vscale(d, 1.0 / n)
        sm = point_series_metrics(sl, fps, k)
        out["shoulder_line"] = {"hf_deg": stats([math.degrees(v) for v in sm["hf"].values()]),
                                "speed_deg_s": stats([math.degrees(v) for v in sm["speed"].values()])}
    out["chest_band"] = {"hf_deg": out["parts"]["torso"]["world"]["hf_deg"],
                         "acc_deg_s2": out["parts"]["torso"]["world"]["acc_deg_s2"]}
    out["head_relative"] = out["parts"]["head"]["relative"]
    per = {f: {} for f in fs}
    for p in PARTS:
        for f, v in parts_m[p][0]["hf"].items():
            per[f].setdefault("hf_rel_deg", {})[p] = round(v, 3)
    for f, v in pm["hf"].items():
        per[f]["root_hf_mm"] = round(v * 1000.0, 2)
    # ---- image space
    if cameras and raster is not None and all(f in cameras for f in fs):
        corners = {p: {} for p in PARTS}
        height = []
        for f in fs:
            pts_all = []
            for p in PARTS:
                uv = P.project(cameras[f], raster, _corners(model, T[f], p))
                corners[p][f] = uv
                pts_all.extend(uv)
            vs = [q[1] for q in pts_all if q is not None]
            if vs:
                height.append(max(vs) - min(vs))
        h = quantile(height, 0.5) or 1.0
        out["image"]["figure_height_px"] = round(h, 1)
        img_hf = {}
        for p in PARTS:
            hfp = {}
            for f in fs:
                if not all(f + j in corners[p] for j in range(-k, k + 1)):
                    continue
                vals = []
                for c in range(8):
                    ser = {f + j: corners[p][f + j][c][:2] for j in range(-k, k + 1)
                           if corners[p][f + j][c] is not None and _inside(corners[p][f + j][c], raster)}
                    if len(ser) == 2 * k + 1:
                        r = point_series_metrics(ser, fps, k)["hf"].get(f)
                        if r is not None:
                            vals.append(r)
                if len(vals) >= 4:                       # the part is in the picture (at least half its corners)
                    hfp[f] = quantile(vals, 0.5) / h * 1000.0
            img_hf[p] = hfp
            out["image"][p] = {"hf_permille_h": stats(hfp.values())}
        # camera: image hf of a static world point at the figure's mean pelvis
        mean_p = [sum(pel[f][i] for f in fs) / len(fs) for i in range(3)]
        cp = {f: P.project(cameras[f], raster, [mean_p])[0] for f in fs}
        cp = {f: v[:2] for f, v in cp.items() if v is not None}
        cm = point_series_metrics(cp, fps, k)
        crot = rotation_series_metrics({f: K.euler_xyz(cameras[f].rotation_deg) for f in fs}, fps, k)
        out["camera"] = {"static_point_hf_permille_h": stats([v / h * 1000.0 for v in cm["hf"].values()]),
                         "static_point_speed_px_s": stats(cm["speed"].values()),
                         "rotation_speed_deg_s": stats(crot["speed"].values()),
                         "rotation_hf_deg": stats(crot["hf"].values())}
        # ---- support from the detections
        if detections:
            mean_c = [sum(pel[f][i] for f in fs) / len(fs) for i in range(3)]
            ratios, info = support_ratios(detections, fs, fps, h, cameras=cameras, raster=raster, static_point=mean_c)
            for p in SUPPORT_KEYPOINTS:
                r = ratios.get(p)
                if r is None:
                    out["support"][p] = {"observed": False, "note": "too few detections: no support measure"}
                    continue
                out["support"][p] = {"observed": True, "frames_measured": len(r),
                                     "supported_frames": sum(1 for v in r.values() if v >= SUPPORT_RATIO),
                                     "keypoints": info.get(p)}
                for f in fs:
                    if f in r:
                        per[f].setdefault("support_ratio", {})[p] = round(r[f], 2)
            # source comparison: 2D hf of detections vs the model's projected keypoints (same keypoints)
            kp_names = sorted({n for pairs in SUPPORT_KEYPOINTS.values() for kp, anc in pairs for n in (kp,) + anc})
            cmp_ = {}
            for n in kp_names:
                det = {f: list(detections[f][n][:2]) for f in fs if n in (detections.get(f) or {})}
                if len(det) < 2 * k + 2:
                    continue
                mod = {}
                for f in fs:
                    lm = lmw[f].get(n)
                    if lm is not None:
                        uv = P.project(cameras[f], raster, [lm])[0]
                        if uv is not None:
                            mod[f] = uv[:2]
                dh = point_series_metrics(det, fps, k)["hf"]
                mh = point_series_metrics({f: v for f, v in mod.items()}, fps, k)["hf"]
                err = {f: vnorm(vsub(mod[f], det[f])) for f in det if f in mod}
                al = amplitude_lag(mod, det, fps)
                cmp_[n] = {"model_hf_permille_h": stats([v / h * 1000.0 for v in mh.values()]),
                           "source_hf_permille_h": stats([v / h * 1000.0 for v in dh.values()]),
                           "error_px": stats(err.values()), "amplitude_ratio": al["amplitude_ratio"],
                           "lag_frames": al["lag_frames"], "correlation": al["correlation"]}
            out["image"]["keypoints"] = cmp_
        # ---- per-frame instability and intervals
        for f in fs:
            worst, parts_hit = 0.0, []
            for p in PARTS:
                v = img_hf[p].get(f)
                if v is None:
                    continue
                sr = (per[f].get("support_ratio") or {}).get(p)
                supported = sr is not None and sr >= SUPPORT_RATIO
                per[f].setdefault("image_hf_permille_h", {})[p] = round(v, 3)
                if not supported:
                    if v > worst:
                        worst = v
                    parts_hit.append((p, v))
            per[f]["instability_permille_h"] = round(worst, 3)
            per[f]["unsupported_parts"] = [p for p, v in sorted(parts_hit, key=lambda t: -t[1]) if v >= 0.5 * worst
                                           and v > 0]
        out["intervals"] = rank_intervals({f: per[f]["instability_permille_h"] for f in fs if
                                           "instability_permille_h" in per[f]}, per, fps)
        out["instability_permille_h"] = stats([per[f].get("instability_permille_h") for f in fs])
    if contact_frames:
        for p, frames in contact_frames.items():
            tips = {}
            for f in sorted(frames):
                if f in T:
                    lo, hi = model.bbox[p]
                    tips[f] = K.apply(T[f][p], (0.0, hi[1], 0.0)) if hi[1] > abs(lo[1]) else K.apply(T[f][p], (0.0, lo[1], 0.0))
            sp = point_series_metrics(tips, fps, k, scale=1000.0)
            out["contacts"][p] = {"frames": len(tips), "tip_speed_mm_s": stats(sp["speed"].values()),
                                  "tip_hf_mm": stats(sp["hf"].values())}
    if key_frames:
        ph = {}
        k0 = min(key_frames)
        gaps = [b - a for a, b in zip(sorted(key_frames), sorted(key_frames)[1:]) if b > a]
        # the grid spacing = the most common gap (the last key is often closer: the shot's end)
        step = max(sorted(set(gaps)), key=gaps.count) if gaps else 0
        if step > 1:
            for f in fs:
                v = per[f].get("hf_rel_deg")
                if v:
                    ph.setdefault((f - k0) % step, []).append(sum(v.values()) / len(v))
            out["key_grid_phase_hf_deg"] = {str(a): round(quantile(b, 0.5), 4) for a, b in sorted(ph.items())}
    out["per_frame"] = per
    return out


def rank_intervals(score: dict, per: dict, fps: float, top: int = 8) -> list:
    """Runs of frames whose (3-frame median) instability exceeds max(INTERVAL_PERMILLE, 2 x the median); ranked by
    the integral above the threshold. Each: frames, duration (s), peak, integral, affected parts."""
    fs = sorted(score)
    if not fs:
        return []
    med = quantile(list(score.values()), 0.5) or 0.0
    thr = max(INTERVAL_PERMILLE, 2.0 * med)
    sm = {}
    for f in fs:
        v = [score[g] for g in (f - 1, f, f + 1) if g in score]
        sm[f] = sorted(v)[len(v) // 2]
    runs, cur = [], []
    for f in fs:
        if sm[f] > thr and (not cur or f == cur[-1] + 1):
            cur.append(f)
        elif sm[f] > thr:
            runs.append(cur)
            cur = [f]
        elif cur:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    res = []
    for r in runs:
        parts = {}
        for f in r:
            for p in per[f].get("unsupported_parts") or []:
                parts[p] = parts.get(p, 0) + 1
        res.append({"frames": [r[0], r[-1]], "duration_s": round(len(r) / fps, 3),
                    "peak_permille_h": round(max(score[f] for f in r), 3),
                    "integral": round(sum(score[f] - thr for f in r), 3),
                    "parts": [p for p, _ in sorted(parts.items(), key=lambda t: -t[1])][:4]})
    res.sort(key=lambda d: -d["integral"])
    return [dict(d, rank=i + 1, threshold_permille_h=round(thr, 3)) for i, d in enumerate(res[:top])]


# ---------------------------------------------------------------- records

def detections_of(observations: dict, track_id: str, *, border_px: float = 6.0) -> dict:
    """frame -> {keypoint: (u, v, score)} of one track: detected keypoints only, those within border_px of the
    picture's edge excluded (clamped by the detector)."""
    src = observations["source"]
    wdt, hgt = src["width"], src["height"]
    out = {}
    for t in observations.get("tracks", []):
        if t["track_id"] != track_id:
            continue
        for o in t["observations"]:
            d = {}
            for n, kp in (o.get("keypoints") or {}).items():
                if kp.get("status") == "detected" and kp.get("px"):
                    u, v = kp["px"]
                    if border_px < u < wdt - border_px and border_px < v < hgt - border_px:
                        d[n] = (u, v, kp.get("score"))
            out[o["frame"]] = d
    return out


def segment_cameras(seg: dict, plan: dict | None = None, frame_start: int = 1) -> dict:
    """frame -> Camera of one segment: from the scene plan when given (what Blender renders), else the solver's
    per-frame camera."""
    from . import projection as P
    out = {}
    lo, hi = seg["source_frames"]
    if plan is not None:
        for f in range(lo, hi + 1):
            out[f] = P.plan_camera(plan, f + frame_start)
        return out
    sr = seg.get("solver_result") or {}
    cam = sr.get("camera") or {}
    sensor = 36.0
    for c in cam.get("per_frame") or []:
        out[c["frame"]] = P.Camera(location=tuple(c["location"]), rotation_deg=tuple(c["rotation_deg"]),
                                   lens=c["lens"], sensor_width=c.get("sensor_width", sensor))
    return out


def contact_frames_of(constraints_shot: dict, root: str) -> dict:
    """{part: set(frames)} of the declared surface / point contacts of one character in one shot's constraints."""
    out = {}
    ch = (constraints_shot.get("characters") or {}).get(root) or {}
    for c in ch.get("contacts") or []:
        sc = c.get("surface_contact") or {}
        part = (sc.get("proxy") or {}).get("part") or c.get("part")
        fr = c.get("frames")
        if part and fr:
            out.setdefault(part, set()).update(range(fr[0], fr[1] + 1))
    return out


def analyse_record(record: dict, spec: dict, *, observations: dict | None = None, plan: dict | None = None,
                   constraints: dict | None = None, frame_start: int = 1, characters=None) -> dict:
    """Diagnostics of every character in every shot segment of a reconstruction record (reconstruction.json)."""
    from . import projection as P
    fps = 24.0
    raster = None
    if observations:
        s = observations["source"]
        fps = float(s["fps"]["value"]) if isinstance(s.get("fps"), dict) else float(s.get("fps") or 24.0)
        raster = P.Raster(s["width"], s["height"], tuple(s.get("pixel_aspect") or (1.0, 1.0)))
    elif plan:
        raster = P.plan_raster(plan)
    shots_c = {s.get("segment"): s for s in (constraints or {}).get("shots") or []}
    out = {"schema": VERSION, "record": record.get("id"), "fps": fps, "segments": {}}
    for seg in record.get("segments") or []:
        sr = seg.get("solver_result") or {}
        cams = segment_cameras(seg, plan, frame_start) if raster is not None else None
        so = {"source_frames": seg.get("source_frames"), "single_frame": seg.get("single_frame"), "characters": {}}
        for ch in sr.get("characters") or []:
            root = ch["character"]
            if characters and root not in characters:
                continue
            xs = {d["frame"]: vector(d["x"]) for d in ch["per_frame"]}
            model = model_of(spec, ch)
            det = detections_of(observations, ch["track_id"]) if observations and ch.get("track_id") else None
            cf = contact_frames_of(shots_c.get(seg["id"]) or {}, root) if constraints else None
            so["characters"][root] = analyse_track(model, xs, floor=sr.get("floor_z") or 0.0, fps=fps, cameras=cams,
                                                   raster=raster, detections=det, contact_frames=cf,
                                                   key_frames=ch.get("key_frames"))
        out["segments"][seg["id"]] = so
    return out


def summary(track: dict) -> dict:
    """The headline numbers of one analysed track (for tables and compare-stability)."""
    if not track.get("parts"):
        return {"note": track.get("note")}
    s = {"frames": track["frames"],
         "torso_world_hf_deg": track["parts"]["torso"]["world"]["hf_deg"],
         "head_relative_hf_deg": track["parts"]["head"]["relative"]["hf_deg"],
         "shoulder_line_hf_deg": track.get("shoulder_line", {}).get("hf_deg"),
         "root_hf_mm": track["root"]["hf_mm"], "root_speed_m_s": track["root"]["speed_m_s"],
         "limb_relative_hf_deg": {p: track["parts"][p]["relative"]["hf_deg"] for p in PARTS if p not in ("torso", "head")},
         "reversals_per_s": {p: track["parts"][p]["relative"]["reversals_per_s"] for p in PARTS}}
    if track.get("instability_permille_h"):
        s["instability_permille_h"] = track["instability_permille_h"]
        s["image_hf_permille_h"] = {p: track["image"][p]["hf_permille_h"] for p in PARTS if p in track["image"]}
        s["intervals"] = track["intervals"][:5]
    return s
