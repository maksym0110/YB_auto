"""Near-vertical line segments and the camera's tilt and roll from their vanishing point (v0.7 R5-C). numpy only.

Detection (`vertical_segments`): Sobel gradients of the lightly blurred grey image; edge pixels with a strong gradient
whose edge direction is within `max_dev_deg` of the picture's vertical vote in a Hough space parametrised by the edge's
angle from vertical and its x position on the middle row (each over the angle bins within 2 deg of its own). Each
peak collects the pixels near it, the edge centre of every row is taken, runs of rows (gaps up to `max_gap` px) are
fitted by weighted least squares and kept when they are at least `min_len` long, at least half their rows carry
edge pixels, and they are straight (row-centre RMS).
Excluded pixels (people, black bars) never vote.

Estimation (`tilt_roll`): world verticals meet in the vertical vanishing point; for a camera with focal length f,
principal point at the centre, tilt (look up = +) and roll, the direction of every vertical segment must point at
that point. RANSAC over pairs of segments, then a least-squares refinement of (tilt, roll) on the inliers by the
length-weighted angle between each segment and the line from its midpoint to the vanishing point. Uncertainty:
bootstrap over the inlier segments. Segments from several frames of a shot are combined through the measured relative
camera rotations. Lines that are not world verticals (slanted objects, a person's outline the mask missed) are
outliers. The angles are relative to gravity only if the scene's vertical lines are truly vertical (an assumption,
stated in the result).
"""
from __future__ import annotations

import math

import numpy as np

import calib


def _blur(g, sigma):
    r = int(3 * sigma + 1)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    p = np.pad(g, r, mode="edge")
    out = sum(k[i] * p[:, i:i + g.shape[1]] for i in range(2 * r + 1))
    return sum(k[i] * out[i:i + g.shape[0], :] for i in range(2 * r + 1))


def vertical_segments(gray, exclude=None, *, max_dev_deg=30.0, min_len=None, max_gap=None, max_segments=80,
                      grad_thr=None, blur=1.0, max_resid=0.8):
    """Near-vertical straight edges: list of {p0, p1 (source pixels, top to bottom), length, residual_px, support}.
    Real video (dark, compressed) has noisy gradient angles, so the picture is blurred lightly first (sigma `blur`),
    every edge pixel votes over the angle bins within 2 deg of its own, and a peak collects the pixels within 2 px and
    6 deg of it. The line is then fitted to the gradient-weighted edge centre of each row (not to the pixel cloud,
    whose spread is the edge's thickness); the RMS of the row centres about the line must be at most `max_resid`."""
    h, w = gray.shape
    min_len = min_len or max(20, int(0.06 * h))
    max_gap = max_gap or max(4, int(0.01 * h))
    g = gray.astype(np.float32)
    if blur:
        g = _blur(g, blur).astype(np.float32)
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[1:-1, 1:-1] = (g[:-2, 2:] + 2 * g[1:-1, 2:] + g[2:, 2:] - g[:-2, :-2] - 2 * g[1:-1, :-2] - g[2:, :-2]) / 8
    gy[1:-1, 1:-1] = (g[2:, :-2] + 2 * g[2:, 1:-1] + g[2:, 2:] - g[:-2, :-2] - 2 * g[:-2, 1:-1] - g[:-2, 2:]) / 8
    mag = np.hypot(gx, gy)
    thr = grad_thr if grad_thr is not None else max(1.5, float(np.percentile(mag, 90)))
    ang = np.degrees(np.arctan2(gy, gx))           # gradient angle; vertical edge -> gradient ~ 0 or 180
    dev = (ang + 90.0) % 180.0 - 90.0               # folded to (-90, 90]; 0 = vertical edge
    cand = (mag > thr) & (np.abs(dev) <= max_dev_deg + 2.0)
    if exclude is not None:
        cand &= ~exclude
    cand[:3, :] = cand[-3:, :] = False
    cand[:, :3] = cand[:, -3:] = False
    ys, xs = np.nonzero(cand)
    if len(xs) < min_len:
        return []
    th = -dev[ys, xs]                              # edge lean: x = x_mid + (y - y_mid) tan(th); the gradient angle is -th
    wts = mag[ys, xs]
    ymid = h / 2.0
    step = 0.5
    bins_t = np.arange(-max_dev_deg, max_dev_deg + step / 2, step)
    alive = np.ones(len(xs), bool)
    segs = []
    spread = int(round(2.0 / step))
    for _ in range(max_segments * 4):
        if alive.sum() < min_len or len(segs) >= max_segments:
            break
        idx = np.flatnonzero(alive)
        acc = np.zeros((len(bins_t), 3 * w))
        base = np.round((th[idx] + max_dev_deg) / step).astype(int)
        for o in range(-spread, spread + 1):
            ti = base + o
            ok = (ti >= 0) & (ti < len(bins_t))
            xm = xs[idx][ok] - (ys[idx][ok] - ymid) * np.tan(np.radians(bins_t[ti[ok]]))
            xi = np.round(xm).astype(int) + w
            ok2 = (xi >= 0) & (xi < 3 * w)
            np.add.at(acc, (ti[ok][ok2], xi[ok2]), wts[idx][ok][ok2])
        k = int(np.argmax(acc))
        bt, bx = divmod(k, 3 * w)
        if acc[bt, bx] < 0.5 * min_len * thr:
            break
        tt = math.tan(math.radians(bins_t[bt]))
        xline = (bx - w) + (ys - ymid) * tt
        near = alive & (np.abs(xs - xline) <= 2.0) & (np.abs(th - bins_t[bt]) <= 6.0)
        sel = np.flatnonzero(near)
        alive[sel] = False
        if len(sel) < min_len // 2:
            continue
        # edge centre per row (gradient weighted)
        rows = ys[sel]
        order = np.argsort(rows)
        rows, xsel, wsel = rows[order], xs[sel][order].astype(float) + 0.5, wts[sel][order].astype(float)
        ur, start = np.unique(rows, return_index=True)
        sw = np.add.reduceat(wsel, start)
        cxr = np.add.reduceat(wsel * xsel, start) / sw
        brk = np.flatnonzero(np.diff(ur) > max_gap)
        starts = np.concatenate([[0], brk + 1])
        ends = np.concatenate([brk, [len(ur) - 1]])
        for s0, e0 in zip(starts, ends):
            y0, y1 = ur[s0], ur[e0]
            if y1 - y0 + 1 < min_len or e0 - s0 + 1 < 0.5 * (y1 - y0 + 1):
                continue
            yy = ur[s0:e0 + 1].astype(float) + 0.5
            xx = cxr[s0:e0 + 1]
            ww = sw[s0:e0 + 1]
            A = np.stack([np.ones_like(yy), yy - yy.mean()], 1)
            coef = np.linalg.lstsq(A * np.sqrt(ww)[:, None], xx * np.sqrt(ww), rcond=None)[0]
            res = xx - A @ coef
            resid = float(np.sqrt(np.average(res ** 2, weights=ww)))
            if resid > max_resid:
                continue
            xa = coef[0] + coef[1] * (y0 + 0.5 - yy.mean())
            xb = coef[0] + coef[1] * (y1 + 0.5 - yy.mean())
            segs.append({"p0": [float(xa), float(y0 + 0.5)], "p1": [float(xb), float(y1 + 0.5)],
                         "length": float(math.hypot(xb - xa, y1 - y0)), "residual_px": round(resid, 3),
                         "support": int(e0 - s0 + 1)})
    return segs


# Systematic SD added to the bootstrap SD (the bootstrap does not see a bias shared by all segments, nor that the same
# edge seen on several identical frames is counted several times). Set from the R5 synthetic suite: tilt errors up to
# 1.04 deg (single frame, bootstrap 0.33) and 0.94 deg (static camera, bootstrap 0.11) over 19 shots; 0.6 keeps every
# one within 2 SD (the largest at 1.5 SD). 0.3 left both at about 3 SD.
SYSTEMATIC_SD_DEG = 0.6


def up_vector_cv(tilt_deg, roll_deg):
    """World up in computer-vision camera axes for a camera with Blender Euler (90 + tilt, roll, 0)."""
    m = calib.euler_xyz((90.0 + tilt_deg, roll_deg, 0.0))
    return calib.CV @ (m.T @ np.array([0.0, 0.0, 1.0]))


def _angles(p0, p1, vdirs, f, cx, cy):
    """Angle (deg) between each segment (arrays p0, p1 [n, 2]) and the image line from its midpoint towards the
    vanishing direction vdirs [n, 3] (computer-vision camera axes)."""
    m = (p0 + p1) / 2.0
    mx, my = (m[:, 0] - cx) / f, (m[:, 1] - cy) / f
    dx = vdirs[:, 0] - mx * vdirs[:, 2]
    dy = vdirs[:, 1] - my * vdirs[:, 2]
    sd = p1 - p0
    return np.degrees(np.arctan2(np.abs(sd[:, 0] * dy - sd[:, 1] * dx), np.abs(sd[:, 0] * dx + sd[:, 1] * dy)))


# (v0.7 R6-C) confidence checks of an orientation estimate, fixed before any real clip was evaluated with them:
#  consensus  the residuals of ALL segments about the estimate must show a vanishing point: the density of segments
#             within 1.5 x inlier_deg at least CONSENSUS_MIN times the density between 1.5 and 6 x inlier_deg. Lines
#             that lean at random about the vertical (trees, stems, leaning posts: residual SD of several degrees) give
#             a ratio near 1 (|N(0, 5 deg)|: 1.3); world verticals with a fraction of a degree of noise give >> 3;
#  span       the inlier midpoints must spread over at least SPAN_MIN of the picture width (5-95 percentile): lines
#             in one narrow region hardly fix where they converge;
#  frames     a shot with segments from several frames: the frames whose own segments give an estimate (at least 2
#             of them) must mostly (at least half) agree with the combined estimate within max(FRAME_TOL_DEG,
#             3 x its SD). An estimate that the frames do not repeat is not measured.
# A failed check makes the result `weak` (reported, never applied); the checks run only when `checks` is set (jobs of
# calibration profile v0.7r6). Profile v0.7r5 (and every job written before R6) reproduces R5 exactly.
CONSENSUS_MIN = 3.0
SPAN_MIN = 0.25
FRAME_TOL_DEG = 2.0


def confidence(P0, P1, RS, lens, t, r, f, width, height, inl, frame_keys, per_frame, sd_t, *, inlier_deg=1.0):
    """The R6-C confidence document of an estimate (t, r) over all segments (see the constants above)."""
    cx, cy = width / 2.0, height / 2.0
    ang = _angles(P0, P1, RS @ up_vector_cv(t, r), f, cx, cy)
    a, b, c = 1.5 * inlier_deg, 1.5 * inlier_deg, 6.0 * inlier_deg
    n_in = int((ang < a).sum())
    n_bg = int(((ang >= b) & (ang < c)).sum())
    ratio = (n_in / a) / max(n_bg / (c - b), 1e-9) if n_bg else (float("inf") if n_in else 0.0)
    mids = ((P0 + P1) / 2.0)[inl, 0] if len(inl) else np.zeros(0)
    span = float((np.percentile(mids, 95) - np.percentile(mids, 5)) / width) if len(mids) > 1 else 0.0
    checks = {"consensus": {"value": round(ratio, 3) if math.isfinite(ratio) else None, "min": CONSENSUS_MIN,
                            "within_deg": a, "background_deg": [b, c], "segments_within": n_in,
                            "segments_background": n_bg, "pass": bool(ratio >= CONSENSUS_MIN)},
              "span": {"value": round(span, 3), "min": SPAN_MIN, "pass": bool(span >= SPAN_MIN)}}
    if len(set(frame_keys)) > 1:
        tol = max(FRAME_TOL_DEG, 3.0 * sd_t)
        est = {k: v for k, v in per_frame.items() if v.get("tilt_deg") is not None}
        agree = [k for k, v in est.items() if abs(v["tilt_deg"] - t) <= tol and abs(v["roll_deg"] - r) <= tol]
        checks["frames"] = {"frames": len(set(frame_keys)), "frames_with_estimate": len(est), "agreeing": len(agree),
                            "tolerance_deg": round(tol, 3),
                            "per_frame": {str(k): [v.get("tilt_deg"), v.get("roll_deg")] for k, v in per_frame.items()},
                            "pass": bool(len(est) >= 2 and 2 * len(agree) >= len(est))}
    else:
        checks["frames"] = {"frames": 1, "pass": None, "note": "single frame: no repetition to check"}
    ok = all(v["pass"] is not False for v in checks.values())
    return {"checks": checks, "pass": ok}


def tilt_roll(segments, f, width, height, *, rel_rot=None, inlier_deg=1.0, seed=0, boot=60, checks=False):
    """segments: list of (frame_key, segment dict). rel_rot: {frame_key: R (CV, b_t = R b_ref)}; None = one frame.
    Returns the estimate for the REFERENCE frame of the rotations. `checks` (v0.7 R6-C): a measured estimate that
    fails the confidence checks becomes `weak`; the checks are reported in either case."""
    cx, cy = width / 2.0, height / 2.0
    uv, rots, lens, keys = [], [], [], []
    for key, s in segments:
        r = np.eye(3) if rel_rot is None else rel_rot.get(key)
        if r is None:
            continue
        uv.append((s["p0"], s["p1"]))
        rots.append(r)
        lens.append(s["length"])
        keys.append(key)
    n = len(uv)
    if n < 3:
        return {"status": "not_determined", "reason": f"{n} vertical segments (at least 3 needed)",
                "segments": n}
    lens = np.array(lens)
    P0 = np.array([a for a, _ in uv], float)
    P1 = np.array([b for _, b in uv], float)
    RS = np.stack(rots)

    def residuals(t, r, idx):
        idx = np.asarray(idx, dtype=int)
        u = up_vector_cv(t, r)
        return _angles(P0[idx], P1[idx], RS[idx] @ u, f, cx, cy)

    def refine(idx, t0, r0):
        t, r = t0, r0
        for step in (2.0, 0.5, 0.1, 0.02):
            improved = True
            while improved:
                improved = False
                base = np.sum(lens[idx] * residuals(t, r, idx) ** 2)
                for dt, dr in ((step, 0), (-step, 0), (0, step), (0, -step)):
                    c = np.sum(lens[idx] * residuals(t + dt, r + dr, idx) ** 2)
                    if c < base - 1e-12:
                        t, r, base, improved = t + dt, r + dr, c, True
                        break
        return t, r
    # RANSAC: coarse grid seeds scored by length-weighted inliers
    best, best_score = (0.0, 0.0), -1.0
    all_idx = list(range(n))
    for t in np.arange(-40, 40.1, 2.0):
        for r in np.arange(-20, 20.1, 2.0):
            res = residuals(t, r, all_idx)
            score = float(np.sum(lens[res < 3 * inlier_deg]))
            if score > best_score:
                best, best_score = (float(t), float(r)), score
    t, r = refine(all_idx, *best)
    res = residuals(t, r, all_idx)
    inl = [i for i in all_idx if res[i] < 2 * inlier_deg]
    if len(inl) < 3:
        return {"status": "not_determined", "reason": "fewer than 3 segments agree on a vertical vanishing point",
                "segments": n}
    t, r = refine(inl, t, r)
    res = residuals(t, r, all_idx)
    inl = [i for i in all_idx if res[i] < inlier_deg * 1.5]
    if len(inl) < 3:
        return {"status": "not_determined", "reason": "fewer than 3 inlier segments after refinement", "segments": n}
    t, r = refine(inl, t, r)
    rng = np.random.default_rng(seed)
    bt, br = [], []
    for _ in range(boot):
        smp = list(rng.choice(inl, len(inl), replace=True))
        a, b = refine(smp, t, r)
        bt.append(a)
        br.append(b)
    rin = residuals(t, r, inl)
    boot_t, boot_r = float(np.std(bt)), float(np.std(br))
    # the bootstrap covers the spread of the segments, not a detection bias common to them: on rendered synthetic
    # frames (five orientations, tilt -12..+6 deg) the error reached 0.42 deg with bootstrap SDs of 0.13-0.32 deg
    sd_t, sd_r = math.hypot(boot_t, SYSTEMATIC_SD_DEG), math.hypot(boot_r, SYSTEMATIC_SD_DEG)
    status = "measured" if (len(inl) >= 4 and sd_t <= 1.5 and sd_r <= 1.5) else "weak"
    extra = {}
    if checks:
        per = {}
        if len(set(keys)) > 1:
            for k in sorted(set(keys), key=str):
                one = [(k, segments_k) for kk, segments_k in segments if kk == k]
                rk = tilt_roll(one, f, width, height, rel_rot={k: rel_rot[k]} if rel_rot is not None else None,
                               inlier_deg=inlier_deg, seed=seed, boot=10)
                per[k] = {"tilt_deg": rk.get("tilt_deg"), "roll_deg": rk.get("roll_deg")}
        conf = confidence(P0, P1, RS, lens, t, r, f, width, height, inl, keys, per, sd_t, inlier_deg=inlier_deg)
        extra["confidence"] = conf
        if status == "measured" and not conf["pass"]:
            status = "weak"
            failed = [k for k, v in conf["checks"].items() if v["pass"] is False]
            extra["reason"] = ("the estimate fails the confidence check(s) " + ", ".join(failed) +
                               " (v0.7 R6-C): reported, not applied")
    return {"status": status, **extra, "tilt_deg": round(t, 3), "roll_deg": round(r, 3),
            "tilt_sd_deg": round(sd_t, 3), "roll_sd_deg": round(sd_r, 3),
            "bootstrap_sd_deg": [round(boot_t, 3), round(boot_r, 3)], "systematic_sd_deg": SYSTEMATIC_SD_DEG,
            "segments": n, "inliers": len(inl), "inlier_length_px": round(float(lens[inl].sum()), 1),
            "residual_deg_rms": round(float(math.sqrt(np.mean(rin ** 2))), 4),
            "assumption": "the inlier segments are world-vertical edges (walls, doors, furniture)",
            "_inliers": inl}
