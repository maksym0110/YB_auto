"""Camera calibration and trajectory from background tracks of ONE shot (v0.7 R5-C / R5-D). numpy only.

Camera coordinates here are the computer-vision convention (x right, y DOWN, z forward); `blender_rotation` converts.
Image coordinates are the pipeline's source convention (pixel i spans [i, i + 1)); principal point = picture centre
(Blender: shift 0). Square pixels.

1. Rotation model (`fit_rotation`): every static background point is a direction d_i; on frame t it is seen along
   b_it = R_t d_i (R_ref = identity). Alternating least squares: directions from the rotations, rotations from the
   directions (Kabsch per frame), with Huber weights on the pixel residual. Tracks with a large residual are moving
   objects and are rejected.
2. Focal length (`focal_profile`): the rotation model is refitted for focal lengths on a log grid and then refined;
   the residual changes with the focal length only through the perspective of the rotation (edges of the picture
   move differently from the centre), so the evidence grows with the amount of rotation. Uncertainty: the profile
   interval (cost rise of 4 units after correcting for correlation along tracks) and the spread between halves of
   the tracks (split by id parity); the larger counts. A focal length is `measured` only when this interval is
   narrower than a factor of 1.3 and does not touch the grid edge; otherwise it is `not_determined`.
3. Zoom (`zoom_test`): per-frame focal length against a constant one, by an information criterion.
4. Motion model (`motion_models`): on frame pairs, static / rotation / translation / rotation + translation are
   compared with Torr's GRIC (robust residual plus penalties for model dimension and parameters), so a richer model
   is chosen only when the evidence requires it. With a translation the direction is measured, its length is not
   (monocular scale ambiguity).
5. Trajectory (`trajectory`): frames with a rotation estimate are `measured`; frames between them are interpolated
   on the rotation group (slerp) and flagged `interpolated`; frames before the first / after the last measured frame
   are held and flagged `extrapolated`; a part of the shot that shares no track with the reference part cannot be
   related to it and is `unavailable`. Nothing is filled with zero motion.
"""
from __future__ import annotations

import math

import numpy as np


# ---------------------------------------------------------------- geometry helpers

def bearings(uv, f, cx, cy):
    x = (uv[:, 0] - cx) / f
    y = (uv[:, 1] - cy) / f
    b = np.stack([x, y, np.ones_like(x)], axis=1)
    return b / np.linalg.norm(b, axis=1, keepdims=True)


def project_f(d, f, cx, cy):
    """project() with a scalar or a per-row focal length."""
    z = np.where(np.abs(d[:, 2]) < 1e-9, 1e-9, d[:, 2])
    return np.stack([cx + f * d[:, 0] / z, cy + f * d[:, 1] / z], axis=1), d[:, 2] > 0


def project(d, f, cx, cy):
    z = np.where(np.abs(d[:, 2]) < 1e-9, 1e-9, d[:, 2])
    return np.stack([cx + f * d[:, 0] / z, cy + f * d[:, 1] / z], axis=1), d[:, 2] > 0


def kabsch_batch(h):
    """Rotations R (n, 3, 3) maximising trace(R H) for H = sum w * b d^T, i.e. b ~ R d."""
    u, _, vt = np.linalg.svd(h)
    det = np.linalg.det(u @ vt)
    s = np.ones((len(h), 3))
    s[:, 2] = np.sign(det)
    return u @ (s[:, :, None] * vt)


def rot_angle_deg(r):
    c = (np.trace(r, axis1=-2, axis2=-1) - 1.0) / 2.0
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def axis_angle(r):
    ang = math.radians(float(rot_angle_deg(r)))
    if ang < 1e-9:
        return np.zeros(3)
    w = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]]) / (2 * math.sin(ang))
    return w * ang


def from_axis_angle(v):
    a = float(np.linalg.norm(v))
    if a < 1e-12:
        return np.eye(3)
    k = v / a
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * kx + (1 - math.cos(a)) * kx @ kx


def slerp(ra, rb, u):
    return ra @ from_axis_angle(u * axis_angle(ra.T @ rb))


CV = np.diag([1.0, -1.0, -1.0])     # computer-vision camera axes <-> Blender camera axes


def euler_xyz(deg):
    x, y, z = (math.radians(v) for v in deg)
    rx = np.array([[1, 0, 0], [0, math.cos(x), -math.sin(x)], [0, math.sin(x), math.cos(x)]])
    ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    rz = np.array([[math.cos(z), -math.sin(z), 0], [math.sin(z), math.cos(z), 0], [0, 0, 1]])
    return rz @ ry @ rx


def matrix_to_euler_xyz(m):
    """Inverse of euler_xyz (degrees), the branch with |y| <= 90."""
    sy = -m[2, 0]
    y = math.asin(max(-1.0, min(1.0, sy)))
    if abs(m[2, 0]) < 1 - 1e-9:
        x = math.atan2(m[2, 1], m[2, 2])
        z = math.atan2(m[1, 0], m[0, 0])
    else:
        x = math.atan2(-m[1, 2], m[1, 1])
        z = 0.0
    return [math.degrees(x), math.degrees(y), math.degrees(z)]


def blender_rotation(m0_blender, r_t):
    """Camera-to-world matrix (Blender) of frame t, from the reference frame's matrix and the relative rotation
    (computer-vision axes, b_t = R_t b_ref)."""
    return m0_blender @ CV @ r_t.T @ CV


# ---------------------------------------------------------------- observations of one shot

class Obs:
    def __init__(self, tracks, frames, *, exclude_ids=()):
        ex = set(exclude_ids)
        self.frames = list(frames)
        fidx = {f: i for i, f in enumerate(self.frames)}
        ti, fi, uv, ids = [], [], [], []
        keep = [t for t in tracks if t["id"] not in ex]
        for k, t in enumerate(keep):
            for f, x, y in t["obs"]:
                if f in fidx:
                    ti.append(k)
                    fi.append(fidx[f])
                    uv.append((x, y))
        self.track_ids = [t["id"] for t in keep]
        self.ti = np.array(ti, dtype=np.int64)
        self.fi = np.array(fi, dtype=np.int64)
        self.uv = np.array(uv, dtype=np.float64).reshape(-1, 2)
        self.nt = len(keep)
        self.nf = len(self.frames)

    def every(self, step: int):
        """The observations of every `step`-th frame (frames re-indexed; tracks kept)."""
        if step <= 1:
            return self
        keep_f = list(range(0, self.nf, step))
        if keep_f[-1] != self.nf - 1:
            keep_f.append(self.nf - 1)
        new_idx = -np.ones(self.nf, dtype=np.int64)
        new_idx[keep_f] = np.arange(len(keep_f))
        m = new_idx[self.fi] >= 0
        o = Obs.__new__(Obs)
        o.frames = [self.frames[i] for i in keep_f]
        o.track_ids, o.nt, o.nf = self.track_ids, self.nt, len(keep_f)
        o.ti, o.fi, o.uv = self.ti[m], new_idx[self.fi[m]], self.uv[m]
        return o

    def subset(self, mask_obs):
        o = Obs.__new__(Obs)
        o.frames, o.track_ids, o.nt, o.nf = self.frames, self.track_ids, self.nt, self.nf
        o.ti, o.fi, o.uv = self.ti[mask_obs], self.fi[mask_obs], self.uv[mask_obs]
        return o


def _chain_init(obs, b, min_shared=6):
    """Relative rotations from consecutive shared tracks; frames not linked to frame 0's component stay None."""
    nf = obs.nf
    per = [dict() for _ in range(nf)]
    for k in range(len(obs.ti)):
        per[obs.fi[k]][obs.ti[k]] = k
    r = [None] * nf
    first = next((i for i in range(nf) if len(per[i]) >= min_shared), None)
    if first is None:
        return r, None
    r[first] = np.eye(3)
    last_good = first
    for i in range(first + 1, nf):
        shared = [t for t in per[i] if t in per[last_good]]
        if len(shared) < min_shared:
            continue
        p = b[[per[last_good][t] for t in shared]]
        q = b[[per[i][t] for t in shared]]
        rel = kabsch_batch((q.T @ p)[None])[0]
        r[i] = rel @ r[last_good]
        last_good = i
    return r, first


def fit_rotation(obs, f, cx, cy, *, iters=6, init=None, huber_px=1.0, min_points=4, weights=None, ba=True,
                 ba_iters=30):
    """Alternating fit of the rotation model. Returns dict with R (nf, 3, 3) or None per frame, D (nt, 3), pixel
    residuals per observation, cost (sum of Huber-weighted squared residuals), and the frames that are linked."""
    f = f[obs.fi] if np.ndim(f) else f          # per-frame focal lengths (zoom) -> per observation
    b = bearings(obs.uv, f, cx, cy)
    if init is None:
        rr, ref = _chain_init(obs, b)
    else:
        rr = [init["R"][i].copy() if init["linked"][i] else None for i in range(len(init["R"]))]
        ref = init["ref"]
    if ref is None:
        return None
    linked = np.array([x is not None for x in rr])
    R = np.stack([x if x is not None else np.eye(3) for x in rr])
    use = linked[obs.fi]
    w = np.ones(len(obs.ti)) if weights is None else weights.copy()
    w[~use] = 0.0
    D = np.zeros((obs.nt, 3))
    res = np.zeros(len(obs.ti))
    for it in range(iters):
        # directions
        v = np.einsum("nji,nj->ni", R[obs.fi], b)          # R^T b
        D = _segsum(obs.ti, v * w[:, None], obs.nt)
        n = np.linalg.norm(D, axis=1, keepdims=True)
        D = D / np.where(n < 1e-12, 1.0, n)
        # rotations
        h = _segsum(obs.fi, w[:, None, None] * b[:, :, None] * D[obs.ti][:, None, :], obs.nf)
        cnt = np.bincount(obs.fi, weights=(w > 0).astype(float), minlength=obs.nf)
        ok = linked & (cnt >= min_points)
        if ok.any():
            R[ok] = kabsch_batch(h[ok])
        # gauge: reference frame = identity
        g = R[ref].copy()
        R = R @ g.T
        D = D @ g.T
        # residuals and Huber weights
        pred, front = project_f(np.einsum("nij,nj->ni", R[obs.fi], D[obs.ti]), f, cx, cy)
        res = np.hypot(*(pred - obs.uv).T)
        res[~front] = 1e3
        hub = np.where(res <= huber_px, 1.0, huber_px / np.maximum(res, 1e-9))
        w = hub * (1.0 if weights is None else weights)
        w[~use] = 0.0
        linked = ok
    if ba:
        zero = np.linalg.norm(D, axis=1) < 1e-9          # tracks without a usable observation: any unit vector
        D[zero] = (0.0, 0.0, 1.0)
        R, D, res = bundle_adjust(obs, R, D, f, cx, cy, linked=linked, ref=ref, huber_px=huber_px,
                                  weights=weights, iters=ba_iters)
    cost = float(np.sum(np.where(res <= huber_px, res ** 2, 2 * huber_px * res - huber_px ** 2)[use]))
    return {"R": R, "D": D, "res": res, "cost": cost, "linked": linked, "ref": ref, "used": use}


def _tangent_basis(d):
    """Two unit vectors orthogonal to each direction d (n, 3)."""
    a = np.where(np.abs(d[:, :1]) < 0.9, np.array([[1.0, 0.0, 0.0]]), np.array([[0.0, 1.0, 0.0]]))
    e1 = np.cross(d, a)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(d, e1)
    return e1, e2


def _skew_batch(x):
    z = np.zeros(len(x))
    return np.stack([np.stack([z, -x[:, 2], x[:, 1]], 1), np.stack([x[:, 2], z, -x[:, 0]], 1),
                     np.stack([-x[:, 1], x[:, 0], z], 1)], 1)


def _rodrigues_batch(w):
    out = np.empty((len(w), 3, 3))
    for i, v in enumerate(w):
        out[i] = from_axis_angle(v)
    return out


def _segsum(idx, vals, n):
    """Sum of vals (m, ...) per index idx (m,) into (n, ...) (np.bincount per component; np.add.at is slow)."""
    flat = vals.reshape(len(idx), -1)
    out = np.empty((n, flat.shape[1]))
    for k in range(flat.shape[1]):
        out[:, k] = np.bincount(idx, weights=flat[:, k], minlength=n)
    return out.reshape((n,) + vals.shape[1:])


def bundle_adjust(obs, R, D, f, cx, cy, *, linked, ref, huber_px, weights=None, iters=30, lam=1e-3):
    """Levenberg-Marquardt on the rotation model: per linked frame a rotation (the reference frame is fixed), per
    track a direction (2 tangent parameters); the directions are eliminated per track (Schur complement), so the
    reduced system has 3 unknowns per frame. Residuals in pixels, Huber weights (IRLS)."""
    cams = [i for i in np.flatnonzero(linked) if i != ref]
    col = {c: k for k, c in enumerate(cams)}
    nc = len(cams)
    use = linked[obs.fi] & (np.ones(len(obs.fi), bool) if weights is None else weights > 0)
    ti, fi, uv = obs.ti[use], obs.fi[use], obs.uv[use]
    fall = np.broadcast_to(np.asarray(f, float), obs.fi.shape) if np.ndim(f) else np.full(len(obs.fi), float(f))
    f = fall[use]
    wext = np.ones(len(ti)) if weights is None else weights[use]
    ci = np.array([col.get(int(x), -1) for x in fi])

    def residual(R_, D_):
        X = np.einsum("nij,nj->ni", R_[fi], D_[ti])
        z = np.where(np.abs(X[:, 2]) < 1e-9, 1e-9, X[:, 2])
        r = np.stack([cx + f * X[:, 0] / z - uv[:, 0], cy + f * X[:, 1] / z - uv[:, 1]], 1)
        r[X[:, 2] <= 0] = 1e3
        return X, r

    def huber_w(r):
        e = np.hypot(r[:, 0], r[:, 1])
        return np.where(e <= huber_px, 1.0, huber_px / np.maximum(e, 1e-9)) * wext, e

    def cost_of(r):
        e = np.hypot(r[:, 0], r[:, 1])
        return float(np.sum(wext * np.where(e <= huber_px, e ** 2, 2 * huber_px * e - huber_px ** 2)))
    X, r = residual(R, D)
    cost = cost_of(r)
    nt = obs.nt
    for _ in range(iters):
        w, _e = huber_w(r)
        z = X[:, 2]
        jp = np.zeros((len(ti), 2, 3))
        jp[:, 0, 0] = f / z
        jp[:, 0, 2] = -f * X[:, 0] / z ** 2
        jp[:, 1, 1] = f / z
        jp[:, 1, 2] = -f * X[:, 1] / z ** 2
        jc = -jp @ _skew_batch(X)                                   # d r / d omega (left perturbation)
        e1, e2 = _tangent_basis(D)
        B = np.stack([e1, e2], axis=2)                              # (nt, 3, 2)
        jd = jp @ (R[fi] @ B[ti])                                   # d r / d delta
        wr = w[:, None] * r
        # blocks
        jdT = jd.transpose(0, 2, 1)
        jcT = jc.transpose(0, 2, 1)
        V = _segsum(ti, (jdT * w[:, None, None]) @ jd, nt)
        gd = _segsum(ti, (jdT @ wr[:, :, None])[:, :, 0], nt)
        cm = ci >= 0
        U = _segsum(ci[cm], (jcT[cm] * w[cm, None, None]) @ jc[cm], nc)
        gc = _segsum(ci[cm], (jcT[cm] @ wr[cm, :, None])[:, :, 0], nc)
        Wb = (jcT * w[:, None, None]) @ jd                          # (nobs, 3, 2)
        # one observation per (frame, track): the blocks of E are assigned, not accumulated
        E4 = np.zeros((nc, 3, nt, 2))
        E4[ci[cm], :, ti[cm], :] = Wb[cm]
        E = E4.reshape(nc * 3, nt * 2)
        improvement = 0.0
        while True:
            Vd = V + lam * (np.einsum("nii->ni", V)[:, :, None] * np.eye(2) + 1e-9 * np.eye(2))
            Vi = np.linalg.inv(Vd)
            Ud = U + lam * (np.einsum("nii->ni", U)[:, :, None] * np.eye(3) + 1e-9 * np.eye(3))
            S = np.zeros((nc * 3, nc * 3))
            for k in range(nc):
                S[3 * k:3 * k + 3, 3 * k:3 * k + 3] = Ud[k]
            EV = E.reshape(nc * 3, nt, 2)
            EV = np.einsum("ats,tsu->atu", EV, Vi).reshape(nc * 3, nt * 2)
            S -= EV @ E.T
            rhs = -gc.reshape(-1) + EV @ gd.reshape(-1)
            try:
                dc = np.linalg.solve(S, rhs) if nc else np.zeros(0)
            except np.linalg.LinAlgError:
                lam *= 10
                if lam > 1e8:
                    break
                continue
            dd = -np.einsum("tij,tj->ti", Vi, gd + (E.T @ dc).reshape(nt, 2))
            R2 = R.copy()
            if nc:
                R2[cams] = _rodrigues_batch(dc.reshape(nc, 3)) @ R[cams]
            D2 = D + np.einsum("tij,tj->ti", B, dd)
            D2 /= np.linalg.norm(D2, axis=1, keepdims=True)
            X2, r2 = residual(R2, D2)
            c2 = cost_of(r2)
            if c2 < cost:
                R, D, X, r = R2, D2, X2, r2
                improvement = cost - c2
                cost = c2
                lam = max(lam / 3, 1e-9)
                break
            lam *= 10
            if lam > 1e8:
                improvement = 0.0
                break
        if lam > 1e8 or improvement < 1e-7 * max(cost, 1e-9):
            break
    Xa = np.einsum("nij,nj->ni", R[obs.fi], D[obs.ti])
    pred, front = project_f(Xa, fall, cx, cy)
    res = np.hypot(*(pred - obs.uv).T)
    res[~front] = 1e3
    return R, D, res


def reject_tracks(obs, fit, *, sigma, min_obs=3, factor=3.0, floor_px=1.0):
    """Tracks whose median residual exceeds max(factor * sigma, floor) (moving objects, bad tracks)."""
    med = np.full(obs.nt, np.inf)
    cnt = np.bincount(obs.ti, minlength=obs.nt)
    order = np.argsort(obs.ti, kind="stable")
    starts = np.concatenate([[0], np.cumsum(cnt)])
    for t in range(obs.nt):
        idx = order[starts[t]:starts[t + 1]]
        if len(idx):
            med[t] = np.median(fit["res"][idx])
    bad = (med > max(factor * sigma, floor_px)) | (cnt < min_obs)
    return bad


def robust_sigma(res):
    r = res[np.isfinite(res)]
    if len(r) == 0:
        return float("nan")
    return float(1.4826 * np.median(np.abs(r - np.median(r))) + 1e-6)


# ---------------------------------------------------------------- focal length

def focal_grid(width):
    # horizontal field of view 150 deg .. 4 deg
    lo = width / 2 / math.tan(math.radians(75))
    hi = width / 2 / math.tan(math.radians(2))
    return np.exp(np.linspace(math.log(lo), math.log(hi), 36))


def focal_profile(obs, width, height, *, f0, sigma, iters=12, scales=None):
    """`scales` (per frame, optional): focal length of frame t = f * scales[t] (zoom); the profile is over f."""
    cx, cy = width / 2.0, height / 2.0
    hub = 2.0 * sigma
    sc = np.ones(obs.nf) if scales is None else np.asarray(scales, float)
    base = fit_rotation(obs, f0 * sc, cx, cy, iters=iters, huber_px=hub)
    grid = focal_grid(width)
    costs = []
    for f in grid:
        r = fit_rotation(obs, f * sc, cx, cy, iters=iters, huber_px=hub, init=base)
        costs.append(r["cost"] if r else np.inf)
    costs = np.array(costs)
    k = int(np.argmin(costs))
    lo, hi = math.log(grid[max(k - 1, 0)]), math.log(grid[min(k + 1, len(grid) - 1)])
    cache = {}

    def c(lf):
        if lf not in cache:
            r = fit_rotation(obs, math.exp(lf) * sc, cx, cy, iters=iters, huber_px=hub, init=base)
            cache[lf] = r["cost"] if r else np.inf
        return cache[lf]
    g = (math.sqrt(5) - 1) / 2
    a, bnd = lo, hi
    x1, x2 = bnd - g * (bnd - a), a + g * (bnd - a)
    for _ in range(18):
        if c(x1) < c(x2):
            bnd = x2
        else:
            a = x1
        x1, x2 = bnd - g * (bnd - a), a + g * (bnd - a)
    lf = (a + bnd) / 2
    best_f, best_c = math.exp(lf), c(lf)
    n_obs = int(base["used"].sum())
    n_tracks = len(set(obs.ti[base["used"]].tolist()))
    corr = n_tracks / max(n_obs, 1)
    s2 = sigma * sigma
    allf = np.concatenate([grid, np.exp(np.array(list(cache.keys())))])
    allc = np.concatenate([costs, np.array(list(cache.values()))])
    order = np.argsort(allf)
    allf, allc = allf[order], allc[order]
    chi = (allc - best_c) / s2 * corr
    inside = allf[chi <= 4.0]
    if len(inside):
        ilo, ihi = float(inside.min()), float(inside.max())
    else:
        ilo = ihi = best_f
    at_edge = k == 0 or k == len(grid) - 1 or ilo <= grid[0] * 1.0001 or ihi >= grid[-1] * 0.9999
    return {"focal_px": best_f, "cost": best_c, "interval_px": [ilo, ihi], "at_grid_edge": bool(at_edge),
            "grid_px": [round(float(x), 2) for x in grid], "grid_cost": [round(float(x), 4) for x in costs],
            "observations": n_obs, "tracks": n_tracks, "sigma_px": sigma, "base": base}


PHASE_BIAS_PX = 0.04


def phase_biased(obs, amp):
    """A copy of the observations with a sub-pixel phase bias added to every step of every track: a step of
    (dx, dy) between consecutive observations becomes (dx + amp sin(2 pi dx), dy + amp sin(2 pi dy)), accumulated
    along the track. This is the form of the tracker's own bias ("pixel locking"; measured on synthetic pictures with
    an exact Fourier shift: -0.037 px at a 1.866 px step, +0.029 px at 2.34 px, none at whole and half pixels)."""
    o = obs.subset(np.ones(len(obs.ti), dtype=bool))
    order = np.lexsort((obs.fi, obs.ti))
    uv = obs.uv.copy()
    acc = np.zeros(2)
    prev_t, prev_uv = None, None
    for k in order:
        t = int(obs.ti[k])
        if t != prev_t:
            acc = np.zeros(2)
        else:
            step = obs.uv[k] - prev_uv
            acc = acc + amp * np.sin(2.0 * np.pi * step)
        prev_t, prev_uv = t, obs.uv[k]
        uv[k] = obs.uv[k] + acc
    o.uv = uv
    return o


def _golden_focal(o, f, sc, hub, iters, *, span=1.6, steps=16):
    """Focal length minimising the rotation-model cost of observations `o`, golden-section search on log f within
    [f / span, f * span], warm-started from the fit at f. None if no fit."""
    cx_cy = o._cxcy
    base = fit_rotation(o, f * sc, *cx_cy, iters=iters, huber_px=hub)
    if base is None:
        return None
    cache = {}

    def c(lf):
        if lf not in cache:
            r = fit_rotation(o, math.exp(lf) * sc, *cx_cy, iters=iters, huber_px=hub, init=base)
            cache[lf] = r["cost"] if r else np.inf
        return cache[lf]
    g = (math.sqrt(5) - 1) / 2
    lo, hi = math.log(f / span), math.log(f * span)
    x1, x2 = hi - g * (hi - lo), lo + g * (hi - lo)
    for _ in range(steps):
        if c(x1) < c(x2):
            hi = x2
        else:
            lo = x1
        x1, x2 = hi - g * (hi - lo), lo + g * (hi - lo)
    return math.exp((lo + hi) / 2)


def focal_systematic(obs, width, height, *, f, sigma, amp=PHASE_BIAS_PX, scales=None, iters=8):
    """Focal length with the tracks' sub-pixel phase bias at -amp and +amp (see `phase_biased`). The noise-based
    profile interval does not contain this systematic error, which repeats on every frame of a steady motion, builds
    up along the tracks and moves the focal length (on aliased synthetic pictures of a 6 degree pan at 320 x 180:
    +2.4 %, with a noise interval of +-0.5 %). Returns [f(-amp), f(+amp)]."""
    sc = np.ones(obs.nf) if scales is None else np.asarray(scales, float)
    out = []
    for a_ in (-amp, amp):
        o = phase_biased(obs, a_)
        o._cxcy = (width / 2.0, height / 2.0)
        out.append(_golden_focal(o, f, sc, 2.0 * sigma, iters))
    return out


def split_focal(obs, width, height, *, f0, sigma, f_est=None):
    """Focal length from two halves of the tracks (id parity): a check on the profile interval. With `f_est` (the
    estimate from all tracks) each half is searched within f_est / 1.6 .. f_est * 1.6 (golden section) instead of
    a full profile."""
    out = []
    for par in (0, 1):
        m = (np.array(obs.track_ids)[obs.ti] % 2) == par
        sub = obs.subset(m)
        try:
            if f_est is None:
                p = focal_profile(sub, width, height, f0=f0, sigma=sigma, iters=8)
                out.append(p["focal_px"])
            else:
                sub._cxcy = (width / 2.0, height / 2.0)
                out.append(_golden_focal(sub, f_est, np.ones(sub.nf), 2.0 * sigma, 8))
        except Exception:                          # a half without enough tracks
            out.append(None)
    return out


# ---------------------------------------------------------------- zoom

def zoom_test(obs, fit, f, width, height, *, sigma, iters=3):
    """Per-frame focal length (scale s_t of a constant focal length, with the rotation refitted) against a constant
    one. Returns the per-frame focal lengths and the criterion; zoom is reported when the per-frame model lowers the
    track-corrected cost by more than ln(n) per extra parameter (BIC)."""
    cx, cy = width / 2.0, height / 2.0
    D = fit["D"]
    linked = fit["linked"]
    scales = np.ones(obs.nf)
    hub = 2.0 * sigma

    def frame_cost(i, s):
        m = (obs.fi == i) & fit["used"]
        if m.sum() < 6:
            return None, None
        b = bearings(obs.uv[m], f * s, cx, cy)
        d = D[obs.ti[m]]
        r = kabsch_batch((b.T @ d)[None])[0]
        pred, _ = project(d @ r.T, f * s, cx, cy)
        e = np.hypot(*(pred - obs.uv[m]).T)
        return float(np.sum(np.where(e <= hub, e ** 2, 2 * hub * e - hub ** 2))), r
    const = 0.0
    var = 0.0
    for i in range(obs.nf):
        if not linked[i]:
            continue
        c0, _ = frame_cost(i, 1.0)
        if c0 is None:
            continue
        lo, hi = math.log(0.6), math.log(1.7)
        g = (math.sqrt(5) - 1) / 2
        x1, x2 = hi - g * (hi - lo), lo + g * (hi - lo)
        for _ in range(30):
            if frame_cost(i, math.exp(x1))[0] < frame_cost(i, math.exp(x2))[0]:
                hi = x2
            else:
                lo = x1
            x1, x2 = hi - g * (hi - lo), lo + g * (hi - lo)
        s = math.exp((lo + hi) / 2)
        scales[i] = s
        const += c0
        var += frame_cost(i, s)[0]
    n_obs = int(fit["used"].sum())
    n_tracks = len(set(obs.ti[fit["used"]].tolist()))
    corr = n_tracks / max(n_obs, 1)
    k = int(linked.sum()) - 1
    gain = (const - var) / (sigma * sigma) * corr
    penalty = k * math.log(max(n_tracks, 2))
    # (a zoom between the reference frame and frame t also moves the reference: scales are relative to the reference)
    rel = scales / scales[fit["ref"]]
    return {"zoom": bool(gain > penalty and float(np.max(rel) / np.min(rel[linked])) > 1.02),
            "criterion": {"cost_reduction_corrected": round(float(gain), 3), "penalty": round(float(penalty), 3)},
            "focal_px_per_frame": [round(float(f * s), 2) if linked[i] else None for i, s in enumerate(rel)]}


def min_log_scale(cost, lo: float, hi: float, *, grid: int = 33, iters: int = 30, include_one: bool = True):
    """Scale in [lo, hi] (log-uniform) that minimises cost(scale). A capped robust cost is flat where every point
    saturates, so a golden section alone can walk to a bracket edge: a coarse log grid first, then golden section
    inside the best grid cell. Scale 1 (no zoom) is always a candidate, so a nested model never ends worse than the
    model without zoom."""
    xs = np.linspace(math.log(lo), math.log(hi), grid)
    cs = [cost(math.exp(x)) for x in xs]
    i = int(np.argmin(cs))
    a, b = xs[max(0, i - 1)], xs[min(grid - 1, i + 1)]
    g = (math.sqrt(5) - 1) / 2
    x1, x2 = b - g * (b - a), a + g * (b - a)
    c1, c2 = cost(math.exp(x1)), cost(math.exp(x2))
    for _ in range(iters):
        if c1 < c2:
            b, x2, c2 = x2, x1, c1
            x1 = b - g * (b - a)
            c1 = cost(math.exp(x1))
        else:
            a, x1, c1 = x1, x2, c2
            x2 = a + g * (b - a)
            c2 = cost(math.exp(x2))
    best_x, best_c = (x1, c1) if c1 < c2 else (x2, c2)
    if cs[i] < best_c:
        best_x, best_c = xs[i], cs[i]
    if include_one and lo <= 1.0 <= hi:
        c_one = cost(1.0)
        if c_one <= best_c:
            return 1.0
    return math.exp(best_x)


def chain_zoom(obs, f, width, height, *, weights=None, min_shared=8, span=1.3):
    """Relative focal length per frame from consecutive frames: for frames t-1 and t, the scale ratio that best maps
    the bearings of t-1 (rotated) onto the points of t, multiplied along the shot. A zoom about the picture centre is
    a change of scale that a rotation cannot produce, so the ratio is measured nearly independently of the absolute
    focal length f (only the perspective of the rotation part depends on it). Returns scales (1 at the first linked
    frame; frames without enough shared tracks keep the previous scale and are listed)."""
    cx, cy = width / 2.0, height / 2.0
    keep = np.ones(len(obs.ti), bool) if weights is None else np.asarray(weights) > 0
    per = [dict() for _ in range(obs.nf)]
    for k in np.flatnonzero(keep):
        per[obs.fi[k]][obs.ti[k]] = obs.uv[k]
    scales = np.ones(obs.nf)
    gaps = []
    for i in range(1, obs.nf):
        shared = [t for t in per[i] if t in per[i - 1]]
        if len(shared) < min_shared:
            scales[i] = scales[i - 1]
            gaps.append(i)
            continue
        uv0 = np.array([per[i - 1][t] for t in shared])
        uv1 = np.array([per[i][t] for t in shared])
        b0 = bearings(uv0, f * scales[i - 1], cx, cy)

        def cost(ls):
            fs = f * math.exp(ls)
            b1 = bearings(uv1, fs, cx, cy)
            r = kabsch_batch((b1.T @ b0)[None])[0]
            pred, _ = project(b0 @ r.T, fs, cx, cy)
            e = np.hypot(*(pred - uv1).T)
            return float(np.sum(np.minimum(e, 3.0) ** 2))
        # cost over the ratio to the previous frame's scale; ratio 1 = no zoom between the two frames
        ratio = min_log_scale(lambda q: cost(math.log(scales[i - 1] * q)), 1.0 / span, span, iters=40)
        scales[i] = scales[i - 1] * ratio
    return scales, gaps


# ---------------------------------------------------------------- motion models (GRIC)

def _essential_8pt(b0, b1):
    a = np.stack([b1[:, 0] * b0[:, 0], b1[:, 0] * b0[:, 1], b1[:, 0] * b0[:, 2],
                  b1[:, 1] * b0[:, 0], b1[:, 1] * b0[:, 1], b1[:, 1] * b0[:, 2],
                  b1[:, 2] * b0[:, 0], b1[:, 2] * b0[:, 1], b1[:, 2] * b0[:, 2]], axis=1)
    _, _, vt = np.linalg.svd(a)
    e = vt[-1].reshape(3, 3)
    u, s, vt = np.linalg.svd(e)
    return u @ np.diag([1.0, 1.0, 0.0]) @ vt


def _sampson_px(e, b0, b1, f):
    x0 = b0 / b0[:, 2:3]
    x1 = b1 / b1[:, 2:3]
    ex0 = x0 @ e.T
    etx1 = x1 @ e
    num = np.sum(x1 * ex0, axis=1) ** 2
    den = ex0[:, 0] ** 2 + ex0[:, 1] ** 2 + etx1[:, 0] ** 2 + etx1[:, 1] ** 2
    return np.sqrt(num / np.maximum(den, 1e-18)) * f


def _skew(t):
    return np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])


def gric(err_px, sigma, d, k, r=4):
    n = len(err_px)
    rho = np.minimum((err_px / sigma) ** 2, 2.0 * (r - d))
    return float(np.sum(rho) + math.log(r) * d * n + math.log(r * n) * k)


def pair_models(uv0, uv1, f, cx, cy, *, sigma, seed=0, ransac=300):
    """GRIC of the four camera-motion models on one frame pair (same points in both frames)."""
    b0 = bearings(uv0, f, cx, cy)
    b1 = bearings(uv1, f, cx, cy)
    n = len(b0)
    out = {}
    out["static"] = {"err": np.hypot(*(uv1 - uv0).T), "d": 2, "k": 0}
    r = kabsch_batch((b1.T @ b0)[None])[0]
    pred, _ = project(b0 @ r.T, f, cx, cy)
    out["rotation"] = {"err": np.hypot(*(pred - uv1).T), "d": 2, "k": 3, "R": r}
    # rotation + change of focal length (zoom): scale of the second frame's focal length by golden section
    def zerr(sc):
        bz = bearings(uv1, f * sc, cx, cy)
        rz = kabsch_batch((bz.T @ b0)[None])[0]
        pz, _ = project(b0 @ rz.T, f * sc, cx, cy)
        return np.hypot(*(pz - uv1).T)
    zs = min_log_scale(lambda sc: float(np.sum(np.minimum(zerr(sc), 10 * sigma) ** 2)), 0.6, 1.7)
    out["rotation_zoom"] = {"err": zerr(zs), "d": 2, "k": 4, "scale": zs}
    # translation only (R = I): t . (b0 x b1) = 0
    c = np.cross(b0, b1)
    _, _, vt = np.linalg.svd(c)
    t = vt[-1]
    out["translation"] = {"err": _sampson_px(_skew(t), b0, b1, f), "d": 3, "k": 2, "t": t}
    # rotation + translation: 8-point essential matrix with RANSAC. The final matrix is the candidate with the lowest
    # capped robust cost (the residual GRIC scores): the RANSAC sample, its inlier refit, Sampson-weighted refits,
    # and the translation-only matrix (R = I), so the model never fits worse than its translation sub-model.
    rng = np.random.default_rng(seed)
    best, best_score = None, -1
    thr = 3.0 * sigma
    for _ in range(ransac if n >= 8 else 0):
        idx = rng.choice(n, 8, replace=False)
        e = _essential_8pt(b0[idx], b1[idx])
        s = int(np.sum(_sampson_px(e, b0, b1, f) < thr))
        if s > best_score:
            best, best_score = e, s
    if best is not None:
        def rcost(e):
            return float(np.sum(np.minimum(_sampson_px(e, b0, b1, f), 10 * sigma) ** 2))
        cands = [best, _skew(t)]
        inl = _sampson_px(best, b0, b1, f) < thr
        if inl.sum() >= 8:
            cands.append(_essential_8pt(b0[inl], b1[inl]))
        cur = min(cands, key=rcost)
        for _ in range(5):            # Sampson-weighted refit on the current inliers
            err = _sampson_px(cur, b0, b1, f)
            inl = err < thr
            if inl.sum() < 8:
                break
            x0 = b0 / b0[:, 2:3]
            x1 = b1 / b1[:, 2:3]
            ex0, etx1 = x0 @ cur.T, x1 @ cur
            den = np.sqrt(ex0[:, 0] ** 2 + ex0[:, 1] ** 2 + etx1[:, 0] ** 2 + etx1[:, 1] ** 2)
            wgt = 1.0 / np.maximum(den[inl], 1e-12)
            cands.append(_essential_8pt(b0[inl] * wgt[:, None] ** 0.5, b1[inl] * wgt[:, None] ** 0.5))
            nxt = min(cands, key=rcost)
            if nxt is cur:
                break
            cur = nxt
        best = cur
        u_, _, _ = np.linalg.svd(best)
        out["rotation_translation"] = {"err": _sampson_px(best, b0, b1, f), "d": 3, "k": 5, "E": best,
                                       "t": u_[:, 2]}
    for m in out.values():
        m["gric"] = gric(m["err"], sigma, m["d"], m["k"])
        m["rms_px"] = float(np.sqrt(np.mean(np.minimum(m["err"], 10 * sigma) ** 2)))
    return out


def motion_models(tracks, frames, f, width, height, *, sigma, bad_ids=(), gap=12, min_shared=15):
    cx, cy = width / 2.0, height / 2.0
    pos = {}
    bad = set(bad_ids)
    for t in tracks:
        if t["id"] in bad:
            continue
        for fr, x, y in t["obs"]:
            pos.setdefault(fr, {})[t["id"]] = (x, y)
    fr = [x for x in frames if x in pos]
    pairs = []
    if len(fr) >= 2:
        step = max(1, min(gap, len(fr) - 1))
        for i in range(0, len(fr) - 1, step):
            pairs.append((fr[i], fr[min(i + step, len(fr) - 1)]))
        pairs.append((fr[0], fr[-1]))
    totals = {}
    used = []
    for a, b in dict.fromkeys(pairs):
        shared = sorted(set(pos[a]) & set(pos[b]))
        if len(shared) < min_shared:
            continue
        u0 = np.array([pos[a][s] for s in shared])
        u1 = np.array([pos[b][s] for s in shared])
        m = pair_models(u0, u1, f, cx, cy, sigma=sigma)
        ch = min(m, key=lambda k: m[k]["gric"])
        tdir = {k: [round(float(x), 4) for x in m[k]["t"]] for k in ("translation", "rotation_translation")
                if k in m}
        used.append({"frames": [a, b], "points": len(shared),
                     "gric": {k: round(v["gric"], 2) for k, v in m.items()},
                     "rms_px": {k: round(v["rms_px"], 3) for k, v in m.items()},
                     "chosen": ch, "translation_direction_cv": tdir,
                     **({"zoom_scale": round(m["rotation_zoom"]["scale"], 5)} if "rotation_zoom" in m else {})})
        for k, v in m.items():
            totals[k] = totals.get(k, 0.0) + v["gric"]
    if not totals:
        return {"chosen": None, "reason": "no frame pair shares enough background tracks", "pairs": []}
    chosen = min(totals, key=totals.get)
    return {"chosen": chosen, "gric_total": {k: round(v, 2) for k, v in totals.items()}, "pairs": used,
            "sigma_px": sigma,
            "note": "GRIC (Torr): robust residual + penalties for model dimension and parameter count; lower is "
                    "better; a richer model wins only when the residual it removes outweighs its penalty"}


# ---------------------------------------------------------------- trajectory

def trajectory(fit, frames):
    """Per frame: relative rotation (CV) and status. Measured frames come from the fit; frames between measured
    ones are slerped; frames outside are held (extrapolated); frames of an unlinked part are unavailable."""
    nf = len(frames)
    linked = fit["linked"]
    R = fit["R"]
    idx = np.flatnonzero(linked)
    out = []
    for i in range(nf):
        if linked[i]:
            out.append((R[i], "measured"))
            continue
        before = idx[idx < i]
        after = idx[idx > i]
        if len(before) and len(after):
            a, b = before[-1], after[0]
            out.append((slerp(R[a], R[b], (i - a) / (b - a)), "interpolated"))
        elif len(before):
            out.append((R[before[-1]], "extrapolated"))
        elif len(after):
            out.append((R[after[0]], "extrapolated"))
        else:
            out.append((np.eye(3), "unavailable"))
    return out


def smoothness(rots):
    """Angular velocity and acceleration (deg per frame, deg per frame^2) of a rotation sequence."""
    vel = [float(rot_angle_deg(rots[i].T @ rots[i + 1])) for i in range(len(rots) - 1)]
    acc = []
    for i in range(1, len(rots) - 1):
        w1 = axis_angle(rots[i - 1].T @ rots[i])
        w2 = axis_angle(rots[i].T @ rots[i + 1])
        acc.append(float(np.degrees(np.linalg.norm(w2 - w1))))
    return vel, acc
