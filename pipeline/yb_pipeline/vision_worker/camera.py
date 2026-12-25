"""Image-plane camera-motion measurements between two consecutive source frames (numpy only, deterministic).

Everything here is in image pixels of the source frame. Nothing is a calibrated camera parameter.
- person regions (detection boxes, enlarged) are excluded, so the measurements describe the background;
- global translation: phase correlation of the down-scaled background (peak ratio = confidence cue);
- feature correspondences: Harris corners in the earlier frame, matched by normalised cross-correlation in the
  later frame around the phase-correlation shift; a similarity transform (shift, rotation, scale) is fitted with a
  fixed-seed RANSAC;
- discontinuity cues: grey-level histogram L1 distance and mean absolute difference (cut candidates).
"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def small_gray(rgb, factor: int):
    g = rgb.astype(np.float32) @ LUMA
    h, w = (g.shape[0] // factor) * factor, (g.shape[1] // factor) * factor
    return g[:h, :w].reshape(h // factor, factor, w // factor, factor).mean(axis=(1, 3))


def foreground(shape, boxes, factor: int, grow: float = 0.15):
    """True where a person may be: every detection box, enlarged by `grow` of its size, in small-image pixels."""
    m = np.zeros(shape, dtype=bool)
    for x1, y1, x2, y2 in boxes:
        gw, gh = (x2 - x1) * grow, (y2 - y1) * grow
        a = max(int((x1 - gw) / factor), 0)
        b = min(int(np.ceil((x2 + gw) / factor)), shape[1])
        c = max(int((y1 - gh) / factor), 0)
        d = min(int(np.ceil((y2 + gh) / factor)), shape[0])
        m[c:d, a:b] = True
    return m


def _box(img, r):
    """Box filter of radius r (same size, edge-normalised)."""
    k = 2 * r + 1
    p = np.pad(img, r, mode="edge")
    c = p.cumsum(0).cumsum(1)
    c = np.pad(c, ((1, 0), (1, 0)))
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def phase_shift(a, b, valid):
    """Shift (dx, dy) that moves `a` onto `b`, and the correlation peak ratio."""
    fill_a = np.where(valid, a, a[valid].mean() if valid.any() else a.mean())
    fill_b = np.where(valid, b, b[valid].mean() if valid.any() else b.mean())
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    fa = np.fft.fft2((fill_a - fill_a.mean()) * win)
    fb = np.fft.fft2((fill_b - fill_b.mean()) * win)
    r = fb * np.conj(fa)
    r /= np.abs(r) + 1e-9
    corr = np.real(np.fft.ifft2(r))
    iy, ix = np.unravel_index(int(np.argmax(corr)), corr.shape)
    peak = corr[iy, ix]
    ratio = float(peak / (np.abs(corr).mean() + 1e-12))

    def sub(c_m, c_0, c_p):
        d = c_m - 2 * c_0 + c_p
        return 0.0 if abs(d) < 1e-12 else 0.5 * (c_m - c_p) / d
    h, w = corr.shape
    dy = iy + sub(corr[(iy - 1) % h, ix], peak, corr[(iy + 1) % h, ix])
    dx = ix + sub(corr[iy, (ix - 1) % w], peak, corr[iy, (ix + 1) % w])
    if dy > h / 2:
        dy -= h
    if dx > w / 2:
        dx -= w
    return float(dx), float(dy), ratio


def corners(img, valid, n: int, cell: int = 12, border: int = 10):
    gy, gx = np.gradient(img)
    sxx, syy, sxy = _box(gx * gx, 2), _box(gy * gy, 2), _box(gx * gy, 2)
    resp = sxx * syy - sxy * sxy - 0.04 * (sxx + syy) ** 2
    ok = valid.copy()
    ok[:border, :] = ok[-border:, :] = False
    ok[:, :border] = ok[:, -border:] = False
    resp = np.where(ok, resp, -np.inf)
    pts = []
    h, w = img.shape
    for y0 in range(0, h, cell):
        for x0 in range(0, w, cell):
            blk = resp[y0:y0 + cell, x0:x0 + cell]
            if blk.size == 0:
                continue
            j = int(np.argmax(blk))
            v = blk.flat[j]
            if np.isfinite(v) and v > 0:
                pts.append((float(v), y0 + j // blk.shape[1], x0 + j % blk.shape[1]))
    pts.sort(key=lambda t: (-t[0], t[1], t[2]))
    return [(y, x) for _, y, x in pts[:n]]


def match(a, b, pts, shift, valid_b, half: int = 4, search: int = 6, min_ncc: float = 0.8):
    h, w = a.shape
    out = []
    for y, x in pts:
        if y - half < 0 or x - half < 0 or y + half >= h or x + half >= w:
            continue
        t = a[y - half:y + half + 1, x - half:x + half + 1]
        cy, cx = int(round(y + shift[1])), int(round(x + shift[0]))
        y0, y1 = cy - search - half, cy + search + half + 1
        x0, x1 = cx - search - half, cx + search + half + 1
        if y0 < 0 or x0 < 0 or y1 > h or x1 > w:
            continue
        region = b[y0:y1, x0:x1]
        win = sliding_window_view(region, t.shape)
        tz = t - t.mean()
        wz = win - win.mean(axis=(2, 3), keepdims=True)
        num = (wz * tz).sum(axis=(2, 3))
        den = np.sqrt((wz ** 2).sum(axis=(2, 3)) * (tz ** 2).sum()) + 1e-9
        ncc = num / den
        j = int(np.argmax(ncc))
        best = float(ncc.flat[j])
        my, mx = y0 + half + j // ncc.shape[1], x0 + half + j % ncc.shape[1]
        if best >= min_ncc and valid_b[my, mx]:
            out.append((float(x), float(y), float(mx), float(my), best))
    return out


def fit_similarity(m, iters: int = 200, tol: float = 1.0, seed: int = 0):
    """RANSAC similarity x' = s R x + t on matches [(x, y, x', y', ncc)]. Returns params and inlier mask."""
    if len(m) < 3:
        return None, []
    p = np.array([[a[0], a[1]] for a in m])
    q = np.array([[a[2], a[3]] for a in m])
    rng = np.random.default_rng(seed)

    def solve(idx):
        # linear: [x -y 1 0; y x 0 1] [a b tx ty]^T = [x' y']
        A = np.zeros((2 * len(idx), 4))
        A[0::2, 0], A[0::2, 1], A[0::2, 2] = p[idx, 0], -p[idx, 1], 1
        A[1::2, 0], A[1::2, 1], A[1::2, 3] = p[idx, 1], p[idx, 0], 1
        y = q[idx].reshape(-1)
        sol, *_ = np.linalg.lstsq(A, y, rcond=None)
        return sol

    def resid(sol):
        a, b, tx, ty = sol
        px = a * p[:, 0] - b * p[:, 1] + tx
        py = b * p[:, 0] + a * p[:, 1] + ty
        return np.hypot(px - q[:, 0], py - q[:, 1])
    best = None
    for _ in range(iters):
        idx = rng.choice(len(m), 2, replace=False)
        sol = solve(idx)
        inl = resid(sol) < tol
        if best is None or inl.sum() > best.sum():
            best = inl
    sol = solve(np.flatnonzero(best))
    r = resid(sol)
    inl = r < tol
    return sol, inl


def measure(prev_rgb, cur_rgb, prev_boxes, cur_boxes, *, factor: int = 4, max_points: int = 200, keep: int = 40):
    a, b = small_gray(prev_rgb, factor), small_gray(cur_rgb, factor)
    fa, fb = foreground(a.shape, prev_boxes, factor), foreground(b.shape, cur_boxes, factor)
    valid = ~(fa | fb)
    dx, dy, peak = phase_shift(a, b, valid)
    pts = corners(a, ~fa, max_points)
    m = match(a, b, pts, (dx, dy), ~fb)
    sol, inl = fit_similarity(m)
    hist_a = np.histogram(a, bins=64, range=(0, 255))[0] / a.size
    hist_b = np.histogram(b, bins=64, range=(0, 255))[0] / b.size
    out = {"factor": factor, "background_fraction": round(float(valid.mean()), 4),
           "phase_shift_px": [round(dx * factor, 3), round(dy * factor, 3)], "phase_peak_ratio": round(peak, 2),
           "corners": len(pts), "matches": len(m), "inliers": int(np.sum(inl)) if len(m) >= 3 else 0,
           "similarity": None, "residual_px": None,
           "hist_l1": round(float(np.abs(hist_a - hist_b).sum()), 4),
           "mean_abs_diff": round(float(np.abs(a - b).mean() / 255.0), 4), "sample_matches": []}
    if sol is not None and np.sum(inl) >= 3:
        ga, gb, tx, ty = (float(v) for v in sol)
        p = np.array([[x[0], x[1]] for x in m])[inl]
        q = np.array([[x[2], x[3]] for x in m])[inl]
        flow = (q - p) * factor
        out["similarity"] = {"tx_px": round(tx * factor, 3), "ty_px": round(ty * factor, 3),
                             "rotation_deg": round(float(np.degrees(np.arctan2(gb, ga))), 4),
                             "scale": round(float(np.hypot(ga, gb)), 5),
                             "median_flow_px": [round(float(np.median(flow[:, 0])), 3),
                                                round(float(np.median(flow[:, 1])), 3)]}
        pred = np.stack([ga * p[:, 0] - gb * p[:, 1] + tx, gb * p[:, 0] + ga * p[:, 1] + ty], 1)
        out["residual_px"] = round(float(np.median(np.hypot(*(pred - q).T)) * factor), 3)
        sel = np.flatnonzero(inl)[:keep]
        out["sample_matches"] = [[round(m[i][0] * factor, 1), round(m[i][1] * factor, 1),
                                  round(m[i][2] * factor, 1), round(m[i][3] * factor, 1), round(m[i][4], 3)]
                                 for i in sel]
    return out
