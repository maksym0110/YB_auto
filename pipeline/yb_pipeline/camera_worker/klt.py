"""Background feature tracking for camera estimation (v0.7 R5-B). numpy only, deterministic.

Coordinates: every function here works in INDEX coordinates of the working image (pixel j has its centre at j).
`to_source` / `from_source` convert to the pipeline's source convention (origin top-left, pixel i spans [i, i+1), so
the centre of source pixel i is i + 0.5) for a working image that is the source reduced by an integer `factor`
(block mean): working index j  <->  source  factor * (j + 0.5).

Method (standard, no tuning to a task):
- the working image is contrast-normalised per neighbourhood ((g - local mean) / (local std + c)), so a change of
  brightness or exposure does not move the features or break the match;
- corners: Shi-Tomasi minimum eigenvalue of the structure tensor, non-maximum suppression, one corner per grid cell,
  only where the validity mask allows (no person, no black bar, not at the border);
- tracking: pyramidal Lucas-Kanade (image pyramid of 2x2 means, a window of (2 * half + 1)^2 pixels, the earlier
  frame's gradients, iterations until the update is below `eps`), then the same from the later frame back to the
  earlier one; a point is kept only when it returns to within `fb_max` working pixels of where it started
  (forward-backward consistency) and its aligned patches correlate (normalised cross-correlation >= `ncc_min`).
"""
from __future__ import annotations

import numpy as np

LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def to_source(xy, factor: int):
    return (np.asarray(xy, dtype=np.float64) + 0.5) * factor


def from_source(xy, factor: int):
    return np.asarray(xy, dtype=np.float64) / factor - 0.5


def gray(rgb):
    return rgb.astype(np.float32) @ LUMA


def reduce(img, factor: int):
    if factor == 1:
        return img.astype(np.float32)
    h, w = (img.shape[0] // factor) * factor, (img.shape[1] // factor) * factor
    return img[:h, :w].reshape(h // factor, factor, w // factor, factor).mean(axis=(1, 3)).astype(np.float32)


def reduce_mask(mask, factor: int):
    """True where ANY source pixel of the working pixel is True (conservative for exclusion masks)."""
    if factor == 1:
        return mask.astype(bool)
    h, w = (mask.shape[0] // factor) * factor, (mask.shape[1] // factor) * factor
    return mask[:h, :w].reshape(h // factor, factor, w // factor, factor).any(axis=(1, 3))


def box(img, r: int):
    """Box filter of radius r (same size, edge-normalised)."""
    k = 2 * r + 1
    p = np.pad(img, r, mode="edge")
    c = np.pad(p.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def dilate(mask, r: int):
    if r <= 0:
        return mask.copy()
    return box(mask.astype(np.float32), r) > 1e-6


def normalise(g, r: int = 6, c: float = 4.0):
    """Local contrast normalisation: removes brightness and gain differences between frames."""
    m = box(g, r)
    v = np.maximum(box(g * g, r) - m * m, 0.0)
    return ((g - m) / (np.sqrt(v) + c)).astype(np.float32)


def _blur(img):
    k = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float32) / 16.0
    p = np.pad(img, 2, mode="edge")
    t = sum(k[i] * p[:, i:i + img.shape[1]] for i in range(5))
    return sum(k[i] * t[i:i + img.shape[0], :] for i in range(5)).astype(np.float32)


def pyramid(img, levels: int):
    out = [img]
    for _ in range(levels - 1):
        b = _blur(out[-1])
        h, w = (b.shape[0] // 2) * 2, (b.shape[1] // 2) * 2
        out.append(b[:h, :w].reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3)))
    return out


def gradients(img):
    gy, gx = np.gradient(img)
    return gx.astype(np.float32), gy.astype(np.float32)


def bilinear(img, x, y):
    """Sample img at index coordinates (x, y) (same shapes); coordinates are clamped to the image."""
    h, w = img.shape
    x = np.clip(x, 0.0, w - 1.001)
    y = np.clip(y, 0.0, h - 1.001)
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    ax = (x - x0).astype(np.float32)
    ay = (y - y0).astype(np.float32)
    f = img.reshape(-1)
    i = y0 * w + x0
    return ((1 - ay) * ((1 - ax) * f[i] + ax * f[i + 1]) + ay * ((1 - ax) * f[i + w] + ax * f[i + w + 1]))


def level_coord(p, level: int):
    """Index coordinate at pyramid level `level` of an index coordinate at level 0 (2x2 means per level)."""
    s = 2.0 ** level
    return (p - (s - 1.0) / 2.0) / s


def min_eigen(img, r: int = 2):
    gx, gy = gradients(img)
    a, b, c = box(gx * gx, r), box(gx * gy, r), box(gy * gy, r)
    return 0.5 * (a + c - np.sqrt((a - c) ** 2 + 4.0 * b * b))


def corners(img, valid, *, cell: int, quality: float = 0.02, floor: float = 1e-3, occupied=None, max_n: int = 2000):
    """Shi-Tomasi corners, at most one per `cell` x `cell` grid cell, only where `valid`; cells in `occupied` (a set of
    (cy, cx)) are skipped. Returns an (N, 2) array of index coordinates (x, y), strongest first."""
    e = min_eigen(img)
    e = np.where(valid, e, 0.0)
    if e.max() <= 0:
        return np.zeros((0, 2))
    thr = max(quality * float(e.max()), floor)
    pad = np.pad(e, 1, mode="constant")
    nb = np.max(np.stack([pad[dy:dy + e.shape[0], dx:dx + e.shape[1]] for dy in range(3) for dx in range(3)
                          if not (dy == 1 and dx == 1)]), axis=0)
    ys, xs = np.nonzero((e >= nb) & (e > thr))
    if len(xs) == 0:
        return np.zeros((0, 2))
    order = np.argsort(-e[ys, xs], kind="stable")
    taken = set(occupied or ())
    out = []
    for i in order:
        key = (int(ys[i]) // cell, int(xs[i]) // cell)
        if key in taken:
            continue
        taken.add(key)
        out.append((float(xs[i]), float(ys[i])))
        if len(out) >= max_n:
            break
    return np.array(out, dtype=np.float64).reshape(-1, 2)


class Frame:
    """A prepared working frame: normalised image pyramid and gradients."""

    def __init__(self, img, levels: int):
        self.img = img
        self.pyr = pyramid(img, levels)
        self.grad = [gradients(p) for p in self.pyr]


def lk(a: Frame, b: Frame, pts, guess=None, *, half: int = 7, iters: int = 15, eps: float = 0.01):
    """Pyramidal Lucas-Kanade from frame a to frame b. pts (N, 2) index coordinates in a. Returns (new points,
    ok flag, normalised cross-correlation of the aligned patches at level 0)."""
    n = len(pts)
    if n == 0:
        return np.zeros((0, 2)), np.zeros(0, bool), np.zeros(0)
    levels = len(a.pyr)
    off = np.arange(-half, half + 1, dtype=np.float32)
    ox, oy = np.meshgrid(off, off)
    ox, oy = ox.reshape(1, -1), oy.reshape(1, -1)
    d = np.zeros((n, 2)) if guess is None else (np.asarray(guess, dtype=np.float64) - pts)
    d = d / (2.0 ** (levels - 1))
    ok = np.ones(n, bool)
    for lev in range(levels - 1, -1, -1):
        pa = level_coord(pts, lev)
        x = pa[:, :1] + ox
        y = pa[:, 1:] + oy
        t = bilinear(a.pyr[lev], x, y)
        gx = bilinear(a.grad[lev][0], x, y)
        gy = bilinear(a.grad[lev][1], x, y)
        gxx, gxy, gyy = (gx * gx).sum(1), (gx * gy).sum(1), (gy * gy).sum(1)
        det = gxx * gyy - gxy * gxy
        tr = gxx + gyy
        mineig = 0.5 * (tr - np.sqrt(np.maximum(tr * tr - 4 * det, 0)))
        good = mineig > 1e-4 * ox.size
        ok &= good
        det = np.where(good, det, 1.0)
        act = np.flatnonzero(good)
        for _ in range(iters):
            if len(act) == 0:
                break
            j = bilinear(b.pyr[lev], x[act] + d[act, :1], y[act] + d[act, 1:])
            e = t[act] - j
            bx, by = (gx[act] * e).sum(1), (gy[act] * e).sum(1)
            ux = (gyy[act] * bx - gxy[act] * by) / det[act]
            uy = (gxx[act] * by - gxy[act] * bx) / det[act]
            d[act, 0] += ux
            d[act, 1] += uy
            act = act[np.hypot(ux, uy) >= eps]
        if lev > 0:
            d *= 2.0
    new = pts + d
    h, w = b.img.shape
    inside = (new[:, 0] >= half) & (new[:, 0] <= w - 1 - half) & (new[:, 1] >= half) & (new[:, 1] <= h - 1 - half)
    x0, y0 = pts[:, :1] + ox, pts[:, 1:] + oy
    t = bilinear(a.img, x0, y0)
    j = bilinear(b.img, x0 + d[:, :1], y0 + d[:, 1:])
    t = t - t.mean(1, keepdims=True)
    j = j - j.mean(1, keepdims=True)
    ncc = (t * j).sum(1) / (np.sqrt((t * t).sum(1) * (j * j).sum(1)) + 1e-9)
    return new, ok & inside & np.isfinite(new).all(1), ncc


def track_pair(a: Frame, b: Frame, pts, *, half: int = 7, fb_max: float = 0.5, ncc_min: float = 0.8, guess=None):
    """Forward-backward checked LK. Returns (new points, keep flags, fb error, ncc, reason codes)."""
    fwd, ok1, ncc = lk(a, b, pts, guess, half=half)
    back, ok2, _ = lk(b, a, fwd, pts, half=half)
    fb = np.hypot(*(back - pts).T) if len(pts) else np.zeros(0)
    reason = np.full(len(pts), "", dtype=object)
    reason[~ok1] = "lost"
    reason[(reason == "") & ~ok2] = "lost_backward"
    reason[(reason == "") & (fb > fb_max)] = "forward_backward"
    reason[(reason == "") & (ncc < ncc_min)] = "appearance"
    return fwd, reason == "", fb, ncc, reason
