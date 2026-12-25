"""Arm evidence worker (v0.8 R3A). Runs in the isolated vision venv (numpy only); nothing is installed. Reads the source
video, writes only `out` and `report`.

Usage: python -I -B worker.py <job.json>
Job (written by `yb_pipeline.armevidence`):
  {"source": {"path", "ffmpeg", "width", "height"}, "first", "last",
   "arms": {"<track>": {"frames": {"<f>": {"unit": px, "segments": {"left_upper_arm": [ax, ay, bx, by], ...}}}}},
   "settings": {...}, "out", "report"}
For every arm segment (from its two detected keypoints) the picture is resampled along the segment (rows) and across it
(offsets, in source px, positive towards n = (-dy, dx)). Searched is a STRIP: two edges, roughly parallel to the segment, that most
rows support, with an even inside. The worker does not know what it looks at: whether a strip is the arm is decided by
`armevidence.classify` together with the person mask and the keypoints.
Output per segment and frame: {"strip": [o1a, o1b, o2a, o2b] (offsets of both edges at the first and last row), "support": [r1, r2]
(share of the rows with an edge there), "contrast": [c1, c2] (median colour step, 0..1), "inside": [r, g, b], "outside":
[[r, g, b], [r, g, b]], "uneven": x (inside variation along the strip / contrast)}, or null without a strip.
(v0.8 R3A.1) "candidates": up to `keep` different strips, best first (the first is the strip above), each with a "profile": at
several places along the segment [position 0..1, offset of edge 1, offset of edge 2, share of the rows there with edge 1, with edge 2].
Both edges are looked for again in every row near the strip's line, so a width is measured in many places, not once.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

SCHEMA = "yb.arm-evidence-worker/1"
DEFAULTS = {"rows": 16, "samples": 65, "reach": 0.46, "band": 0.075, "min_width": 0.11, "max_width": 0.52, "axis_slack": 0.10,
            "step_floor": 0.030, "step_noise": 2.0, "skew": [-0.12, -0.06, 0.0, 0.06, 0.12], "span": {"upper_arm": [0.25, 0.95],
            "forearm": [0.08, 0.92]}, "keep": 6, "apart_units": 0.05, "row_reach": 0.05,
            "profile": {"upper_arm": [0.35, 0.5, 0.65, 0.8, 0.9], "forearm": [0.2, 0.35, 0.5, 0.65, 0.8]}, "profile_half": 0.09}


def write_json_atomic(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    for attempt in range(50):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 49:
                raise
            time.sleep(0.2)


def decode(ffmpeg, path, w, h, last):
    cmd = [ffmpeg, "-v", "error", "-nostdin", "-i", path, "-map", "0:v:0", "-fps_mode", "passthrough", "-f", "rawvideo",
           "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    n, i = w * h * 3, 0
    try:
        while i <= last:
            buf = p.stdout.read(n)
            if len(buf) < n:
                break
            yield i, np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            i += 1
    finally:
        p.stdout.close()
        p.kill()
        p.wait()


def prepare(rgb, fac):
    """Square-root intensities (dark scenes keep their steps), area-averaged by `fac`."""
    a = np.sqrt(rgb.astype(np.float32) / 255.0)
    if fac > 1:
        h, w = a.shape[0] // fac * fac, a.shape[1] // fac * fac
        a = a[:h, :w].reshape(h // fac, fac, w // fac, fac, 3).mean((1, 3))
    return a


def sample(img, x, y):
    """Bilinear; NaN outside the picture."""
    h, w = img.shape[:2]
    bad = (x < 0) | (y < 0) | (x > w - 1) | (y > h - 1)
    x0, y0 = np.clip(np.floor(x).astype(int), 0, w - 2), np.clip(np.floor(y).astype(int), 0, h - 2)
    fx, fy = (x - x0)[..., None], (y - y0)[..., None]
    v = ((1 - fy) * ((1 - fx) * img[y0, x0] + fx * img[y0, x0 + 1]) + fy * ((1 - fx) * img[y0 + 1, x0] + fx * img[y0 + 1, x0 + 1]))
    v[bad] = np.nan
    return v


def measure(img, fac, seg, unit, part, st):
    """The best strip along one segment. `img` from prepare(); `seg` = (ax, ay, bx, by) in source px."""
    a, b = np.array(seg[:2], float), np.array(seg[2:], float)
    length = float(np.hypot(*(b - a)))
    if length < 0.25 * unit or unit < 12:
        return None
    d = (b - a) / length
    n = np.array([-d[1], d[0]])
    s0, s1 = st["span"][part]
    s = np.linspace(s0, s1, int(st["rows"]))
    R = st["reach"] * unit
    t = np.linspace(-R, R, int(st["samples"]))
    dt = t[1] - t[0]
    pts = a + s[:, None, None] * (b - a) + t[None, :, None] * n
    P = sample(img, (pts[..., 0] + 0.5) / fac - 0.5, (pts[..., 1] + 0.5) / fac - 0.5)
    if np.isnan(P[..., 0]).mean() > 0.5:
        return None
    k = max(2, int(round(st["band"] * unit / dt)))
    rows_ok = ~np.isnan(P[:, len(t) // 2, 0])
    if rows_ok.sum() < 6:
        return None
    # colour step of every row at every offset: mean of k samples after minus k samples before
    C = np.cumsum(np.concatenate([np.zeros((P.shape[0], 1, 3), np.float32), np.nan_to_num(P)], 1), 1)
    bad = np.cumsum(np.concatenate([np.zeros((P.shape[0], 1)), np.isnan(P[..., 0])], 1), 1)
    m = len(t)
    idx = np.arange(k, m - k + 1)
    after, before = (C[:, idx + k] - C[:, idx]) / k, (C[:, idx] - C[:, idx - k]) / k
    D = np.sqrt(((after - before) ** 2).sum(-1))
    D[(bad[:, idx + k] - bad[:, idx - k]) > 0] = np.nan
    noise = np.nanmedian(np.abs(np.diff(P, axis=1)).sum(-1))
    thr = max(st["step_floor"], st["step_noise"] * float(noise))
    off = t[idx] - dt / 2                                   # offset of the edge between samples idx-1 and idx
    best = {}
    mid = (s0 + s1) / 2
    r_i = np.arange(len(s))
    for q in st["skew"]:
        sh = q * unit * (s - mid) / max(s1 - s0, 1e-6)     # an edge at offset o + sh(row)
        col = np.round((off[None, :] + sh[:, None] - off[0]) / dt).astype(int)
        ok = (col >= 0) & (col < len(off))
        v = np.where(ok, D[r_i[:, None], np.clip(col, 0, len(off) - 1)], np.nan)
        seen = (~np.isnan(v)).sum(0)
        sup = np.where(seen >= 6, (np.nan_to_num(v) > thr).sum(0) / np.maximum(seen, 1), 0.0)
        with np.errstate(all="ignore"):
            med = np.where(seen >= 6, np.nanmedian(np.where(np.isnan(v), 0.0, v), 0), 0.0)
        best[q] = (sup, med)
    # per offset the best skew; then the best pair of edges
    Q = list(best)
    S = np.stack([best[q][0] * np.minimum(1.0, best[q][1] / (2 * thr)) for q in Q])
    M = np.stack([best[q][1] for q in Q])
    U = np.stack([best[q][0] for q in Q])
    qi = S.argmax(0)
    j = np.arange(len(off))
    e, em, eu = S[qi, j], M[qi, j], U[qi, j]
    slack = st["axis_slack"] * unit
    out, top = None, 0.0
    cand = [i for i in j if e[i] > 0.25 and e[i] >= e[max(0, i - 2):i + 3].max() - 1e-9]
    pool = []
    for i1 in cand:
        if off[i1] > slack:
            break
        for i2 in cand:
            w = off[i2] - off[i1]
            if w < st["min_width"] * unit or w > st["max_width"] * unit or off[i2] < -slack:
                continue
            a1 = off[i1] + Q[qi[i1]] * unit * (s - mid) / max(s1 - s0, 1e-6)
            a2 = off[i2] + Q[qi[i2]] * unit * (s - mid) / max(s1 - s0, 1e-6)
            if (a2 - a1).min() < 0.6 * st["min_width"] * unit:
                continue
            ins = (t[None, :] > a1[:, None] + dt) & (t[None, :] < a2[:, None] - dt) & ~np.isnan(P[..., 0])
            cnt = ins.sum(1)
            use = cnt >= 2
            if use.sum() < 6:
                continue
            mean = np.where(ins[..., None], np.nan_to_num(P), 0).sum(1)[use] / cnt[use][:, None]
            con = min(em[i1], em[i2])
            # even inside: the row means vary slowly along the strip, and across it there is little structure
            var = np.sqrt(((mean - np.median(mean, 0)) ** 2).sum(1))
            across = np.sqrt((np.where(ins[..., None], (np.nan_to_num(P) - (np.where(ins[..., None], np.nan_to_num(P), 0).sum(1)
                              / np.maximum(cnt, 1)[:, None])[:, None]) ** 2, 0).sum(-1)).sum(1)[use] / cnt[use])
            uneven = float((np.median(var) + np.median(across)) / max(con, 1e-6))
            val = min(e[i1], e[i2]) * (1.0 / (1.0 + max(0.0, uneven - 0.35)))
            pool.append((float(val), int(i1), int(i2), a1, a2, np.median(mean, 0), uneven))
            if val > top:
                bnd = lambda a0, sg: np.nanmedian(np.stack([P[r, np.clip(np.round((a0[r] + sg * (l + 1) * dt - t[0]) / dt).astype(int), 0, m - 1)]
                                                            for r in range(len(s)) for l in range(k)]), 0)
                top = val
                out = {"strip": [round(float(v), 2) for v in (a1[0], a1[-1], a2[0], a2[-1])], "score": round(float(val), 3),
                       "support": [round(float(eu[i1]), 3), round(float(eu[i2]), 3)],
                       "contrast": [round(float(em[i1]), 4), round(float(em[i2]), 4)],
                       "inside": [round(float(v), 4) for v in np.median(mean, 0)],
                       "outside": [[round(float(v), 4) for v in bnd(a1, -1)], [round(float(v), 4) for v in bnd(a2, 1)]],
                       "uneven": round(uneven, 3), "threshold": round(float(thr), 4)}
    if out is not None:                                      # (v0.8 R3A.1) the alternatives, and the width in many places
        kept = []
        for c in sorted(pool, key=lambda c: -c[0]):
            if len(kept) >= int(st["keep"]):
                break
            if all(max(np.abs(c[3] - o[3]).mean(), np.abs(c[4] - o[4]).mean()) > st["apart_units"] * unit for o in kept):
                kept.append(c)
        out["candidates"] = [{"strip": [round(float(v), 2) for v in (c[3][0], c[3][-1], c[4][0], c[4][-1])], "score": round(c[0], 3),
                              "support": [round(float(eu[c[1]]), 3), round(float(eu[c[2]]), 3)],
                              "contrast": [round(float(em[c[1]]), 4), round(float(em[c[2]]), 4)],
                              "inside": [round(float(v), 4) for v in c[5]], "uneven": round(c[6], 3),
                              "profile": profile(D, off, dt, s, c[3], c[4], thr, unit, part, st)} for c in kept]
    return out


def profile(D, off, dt, s, a1, a2, thr, unit, part, st):
    """Both edges again, row by row: the largest colour step within `row_reach` of the strip's line (nearer counts more), then the
    median of the rows around each place. A place where few rows have both edges says so in its shares."""
    reach, edges = st["row_reach"] * unit, []
    for a in (a1, a2):
        d = np.abs(off[None, :] - a[:, None])
        v = np.where((d <= reach) & ~np.isnan(D), np.nan_to_num(D) * (1.0 - 0.5 * d / reach), 0.0)
        i = v.argmax(1)
        edges.append(np.where(D[np.arange(len(s)), i] > thr, off[i], np.nan))
    out = []
    for q in st["profile"][part]:
        near = np.abs(s - q) <= st["profile_half"]
        g = [e[near] for e in edges]
        ok = [~np.isnan(e) for e in g]
        out.append([q] + [round(float(np.median(e[k])), 2) if k.any() else None for e, k in zip(g, ok)]
                   + [round(float(k.mean()), 2) if len(k) else 0.0 for k in ok])
    return out


def factor_for(unit, st):
    return max(1, int(round(2 * st["reach"] * unit / st["samples"])))


def measure_frame(rgb, items, st):
    """items: [(key, part, seg, unit)] -> {key: strip}."""
    cache, out = {}, {}
    for key, part, seg, unit in items:
        fac = factor_for(unit, st)
        if fac not in cache:
            cache[fac] = prepare(rgb, fac)
        out[key] = measure(cache[fac], fac, seg, unit, part, st)
    return out


def main(job_path):
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    t0, src, st = time.time(), job["source"], {**DEFAULTS, **(job.get("settings") or {})}
    out = {"schema": SCHEMA, "settings": st, "arms": {t: {} for t in job["arms"]}}
    n = 0
    for f, rgb in decode(src["ffmpeg"], src["path"], int(src["width"]), int(src["height"]), int(job["last"])):
        if f < job["first"]:
            continue
        for t, d in job["arms"].items():
            fr = d["frames"].get(str(f))
            if fr:
                got = measure_frame(rgb, [(p, p.split("_", 1)[1], s, fr["unit"]) for p, s in fr["segments"].items()], st)
                out["arms"][t][str(f)] = got
                n += len(got)
    write_json_atomic(job["out"], out)
    write_json_atomic(job["report"], {"status": "ok", "segments": n, "seconds": round(time.time() - t0, 2), "numpy": np.__version__})


if __name__ == "__main__":
    try:
        main(sys.argv[1])
    except Exception as exc:  # noqa: BLE001 - reported to the caller
        try:
            j = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
            write_json_atomic(j["report"], {"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        except Exception:  # noqa: BLE001
            pass
        raise
