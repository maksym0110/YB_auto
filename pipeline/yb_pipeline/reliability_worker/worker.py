"""Landmark reliability worker (v0.7 R13-C). Runs in the isolated vision venv (numpy only); nothing is installed.
It reuses the camera worker's pyramidal Lucas-Kanade tracker (camera_worker/klt.py, forward-backward checked).

Usage: python -I -B worker.py <job.json>

Job (written by `yb_pipeline.landmarkrel`):
  {"source": {"path", "ffmpeg", "width", "height"},
   "segments": [{"name", "frames": [first, last]}],           pairs (f, f + 1) are tracked inside a segment only
   "points": {"<track>": {"<keypoint>": {"<frame>": [u, v]}}},  detected positions (source px)
   "heights": {"<track>": px},                                 the figure's height in the picture (ring radius)
   "exclude_boxes": {"<frame>": [[x1, y1, x2, y2], ...]},     person boxes (background flow is measured outside)
   "tracker": {"factor", "levels", "half", "fb_max", "ncc_min", "ring_frac", "ring_n", "bg_cell", "bg_max"},
   "out", "report"}
Output (`out`): {"pairs": {"<track>": {"<keypoint>": {"<frame f>": [dx, dy, n_ok, fb_med, ncc_med, spread]}}},
                 "background": {"<frame f>": [dx, dy, n]}}  displacements f -> f + 1 in source px.
For each detected keypoint on frame f, a ring of ring_n points (radius ring_frac x the figure's height, at least
3 px) and its centre are tracked to f + 1 and back; the displacement is the median of the points that pass the
forward-backward and appearance checks. The worker reads the source video only and writes only `out` and `report`.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CAM = HERE.parent / "camera_worker"
for p in (str(HERE), str(CAM)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402

import klt  # noqa: E402

SCHEMA = "yb.landmark-tracking-worker/1"


def write_json_atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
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


def decode(ffmpeg, path, w, h, first, last):
    cmd = [ffmpeg, "-v", "error", "-nostdin", "-i", path, "-map", "0:v:0", "-fps_mode", "passthrough",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    n = w * h * 3
    i = 0
    try:
        while i <= last:
            buf = p.stdout.read(n)
            if len(buf) < n:
                break
            if i >= first:
                yield i, np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            i += 1
    finally:
        p.stdout.close()
        p.kill()
        p.wait()


def ring(u, v, r, n):
    a = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.vstack([[u, v], np.stack([u + r * np.cos(a), v + r * np.sin(a)], 1)])


def main(job_path):
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    t0 = time.time()
    src, tr = job["source"], job["tracker"]
    w, h = int(src["width"]), int(src["height"])
    fac, levels, half = int(tr["factor"]), int(tr["levels"]), int(tr["half"])
    seg_of = {}
    for s in job["segments"]:
        for f in range(s["frames"][0], s["frames"][1] + 1):
            seg_of[f] = s["name"]
    first = min(seg_of)
    last = max(seg_of)
    pts = job["points"]
    heights = job.get("heights") or {}
    boxes = job.get("exclude_boxes") or {}
    out = {"schema": SCHEMA, "pairs": {t: {k: {} for k in kps} for t, kps in pts.items()}, "background": {}}
    prev = prev_f = None
    pairs = 0
    for f, rgb in decode(src["ffmpeg"], src["path"], w, h, first, last + 1):
        img = klt.normalise(klt.reduce(klt.gray(rgb), fac))
        cur = klt.Frame(img, levels)
        g = f - 1
        if prev is not None and prev_f == g and seg_of.get(g) is not None and seg_of.get(g) == seg_of.get(f):
            # keypoints
            for t, kps in pts.items():
                r = max(3.0, float(tr["ring_frac"]) * float(heights.get(t) or 500.0))
                for kn, ser in kps.items():
                    p = ser.get(str(g))
                    if p is None:
                        continue
                    src_pts = ring(p[0], p[1], r, int(tr["ring_n"]))
                    ix = klt.from_source(src_pts, fac)
                    inside = ((ix[:, 0] > half + 1) & (ix[:, 0] < img.shape[1] - half - 2) & (ix[:, 1] > half + 1)
                              & (ix[:, 1] < img.shape[0] - half - 2))
                    if inside.sum() < 3:
                        continue
                    ix = ix[inside]
                    new, keep, fb, ncc, _ = klt.track_pair(prev, cur, ix, half=half, fb_max=float(tr["fb_max"]),
                                                           ncc_min=float(tr["ncc_min"]))
                    d = (new - ix) * fac
                    ok = keep & np.isfinite(d).all(1)
                    if ok.sum() == 0:
                        out["pairs"][t][kn][str(g)] = [None, None, 0, float(np.median(fb) * fac) if len(fb) else None,
                                                       float(np.median(ncc)) if len(ncc) else None, None]
                        continue
                    dm = np.median(d[ok], 0)
                    spread = float(np.median(np.hypot(*(d[ok] - dm).T)))
                    out["pairs"][t][kn][str(g)] = [round(float(dm[0]), 3), round(float(dm[1]), 3), int(ok.sum()),
                                                   round(float(np.median(fb[ok]) * fac), 3),
                                                   round(float(np.median(ncc[ok])), 4), round(spread, 3)]
            # background flow outside the (enlarged) person boxes
            valid = np.ones(img.shape, bool)
            b = half + 4
            valid[:b, :] = valid[-b:, :] = False
            valid[:, :b] = valid[:, -b:] = False
            for bx in boxes.get(str(g), []) + boxes.get(str(f), []):
                x1, y1, x2, y2 = bx
                mx, my = 0.1 * (x2 - x1), 0.1 * (y2 - y1)
                a1, b1 = klt.from_source([x1 - mx, y1 - my], fac)
                a2, b2 = klt.from_source([x2 + mx, y2 + my], fac)
                valid[max(0, int(b1)):max(0, int(b2) + 1), max(0, int(a1)):max(0, int(a2) + 1)] = False
            cs = klt.corners(prev.img, valid, cell=int(tr["bg_cell"]), max_n=int(tr["bg_max"]))
            if len(cs):
                new, keep, fb, ncc, _ = klt.track_pair(prev, cur, cs, half=half, fb_max=0.5, ncc_min=0.8)
                if keep.sum() >= 8:
                    d = (new[keep] - cs[keep]) * fac
                    dm = np.median(d, 0)
                    out["background"][str(g)] = [round(float(dm[0]), 3), round(float(dm[1]), 3), int(keep.sum())]
                else:
                    out["background"][str(g)] = [None, None, int(keep.sum())]
            pairs += 1
        prev, prev_f = cur, f
    write_json_atomic(job["out"], out)
    write_json_atomic(job["report"], {"schema": SCHEMA, "status": "ok", "pairs": pairs,
                                      "seconds": round(time.time() - t0, 2)})


if __name__ == "__main__":
    try:
        main(sys.argv[1])
    except Exception as e:  # noqa: BLE001
        job = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
        write_json_atomic(job["report"], {"schema": SCHEMA, "status": "error", "error": f"{type(e).__name__}: {e}"})
        raise
