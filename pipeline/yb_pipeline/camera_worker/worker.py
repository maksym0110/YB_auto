"""Camera calibration worker (v0.7 R5). Runs in the isolated vision venv (numpy, Pillow); nothing is installed.

Usage: python -I -B worker.py <job.json>

Job (written by `yb_pipeline.camcalib`):
  {"mode": "calibrate",
   "source": {"kind": "video", "path", "ffmpeg", "width", "height"} | {"kind": "synthetic", "scene": {...}},
   "segments": [{"name", "frames": [first, last]}, ...],     shots; nothing is tracked across a boundary
   "exclusion": {"frames": {"<frame>": [{"box": [x1, y1, x2, y2], "mask_file": path | null, "mask_key": k}]},
                 "margin_px": n, "bars": "auto" | "none"},
   "tracker": {...ShotTracker settings}, "lens_assumed_mm", "sensor_width_mm", "line_frames": n,
   "overlays": {"dir": path, "frames": [..]} | null, "out": path, "report": path}
The worker reads the source video and the mask files, never writes next to them, and writes only `out`, `report`
and the overlay images.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import klt  # noqa: E402
import lines as L  # noqa: E402
import shot as S  # noqa: E402
import track as T  # noqa: E402

SCHEMA = "yb.camera-calibration-worker/1"


def write_json_atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    for attempt in range(50):          # Windows: a scanner may hold the new file open for a moment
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


def rle_decode(rle, h, w):
    counts = np.asarray(rle["counts"], dtype=np.int64)
    vals = np.zeros(len(counts), bool)
    vals[1::2] = True
    return np.repeat(vals, counts).reshape(h, w)


def black_bars(frames_rgb, thr=20.0, max_frac=0.2):
    """Columns / rows at the picture edges that are black on every sampled frame: [left, right, top, bottom]."""
    g = np.max(np.stack([f.astype(np.float32).mean(axis=2) for f in frames_rgb]), axis=0)
    return bars_of(g, thr, max_frac)


def bars_of(g, thr=20.0, max_frac=0.2):
    """Black edge columns / rows of a brightness picture (e.g. the maximum over a shot's frames)."""
    col = g.max(axis=0)
    row = g.max(axis=1)
    w, h = len(col), len(row)

    def run(v, lim):
        n = 0
        while n < lim and v[n] < thr:
            n += 1
        return n
    return [run(col, int(max_frac * w)), run(col[::-1], int(max_frac * w)), run(row, int(max_frac * h)),
            run(row[::-1], int(max_frac * h))]


class Exclusion:
    def __init__(self, spec, w, h):
        self.frames = (spec or {}).get("frames") or {}
        self.margin = int((spec or {}).get("margin_px", 0))
        self.w, self.h = w, h
        self.cache = {}
        self.bars = [0, 0, 0, 0]

    def mask(self, frame, person_mask=None):
        m = np.zeros((self.h, self.w), bool)
        if person_mask is not None:
            m |= person_mask
        for d in self.frames.get(str(frame), []):
            got = False
            if d.get("mask_file"):
                f = d["mask_file"]
                if f not in self.cache:
                    self.cache = {f: json.loads(Path(f).read_text(encoding="utf-8"))}
                rle = self.cache[f]["masks"].get(d["mask_key"])
                if rle is not None:
                    m |= rle_decode(rle, self.h, self.w)
                    got = True
            if not got and d.get("box"):
                x1, y1, x2, y2 = d["box"]
                m[max(int(y1), 0):min(int(np.ceil(y2)), self.h), max(int(x1), 0):min(int(np.ceil(x2)), self.w)] = True
        if self.margin:
            m = klt.dilate(m, self.margin)
        l, r, t, b = self.bars
        if l:
            m[:, :l + self.margin] = True
        if r:
            m[:, self.w - r - self.margin:] = True
        if t:
            m[:t + self.margin, :] = True
        if b:
            m[self.h - b - self.margin:, :] = True
        return m


def overlay(path, rgb, excl, tracks, frame, rejected, held, R_prev_cur=None, f=None):
    from PIL import Image, ImageDraw
    img = rgb.astype(np.float32).copy()
    img[excl] = img[excl] * 0.45 + np.array([200, 60, 200]) * 0.55
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    dr = ImageDraw.Draw(im)
    for t in tracks:
        pts = [(x, y) for fr, x, y in t["obs"] if frame - 12 <= fr <= frame]
        if not pts or not any(fr == frame for fr, _, _ in t["obs"]):
            continue
        col = (230, 40, 40) if t["id"] in rejected else ((250, 200, 0) if t["id"] in held else (40, 220, 80))
        if len(pts) > 1:
            dr.line(pts, fill=col, width=2)
        x, y = pts[-1]
        dr.ellipse([x - 2, y - 2, x + 2, y + 2], outline=col)
    dr.rectangle([0, 0, 520, 62], fill=(0, 0, 0))
    dr.text((8, 6), f"frame {frame}  green: background tracks (fit)  yellow: held out", fill=(255, 255, 255))
    dr.text((8, 24), "red: rejected (moving / inconsistent)  magenta: excluded (people, bars)", fill=(255, 255, 255))
    if R_prev_cur is not None:
        dr.text((8, 42), R_prev_cur, fill=(255, 255, 255))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    im.save(path)


def calibrate(job, report):
    src = job["source"]
    t0 = time.perf_counter()
    if src["kind"] == "synthetic":
        import synth
        scene = synth.build(**src["scene"])
        w, h = scene["width"], scene["height"]
        gen = ((f, rgb, pm) for f, rgb, pm in synth.frames_of(scene))
        report["ground_truth"] = {k: scene[k] for k in ("rotation_deg", "location", "lens", "segments")}
    else:
        w, h = int(src["width"]), int(src["height"])
        first = min(s["frames"][0] for s in job["segments"])
        last = max(s["frames"][1] for s in job["segments"])
        gen = ((f, rgb, None) for f, rgb in decode(src["ffmpeg"], src["path"], w, h, first, last))
    ex = Exclusion(job.get("exclusion"), w, h)
    tr_set = dict(job.get("tracker") or {})
    seg_of = {}
    for s in job["segments"]:
        for f in range(s["frames"][0], s["frames"][1] + 1):
            seg_of[f] = s["name"]
    ov = job.get("overlays") or {}
    ov_frames = set(ov.get("frames") or [])
    n_line = int(job.get("line_frames", 6))
    out = {"schema": SCHEMA, "shots": [], "picture": [w, h]}
    cur = None
    kept_rgb = {}
    frames_seen = []
    shot_max = {}

    def finish(state):
        name, tracker, frames, segs, bars = state
        res = tracker.result()
        doc = S.calibrate_shot(res["tracks"], frames, w, h, lens_assumed_mm=float(job["lens_assumed_mm"]),
                               sensor_width_mm=float(job["sensor_width_mm"]), segments_by_frame=segs,
                               orientation_checks=bool(job.get("orientation_checks", False)))
        doc["name"] = name
        mb = bars_of(shot_max[name]) if name in shot_max else bars
        doc["black_bars_px"] = {"left": mb[0], "right": mb[1], "top": mb[2], "bottom": mb[3],
                                "rule": "edge columns / rows whose brightest value over all frames of the shot is "
                                        "below 20 of 255"}
        doc["excluded_edges_px"] = {"left": bars[0], "right": bars[1], "top": bars[2], "bottom": bars[3],
                                    "note": "dark edges of the shot's first frame, excluded from tracking (with the "
                                            "margin); may include dark scenery"}
        doc["tracking"] = {"settings": res["settings"], "per_frame": res["per_frame"],
                           "tracks": len(res["tracks"]),
                           "track_length_median": int(np.median([len(t["obs"]) for t in res["tracks"]]))
                           if res["tracks"] else 0,
                           "reacquired_tracks": sum(1 for t in res["tracks"] if t.get("reacquired"))}
        doc["_tracks"] = res["tracks"]
        return doc

    shot_frames = {s["name"]: list(range(s["frames"][0], s["frames"][1] + 1)) for s in job["segments"]}
    for f, rgb, pm in gen:
        if f not in seg_of:
            continue
        name = seg_of[f]
        if cur is None or cur[0] != name:
            if cur is not None:
                out["shots"].append(finish(cur))
            fr = shot_frames[name]
            sample = [rgb]
            bars = black_bars(sample) if (job.get("exclusion") or {}).get("bars", "auto") == "auto" else [0, 0, 0, 0]
            ex.bars = bars
            tracker = T.ShotTracker(w, h, **tr_set)
            k = max(1, len(fr) // max(1, n_line))
            line_frames = set(fr[::k][:n_line]) | {fr[0]}
            cur = (name, tracker, [], {}, bars)
            cur_lines = line_frames
        gmean = rgb.astype(np.float32).mean(axis=2)
        shot_max[name] = gmean if name not in shot_max else np.maximum(shot_max[name], gmean)
        m = ex.mask(f, pm)
        cur[1].add(f, rgb, m)
        cur[2].append(f)
        if f in cur_lines:
            g = rgb.astype(np.float32) @ klt.LUMA
            cur[3][f] = L.vertical_segments(g, m)
        if f in ov_frames:
            kept_rgb[f] = (rgb.copy(), m)
        frames_seen.append(f)
    if cur is not None:
        out["shots"].append(finish(cur))
    # overlays (after the fit: rejected and held-out tracks are known)
    if ov.get("dir"):
        for f, (rgb, m) in sorted(kept_rgb.items()):
            sdoc = next(s for s in out["shots"] if s["frames"][0] <= f <= s["frames"][1])
            rej = set(sdoc.get("motion", {}).get("tracks_rejected", []))
            held = set(sdoc["holdout"]["track_ids"])
            tr = next((t for t in sdoc["trajectory"] if t["frame"] == f), None)
            label = f"camera {tr['status']}" if tr else ""
            overlay(Path(ov["dir"]) / f"tracks_{f:06d}.png", rgb, m, sdoc["_tracks"], f, rej, held, label)
    if job.get("tracks_out"):
        write_json_atomic(job["tracks_out"], {"schema": "yb.camera-tracks/1",
                                              "shots": {s["name"]: s["_tracks"] for s in out["shots"]}})
    for s in out["shots"]:
        s.pop("_tracks", None)
    out["seconds"] = round(time.perf_counter() - t0, 2)
    out["frames_read"] = len(frames_seen)
    write_json_atomic(job["out"], out)
    report["status"] = "ok"


def main(argv):
    job = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    report = {"schema": "yb.camera-worker-report/1", "status": "failed", "python": sys.version.split()[0],
              "numpy": np.__version__}
    code = 0
    try:
        if job["mode"] == "calibrate":
            calibrate(job, report)
        else:
            raise ValueError(f"unknown mode {job['mode']!r}")
    except Exception as e:                      # reported to the main pipeline, which fails the command
        import traceback
        report["error"] = f"{type(e).__name__}: {e}"
        report["traceback"] = traceback.format_exc()
        code = 1
    write_json_atomic(job["report"], report)
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv))
