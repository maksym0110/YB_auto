"""(v0.7 R3) Shot-boundary evidence: how alike two consecutive source frames are as PICTURES.

Runs in a vision venv:  python -I -B shots.py JOB.json
Deliberately OUTSIDE vision_worker/ so the observation worker's code fingerprint (worker_sha256) and its frame cache
are unchanged. numpy only; no model, no GPU.

Why: the observation worker's cut cue compares grey-level histograms. Two different dark scenes have similar
histograms, so a hard cut between them is missed (p956a0115_t001-1, docs/PIPELINE_v0.7_R2_REPORT.md §4). The
correlation of the two pictures does not have that weakness: it is near 1 inside a shot and near 0 across a cut,
and it does not change with overall brightness or contrast.

Measures for every step k (source frame k-1 -> k), on a small grey picture (width `width`, box-blurred):
  picture_correlation   Pearson correlation of the two pictures; the best value over shifts of up to `max_shift`
                        small-picture pixels in x and y (so a pan or a shake does not look like a cut)
  shift                 [dx, dy] of that best match, in small-picture pixels
  unshifted             the correlation without any shift
  mean_abs_diff         mean absolute grey difference / 255
  histogram_correlation correlation of the two grey histograms (256 bins), for comparison with other tools
  contrast              [std of frame k-1, std of frame k] in grey levels; a flat picture has no usable correlation

Job:    {"source", "ffmpeg", "width", "max_shift", "report" (new file)}
Report: {"status", "error", "worker_version", "size": [w, h], "frames": N, "steps": [{"frame": k, ...}],
         "seconds"}
This file only measures. What counts as a cut is decided in yb_pipeline/shots.py.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

WORKER_VERSION = 1


def probe_size(ffmpeg: str, source: str) -> tuple[int, int]:
    """(width, height) of the first video stream, read from FFmpeg's own stream line (no ffprobe needed)."""
    import re
    run = subprocess.run([ffmpeg, "-hide_banner", "-i", source], capture_output=True, timeout=120)
    text = run.stderr.decode("utf-8", "replace")
    for line in text.splitlines():
        if "Video:" in line:
            m = re.search(r"(?<![0-9])(\d{2,5})x(\d{2,5})(?![0-9])", line.split("Video:", 1)[1])
            if m:
                return int(m.group(1)), int(m.group(2))
    raise RuntimeError("no video stream found")


def decode_small(ffmpeg: str, source: str, width: int) -> np.ndarray:
    """All frames as grey pictures (N, h, w) float32, area-averaged to `width`."""
    sw, sh = probe_size(ffmpeg, source)
    w = min(width, sw)
    h = max(2, int(round(sh * w / sw)))
    cmd = [ffmpeg, "-v", "error", "-i", source, "-map", "0:v:0", "-vf", f"scale={w}:{h}:flags=area",
           "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    run = subprocess.run(cmd, capture_output=True, timeout=3600)
    if run.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {run.stderr.decode('utf-8', 'replace')[-400:]}")
    n = len(run.stdout) // (w * h)
    if n < 1:
        raise RuntimeError("ffmpeg decoded no frames")
    return np.frombuffer(run.stdout[:n * w * h], np.uint8).reshape(n, h, w).astype(np.float32)


def blur(img: np.ndarray) -> np.ndarray:
    """3x3 box blur (edge-replicated), so sensor noise and compression grain do not lower the correlation."""
    p = np.pad(img, 1, mode="edge")
    return (p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:] + p[1:-1, :-2] + p[1:-1, 1:-1] + p[1:-1, 2:]
            + p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]) / 9.0


def corr(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    d = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 1e-9 else 0.0


def best_shift(a: np.ndarray, b: np.ndarray, max_shift: int):
    """(best correlation, [dx, dy], unshifted correlation): b compared with a moved by (dx, dy).
    Coarse search on a grid of 3 pixels over +-max_shift (vertically at most a third of the height), then a fine
    search of +-2 pixels around the best coarse position."""
    h, w = a.shape

    def at_shift(dx, dy):
        ya, yb = (dy, 0) if dy >= 0 else (0, -dy)
        xa, xb = (dx, 0) if dx >= 0 else (0, -dx)
        hh, ww = h - abs(dy), w - abs(dx)
        return corr(a[yb:yb + hh, xb:xb + ww], b[ya:ya + hh, xa:xa + ww])
    plain = corr(a, b)
    best, at = plain, [0, 0]
    mx, my = min(max_shift, w // 3), min(max_shift, h // 3)
    for dy in range(-my, my + 1, 3):
        for dx in range(-mx, mx + 1, 3):
            c = at_shift(dx, dy)
            if c > best:
                best, at = c, [dx, dy]
    cx, cy = at
    for dy in range(max(-my, cy - 2), min(my, cy + 2) + 1):
        for dx in range(max(-mx, cx - 2), min(mx, cx + 2) + 1):
            c = at_shift(dx, dy)
            if c > best:
                best, at = c, [dx, dy]
    return best, at, plain


def measure(frames: np.ndarray, max_shift: int) -> list[dict]:
    hist = np.stack([np.bincount(f.astype(np.uint8).ravel(), minlength=256) for f in frames]).astype(np.float64)
    hist /= hist.sum(axis=1, keepdims=True)
    small = [blur(f) for f in frames]
    out = []
    for k in range(1, len(frames)):
        a, b = small[k - 1], small[k]
        best, at, plain = best_shift(a, b, max_shift)
        ha, hb = hist[k - 1] - hist[k - 1].mean(), hist[k] - hist[k].mean()
        hd = float(np.sqrt((ha * ha).sum() * (hb * hb).sum()))
        out.append({"frame": k, "picture_correlation": round(best, 5), "shift": at, "unshifted": round(plain, 5),
                    "mean_abs_diff": round(float(np.abs(frames[k] - frames[k - 1]).mean() / 255.0), 5),
                    "histogram_correlation": round(float((ha * hb).sum() / hd), 5) if hd > 1e-12 else None,
                    "contrast": [round(float(a.std()), 3), round(float(b.std()), 3)]})
    return out


def main(job_path: str) -> int:
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    report = {"status": "failed", "error": None, "worker_version": WORKER_VERSION}
    t0 = time.perf_counter()
    try:
        frames = decode_small(job["ffmpeg"], job["source"], int(job["width"]))
        report.update(size=[int(frames.shape[2]), int(frames.shape[1])], frames=int(len(frames)),
                      steps=measure(frames, int(job["max_shift"])), status="ok")
    except Exception as exc:  # noqa: BLE001 - reported to the caller
        report["error"] = f"{type(exc).__name__}: {exc}"
    report["seconds"] = round(time.perf_counter() - t0, 3)
    with open(job["report"], "x", encoding="utf-8", newline="\n") as fh:
        json.dump(report, fh, ensure_ascii=False)
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
