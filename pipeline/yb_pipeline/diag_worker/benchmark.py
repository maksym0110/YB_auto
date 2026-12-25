"""(v0.7 R1) Reference benchmark measurements: how well a reconstructed figure covers the person it stands for.

Runs in a vision venv:  python -I -B benchmark.py JOB.json
Deliberately OUTSIDE vision_worker/ so the observation worker's code fingerprint (worker_sha256) is unchanged; the
person detector is the observation worker's own TorchDetector, imported read-only.

OUR DIAGNOSTICS, NOT OFFICIAL QC, and not thresholds. The measurements are the ones of
docs/REFERENCE_BENCHMARKS.md (sections 2-4 and the marker table), so a candidate and the reference samples are
measured on one scale.

Two modes, one measurement:

  video   a stacked comparison video (original on top, reconstruction below), decoded through FFmpeg.
          person mask: Mask R-CNN on the original half (cached per frame), or, for tests only, a colour.
          figure mask: colour segmentation of the reconstruction half; marker bands by their pale colour.
  render  frames of a candidate rendered by render_diag.py from the scene camera.
          person mask: the observed mask of the character's own track (from `yb vision`), resized.
          figure mask: the character's region in the ID render (occlusion resolved by the renderer).
          marker bands: their regions in the marker render.

Job (JSON):
  common  {"mode", "out_dir" (new), "report" (new file), "ffmpeg", "title", "keep": [frame, ...], "min_fraction"}
  video   + {"video", "half_w", "half_h", "max_frames" | null, "cache_dir" | null,
             "person": {"provider": "torch", "weights", "weights_sha256", "min_score", "mask_threshold", "device"}
                     | {"provider": "colour", "colour": "green"}}
  render  + {"source", "frames": [{"frame", "ids", "shaded" | null, "markers" | null,
             "characters": [{"root", "colour": [r, g, b], "observed_mask": RLE | null}]}],
             "marker_colours": {"eye": [r, g, b], "chest": [r, g, b]} | null}

Report: {"status", "error", "mode", "frames": [per-frame record], "runtime", "kept": {frame: {kind: png}},
         "written": [...]}. A per-frame record holds, per figure, its area, box, centroid and marker pixels, and the
match with its person: IoU, centre / top / bottom offsets over the person's height, height, width and area ratios.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

WORKER_VERSION = 1          # part of the detection cache key: raise it when the cached content changes meaning

FIG = {"red": lambda h, s, v: ((h < 16) | (h > 346)) & (s > 0.28) & (v > 0.12),
       "blue": lambda h, s, v: (h > 205) & (h < 245) & (s > 0.28) & (v > 0.12),
       "green": lambda h, s, v: (h > 120) & (h < 165) & (s > 0.45) & (v > 0.18),
       "yellow": lambda h, s, v: (h > 38) & (h < 52) & (s > 0.75) & (v > 0.6)}
PERSON_OUTLINE, FIGURE_OUTLINE = (0, 255, 255), (255, 255, 0)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def hsv(rgb):
    a = rgb.astype(np.float32) / 255.0
    mx, mn = a.max(-1), a.min(-1)
    d = mx - mn
    s = np.where(mx > 0, d / np.maximum(mx, 1e-6), 0)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    dd = np.maximum(d, 1e-6)
    h = np.where(mx == r, ((g - b) / dd) % 6, np.where(mx == g, (b - r) / dd + 2, (r - g) / dd + 4)) * 60.0
    h = np.where(d < 1e-6, 0, h)
    return h, s, mx


def fill(mask):
    """Pixels that have mask pixels on both sides in their row AND in their column (cheap hole fill)."""
    def span(m):
        c1 = np.maximum.accumulate(m, axis=1)
        c2 = np.maximum.accumulate(m[:, ::-1], axis=1)[:, ::-1]
        return c1 & c2
    return span(mask) & span(mask.T).T


def bbox(mask):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def centroid(mask):
    ys, xs = np.nonzero(mask)
    return [float(xs.mean()), float(ys.mean())] if len(xs) else None


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0


def outline(mask):
    inner = mask & np.roll(mask, 1, 0) & np.roll(mask, -1, 0) & np.roll(mask, 1, 1) & np.roll(mask, -1, 1)
    e = mask & ~inner
    return e | np.roll(e, 1, 0) | np.roll(e, 1, 1)


def components(mask):
    """4-connected components of a small boolean mask: list of (ys, xs) arrays."""
    pts = set(zip(*np.nonzero(mask)))
    out = []
    while pts:
        seed = pts.pop()
        stack, comp = [seed], [seed]
        while stack:
            y, x = stack.pop()
            for q in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if q in pts:
                    pts.remove(q)
                    stack.append(q)
                    comp.append(q)
        a = np.array(comp)
        out.append((a[:, 0], a[:, 1]))
    return out


def keep_main(mask, cell=4, rel=0.15):
    """Drop stray same-coloured pixels (props in shadow, compression noise): keep the connected blobs, found on a
    coarse grid, whose area is at least `rel` of the largest one."""
    H, W = mask.shape
    h, w = H // cell, W // cell
    g = mask[:h * cell, :w * cell].reshape(h, cell, w, cell).any((1, 3))
    comps = components(g)
    if len(comps) <= 1:
        return mask
    big = max(len(c[0]) for c in comps)
    keep = np.zeros((h, w), bool)
    for ys, xs in comps:
        if len(ys) >= rel * big:
            keep[ys, xs] = True
    up = np.zeros_like(mask)
    up[:h * cell, :w * cell] = np.repeat(np.repeat(keep, cell, 0), cell, 1)
    return mask & up


def neck_row(full):
    """Row where the head ends: the narrowest row after the head's widest row and before the shoulders widen.
    None when the profile shows no head-and-shoulders shape."""
    wd = full.sum(1).astype(np.float32)
    ys = np.nonzero(wd)[0]
    if len(ys) < 12:
        return None
    wd = np.convolve(wd, np.ones(3) / 3.0, mode="same")
    m, lo, ylo, falling = 0.0, None, None, False
    for y in range(ys[0], ys[-1] + 1):
        v = wd[y]
        if not falling:
            m = max(m, v)
            if v < 0.8 * m and y - ys[0] >= 4:
                falling, lo, ylo = True, v, y
        else:
            if v < lo:
                lo, ylo = v, y
            elif v > max(1.25 * lo, lo + 3) and v > 0.9 * m:
                return int(ylo)
    return None


def marker_bands(white, full, fig_px):
    """Marker bands by colour: compact, wider-than-tall pale components inside the figure. A band above the neck
    row counts as the eye band, below it as the chest band."""
    out = {"eye_px": 0, "chest_px": 0, "unclassified_px": 0, "neck_row": neck_row(full), "source": "colour"}
    keep = np.zeros_like(white)
    for ys, xs in components(white):
        px = len(ys)
        if px < max(6, 0.0025 * fig_px):
            continue
        bw, bh = int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)
        if px / float(bw * bh) < 0.5 or bw < 0.9 * bh:
            continue
        if out["neck_row"] is None:
            kind = "unclassified"
        else:
            kind = "eye" if float(ys.mean()) < out["neck_row"] else "chest"
        out[kind + "_px"] += px
        keep[ys, xs] = True
    return out, keep


def decode_rle(rle):
    h, w = rle["size"]
    counts = np.asarray(rle["counts"], dtype=np.int64)
    values = np.zeros(len(counts), dtype=bool)
    values[1::2] = True
    flat = np.repeat(values, counts)
    if flat.size != h * w:
        raise ValueError("RLE counts do not cover the mask")
    return flat.reshape(h, w)


def figure_record(mask, full, markers, w, h):
    bb = bbox(full)
    return {"area_px": int(mask.sum()), "area_frac": round(float(mask.sum()) / float(w * h), 5), "bbox": bb,
            "centroid": centroid(full), "markers": markers,
            "touches_edge": {"left": bb[0] <= 1, "right": bb[2] >= w - 1, "top": bb[1] <= 1, "bottom": bb[3] >= h - 1}}


def match_record(full, person, w, h, extra=None):
    """The measurements of one figure against one person mask. Offsets are divided by the person's height in the
    image; positive x is to the right, positive y is down."""
    pb, fb = bbox(person), bbox(full)
    ph = max(1, pb[3] - pb[1])
    pc, fc = centroid(person), centroid(full)
    rec = {"iou": round(iou(full, person), 4), "person_bbox": pb, "figure_bbox": fb,
           "person_area": int(person.sum()), "figure_area": int(full.sum()),
           "centre_offset_over_person_height": [round((fc[0] - pc[0]) / ph, 4), round((fc[1] - pc[1]) / ph, 4)],
           "height_ratio": round((fb[3] - fb[1]) / ph, 4),
           "width_ratio": round((fb[2] - fb[0]) / max(1, pb[2] - pb[0]), 4),
           "top_offset_over_person_height": round((fb[1] - pb[1]) / ph, 4),
           "bottom_offset_over_person_height": round((fb[3] - pb[3]) / ph, 4),
           "person_at_frame_edge": {"top": pb[1] <= 1, "bottom": pb[3] >= h - 1},
           "figure_at_frame_edge": {"top": fb[1] <= 1, "bottom": fb[3] >= h - 1}}
    rec.update(extra or {})
    return rec


def overlay(image, person_union, figure_union):
    ov = image.copy()
    if person_union.any():
        ov[outline(person_union)] = PERSON_OUTLINE
    if figure_union.any():
        ov[outline(figure_union)] = FIGURE_OUTLINE
    return ov


# ---------------------------------------------------------------- person masks (video mode)

class ColourPersons:
    """Tests only: the 'person' is every pixel of one colour in the original half. No model, no cache."""

    def __init__(self, spec):
        self.fn = FIG[spec["colour"]]
        self.info = {"provider": "colour", "colour": spec["colour"], "note": "synthetic test input, not a detector"}
        self.cached = self.inferred = 0

    def __call__(self, n, top):
        m = self.fn(*hsv(top))
        return ([m], [1.0]) if m.any() else ([], [])


class TorchPersons:
    """Mask R-CNN person masks of the original half, cached per frame. The model is loaded only when a frame is
    not in the cache."""

    def __init__(self, spec, cache_dir, w, h):
        self.spec, self.w, self.h = spec, w, h
        self.cache = Path(cache_dir) if cache_dir else None
        self.det = None
        self.cached = self.inferred = self.cache_write_failures = 0
        self.info = {"provider": "torch", "model": "torchvision maskrcnn_resnet50_fpn_v2 (COCO, person = label 1)",
                     "weights": spec["weights"], "weights_sha256": spec["weights_sha256"],
                     "min_score": spec["min_score"], "mask_threshold": spec["mask_threshold"],
                     "device_requested": spec["device"], "device": None, "loaded": False}

    def _load(self):
        got = sha256(self.spec["weights"])
        if got != self.spec["weights_sha256"]:
            raise RuntimeError(f"detector weights have SHA-256 {got}, the job declares {self.spec['weights_sha256']}")
        here = Path(__file__).resolve().parents[1] / "vision_worker"
        if str(here) not in sys.path:
            sys.path.insert(0, str(here))
        import providers                                   # the observation worker's detector, unchanged
        import torch
        self.det = providers.TorchDetector(self.spec["weights"], got, self.spec["min_score"])
        self.det.load(self.spec["device"])
        self.info.update(loaded=True, device=self.spec["device"], torch=torch.__version__,
                         gpu=torch.cuda.get_device_name(0) if self.spec["device"] == "cuda" else None)

    def __call__(self, n, top):
        cfile = self.cache / f"{n:06d}.npz" if self.cache else None
        if cfile is not None and cfile.is_file():
            try:
                with np.load(cfile, allow_pickle=False) as z:
                    masks = np.unpackbits(z["masks"], axis=-1)[..., :self.w].astype(bool).reshape(-1, self.h, self.w)
                    scores = [float(s) for s in z["scores"]]
                self.cached += 1
                return list(masks), scores
            except (OSError, ValueError, KeyError):
                pass                                       # unreadable cache entry: measure the frame again
        if self.det is None:
            self._load()
        res = self.det.infer(np.ascontiguousarray(top), n)
        masks = np.zeros((len(res), self.h, self.w), bool)
        for i, r in enumerate(res):
            masks[i] = r["mask_prob"] > self.spec["mask_threshold"]
        scores = np.asarray([r["score"] for r in res], np.float32)
        if cfile is not None and not self._store(cfile, masks, scores):
            self.cache_write_failures += 1
        self.inferred += 1
        return list(masks), [float(s) for s in scores]


    @staticmethod
    def _store(cfile, masks, scores) -> bool:
        """Write one cache entry through a temporary file. A cache that cannot be written never fails the
        measurement: on this machine a new file on drive D: is sometimes held by another program for a moment, so
        the rename is tried a few times and then given up (the frame is simply measured again next time)."""
        tmp = cfile.with_name(cfile.stem + ".part")
        try:
            with open(tmp, "wb") as fh:
                np.savez_compressed(fh, masks=np.packbits(masks, axis=-1), scores=scores)
            for attempt in range(6):
                try:
                    tmp.replace(cfile)
                    return True
                except OSError:
                    time.sleep(0.25 * (attempt + 1))
        except OSError:
            pass
        try:
            tmp.unlink()
        except OSError:
            pass
        return False


# ---------------------------------------------------------------- video mode

def measure_video(job, out_dir, report):
    w, h = job["half_w"], job["half_h"]
    floor_px = job.get("min_fraction", 0.0008) * w * h
    spec = job["person"]
    persons_of = ColourPersons(spec) if spec["provider"] == "colour" else TorchPersons(spec, job.get("cache_dir"), w, h)
    keep = set(job.get("keep") or [])
    cmd = [job["ffmpeg"], "-v", "error", "-nostdin", "-i", job["video"], "-vf", f"scale={w}:{2 * h}:flags=area",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    size, n = w * 2 * h * 3, 0
    limit = job.get("max_frames")
    try:
        while limit is None or n < limit:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            fr = np.frombuffer(buf, np.uint8).reshape(2 * h, w, 3)
            top, bot = fr[:h], fr[h:]
            rec = {"frame": n, "figures": {}, "match": {}}
            hh, ss, vv = hsv(bot)
            figs, filled = {}, {}
            for name, fn in FIG.items():
                if spec["provider"] == "colour" and name == spec["colour"]:
                    continue                                    # the test's person colour is not a figure colour
                m = fn(hh, ss, vv)
                if m.sum() >= floor_px:
                    m = keep_main(m)
                if m.sum() >= floor_px:
                    figs[name] = m
            fig_union = np.zeros((h, w), bool)
            for name, m in figs.items():
                f = fill(m)
                pale = f & ~m & (ss < 0.2) & (vv > 0.3)
                bands, white = marker_bands(pale, f | m, int(m.sum()))
                full = m | white
                filled[name] = full
                fig_union |= full
                rec["figures"][name] = figure_record(m, full, bands, w, h)
            masks, scores = persons_of(n, top)
            persons = [(masks[i], scores[i]) for i in range(len(scores)) if masks[i].sum() >= floor_px]
            person_union = np.zeros((h, w), bool)
            for m, _ in persons:
                person_union |= m
            used = set()
            for name, full in sorted(filled.items(), key=lambda kv: -kv[1].sum()):   # greedy, largest figure first
                best, bi = 0.0, None
                for i, (m, _) in enumerate(persons):
                    if i in used:
                        continue
                    x = iou(full, m)
                    if x > best:
                        best, bi = x, i
                if bi is None:
                    rec["match"][name] = None
                    continue
                used.add(bi)
                rec["match"][name] = match_record(full, persons[bi][0], w, h,
                                                  {"person_index": bi, "person_score": round(persons[bi][1], 3)})
            rec["persons"] = [{"score": round(s, 3), "area_frac": round(float(m.sum()) / float(w * h), 5),
                               "matched": i in used} for i, (m, s) in enumerate(persons)]
            rec["persons_confident_unmatched"] = sum(1 for i, (_, s) in enumerate(persons)
                                                     if i not in used and s >= 0.8)
            if n in keep:
                report["kept"][str(n)] = save_kept(out_dir, n, top, bot, overlay(top, person_union, fig_union), report)
            report["frames"].append(rec)
            n += 1
    finally:
        proc.stdout.close()
        err = proc.stderr.read().decode("utf-8", "replace")
        proc.stderr.close()
        if limit is not None and proc.poll() is None:
            proc.kill()
        proc.wait()
    if n == 0:
        raise RuntimeError(f"FFmpeg decoded no frame of {job['video']}: {err[-400:]}")
    report["runtime"] = {"person_masks": persons_of.info, "frames_from_cache": persons_of.cached,
                         "frames_inferred": persons_of.inferred, "frames_read": n, "half_size": [w, h],
                         "cache_write_failures": getattr(persons_of, "cache_write_failures", 0)}


def save_kept(out_dir, n, top, bot, ov, report):
    paths = {}
    for kind, arr in (("orig", top), ("recon", bot), ("overlay", ov)):
        p = out_dir / "frames" / f"f{n:06d}_{kind}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.ascontiguousarray(arr)).save(p)
        paths[kind] = str(p)
        report["written"].append(str(p))
    return paths


# ---------------------------------------------------------------- render mode

def colour_mask(arr, colour, tol=8):
    return np.all(np.abs(arr - np.asarray(colour, dtype=np.int16)) <= tol, axis=2)


def extract_frames(ffmpeg, source, frames, folder):
    out = {}
    for f in frames:
        path = Path(folder) / f"src-{f:06d}.png"
        argv = [ffmpeg, "-v", "error", "-nostdin", "-i", source, "-vf", f"select=eq(n\\,{f})", "-frames:v", "1",
                "-fps_mode", "passthrough", str(path)]
        r = subprocess.run(argv, capture_output=True, text=True, timeout=600)
        if r.returncode != 0 or not path.is_file():
            raise RuntimeError(f"ffmpeg could not extract frame {f}: {r.stderr[-500:]}")
        out[f] = path
    return out


def measure_render(job, out_dir, report):
    keep = [fr["frame"] for fr in job["frames"] if fr["frame"] in set(job.get("keep") or []) and fr.get("shaded")]
    mcol = job.get("marker_colours")
    size = None
    with tempfile.TemporaryDirectory() as tmp:
        src = extract_frames(job["ffmpeg"], job["source"], keep, tmp) if keep else {}
        for fr in job["frames"]:
            ids = np.asarray(Image.open(fr["ids"]).convert("RGB")).astype(np.int16)
            h, w = ids.shape[:2]
            size = [w, h]
            floor_px = job.get("min_fraction", 0.0008) * w * h
            mk = np.asarray(Image.open(fr["markers"]).convert("RGB")).astype(np.int16) if fr.get("markers") else None
            rec = {"frame": fr["frame"], "figures": {}, "match": {}}
            fig_union = np.zeros((h, w), bool)
            person_union = np.zeros((h, w), bool)
            for c in fr["characters"]:
                root = c["root"]
                full = colour_mask(ids, c["colour"])
                person = None
                if c.get("observed_mask"):
                    m = decode_rle(c["observed_mask"])
                    person = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((w, h), Image.NEAREST)) > 127
                    if not person.any():
                        person = None
                if person is not None:
                    person_union |= person
                if full.sum() < floor_px:                        # hidden or out of frame: no figure on this frame
                    rec["match"][root] = None
                    continue
                fig_union |= full
                if mk is not None and mcol and c.get("markers"):
                    markers = {"eye_px": int((colour_mask(mk, mcol["eye"]) & full).sum()),
                               "chest_px": int((colour_mask(mk, mcol["chest"]) & full).sum()),
                               "unclassified_px": 0, "neck_row": None, "source": "marker render"}
                else:
                    markers = {"eye_px": None, "chest_px": None, "unclassified_px": None, "neck_row": None,
                               "source": "not rendered"}
                rec["figures"][root] = figure_record(full, full, markers, w, h)
                rec["match"][root] = match_record(full, person, w, h) if person is not None else None
            rec["persons"] = []
            rec["persons_confident_unmatched"] = None
            if fr["frame"] in src:
                top = np.asarray(Image.open(src[fr["frame"]]).convert("RGB").resize((w, h), Image.BILINEAR))
                bot = np.asarray(Image.open(fr["shaded"]).convert("RGB").resize((w, h), Image.BILINEAR))
                report["kept"][str(fr["frame"])] = save_kept(out_dir, fr["frame"], top, bot,
                                                              overlay(top, person_union, fig_union), report)
            report["frames"].append(rec)
    report["runtime"] = {"person_masks": {"provider": "observations",
                                          "note": "the observed mask of the character's own track (yb vision)"},
                         "frames_read": len(job["frames"]), "half_size": size}


# ---------------------------------------------------------------- contact sheet

INK, MUTED, BG = (28, 30, 34), (104, 110, 120), (250, 250, 248)


def font(size, bold=False):
    for name in (("segoeuib.ttf", "arialbd.ttf") if bold else ("segoeui.ttf", "arial.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def make_sheet(job):
    """The layout of the reference analysis' per-sample sheets: a header, then three columns by two blocks of
    kept frames, each as original / reconstruction / original with both outlines.
    Job: {"mode": "sheet", "out" (new png), "title", "subtitle", "lines": [...], "person_legend", "note",
          "cells": [{"label", "orig", "recon", "overlay"}]}"""
    cells = job["cells"][:6]
    tw = 640
    with Image.open(cells[0]["orig"]) as first:
        th = max(60, round(tw * first.height / first.width))
    lines = job.get("lines") or []
    head = 150 + 26 * len(lines)
    rows = (len(cells) + 2) // 3
    W, H = 3 * tw, head + rows * (3 * th + 34) + 6
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.text((18, 12), job["title"][:100], font=font(32, True), fill=INK)
    d.text((18, 56), (job.get("subtitle") or "")[:190], font=font(19), fill=MUTED)
    y = 84
    for line in lines:
        d.text((18, y), line[:200], font=font(19), fill=INK)
        y += 26
    d.text((18, head - 52), "Rows: original  /  reconstruction  /  original with outlines:", font=font(18), fill=MUTED)
    d.rectangle((560, head - 46, 590, head - 34), fill=(0, 220, 220))
    d.text((598, head - 52), (job.get("person_legend") or "person mask")[:40], font=font(18), fill=MUTED)
    d.rectangle((1000, head - 46, 1030, head - 34), fill=(235, 215, 0))
    d.text((1038, head - 52), "reconstructed figure silhouette", font=font(18), fill=MUTED)
    d.text((18, head - 28), (job.get("note") or "")[:230], font=font(16), fill=MUTED)
    for i, c in enumerate(cells):
        x, y0 = (i % 3) * tw, head + (i // 3) * (3 * th + 34)
        for r, kind in enumerate(("orig", "recon", "overlay")):
            with Image.open(c[kind]) as tile:
                im.paste(tile.convert("RGB").resize((tw - 4, th - 4), Image.LANCZOS), (x + 2, y0 + 30 + r * th))
        d.text((x + 8, y0 + 2), c["label"][:70], font=font(20, True), fill=INK)
    with open(job["out"], "xb") as fh:
        im.save(fh, format="PNG")
    return 0


# ---------------------------------------------------------------- main

def main(job_path):
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    if job.get("mode") == "sheet":
        return make_sheet(job)
    out_dir = Path(job["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=False)
    report = {"status": "error", "error": None, "mode": job.get("mode"), "worker_version": WORKER_VERSION,
              "frames": [], "kept": {}, "written": [], "runtime": None,
              "kind": "benchmark measurements of this workspace; not official QC, not thresholds"}
    try:
        if job["mode"] == "video":
            measure_video(job, out_dir, report)
        elif job["mode"] == "render":
            measure_render(job, out_dir, report)
        else:
            raise ValueError(f"unknown mode {job.get('mode')!r}")
        report["status"] = "ok"
    except Exception as exc:                                      # reported, never hidden
        report["error"] = f"{type(exc).__name__}: {exc}"
    with open(job["report"], "x", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False)
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
