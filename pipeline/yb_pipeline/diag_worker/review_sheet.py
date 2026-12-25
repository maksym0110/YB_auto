"""(v0.6.1) Human-review contact sheets from the ORIGINAL source frames and existing diagnostic renders.

Runs in the vision venv (numpy + PIL; no torch, no models):  python -I -B review_sheet.py JOB.json
Outside vision_worker/ (the observation worker fingerprint is unchanged). Reads; never modifies inputs.

Job: {"source", "ffmpeg", "width", "height", "out_dir", "report", "banner",
      "records": [{"label", "record", "panel_job"}],      # panel-job.json of a `yb reconstruct diagnose` run
      "sheets": [{"name", "title", "question", "notes": [...], "frames": [...], "characters": [...] | null}]}

Per sheet: <out_dir>/<name>.png (one row per frame: original | per record: shaded render | overlay of the rendered
silhouette and keypoints on the original) and the individual images under <out_dir>/<name>/frame-NNNNNN/.
Every image carries the banner (experimental, not official QC, estimated values are not measurements).
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

TILE_W = 400
COCO = ("nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder", "left_elbow",
        "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle",
        "right_ankle")


def font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def extract(ffmpeg, source, frame, out):
    cmd = [ffmpeg, "-v", "error", "-y", "-i", source, "-vf", f"select=eq(n\\,{frame})", "-vsync", "0", "-frames:v",
           "1", str(out)]
    subprocess.run(cmd, check=True, capture_output=True)
    return Image.open(out).convert("RGB")


def decode_id(path, colours, size):
    """{root: bool mask} from an ID render (exact colours), resized to `size` (nearest)."""
    im = Image.open(path).convert("RGB").resize(size, Image.NEAREST)
    a = np.asarray(im).astype(np.int16)
    return {root: (np.abs(a - np.array(c, dtype=np.int16)).sum(axis=2) <= 6) for root, c in colours.items()}


def overlay(orig, masks, colours, kps):
    base = np.asarray(orig).astype(np.float32) * 0.6
    for root, m in masks.items():
        col = np.array(colours[root], dtype=np.float32)
        base[m] = base[m] * 0.45 + col * 0.55
    im = Image.fromarray(base.clip(0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    for root, (obs, mdl, col) in kps.items():
        for o, m in zip(obs, mdl):
            if o and o[2] == "detected":
                d.ellipse([o[0] - 6, o[1] - 6, o[0] + 6, o[1] + 6], fill=(255, 255, 255), outline=(0, 0, 0))
            elif o:
                d.ellipse([o[0] - 6, o[1] - 6, o[0] + 6, o[1] + 6], outline=(255, 255, 255), width=2)
            if m:
                d.line([m[0] - 7, m[1] - 7, m[0] + 7, m[1] + 7], fill=tuple(col), width=3)
                d.line([m[0] - 7, m[1] + 7, m[0] + 7, m[1] - 7], fill=tuple(col), width=3)
            if o and m:
                d.line([o[0], o[1], m[0], m[1]], fill=(255, 255, 0), width=1)
    return im


def label(im, text, size=22, bg=(20, 20, 20)):
    f = font(size)
    out = Image.new("RGB", (im.width, im.height + size + 12), bg)
    out.paste(im, (0, size + 12))
    ImageDraw.Draw(out).text((8, 5), text, fill=(255, 255, 255), font=f)
    return out


def wrap(text, width):
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    if cur:
        lines.append(cur)
    return lines


def main(job_path):
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    out_dir = Path(job["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=False)
    w, h = job["width"], job["height"]
    th = int(TILE_W * h / w)
    recs = []
    for r in job["records"]:
        pj = json.loads(Path(r["panel_job"]).read_text(encoding="utf-8"))
        recs.append((r, {fr["frame"]: fr for fr in pj["frames"]}))
    written = []
    tmp = Path(tempfile.mkdtemp(prefix="yb-review-"))
    cache = {}
    for sh in job["sheets"]:
        rows = []
        for f in sh["frames"]:
            if f not in cache:
                cache[f] = extract(job["ffmpeg"], job["source"], f, tmp / f"f{f:06d}.png")
            orig = cache[f]
            fdir = out_dir / sh["name"] / f"frame-{f:06d}"
            fdir.mkdir(parents=True, exist_ok=True)
            orig.save(fdir / "original.png")
            written.append(str(fdir / "original.png"))
            tiles = [label(orig.resize((TILE_W, th)), f"original frame {f}")]
            for r, frames in recs:
                fr = frames.get(f)
                if fr is None:
                    blank = Image.new("RGB", (TILE_W, th), (60, 60, 60))
                    ImageDraw.Draw(blank).text((10, th // 2), "not rendered for this frame", fill=(255, 255, 255),
                                               font=font(18))
                    tiles += [label(blank, f"{r['label']}: render"), label(blank, f"{r['label']}: overlay")]
                    continue
                shaded = Image.open(fr["shaded"]).convert("RGB").resize((w, h))
                chars = [c for c in fr["characters"] if not sh.get("characters") or c["root"] in sh["characters"]]
                colours = {c["root"]: c["colour"] for c in fr["characters"]}
                masks = decode_id(fr["ids"], {c["root"]: colours[c["root"]] for c in chars}, (w, h))
                kps = {c["root"]: (c["observed_kps"], c["model_kps"], colours[c["root"]]) for c in chars}
                ov = overlay(orig, masks, colours, kps)
                tag = r["label"].replace(" ", "_").replace("/", "_")
                shaded.save(fdir / f"{tag}-render.png")
                ov.save(fdir / f"{tag}-overlay.png")
                written += [str(fdir / f"{tag}-render.png"), str(fdir / f"{tag}-overlay.png")]
                tiles += [label(shaded.resize((TILE_W, th)), f"{r['label']}: render ({r['record'].removeprefix('rec-')})"),
                          label(ov.resize((TILE_W, th)), f"{r['label']}: model on original")]
            row = Image.new("RGB", (sum(t.width for t in tiles) + 6 * (len(tiles) - 1), tiles[0].height), (255, 255, 255))
            x = 0
            for t in tiles:
                row.paste(t, (x, 0))
                x += t.width + 6
            rows.append(row)
        width = max(r.width for r in rows)
        head = [job["banner"], ""] + [sh["title"]] + wrap("QUESTION: " + sh["question"], int(width / 11)) + \
            sum((wrap("- " + n, int(width / 11)) for n in sh.get("notes", [])), []) + \
            ["Legend: coloured area = rendered model silhouette; white dot = detected keypoint; hollow dot = "
             "low-confidence keypoint (not evidence); x = model keypoint; yellow line = keypoint error."]
        hf = font(22)
        hh = 34 * len(head) + 20
        sheet = Image.new("RGB", (width, hh + sum(r.height + 8 for r in rows)), (255, 255, 255))
        d = ImageDraw.Draw(sheet)
        for i, line in enumerate(head):
            d.text((14, 10 + 34 * i), line, fill=(160, 0, 0) if i == 0 else (0, 0, 0), font=hf)
        y = hh
        for r in rows:
            sheet.paste(r, (0, y))
            y += r.height + 8
        p = out_dir / f"{sh['name']}.png"
        sheet.save(p)
        written.append(str(p))
    Path(job["report"]).write_text(json.dumps({"status": "ok", "written": written}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    try:
        main(sys.argv[1])
    except Exception as exc:                       # reported to the caller, never hidden
        job = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
        Path(job["report"]).write_text(json.dumps({"status": "error", "error": f"{type(exc).__name__}: {exc}"}),
                                       encoding="utf-8")
        raise
