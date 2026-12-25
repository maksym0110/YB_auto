"""(v0.6) Diagnostic panels and rendered-silhouette measurements for one reconstruction candidate.

Runs in the vision venv (numpy + PIL; no torch, no models):  python -I -B panels.py JOB.json
Deliberately OUTSIDE vision_worker/ so the observation worker's code fingerprint (worker_sha256) is unchanged.

Job: {"source", "ffmpeg", "width", "height", "out_dir", "report", "title",
      "frames": [{"frame", "shaded", "ids", "characters": [{"root", "colour", "observed_mask" (RLE | null),
                  "observed_kps": [[u, v, status] | null] * 17, "model_kps": [[u, v] | null] * 17,
                  "text": {"posture": [...], "contact": [...], "reliability": [...]}}]}]}

Per frame it writes panel-<frame>.png (3 x 3):
  original | reconstructed (shaded render) | original silhouette (observed masks)
  rendered silhouette (ID render) | keypoint reprojection | silhouette difference
  posture assessment | contact / penetration | reliability
and measures, per character, the RENDERED visible-region IoU against the observed mask (both at the render's
resolution). These are rendered measurements: distinct from the solver's proxy silhouette and from official QC.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ORANGE = (244, 114, 48)       # observed only
BLUE = (37, 125, 224)         # rendered only
BOTH = (235, 235, 235)
TILE_W = 480
COCO = ("nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder", "left_elbow",
        "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle",
        "right_ankle")


def decode(rle):
    h, w = rle["size"]
    counts = np.asarray(rle["counts"], dtype=np.int64)
    values = np.zeros(len(counts), dtype=bool)
    values[1::2] = True
    flat = np.repeat(values, counts)
    if flat.size != h * w:
        raise ValueError("RLE counts do not cover the mask")
    return flat.reshape(h, w)


def extract_frames(ffmpeg, source, frames, folder):
    """Exact source frames by decode index (n), one PNG each."""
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


def font(size=14):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def tile(img: Image.Image, title: str, size):
    t = img.convert("RGB").resize(size, Image.BILINEAR)
    d = ImageDraw.Draw(t)
    d.rectangle([0, 0, size[0], 20], fill=(25, 25, 25))
    d.text((6, 3), title, fill=(255, 255, 255), font=font(13))
    return t


def text_tile(title: str, lines: list, size):
    t = Image.new("RGB", size, (250, 250, 250))
    d = ImageDraw.Draw(t)
    d.rectangle([0, 0, size[0], 20], fill=(25, 25, 25))
    d.text((6, 3), title, fill=(255, 255, 255), font=font(13))
    y = 28
    f = font(12)
    for ln in lines:
        if y > size[1] - 14:
            d.text((8, y), "...", fill=(25, 25, 25), font=f)
            break
        d.text((8, y), str(ln)[:90], fill=(25, 25, 25), font=f)
        y += 16
    return t


def id_masks(ids_png, colours, tol=8):
    arr = np.asarray(Image.open(ids_png).convert("RGB")).astype(np.int16)
    out = {}
    for root, c in colours.items():
        out[root] = np.all(np.abs(arr - np.asarray(c, dtype=np.int16)) <= tol, axis=2)
    return out


def main(job_path):
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    out_dir = Path(job["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=False)
    report = {"status": "error", "frames": [], "written": [], "error": None,
              "kind": "rendered measurements (Workbench ID render vs observed masks); not proxy, not official QC"}
    try:
        with tempfile.TemporaryDirectory() as tmp:
            src = extract_frames(job["ffmpeg"], job["source"], [fr["frame"] for fr in job["frames"]], tmp)
            for fr in job["frames"]:
                report["frames"].append(panel(job, fr, src[fr["frame"]], out_dir, report))
        report["status"] = "ok"
    except Exception as exc:                                      # reported, never hidden
        report["error"] = f"{type(exc).__name__}: {exc}"
    with open(job["report"], "x", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1)
    return 0 if report["status"] == "ok" else 1


def panel(job, fr, src_png, out_dir, report):
    W, H = job["width"], job["height"]
    shaded = Image.open(fr["shaded"]).convert("RGB")
    rw, rh = shaded.size
    sx, sy = rw / W, rh / H
    source = Image.open(src_png).convert("RGB")
    colours = {c["root"]: tuple(c["colour"]) for c in fr["characters"]}
    rend = id_masks(fr["ids"], colours)
    th = round(TILE_W * rh / rw)
    size = (TILE_W, th)
    metrics = {"frame": fr["frame"], "render_size": [rw, rh], "characters": {}}
    obs_all = np.zeros((rh, rw), dtype=bool)
    rend_all = np.zeros((rh, rw), dtype=bool)
    obs_img = np.zeros((rh, rw, 3), dtype=np.uint8)
    for c in fr["characters"]:
        r = rend[c["root"]]
        rend_all |= r
        m = None
        if c.get("observed_mask"):
            full = decode(c["observed_mask"])
            m = np.asarray(Image.fromarray(full.astype(np.uint8) * 255).resize((rw, rh), Image.NEAREST)) > 127
            obs_all |= m
            obs_img[m] = colours[c["root"]]
        inter = int((r & m).sum()) if m is not None else None
        union = int((r | m).sum()) if m is not None else None
        metrics["characters"][c["root"]] = {
            "rendered_visible_px": int(r.sum()), "observed_px": int(m.sum()) if m is not None else None,
            "rendered_iou_visible": round(inter / union, 4) if union else None,
            "observed_covered_fraction": round(inter / max(int(m.sum()), 1), 4) if m is not None else None,
            "rendered_inside_fraction": round(inter / max(int(r.sum()), 1), 4) if m is not None else None}
    # tiles
    src_small = source.resize((rw, rh), Image.BILINEAR)
    t1 = tile(source, f"original  frame {fr['frame']}", size)
    t2 = tile(shaded, "reconstructed (shaded render)", size)
    t3 = tile(Image.fromarray(obs_img), "original silhouette (observed masks)", size)
    ids_img = Image.open(fr["ids"]).convert("RGB")
    t4 = tile(ids_img, "rendered silhouette (visible, per character)", size)
    kp = src_small.copy()
    kp = Image.blend(kp, Image.new("RGB", kp.size, (0, 0, 0)), 0.45)
    d = ImageDraw.Draw(kp)
    rad = max(2, round(3 * rw / 960))
    for c in fr["characters"]:
        col = colours[c["root"]]
        for ob, mo in zip(c.get("observed_kps") or [None] * 17, c.get("model_kps") or [None] * 17):
            if ob and mo:
                d.line([(ob[0] * sx, ob[1] * sy), (mo[0] * sx, mo[1] * sy)], fill=(255, 255, 255), width=1)
            if ob:
                u, v = ob[0] * sx, ob[1] * sy
                if ob[2] == "detected":
                    d.ellipse([u - rad, v - rad, u + rad, v + rad], fill=(255, 255, 255))
                else:
                    d.ellipse([u - rad, v - rad, u + rad, v + rad], outline=(170, 170, 170))
            if mo:
                u, v = mo[0] * sx, mo[1] * sy
                d.line([(u - rad, v - rad), (u + rad, v + rad)], fill=col, width=2)
                d.line([(u - rad, v + rad), (u + rad, v - rad)], fill=col, width=2)
    t5 = tile(kp, "keypoints: dot observed (hollow = low conf.), x model", size)
    diff = np.zeros((rh, rw, 3), dtype=np.uint8)
    diff[obs_all & ~rend_all] = ORANGE
    diff[rend_all & ~obs_all] = BLUE
    diff[obs_all & rend_all] = BOTH
    lines = [f"{k}: IoU {v['rendered_iou_visible']}" for k, v in metrics["characters"].items()]
    t6 = tile(Image.fromarray(diff), "silhouette diff: orange observed only, blue rendered only", size)
    dd = ImageDraw.Draw(t6)
    for i, ln in enumerate(lines):
        dd.text((6, 26 + 15 * i), ln, fill=(255, 255, 255), font=font(12))
    txt = {k: [] for k in ("posture", "contact", "reliability")}
    for c in fr["characters"]:
        for k in txt:
            items = (c.get("text") or {}).get(k) or []
            txt[k].append(f"{c['root']}:")
            txt[k] += [f"  {s}" for s in items] or ["  -"]
    t7 = text_tile("posture assessment", txt["posture"], size)
    t8 = text_tile("contact / penetration", txt["contact"], size)
    t9 = text_tile("per-frame reliability", txt["reliability"], size)
    sheet = Image.new("RGB", (TILE_W * 3 + 8, th * 3 + 8 + 26), (255, 255, 255))
    ds = ImageDraw.Draw(sheet)
    ds.text((6, 5), (job.get("title") or "")[:160], fill=(25, 25, 25), font=font(14))
    for i, t in enumerate((t1, t2, t3, t4, t5, t6, t7, t8, t9)):
        sheet.paste(t, (2 + (i % 3) * (TILE_W + 2), 28 + (i // 3) * (th + 2)))
    path = out_dir / f"panel-{fr['frame']:06d}.png"
    sheet.save(path)
    report["written"].append(str(path))
    metrics["panel"] = str(path)
    return metrics


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
