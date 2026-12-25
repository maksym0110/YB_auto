"""Preview overlays (PIL). Draws only what the main pipeline put into the overlay spec; it decides nothing.

Spec per frame:
  {"title": str, "items": [{"label": str, "color": [r, g, b], "box": [x1, y1, x2, y2] | None,
     "mask": RLE | None, "dashed": bool,
     "keypoints": [[x, y, status], ...]   # status: detected | low_confidence | interpolated
     "skeleton": [[i, j], ...]}]}       # indices into keypoints (only drawn if both ends are present)
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import rle


def _font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def overlay(rgb, spec):
    base = rgb.astype(np.float32)
    for it in spec.get("items", []):
        if it.get("mask"):
            m = rle.decode(it["mask"])
            if m.shape == base.shape[:2]:
                col = np.array(it["color"], dtype=np.float32)
                base[m] = base[m] * 0.6 + col * 0.4
    img = Image.fromarray(base.clip(0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    h = img.height
    lw = max(2, h // 360)
    font = _font(max(14, h // 45))
    for it in spec.get("items", []):
        col = tuple(int(c) for c in it["color"])
        box = it.get("box")
        if box:
            x1, y1, x2, y2 = box
            if it.get("dashed"):
                step = 12
                for x in range(int(x1), int(x2), step * 2):
                    d.line([(x, y1), (min(x + step, x2), y1)], fill=col, width=lw)
                    d.line([(x, y2), (min(x + step, x2), y2)], fill=col, width=lw)
                for y in range(int(y1), int(y2), step * 2):
                    d.line([(x1, y), (x1, min(y + step, y2))], fill=col, width=lw)
                    d.line([(x2, y), (x2, min(y + step, y2))], fill=col, width=lw)
            else:
                d.rectangle([x1, y1, x2, y2], outline=col, width=lw)
            label = it.get("label") or ""
            if label:
                tb = d.textbbox((x1, y1), label, font=font)
                ty = max(0, y1 - (tb[3] - tb[1]) - 6)
                d.rectangle([x1, ty, x1 + (tb[2] - tb[0]) + 8, ty + (tb[3] - tb[1]) + 6], fill=col)
                d.text((x1 + 4, ty + 1), label, fill=(0, 0, 0), font=font)
        kps = it.get("keypoints") or []
        for i, j in it.get("skeleton") or []:
            if i < len(kps) and j < len(kps) and kps[i] and kps[j]:
                d.line([tuple(kps[i][:2]), tuple(kps[j][:2])], fill=col, width=lw)
        r = lw * 2 + 1
        for kp in kps:
            if not kp:
                continue
            x, y, status = kp[0], kp[1], kp[2]
            if status == "detected":
                d.ellipse([x - r, y - r, x + r, y + r], fill=(255, 255, 255), outline=col, width=1)
            elif status == "interpolated":
                d.line([(x - r, y - r), (x + r, y + r)], fill=(255, 255, 0), width=lw)
                d.line([(x - r, y + r), (x + r, y - r)], fill=(255, 255, 0), width=lw)
            else:
                d.ellipse([x - r, y - r, x + r, y + r], outline=(255, 64, 64), width=lw)
    title = spec.get("title")
    if title:
        tb = d.textbbox((10, 10), title, font=font)
        d.rectangle([4, 4, tb[2] + 8, tb[3] + 8], fill=(0, 0, 0))
        d.text((10, 8), title, fill=(255, 255, 255), font=font)
    return img


def contact_sheet(thumbs, width=480, cols=4):
    if not thumbs:
        raise ValueError("no images")
    w0, h0 = thumbs[0][1].size
    th = round(width * h0 / w0)
    rows = (len(thumbs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * width, rows * th), (20, 20, 20))
    for k, (_, img) in enumerate(thumbs):
        sheet.paste(img.resize((width, th), Image.BILINEAR), ((k % cols) * width, (k // cols) * th))
    return sheet
