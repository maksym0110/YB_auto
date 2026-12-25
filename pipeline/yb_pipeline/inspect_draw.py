"""Draws the evidence pictures of `yb inspect` (PIL; runs in the vision interpreter, `python -I -B inspect_draw.py job.json`)."""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

H, SIDE, GAP, TOP = 460, 250, 6, 92
INK, SOFT, LINE = "#1b1b1b", "#555555", "#cccccc"
MARK = {"blocking": "#c62828", "review": "#b26a00"}
RED, SEEN = (214, 48, 40), "#00b8d4"
BONES = (("shoulder", "elbow"), ("elbow", "wrist"), ("shoulder", "hip"), ("hip", "knee"), ("knee", "ankle"))


def font(n, bold=False):
    for name in (("arialbd.ttf", "DejaVuSans-Bold.ttf") if bold else ("arial.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(name, n)
        except OSError:
            pass
    return ImageFont.load_default()


def shade(c, k):
    return tuple(int(v * k) for v in c)


def colour(page, root, part):
    if root != page["character"]:
        return (176, 190, 205) if (page.get("other") or "").split(":")[0] != root else (240, 180, 90)
    if part in page["parts"]:
        return RED
    if part == page.get("other"):
        return (240, 180, 90)
    return (225, 225, 225) if part != "torso" else (205, 210, 216)


def crop_of(page, size):
    """The same cut for source and scene: around the person in both."""
    pts = [p for i in page["frames"] for r, part, q, _ in i["faces"]["camera"] if r == page["character"] for p in q]
    for i in page["frames"]:
        b = i.get("box")
        if b:
            pts += [[b[0], b[1]], [b[2], b[3]]]
    W, HH = size
    x0, x1 = max(0, min(p[0] for p in pts)), min(W, max(p[0] for p in pts))
    y0, y1 = max(0, min(p[1] for p in pts)), min(HH, max(p[1] for p in pts))
    if x1 - x0 < 50 or y1 - y0 < 50:
        return (0, 0, W, HH)
    m = 0.06 * max(x1 - x0, y1 - y0)
    x0, x1, y0, y1 = x0 - m, x1 + m, y0 - m, y1 + m
    w = max(x1 - x0, 0.8 * (y1 - y0))
    w = min(w, 1.5 * (y1 - y0))
    c = (x0 + x1) / 2
    return tuple(int(v) for v in (c - w / 2, y0, c + w / 2, y1))


def poly(d, pts, fill, edge=(90, 90, 90)):
    d.polygon([tuple(p) for p in pts], fill=fill, outline=edge)


def views(page, item, view, w, h):
    """Orthographic drawing (side or top), metres, centred on the person."""
    im = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(im)
    rows = [r for r in item["faces"][view] if r[0] == page["character"]]
    xs, ys = [p[0] for r in rows for p in r[2]], [p[1] for r in rows for p in r[2]]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    k = min(w / max(0.9, max(xs) - min(xs) + 0.15), h / max(0.7, max(ys) - min(ys) + 0.15))
    to = lambda p: (w / 2 + (p[0] - cx) * k, h / 2 - (p[1] - cy) * k)
    for root, part, q, light in rows:
        poly(d, [to(p) for p in q], shade(colour(page, root, part), light))
    d.text((6, 4), "side view, camera at the left" if view == "side" else "top view, camera at the bottom", fill=SOFT, font=font(13))
    d.rectangle((0, 0, w - 1, h - 1), outline=LINE)
    return im


def cut(item, page, job, box, k, w, h, points=True):
    """(source, scene) of one frame through the same cut."""
    size = job["size"]
    src = Image.open(job["frames"][str(item["frame"])]).convert("RGB")
    if src.size != tuple(size):
        src = src.resize(size)
    a = src.crop(box).resize((w, h))
    to = lambda p: ((p[0] - box[0]) * k, (p[1] - box[1]) * k)
    b = Image.blend(a, Image.new("RGB", (w, h), "white"), 0.72)
    if points:
        q = ImageDraw.Draw(a)
        for s in ("left", "right"):
            for u, v in BONES:
                p, r = item["points"].get(f"{s}_{u}"), item["points"].get(f"{s}_{v}")
                if p and r:
                    q.line([to(p), to(r)], fill=SEEN, width=2)
        for p in item["points"].values():
            x, z = to(p)
            q.ellipse((x - 3, z - 3, x + 3, z + 3), outline=SEEN, width=2)
    q = ImageDraw.Draw(b)
    for root, part, pts, light in item["faces"]["camera"]:
        poly(q, [to(p) for p in pts], shade(colour(page, root, part), light))
    return a, b


def draw_strip(page, job):
    """A movement: the same cut on consecutive frames, source above, scene below."""
    items, w = page["strip"], 200
    box = crop_of({**page, "frames": items}, job["size"])
    k = w / (box[2] - box[0])
    h = int((box[3] - box[1]) * k)
    im = Image.new("RGB", (len(items) * (w + 4), 2 * h + 24), "white")
    d = ImageDraw.Draw(im)
    for i, item in enumerate(items):
        a, b = cut(item, page, job, box, k, w, h)
        d.text((i * (w + 4) + 3, 3), f"{item['frame']}" + (" (worst)" if item["frame"] == page["worst"] else ""), fill=INK, font=font(14, item["frame"] == page["worst"]))
        im.paste(a, (i * (w + 4), 22))
        im.paste(b, (i * (w + 4), 24 + h))
    im.save(Path(job["out"]) / f"{page['id']}_strip.jpg", quality=80)


def draw_page(page, job):
    size, TOP = job["size"], 0 if job.get("bare") else globals()["TOP"]
    box = crop_of(page, size)
    k = H / (box[3] - box[1])
    w = int((box[2] - box[0]) * k)
    rows = len(page["frames"])
    width = max(2 * w + SIDE + 4 * GAP, 900)
    im = Image.new("RGB", (width, TOP + rows * (H + 24 + GAP)), "white")
    d = ImageDraw.Draw(im)
    if TOP:
        d.rectangle((0, 0, 8, TOP - 6), fill=MARK.get(page["severity"], SOFT))
        d.text((18, 4), f"{page['id']}  {page['title']}", fill=INK, font=font(21, True))
        d.text((18, 32), f"{page['severity']}, {page['confidence']}; {page['when']}; {job['head']}", fill=SOFT, font=font(14))
        d.text((18, 51), "; ".join(page["evidence"])[: int(width / 7)], fill=INK, font=font(14))
        d.text((18, 70), "suggested: " + page["action"], fill=SOFT, font=font(14))
    for n, item in enumerate(page["frames"]):
        y = TOP + n * (H + 24 + GAP)
        a, b = cut(item, page, job, box, k, w, H)
        for x, pic, name in ((GAP, a, f"source frame {item['frame']} with the detected points"), (2 * GAP + w, b, "scene through its camera, the part in red")):
            d.text((x + 2, y), name, fill=SOFT, font=font(14))
            im.paste(pic, (x, y + 20))
        im.paste(views(page, item, "side", SIDE, int(H * 0.6)), (3 * GAP + 2 * w, y + 20))
        im.paste(views(page, item, "top", SIDE, H - int(H * 0.6) - GAP), (3 * GAP + 2 * w, y + 20 + int(H * 0.6) + GAP))
    if job.get("bare"):
        im.save(Path(job["out"]) / f"{page['id']}.jpg", quality=80)
    else:
        im.save(Path(job["out"]) / f"{page['id']}.png")
    return im


def main():
    job = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    done = [draw_page(p, job) for p in job["pages"]]
    for p in job["pages"]:
        if p.get("strip"):
            draw_strip(p, job)
    for name, path in (job.get("finals") or {}).items():
        i = Image.open(path).convert("RGB")
        q = Image.open(job["frames"][name]).convert("RGB").resize(i.size)
        both = Image.new("RGB", (2 * i.width + GAP, i.height), "white")
        both.paste(q, (0, 0))
        both.paste(i, (i.width + GAP, 0))
        both.save(Path(job["out"]) / f"final_{name}.jpg", quality=80)
    if job.get("bare"):
        return
    w = 760
    small = [i.resize((w, int(i.height * w / i.width))) for i in done[:9]]
    cols = 1 if len(small) == 1 else 2 if len(small) <= 4 else 3
    hs = [0] * cols
    place = []
    for i in small:
        c = hs.index(min(hs))
        place.append((c * (w + GAP), hs[c]))
        hs[c] += i.height + GAP * 2
    im = Image.new("RGB", (cols * (w + GAP), max(hs)), "white")
    for i, p in zip(small, place):
        im.paste(i, p)
    im.save(Path(job["out"]) / "overview.png")


if __name__ == "__main__":
    main()
