"""Silhouette agreement between the posed model and v0.4 person masks (v0.5). Pure Python, downscaled grid.

- masks (`yb-rle-rowmajor/1`) are sampled at the centre pixel of every `factor` x `factor` cell;
- the model silhouette is the union of the projected part boxes (convex hull of the 8 projected corners per part;
  the head block is the model's own geometry, a sphere would be smaller in the corners);
- comparison is occlusion-aware: cells covered by ANOTHER person's mask are ignored (the model may be hidden
  there), cells outside the frame do not exist, parts declared hidden in the constraints are not drawn;
- results: IoU, precision (model cells on the mask), recall (mask cells covered by the model), areas.
Nothing here changes masks, the model or the official QC; it is a diagnostic and a fitting term.
"""
from __future__ import annotations

import math

from . import kinematics as K
from .basemodel import PARTS


def decode_grid(rle: dict, factor: int) -> set:
    """Set of (row, col) grid cells whose centre pixel is foreground."""
    h, w = rle["size"]
    gh, gw = h // factor, w // factor
    off = factor // 2
    cells = set()
    pos = 0
    fg = False
    for n in rle["counts"]:
        if fg and n:
            start, end = pos, pos + n                     # [start, end) in row-major pixel index
            r0, r1 = start // w, (end - 1) // w
            for r in range(r0, r1 + 1):
                if r % factor != off or r // factor >= gh:
                    continue
                c0 = start - r * w if r == r0 else 0
                c1 = end - r * w if r == r1 else w        # exclusive
                gr = r // factor
                first = (c0 - off + factor - 1) // factor if c0 > off else 0
                c = first * factor + off
                while c < c1 and c // factor < gw:
                    if c >= c0:
                        cells.add((gr, c // factor))
                    c += factor
        pos += n
        fg = not fg
    return cells


def _hull(points):
    pts = sorted(set(points))
    if len(pts) <= 2:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def _fill_polygon(poly, factor, gw, gh, cells):
    """Grid cells whose centre lies inside a convex polygon (pixel coordinates)."""
    if len(poly) < 3:
        return
    off = factor / 2.0
    ys = [p[1] for p in poly]
    r0 = max(0, int((min(ys) - off) // factor))
    r1 = min(gh - 1, int((max(ys) - off) // factor) + 1)
    n = len(poly)
    for r in range(r0, r1 + 1):
        y = r * factor + off
        xs = []
        for i in range(n):
            (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % n]
            if (y1 <= y < y2) or (y2 <= y < y1):
                xs.append(x1 + (y - y1) * (x2 - x1) / (y2 - y1))
        if len(xs) < 2:
            continue
        a, b = min(xs), max(xs)
        c0 = max(0, math.ceil((a - off) / factor))
        c1 = min(gw - 1, math.floor((b - off) / factor))
        for c in range(c0, c1 + 1):
            cells.add((r, c))


def outline_geometry(problem) -> str:
    return (getattr(problem, "solver", None) or {}).get("outline_geometry", "hull")


def model_grid(problem, x, factor: int, *, hidden=()) -> set:
    """Cells covered by the posed model of a posefit.FrameProblem (parts in `hidden` are not drawn).
    (v0.7 R4-B) Each part is drawn from its real outline points (`Model.hull`; the box corners when the spec has
    none) unless the problem's solver settings say `outline_geometry: "bbox"` (the solver before R4)."""
    w = problem.world(x)
    points = problem.model.box_corners if outline_geometry(problem) == "bbox" else problem.model.hull_points
    gw, gh = problem.raster.width // factor, problem.raster.height // factor
    cells: set = set()
    for p in PARTS:
        if p in hidden:
            continue
        pts = []
        for c in points(w, p):
            u, v, d = problem.project(c)
            if d <= 0:
                pts = []
                break
            pts.append((u, v))
        if pts:
            _fill_polygon(_hull(pts), factor, gw, gh, cells)
    return cells


def head_band(problem, x, factor: int, allowance: float) -> set:
    """(v0.7 R11-C) Cells within (1 + allowance) x the projected head radius of the head centre (the head's box
    centre, radius Model.head_radius). Used as an allowance for hair: observed mask cells there that the model does
    not cover are left out of the comparison (neither a miss nor a pull). The head geometry is not changed."""
    if allowance <= 0:
        return set()
    w = problem.world(x)
    lo, hi = problem.model.bbox["head"]
    c = K.apply(w["head"], tuple((a + b) / 2 for a, b in zip(lo, hi)))
    r = problem.model.head_radius
    u, v, d = problem.project(c)
    if d <= 0:
        return set()
    u2, v2, d2 = problem.project((c[0], c[1], c[2] + r))
    rp = math.hypot(u2 - u, v2 - v) * (1 + allowance)
    gw, gh = problem.raster.width // factor, problem.raster.height // factor
    out = set()
    for gy in range(max(0, int((v - rp) // factor)), min(gh, int((v + rp) // factor) + 1)):
        for gx in range(max(0, int((u - rp) // factor)), min(gw, int((u + rp) // factor) + 1)):
            if math.hypot((gx + 0.5) * factor - u, (gy + 0.5) * factor - v) <= rp:
                out.add((gy, gx))
    return out


def compare(model_cells: set, mask_cells: set, ignore: set = frozenset()) -> dict:
    m = model_cells - ignore
    s = mask_cells - ignore
    inter = len(m & s)
    union = len(m | s)
    return {"iou": round(inter / union, 4) if union else None,
            "precision": round(inter / len(m), 4) if m else None,
            "recall": round(inter / len(s), 4) if s else None,
            "model_cells": len(m), "mask_cells": len(s), "ignored_cells": len(ignore & (model_cells | mask_cells))}


def grid_to_rle(cells: set, factor: int, width: int, height: int) -> dict:
    """Full-resolution yb-rle-rowmajor/1 of a grid (for preview overlays only)."""
    gw = width // factor
    counts = []
    rows = {}
    for r, c in cells:
        rows.setdefault(r, []).append(c)
    runs_by_row = {}
    for r, cs in rows.items():
        cs.sort()
        runs, s, prev = [], cs[0], cs[0]
        for c in cs[1:]:
            if c != prev + 1:
                runs.append((s, prev))
                s = c
            prev = c
        runs.append((s, prev))
        runs_by_row[r] = [(a * factor, min((b + 1) * factor, width)) for a, b in runs if a < gw]
    cur = 0
    for y in range(height):
        r = y // factor
        for a, b in runs_by_row.get(r, []):
            start, end = y * width + a, y * width + b
            if counts and start == cur:
                counts[-1] += end - start          # run continues from the previous row
            else:
                counts.append(start - cur)
                counts.append(end - start)
            cur = end
    counts.append(height * width - cur)
    return {"format": "yb-rle-rowmajor/1", "size": [height, width], "counts": counts}
