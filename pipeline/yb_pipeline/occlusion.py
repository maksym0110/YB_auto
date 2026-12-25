"""(v0.7 R10-D) Occlusion from scene geometry: which picture cells and which keypoints of a character are really
visible through the plan's camera, given the environment and the other characters.

Rays from the plan camera (projection.ray) are intersected with
  - every solid environment part of the shot (box exactly; tapered box by its larger cross-section, so it may cover
    slightly more than the mesh; cylinder; sphere / ellipsoid), and
  - every rigid part of every character of the shot (the part's box; the head as its sphere).
`masks` gives per character the FULL cells (the ray hits the character, everything else ignored) and the VISIBLE
cells (the nearest hit is the character) on a grid of `factor` pixels, the observed mask's grid
(silhouette.decode_grid). `compare_masks` measures visible vs full against an observed mask, and how much of the
observed person is covered by an environment object in the model (furniture wrongly hiding a seen body part).
`keypoint_occluders` says which landmarks lie behind an environment object or another character. Nothing is
rendered or changed; this is a diagnostic and an input for keypoint weights (a hidden landmark's detection is not a
reason to pull the limb there).
"""
from __future__ import annotations

import math

from . import kinematics as K
from . import projection as P
from .basemodel import PARTS
from .collisions import SOLID_TYPES, shot_solids

SCHEMA = "yb.occlusion-report/1"
EPS = 1e-9


def _local_ray(inv, o, d):
    r = inv[0]
    ol = K.apply(inv, o)
    dl = (r[0] * d[0] + r[1] * d[1] + r[2] * d[2], r[3] * d[0] + r[4] * d[1] + r[5] * d[2],
          r[6] * d[0] + r[7] * d[1] + r[8] * d[2])
    return ol, dl


def _slab(o, d, lo, hi):
    t0, t1 = -math.inf, math.inf
    for i in range(3):
        if abs(d[i]) < EPS:
            if o[i] < lo[i] or o[i] > hi[i]:
                return None
            continue
        a, b = (lo[i] - o[i]) / d[i], (hi[i] - o[i]) / d[i]
        if a > b:
            a, b = b, a
        t0, t1 = max(t0, a), min(t1, b)
        if t0 > t1:
            return None
    if t1 < 0:
        return None
    return max(t0, 0.0)


def _sphere(o, d, c, r):
    oc = (o[0] - c[0], o[1] - c[1], o[2] - c[2])
    b = sum(oc[i] * d[i] for i in range(3))
    a = sum(x * x for x in d)
    cc = sum(x * x for x in oc) - r * r
    disc = b * b - a * cc
    if disc < 0:
        return None
    t = (-b - math.sqrt(disc)) / a
    if t < 0:
        t = (-b + math.sqrt(disc)) / a
    return t if t >= 0 else None


def hit_primitive(item: dict, ol, dl):
    """Ray parameter of the first hit of a local-frame ray with an environment primitive (None: no hit). The local
    direction is a rotated unit vector, so t is a world distance."""
    t = item["type"]
    if t in ("box", "tapered_box"):
        sx, sy, sz = (s / 2.0 for s in item["size"])
        if t == "tapered_box":
            ts = item.get("top_scale") or [1.0, 1.0]
            sx, sy = sx * max(1.0, ts[0]), sy * max(1.0, ts[1])
        return _slab(ol, dl, (-sx, -sy, -sz), (sx, sy, sz))
    if t == "cylinder":
        r, h = item["radius"], item["height"] / 2.0
        best = None
        a = dl[0] ** 2 + dl[1] ** 2
        if a > EPS:
            b = ol[0] * dl[0] + ol[1] * dl[1]
            c = ol[0] ** 2 + ol[1] ** 2 - r * r
            disc = b * b - a * c
            if disc >= 0:
                for tt in ((-b - math.sqrt(disc)) / a, (-b + math.sqrt(disc)) / a):
                    if tt >= 0 and abs(ol[2] + tt * dl[2]) <= h:
                        best = tt if best is None else min(best, tt)
                        break
        if abs(dl[2]) > EPS:
            for z in (-h, h):
                tt = (z - ol[2]) / dl[2]
                if tt >= 0 and (ol[0] + tt * dl[0]) ** 2 + (ol[1] + tt * dl[1]) ** 2 <= r * r:
                    best = tt if best is None else min(best, tt)
        return best
    if t == "sphere":
        rr = [s / 2.0 for s in item["size"]] if item.get("size") else [item["radius"]] * 3
        o2 = [ol[i] / rr[i] for i in range(3)]
        d2 = [dl[i] / rr[i] for i in range(3)]
        return _sphere(o2, d2, (0.0, 0.0, 0.0), 1.0)
    return None


def _part_hit(model, inv, part, o, d):
    ol, dl = _local_ray(inv, o, d)
    lo, hi = model.bbox[part]
    if part == "head":
        c = tuple((a + b) / 2.0 for a, b in zip(lo, hi))
        return _sphere(ol, dl, c, model.head_radius)
    return _slab(ol, dl, lo, hi)


class Scene:
    """One Blender frame of a plan: camera, raster, characters of the shot (world transforms), solids of the shot."""

    def __init__(self, plan: dict, spec: dict, frame: int, *, solids=None):
        self.plan, self.frame = plan, frame
        self.cam, self.raster = P.plan_camera(plan, frame), P.plan_raster(plan)
        self.k = P.intrinsics(self.cam, self.raster)
        shot = next(s for s in plan["shots"] if s["frames"][0] <= frame <= s["frames"][1])
        self.shot = shot
        chars = {c["root"]: c for c in plan["characters"]}
        self.roots = [r for r in shot.get("characters") or [] if r in chars]
        self.models = {r: K.model_for(spec, chars[r]) for r in self.roots}
        self.worlds = {r: K.character_pose(chars[r], frame, self.models[r]) for r in self.roots}
        self.inv = {(r, p): K.inverse(self.worlds[r][p]) for r in self.roots for p in PARTS}
        self.solids = (solids if solids is not None else shot_solids(plan)).get(shot["id"], [])

    def project_rect(self, points):
        uv = [P.project_camera_space(K.apply(K.inverse(P.camera_transform(self.cam)), q), self.k) for q in points]
        uv = [x for x in uv if x is not None]
        if not uv:
            return None
        return (min(x[0] for x in uv), min(x[1] for x in uv), max(x[0] for x in uv), max(x[1] for x in uv))

    def character_rect(self, root):
        m, w = self.models[root], self.worlds[root]
        return self.project_rect([q for p in PARTS for q in m.hull_points(w, p)])

    def solid_rect(self, item, inv):
        tf = K.inverse(inv)
        if item["type"] in ("box", "tapered_box"):
            sx, sy, sz = (s / 2.0 for s in item["size"])
            if item["type"] == "tapered_box":
                ts = item.get("top_scale") or [1.0, 1.0]
                sx, sy = sx * max(1.0, ts[0]), sy * max(1.0, ts[1])
        elif item["type"] == "cylinder":
            sx = sy = item["radius"]
            sz = item["height"] / 2.0
        else:
            rr = [s / 2.0 for s in item["size"]] if item.get("size") else [item["radius"]] * 3
            sx, sy, sz = rr
        pts = [K.apply(tf, (a, b, c)) for a in (-sx, sx) for b in (-sy, sy) for c in (-sz, sz)]
        cam_inv = K.inverse(P.camera_transform(self.cam))
        if any(K.apply(cam_inv, q)[2] > -1e-6 for q in pts):     # partly behind the camera: assume it may cover
            return (-1e9, -1e9, 1e9, 1e9)
        return self.project_rect(pts)

    def cast(self, u, v, roots=None, solids=None):
        """[(t, kind, name)] of every hit along the pixel's ray, nearest first. kind: 'character' (name = root:part)
        or 'environment' (name = the part's plan name)."""
        o, d = P.ray(self.cam, self.raster, u, v, self.k)
        hits = []
        for r in (self.roots if roots is None else roots):
            for p in PARTS:
                t = _part_hit(self.models[r], self.inv[(r, p)], p, o, d)
                if t is not None:
                    hits.append((t, "character", f"{r}:{p}"))
        for e, inv, _ in (self.solids if solids is None else solids):
            ol, dl = _local_ray(inv, o, d)
            t = hit_primitive(e, ol, dl)
            if t is not None:
                hits.append((t, "environment", e["name"]))
        hits.sort(key=lambda h: h[0])
        return hits


def masks(plan: dict, spec: dict, frame: int, *, factor: int = 8, roots=None, solids=None) -> dict:
    """{root: {"full": cells, "visible": cells, "occluders": {object or root: cells}}} on the observed-mask grid."""
    sc = Scene(plan, spec, frame, solids=solids)
    W, H = sc.raster.width, sc.raster.height
    gw, gh = W // factor, H // factor
    off = factor // 2
    out = {}
    for r in (roots or sc.roots):
        rect = sc.character_rect(r)
        res = {"full": set(), "visible": set(), "occluders": {}}
        out[r] = res
        if rect is None:
            continue
        c0, c1 = max(0, int(rect[0] // factor) - 1), min(gw - 1, int(rect[2] // factor) + 1)
        r0, r1 = max(0, int(rect[1] // factor) - 1), min(gh - 1, int(rect[3] // factor) + 1)
        near = []
        for e, inv, g in sc.solids:
            sr = sc.solid_rect(e, inv)
            if sr and not (sr[2] < c0 * factor or sr[0] > (c1 + 1) * factor or sr[3] < r0 * factor
                           or sr[1] > (r1 + 1) * factor):
                near.append((e, inv, g))
        for gr in range(r0, r1 + 1):
            for gc in range(c0, c1 + 1):
                hits = sc.cast(gc * factor + off, gr * factor + off, solids=near)
                mine = [h for h in hits if h[1] == "character" and h[2].split(":")[0] == r]
                if not mine:
                    continue
                res["full"].add((gr, gc))
                first = hits[0]
                if first[1] == "character" and first[2].split(":")[0] == r:
                    res["visible"].add((gr, gc))
                else:
                    key = first[2] if first[1] == "environment" else first[2].split(":")[0]
                    res["occluders"].setdefault(key, set()).add((gr, gc))
    return out


def environment_cells(plan: dict, spec: dict, frame: int, cells, *, factor: int = 8, solids=None) -> dict:
    """{cell: environment part name} for the given cells whose ray hits an environment solid before any character
    (used to find observed person pixels the model's furniture would cover)."""
    sc = Scene(plan, spec, frame, solids=solids)
    off = factor // 2
    out = {}
    for gr, gc in cells:
        hits = sc.cast(gc * factor + off, gr * factor + off)
        if hits and hits[0][1] == "environment":
            out[(gr, gc)] = hits[0][2]
    return out


def compare_masks(m: dict, observed: set, *, env_cover: dict | None = None, ignore: set = frozenset()) -> dict:
    """IoU / precision / recall of the full and the visible model mask against an observed person mask (cells of
    other people's masks in `ignore` are left out, as the solver does)."""
    def stats(cells):
        a = cells - ignore
        b = observed - ignore
        inter = len(a & b)
        union = len(a | b)
        return {"iou": round(inter / union, 4) if union else None,
                "precision": round(inter / len(a), 4) if a else None,
                "recall": round(inter / len(b), 4) if b else None, "cells": len(a)}
    out = {"full": stats(m["full"]), "visible": stats(m["visible"]), "observed_cells": len(observed - ignore),
           "hidden_by": {k: len(v) for k, v in sorted(m["occluders"].items())}}
    if env_cover is not None:
        wrong = {c: n for c, n in env_cover.items() if c in observed and c not in ignore}
        by = {}
        for n in wrong.values():
            by[n.split("__")[0]] = by.get(n.split("__")[0], 0) + 1
        out["observed_cells_covered_by_environment"] = len(wrong)
        out["observed_fraction_covered_by_environment"] = round(len(wrong) / max(1, len(observed - ignore)), 4)
        out["covered_by"] = dict(sorted(by.items(), key=lambda kv: -kv[1]))
    return out


def keypoint_occluders(plan: dict, spec: dict, frame: int, root: str, *, margin_m: float = 0.02,
                       solids=None) -> dict:
    """{landmark: None | {"by": "environment" | "character", "name": ..., "in_front_m": ...}} for one character:
    what the ray to each landmark hits more than `margin_m` before the landmark itself (its own parts excluded)."""
    sc = Scene(plan, spec, frame, solids=solids)
    m, w = sc.models[root], sc.worlds[root]
    cam_inv = K.inverse(P.camera_transform(sc.cam))
    out = {}
    for name, (part, pt) in m.landmarks.items():
        q = K.apply(w[part], pt)
        uv = P.project_camera_space(K.apply(cam_inv, q), sc.k)
        if uv is None:
            out[name] = {"by": "behind_camera", "name": None, "in_front_m": None}
            continue
        o = sc.cam.location
        dist = math.dist(o, q)
        hits = sc.cast(uv[0], uv[1], roots=[r for r in sc.roots if r != root])
        first = next((h for h in hits if h[0] < dist - margin_m), None)
        out[name] = None if first is None else {"by": first[1], "name": first[2],
                                               "in_front_m": round(dist - first[0], 3),
                                               "px": [round(uv[0], 1), round(uv[1], 1)]}
    return out


def foreground_cover(plan: dict, spec: dict, frame: int, root: str, cells, *, factor: int = 8, solids=None) -> dict:
    """{cell: environment part} for cells whose ray meets an environment solid IN FRONT of the character: before the
    character's own part on that ray, or (where the model does not cover the cell) before the character's torso
    distance. Used on the observed person's cells: furniture of the model covering a body part the source shows."""
    sc = Scene(plan, spec, frame, solids=solids)
    off = factor // 2
    w = sc.worlds[root]
    torso = K.apply(w["torso"], (0.0, 0.0, 0.0))
    ref = math.dist(sc.cam.location, torso)
    out = {}
    for gr, gc in cells:
        hits = sc.cast(gc * factor + off, gr * factor + off, roots=[root])
        mine = next((h[0] for h in hits if h[1] == "character"), None)
        lim = mine if mine is not None else ref
        env = next((h for h in hits if h[1] == "environment"), None)
        if env is not None and env[0] < lim - 0.01:
            out[(gr, gc)] = env[2]
    return out


def report(plan: dict, spec: dict, observations: dict, mask_store, mapping: dict, frames, *, factor: int = 8,
           frame_start: int = 1, keypoints: bool = True) -> dict:
    """Per frame and character: full / visible model masks against the observed mask of the mapped track (other
    selected people's masks ignored), environment objects hiding the model, observed cells covered by foreground
    furniture, and (keypoints=True) landmarks behind an environment object or another character with the detector's
    status for them. `mapping` {track_id: root}; `frames` source frames; `mask_store(frame, detection_id)` -> RLE."""
    from .silhouette import decode_grid
    rows = {}
    for t in observations["tracks"]:
        if t["track_id"] in mapping:
            for o in t["observations"]:
                rows.setdefault(o["frame"], {})[mapping[t["track_id"]]] = o
    solids = shot_solids(plan)
    out = {"schema": SCHEMA, "factor": factor, "frames": []}
    for f in frames:
        bf = f + frame_start
        here = rows.get(f, {})
        obs_cells = {}
        for r, o in here.items():
            rle = mask_store(f, o["detection"]) if o.get("detection") else None
            obs_cells[r] = decode_grid(rle, factor) if rle else None
        try:
            mm = masks(plan, spec, bf, factor=factor, solids=solids)
        except StopIteration:
            continue
        entry = {"source_frame": f, "characters": {}}
        for r, m in mm.items():
            oc = obs_cells.get(r)
            item = {"model_full_cells": len(m["full"]), "model_visible_cells": len(m["visible"]),
                    "hidden_by": {k: len(v) for k, v in sorted(m["occluders"].items())}}
            if oc is not None:
                ignore = set().union(*[c for rr, c in obs_cells.items() if rr != r and c]) - oc
                cover = foreground_cover(plan, spec, bf, r, oc - ignore, factor=factor, solids=solids)
                item.update(compare_masks(m, oc, env_cover=cover, ignore=ignore))
            if keypoints:
                ko = keypoint_occluders(plan, spec, bf, r, solids=solids)
                kp = (here.get(r) or {}).get("keypoints") or {}
                item["occluded_landmarks"] = {n: dict(v, detector=(kp.get(n) or {}).get("status"),
                                                      score=(kp.get(n) or {}).get("score"))
                                              for n, v in ko.items() if v}
            entry["characters"][r] = item
        out["frames"].append(entry)
    return out
