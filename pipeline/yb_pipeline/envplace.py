"""(v0.7 R8) Camera-aware environment placement and edge projection. Pure Python (stdlib + the pipeline's projection).

Monocular footage gives directions, not distances. Every 3D point made here is the intersection of a camera ray with
a plane whose position is an *assumption* written next to the result (a furniture height, a wall depth). So the
output is only as metric as the camera (location, lens) and the assumed plane; callers must keep the assumption in
the object's evidence and mark the object `estimated`.

- `backproject(cam, raster, u, v, plane)`: image point -> world point on a plane {"z": h} | {"y": c} | {"x": c} |
  {"point": p, "normal": n}.
- `box_from_front_edge(left, right, height, depth, ...)`: an upright box (yaw from the edge) whose front top or front
  bottom edge runs between two world points.
- `world_edges(item, items)`: world-space edges of a normalised plan environment item (box, tapered_box, plane,
  cylinder, sphere; parents composed). `project_edges(...)`: those edges in image pixels on a Blender frame.
- `reprojection(...)`: a point picked on one frame, back-projected onto its plane and projected into another frame,
  against the pick on that frame (multi-frame consistency of camera + pick).
"""
from __future__ import annotations

import math

from . import projection as P
from .kinematics import apply, compose, euler_xyz, rotation, translation

PLANE_KEYS = ("z", "y", "x")


def _plane(plane: dict):
    if not isinstance(plane, dict):
        raise ValueError("plane must be an object")
    for k, axis in zip(PLANE_KEYS, ((0, 0, 1), (0, 1, 0), (1, 0, 0))):
        if k in plane:
            c = float(plane[k])
            p = [0.0, 0.0, 0.0]
            p["xyz".index(k)] = c
            return p, list(axis)
    if "point" in plane and "normal" in plane:
        n = [float(x) for x in plane["normal"]]
        ln = math.sqrt(sum(x * x for x in n))
        if ln < 1e-12:
            raise ValueError("plane normal is zero")
        return [float(x) for x in plane["point"]], [x / ln for x in n]
    raise ValueError(f"plane {plane!r} needs one of z, y, x or point+normal")


def intersect(origin, direction, plane: dict):
    p0, n = _plane(plane)
    den = sum(d * m for d, m in zip(direction, n))
    if abs(den) < 1e-12:
        return None
    t = sum((a - o) * m for a, o, m in zip(p0, origin, n)) / den
    if t <= 0:
        return None
    return [origin[i] + t * direction[i] for i in range(3)]


def backproject(cam: P.Camera, raster: P.Raster, u: float, v: float, plane: dict):
    """World point where the ray through pixel (u, v) (top-left convention) meets the plane; None if it never does
    in front of the camera."""
    o, d = P.ray(cam, raster, u, v)
    return intersect(o, d, plane)


def box_from_front_edge(left, right, *, height: float, depth: float, edge: str = "top", extend: str = "away"):
    """Upright box spec {location, size, rotation_deg} whose `edge` ("top" or "bottom") joins the world points `left`
    and `right` (left/right as seen from the camera). The box extends `depth` away from the camera from that edge
    (extend="away": the edge is the box's front) or towards it (extend="toward": the edge is its far side)."""
    if edge not in ("top", "bottom") or extend not in ("away", "toward"):
        raise ValueError("edge must be top|bottom and extend away|toward")
    if extend == "toward":
        left, right = right, left
    dx, dy = right[0] - left[0], right[1] - left[1]
    width = math.hypot(dx, dy)
    if width < 1e-6:
        raise ValueError("left and right points coincide")
    yaw = math.degrees(math.atan2(dy, dx))
    # unit vectors: along the edge (local +X) and away from the camera (local +Y after the yaw)
    ex, ey = dx / width, dy / width
    bx, by = -ey, ex
    mid = [(left[0] + right[0]) / 2.0, (left[1] + right[1]) / 2.0, (left[2] + right[2]) / 2.0]
    zc = mid[2] - height / 2.0 if edge == "top" else mid[2] + height / 2.0
    return {"location": [round(mid[0] + bx * depth / 2.0, 4), round(mid[1] + by * depth / 2.0, 4), round(zc, 4)],
            "size": [round(width, 4), round(depth, 4), round(height, 4)], "rotation_deg": [0.0, 0.0, round(yaw, 3)]}


# ---------------------------------------------------------------- edges of plan items

def _local_edges(item: dict, ring_segments: int = 24):
    t = item["type"]
    if t in ("box", "tapered_box"):
        sx, sy, sz = (s / 2.0 for s in item["size"])
        tx, ty = (sx * item["top_scale"][0], sy * item["top_scale"][1]) if t == "tapered_box" else (sx, sy)
        b = [(-sx, -sy, -sz), (sx, -sy, -sz), (sx, sy, -sz), (-sx, sy, -sz)]
        u = [(-tx, -ty, sz), (tx, -ty, sz), (tx, ty, sz), (-tx, ty, sz)]
        return [(b[i], b[(i + 1) % 4]) for i in range(4)] + [(u[i], u[(i + 1) % 4]) for i in range(4)] + \
            [(b[i], u[i]) for i in range(4)]
    if t == "plane":
        sx, sy = item["size"][0] / 2.0, item["size"][1] / 2.0
        c = [(-sx, -sy, 0.0), (sx, -sy, 0.0), (sx, sy, 0.0), (-sx, sy, 0.0)]
        return [(c[i], c[(i + 1) % 4]) for i in range(4)]
    if t == "cylinder":
        r, h = item["radius"], item["height"] / 2.0
        out = []
        for z in (-h, h):
            pts = [(r * math.cos(2 * math.pi * i / ring_segments), r * math.sin(2 * math.pi * i / ring_segments), z)
                   for i in range(ring_segments)]
            out += [(pts[i], pts[(i + 1) % ring_segments]) for i in range(ring_segments)]
        for i in (0, ring_segments // 4, ring_segments // 2, 3 * ring_segments // 4):
            a = 2 * math.pi * i / ring_segments
            out.append(((r * math.cos(a), r * math.sin(a), -h), (r * math.cos(a), r * math.sin(a), h)))
        return out
    if t == "sphere":
        rx, ry, rz = (s / 2.0 for s in (item.get("size") or [2.0 * item["radius"]] * 3))
        out = []
        n = ring_segments
        for plane in range(3):                       # three great ellipses
            pts = []
            for i in range(n):
                a = 2 * math.pi * i / n
                c, s = math.cos(a), math.sin(a)
                pts.append((rx * c, ry * s, 0.0) if plane == 0 else (rx * c, 0.0, rz * s) if plane == 1
                           else (0.0, ry * c, rz * s))
            out += [(pts[i], pts[(i + 1) % n]) for i in range(n)]
        return out
    return []


def world_transform(item: dict, by_name: dict):
    tf = compose(translation(item["location"]), rotation(euler_xyz(item["rotation_deg"])))
    seen = {item["name"]}
    cur = item.get("parent")
    while cur:
        if cur in seen:
            raise ValueError("parenting cycle")
        seen.add(cur)
        p = by_name[cur]
        tf = compose(compose(translation(p["location"]), rotation(euler_xyz(p["rotation_deg"]))), tf)
        cur = p.get("parent")
    return tf


def world_edges(item: dict, items: list[dict]):
    by_name = {e["name"]: e for e in items}
    tf = world_transform(item, by_name)
    return [(apply(tf, a), apply(tf, b)) for a, b in _local_edges(item)]


def project_edges(plan: dict, frame: int, names=None):
    """{name: [((u0, v0), (u1, v1)), ...]} for the environment items of a normalised plan on a Blender frame.
    Segments with an end behind the camera are dropped."""
    cam, raster = P.plan_camera(plan, frame), P.plan_raster(plan)
    k = P.intrinsics(cam, raster)
    out = {}
    for e in plan["environment"]:
        if e["type"] == "empty" or (names is not None and e["name"] not in names):
            continue
        segs = []
        for a, b in world_edges(e, plan["environment"]):
            pa, pb = P.project(cam, raster, [a, b], k)
            if pa and pb:
                segs.append(((pa[0], pa[1]), (pb[0], pb[1])))
        out[e["name"]] = segs
    return out


def reprojection(plan: dict, pick_a: dict, pick_b: dict, plane: dict) -> dict:
    """pick = {"frame": Blender frame, "u": , "v": }. Back-project pick_a onto the plane, project into pick_b's frame
    and compare (pixels). Under a camera that only rotates, the plane does not change the result much: the error
    measures the camera motion and the picks, not depth."""
    raster = P.plan_raster(plan)
    p = backproject(P.plan_camera(plan, pick_a["frame"]), raster, pick_a["u"], pick_a["v"], plane)
    if p is None:
        return {"point": None, "error_px": None}
    q = P.project(P.plan_camera(plan, pick_b["frame"]), raster, [p])[0]
    if q is None:
        return {"point": p, "error_px": None}
    return {"point": [round(x, 4) for x in p], "predicted": [round(q[0], 1), round(q[1], 1)],
            "error_px": round(math.hypot(q[0] - pick_b["u"], q[1] - pick_b["v"]), 2)}
