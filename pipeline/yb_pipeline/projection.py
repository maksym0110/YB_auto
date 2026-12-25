"""Perspective camera model compatible with Blender (v0.5). Pure Python.

Blender conventions reproduced (BKE_camera_params_compute_viewplane / world_to_camera_view):
- the camera object's world transform is T(location) · R_xyz(rotation_euler); the camera looks along its local −Z,
  local +Y is image up, local +X image right;
- sensor fit AUTO = HORIZONTAL when res_x·pixel_aspect_x >= res_y·pixel_aspect_y, else VERTICAL; AUTO and
  HORIZONTAL use sensor_width, VERTICAL uses sensor_height;
- shift_x / shift_y are in units of the fitted sensor dimension;
- `look_at` orientation = Vector.to_track_quat('-Z', 'Y'): −Z along the view direction, +Y as close to world +Z as
  possible (the builder's rule).
Image coordinates here are the v0.4 source convention: origin top-left, x right, y DOWN, pixels, pixel i spans
[i, i+1). Blender's normalised camera view has its origin bottom-left; `project()` converts explicitly.
Frame conversion: Blender frame = plan scene.frame_start + 0-based source frame index (`blender_frame`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

from .kinematics import apply, compose, euler_xyz, inverse, mat3_mul, matrix_to_euler_xyz, rotation, translation

SENSOR_HEIGHT_DEFAULT = 24.0    # bpy.data.cameras.new() default; plans do not set it


@dataclass(frozen=True)
class Camera:
    location: tuple
    rotation_deg: tuple
    lens: float = 50.0
    sensor_width: float = 36.0
    sensor_height: float = SENSOR_HEIGHT_DEFAULT
    sensor_fit: str = "AUTO"
    shift_x: float = 0.0
    shift_y: float = 0.0


@dataclass(frozen=True)
class Raster:
    width: int
    height: int
    pixel_aspect: tuple = (1.0, 1.0)


def blender_frame(source_index: int, frame_start: int) -> int:
    return frame_start + source_index


def source_index(frame: int, frame_start: int) -> int:
    return frame - frame_start


def look_at_rotation(location, target) -> list:
    """Euler XYZ degrees of to_track_quat('-Z', 'Y') for the direction location -> target."""
    d = [t - l for t, l in zip(target, location)]
    n = math.sqrt(sum(x * x for x in d))
    if n < 1e-12:
        raise ValueError("look_at equals the camera location")
    f = [x / n for x in d]                       # camera −Z
    z = [-x for x in f]                          # camera +Z
    up = (0.0, 0.0, 1.0)
    dot = sum(a * b for a, b in zip(up, f))
    y = [u - dot * fx for u, fx in zip(up, f)]
    ny = math.sqrt(sum(x * x for x in y))
    if ny < 1e-9:                                # looking straight up/down: Blender keeps +Y along world +Y
        y = [0.0, 1.0, 0.0] if f[2] < 0 else [0.0, -1.0, 0.0]
        y = [a - sum(b * c for b, c in zip(y, f)) * fx for a, fx in zip(y, f)]
        ny = math.sqrt(sum(x * x for x in y))
    y = [x / ny for x in y]
    x = [y[1] * z[2] - y[2] * z[1], y[2] * z[0] - y[0] * z[2], y[0] * z[1] - y[1] * z[0]]
    r = (x[0], y[0], z[0], x[1], y[1], z[1], x[2], y[2], z[2])
    return matrix_to_euler_xyz(r)


def camera_transform(cam: Camera):
    return compose(translation(cam.location), rotation(euler_xyz(cam.rotation_deg)))


def fit(cam: Camera, raster: Raster) -> str:
    if cam.sensor_fit != "AUTO":
        return cam.sensor_fit
    ax, ay = raster.pixel_aspect
    return "HORIZONTAL" if raster.width * ax >= raster.height * ay else "VERTICAL"


def intrinsics(cam: Camera, raster: Raster) -> dict:
    """Focal length in horizontal pixels (fx) and vertical pixels (fy), principal point (cx, cy) in top-left image
    coordinates. Equivalent to `project` for points in front of the camera."""
    ax, ay = raster.pixel_aspect
    ycor = ay / ax
    f = fit(cam, raster)
    if f == "HORIZONTAL":
        sensor, viewfac = (cam.sensor_width, raster.width)
    else:
        sensor, viewfac = (cam.sensor_width if cam.sensor_fit == "AUTO" else cam.sensor_height,
                           ycor * raster.height)
    s = sensor / (cam.lens * viewfac)            # plane units (distance 1) per pixel
    return {"fit": f, "fx": 1.0 / s, "fy": 1.0 / (s * ycor),
            "cx": 0.5 * raster.width - cam.shift_x * viewfac,
            "cy": 0.5 * raster.height + cam.shift_y * viewfac / ycor,
            "plane_per_pixel": s, "viewfac": viewfac, "ycor": ycor}


def project_camera_space(pc, k: dict):
    """Camera-space point (x right, y up, looking −Z) -> (u, v, depth) top-left pixels; depth = −z."""
    depth = -pc[2]
    if depth <= 1e-9:
        return None
    return (k["cx"] + k["fx"] * pc[0] / depth, k["cy"] - k["fy"] * pc[1] / depth, depth)


def project(cam: Camera, raster: Raster, points, k: dict | None = None):
    """World points -> [(u, v, depth) | None]. None = behind the camera."""
    k = k or intrinsics(cam, raster)
    inv = inverse(camera_transform(cam))
    return [project_camera_space(apply(inv, p), k) for p in points]


def camera_view(cam: Camera, raster: Raster, point):
    """Blender's world_to_camera_view (x, y normalised, origin bottom-left; z = depth) for tests."""
    r = project(cam, raster, [point])[0]
    if r is None:
        inv = inverse(camera_transform(cam))
        pc = apply(inv, point)
        return None if pc[2] == 0 else (float("nan"), float("nan"), -pc[2])
    u, v, d = r
    return (u / raster.width, 1.0 - v / raster.height, d)


def ray(cam: Camera, raster: Raster, u: float, v: float, k: dict | None = None):
    """World-space ray (origin, unit direction) through image point (u, v)."""
    k = k or intrinsics(cam, raster)
    x = (u - k["cx"]) / k["fx"]
    y = -(v - k["cy"]) / k["fy"]
    tf = camera_transform(cam)
    d = [a for a in apply((tf[0], (0.0, 0.0, 0.0)), (x, y, -1.0))]
    n = math.sqrt(sum(c * c for c in d))
    return tf[1], [c / n for c in d]


def intersect_plane_z(origin, direction, z: float):
    if abs(direction[2]) < 1e-12:
        return None
    t = (z - origin[2]) / direction[2]
    if t <= 0:
        return None
    return [origin[i] + t * direction[i] for i in range(3)]


def panned(cam: Camera, d_yaw_deg: float = 0.0, d_tilt_deg: float = 0.0) -> Camera:
    """The same camera rotated about its own optical centre: yaw about world Z, tilt about its local X."""
    r = euler_xyz(cam.rotation_deg)
    r = mat3_mul(r, euler_xyz((d_tilt_deg, 0.0, 0.0)))      # local X (tilt)
    r = mat3_mul(euler_xyz((0.0, 0.0, d_yaw_deg)), r)       # world Z (pan)
    return replace(cam, rotation_deg=tuple(matrix_to_euler_xyz(r)))


# ---------------------------------------------------------------- camera from a normalised plan

def _lerp(points, frame, mode):
    if frame <= points[0][0]:
        return list(points[0][1])
    if frame >= points[-1][0]:
        return list(points[-1][1])
    for (fa, va), (fb, vb) in zip(points, points[1:]):
        if fa <= frame <= fb:
            if mode == "CONSTANT":
                return list(va if frame < fb else vb)
            u = (frame - fa) / (fb - fa)
            return [a + (b - a) * u for a, b in zip(va, vb)]
    return list(points[-1][1])


def plan_camera_doc(plan: dict, frame: int) -> dict:
    """The camera definition in effect on a Blender frame: the plan's one camera, or (v0.7 R3) the camera of the
    shot that contains the frame (Blender's rule for camera-bound markers: the last shot starting at or before the
    frame; before the first shot, the first)."""
    shots = plan.get("shots")
    if not shots:
        return plan["camera"]
    cur = shots[0]
    for s in shots:
        if s["frames"][0] <= frame:
            cur = s
    return cur["camera"]


def plan_camera(plan: dict, frame: int) -> Camera:
    """Camera of a normalised plan on a Blender frame. Exact for LINEAR/CONSTANT interpolation and for frames that are
    keyframes; BEZIER between keys is Blender's own curve and is refused (ValueError)."""
    c = plan_camera_doc(plan, frame)
    if c["keys"] and c["interpolation"] == "BEZIER":
        key_frames = {k["frame"] for k in c["keys"]}
        if frame not in key_frames and not (frame < min(key_frames) or frame > max(key_frames)):
            raise ValueError("BEZIER camera interpolation between keys is not reproduced")
    # the builder's key states (location / orientation / lens carried forward), with euler continuity
    base = {"location": c["location"], "look_at": c["look_at"], "rotation_deg": c["rotation_deg"], "lens": c["lens"]}

    def orient(state):
        if state.get("look_at") is not None and state.get("rotation_deg") is None:
            return look_at_rotation(state["location"], state["look_at"])
        return list(state["rotation_deg"])

    states = []
    state = dict(base)
    prev = orient(state)
    first = (None, list(state["location"]), prev, state["lens"])
    for k in c["keys"]:
        for f in ("location", "lens"):
            if f in k:
                state[f] = k[f]
        if "look_at" in k:
            state["look_at"] = k["look_at"]
        if "rotation_deg" in k:
            state["rotation_deg"] = k["rotation_deg"]
        e = _compatible(orient(state), prev)
        prev = e
        states.append((k["frame"], list(state["location"]), e, state["lens"], "lens" in k))
    if not states:
        _, loc, rot, lens = first
    else:
        mode = "CONSTANT" if c["interpolation"] == "CONSTANT" else "LINEAR"
        loc = _lerp([(s[0], s[1]) for s in states], frame, mode)
        rot = _lerp([(s[0], s[2]) for s in states], frame, mode)
        lens_keys = [(s[0], [s[3]]) for s in states if s[4]]
        lens = _lerp(lens_keys, frame, mode)[0] if lens_keys else c["lens"]
    return Camera(location=tuple(loc), rotation_deg=tuple(rot), lens=lens, sensor_width=c["sensor_width"],
                  sensor_fit=c["sensor_fit"], shift_x=c["shift_x"], shift_y=c["shift_y"])


def _compatible(e, prev):
    """mathutils Euler.make_compatible: each angle moved by multiples of 360° to be nearest the previous one."""
    out = []
    for a, b in zip(e, prev):
        while a - b > 180.0:
            a -= 360.0
        while a - b < -180.0:
            a += 360.0
        out.append(a)
    return out


def plan_raster(plan: dict) -> Raster:
    s = plan["source"]
    return Raster(s["width"], s["height"], tuple(s.get("pixel_aspect") or (1.0, 1.0)))
