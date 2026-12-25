"""Synthetic camera scenes with known ground truth (v0.7 R5 tests and validation). numpy only, deterministic.

A scene is a set of textured rectangles in Blender world coordinates (Z up) seen by a Blender perspective camera
(looks along its local -Z, +Y up in the picture; sensor fit AUTO; principal point at the picture centre). The renderer
casts one ray per sub-pixel (2 x 2 supersampling) in the pipeline's source convention (pixel i spans [i, i + 1)),
so the camera that made a picture is exactly the camera the pipeline's projection describes.

Scene kinds (`build(kind, ...)`): a room with furniture at several depths (vertical edges, textures), optionally
with moving "people" (textured upright rectangles; their exact masks are returned), a large foreground occluder,
illumination changes, and a hard cut to a second room. Camera motion is given per frame (rotation, location, lens).
"""
from __future__ import annotations

import math

import numpy as np


def euler_xyz(deg):
    x, y, z = (math.radians(v) for v in deg)
    cx, sx, cy, sy, cz, sz = math.cos(x), math.sin(x), math.cos(y), math.sin(y), math.cos(z), math.sin(z)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx


def focal_px(lens: float, sensor_width: float, width: int, height: int) -> float:
    """Focal length in pixels (square pixels, sensor fit AUTO)."""
    return lens / sensor_width * (width if width >= height else height)


def texture(seed: int, n: int = 256):
    rng = np.random.default_rng(seed)
    out = np.zeros((n, n))
    fy = np.fft.fftfreq(n)[:, None]
    fx = np.fft.fftfreq(n)[None, :]
    r = np.sqrt(fx * fx + fy * fy) + 1e-6
    for scale, amp in ((0.02, 1.0), (0.06, 0.7), (0.15, 0.45)):
        noise = rng.normal(size=(n, n))
        f = np.fft.fft2(noise) * np.exp(-(r / scale) ** 2)
        out += amp * np.real(np.fft.ifft2(f))
    out = (out - out.min()) / (out.max() - out.min() + 1e-12)
    return out


class Quad:
    def __init__(self, centre, u, v, half_u, half_v, albedo, tex=None, tex_scale=1.0, mover=None):
        self.c = np.asarray(centre, float)
        self.u = np.asarray(u, float) / np.linalg.norm(u)
        self.v = np.asarray(v, float) / np.linalg.norm(v)
        self.n = np.cross(self.u, self.v)
        self.hu, self.hv = float(half_u), float(half_v)
        self.albedo = float(albedo)
        self.tex = tex
        self.tex_scale = float(tex_scale)
        self.mover = mover            # None or a callable frame -> centre offset (people)


def box_quads(centre, size, albedo, tex, rng, tex_scale=0.6):
    cx, cy, cz = centre
    sx, sy, sz = (s / 2.0 for s in size)
    q = []
    shade = {"front": 1.0, "back": 0.9, "left": 0.75, "right": 0.8, "top": 1.1}
    q.append(Quad((cx, cy - sy, cz), (1, 0, 0), (0, 0, 1), sx, sz, albedo * shade["front"], tex, tex_scale))
    q.append(Quad((cx, cy + sy, cz), (-1, 0, 0), (0, 0, 1), sx, sz, albedo * shade["back"], tex, tex_scale))
    q.append(Quad((cx - sx, cy, cz), (0, -1, 0), (0, 0, 1), sy, sz, albedo * shade["left"], tex, tex_scale))
    q.append(Quad((cx + sx, cy, cz), (0, 1, 0), (0, 0, 1), sy, sz, albedo * shade["right"], tex, tex_scale))
    q.append(Quad((cx, cy, cz + sz), (1, 0, 0), (0, 1, 0), sx, sy, albedo * shade["top"], tex, tex_scale))
    return q


def room(seed: int, depth: float = 7.0, lean_sd: float = 0.0):
    """Back wall at y = depth, side walls at x = +-4, floor z = 0, ceiling z = 3, furniture at several depths.
    lean_sd > 0 (v0.7 R6-C): an "organic" scene instead: no furniture boxes, and the posts on the back wall plus
    free-standing posts at several depths ("trunks") lean at random (SD lean_sd deg about the vertical, in the picture
    plane and in depth); the only true verticals left are the two far wall corners."""
    rng = np.random.default_rng(seed)
    if lean_sd > 0:
        return _leaning_room(seed, depth, lean_sd)
    tex = [texture(seed * 10 + i) for i in range(6)]
    q = [Quad((0, depth, 1.5), (1, 0, 0), (0, 0, 1), 4.0, 1.5, 0.75, tex[0], 1.2),
         Quad((-4, depth / 2, 1.5), (0, 1, 0), (0, 0, 1), depth / 2 + 2, 1.5, 0.6, tex[1], 1.2),
         Quad((4, depth / 2, 1.5), (0, -1, 0), (0, 0, 1), depth / 2 + 2, 1.5, 0.65, tex[2], 1.2),
         Quad((0, depth / 2, 0), (1, 0, 0), (0, 1, 0), 4.0, depth / 2 + 2, 0.5, tex[3], 1.5),
         Quad((0, depth / 2, 3), (1, 0, 0), (0, -1, 0), 4.0, depth / 2 + 2, 0.9, tex[4], 2.0)]
    # framed panels and posts on the back wall (vertical edges)
    for i in range(5):
        x = -3.2 + 1.6 * i + rng.uniform(-0.2, 0.2)
        q.append(Quad((x, depth - 0.01, 1.4), (1, 0, 0), (0, 0, 1), 0.06, 1.4, 0.15, None))
    for i in range(3):
        x = -2.4 + 2.4 * i
        q.append(Quad((x, depth - 0.02, 1.8), (1, 0, 0), (0, 0, 1), 0.45, 0.35, 0.35 + 0.2 * i, tex[5], 0.5))
    # furniture at different depths
    for cx, cy, w, d, h, a in ((-2.5, depth - 1.0, 1.2, 0.6, 1.8, 0.55), (1.8, depth - 2.5, 0.9, 0.9, 1.0, 0.45),
                               (-0.8, depth - 3.5, 0.7, 0.5, 0.8, 0.85), (2.8, depth - 0.8, 1.0, 0.5, 2.2, 0.35)):
        q += box_quads((cx, cy, h / 2), (w, d, h), a, tex[int(rng.integers(0, 6))], rng)
    return q


def _leaning_room(seed: int, depth: float, lean_sd: float):
    rng = np.random.default_rng(seed + 7)
    tex = [texture(seed * 10 + i) for i in range(6)]
    q = [Quad((0, depth, 1.5), (1, 0, 0), (0, 0, 1), 4.0, 1.5, 0.75, tex[0], 1.2),
         Quad((-4, depth / 2, 1.5), (0, 1, 0), (0, 0, 1), depth / 2 + 2, 1.5, 0.6, tex[1], 1.2),
         Quad((4, depth / 2, 1.5), (0, -1, 0), (0, 0, 1), depth / 2 + 2, 1.5, 0.65, tex[2], 1.2),
         Quad((0, depth / 2, 0), (1, 0, 0), (0, 1, 0), 4.0, depth / 2 + 2, 0.5, tex[3], 1.5),
         Quad((0, depth / 2, 3), (1, 0, 0), (0, -1, 0), 4.0, depth / 2 + 2, 0.9, tex[4], 2.0)]
    for i in range(14):
        x = -3.4 + 6.8 * i / 13 + rng.uniform(-0.15, 0.15)
        y = depth - 0.05 - rng.uniform(0.0, 4.0)
        a, b = math.radians(rng.normal(0.0, lean_sd)), math.radians(rng.normal(0.0, lean_sd))
        v = np.array([math.sin(a), math.sin(b), 1.0])
        v /= np.linalg.norm(v)
        u = np.cross(v, (0.0, 1.0, 0.0))
        u /= np.linalg.norm(u)
        hgt = rng.uniform(0.9, 1.4)
        q.append(Quad(tuple(np.array((x, y, 0.0)) + v * hgt), tuple(u), tuple(v), 0.05, hgt,
                      0.12 + 0.1 * rng.random(), None))
    return q


def person_quad(seed: int, start, end, frames: int, height: float = 1.7, width: float = 0.5):
    tex = texture(seed)
    s, e = np.asarray(start, float), np.asarray(end, float)

    def at(f):
        u = f / max(1, frames - 1)
        return (s + (e - s) * u) - s
    return Quad((s[0], s[1], height / 2), (1, 0, 0), (0, 0, 1), width / 2, height / 2, 0.9, tex, 0.4, mover=at)


def render(quads, cam_rot_deg, cam_loc, lens, width, height, *, sensor_width=36.0, frame=0, gain=1.0,
           noise=1.5, seed=0, ss=2, occluder=None):
    """(rgb uint8 [H, W, 3], person mask bool [H, W], depth [H, W]). `occluder` = fraction of the picture covered by
    a flat dark foreground band from the left (frames without background evidence)."""
    f = focal_px(lens, sensor_width, width, height)
    cx, cy = width / 2.0, height / 2.0
    hs, ws = height * ss, width * ss
    j, i = np.mgrid[0:hs, 0:ws]
    u = (i + 0.5) / ss
    v = (j + 0.5) / ss
    xc = (u - cx) / f
    yc = -(v - cy) / f
    m = euler_xyz(cam_rot_deg)
    d = np.stack([xc, yc, -np.ones_like(xc)], axis=-1) @ m.T
    o = np.asarray(cam_loc, float)
    best = np.full((hs, ws), np.inf)
    val = np.zeros((hs, ws))
    person = np.zeros((hs, ws), bool)
    for q in quads:
        c = q.c + (q.mover(frame) if q.mover else 0.0)
        # screen-space bounding box of the rectangle (whole picture when a corner is behind the camera)
        cs = [c + su * q.hu * q.u + sv * q.hv * q.v for su in (-1, 1) for sv in (-1, 1)]
        pc = [(x - o) @ m for x in cs]
        if all(p_[2] < -1e-6 for p_ in pc):
            us = [(cx + f * p_[0] / -p_[2]) * ss for p_ in pc]
            vs = [(cy - f * p_[1] / -p_[2]) * ss for p_ in pc]
            x0, x1 = max(int(min(us)) - 2, 0), min(int(max(us)) + 3, ws)
            y0, y1 = max(int(min(vs)) - 2, 0), min(int(max(vs)) + 3, hs)
            if x0 >= x1 or y0 >= y1:
                continue
        elif all(p_[2] >= -1e-6 for p_ in pc):
            continue
        else:
            x0, x1, y0, y1 = 0, ws, 0, hs
        dd = d[y0:y1, x0:x1]
        den = dd @ q.n
        with np.errstate(divide="ignore", invalid="ignore"):
            t = ((c - o) @ q.n) / den
        p = o + dd * t[..., None]
        a = (p - c) @ q.u
        b = (p - c) @ q.v
        bw = best[y0:y1, x0:x1]
        hit = (t > 1e-3) & (np.abs(a) <= q.hu) & (np.abs(b) <= q.hv) & (t < bw)
        if not hit.any():
            continue
        if q.tex is not None:
            n = q.tex.shape[0]
            tx = ((a[hit] / q.tex_scale) * n / 2.0) % n
            ty = ((b[hit] / q.tex_scale) * n / 2.0) % n
            ix, iy = np.floor(tx).astype(int), np.floor(ty).astype(int)
            fx_, fy_ = tx - ix, ty - iy
            jx, jy = (ix + 1) % n, (iy + 1) % n
            tv = ((1 - fy_) * ((1 - fx_) * q.tex[iy, ix] + fx_ * q.tex[iy, jx]) +
                  fy_ * ((1 - fx_) * q.tex[jy, ix] + fx_ * q.tex[jy, jx]))
            shade = q.albedo * (0.45 + 0.55 * tv)
        else:
            shade = np.full(int(hit.sum()), q.albedo)
        bw[hit] = t[hit]
        val[y0:y1, x0:x1][hit] = shade
        person[y0:y1, x0:x1][hit] = q.mover is not None
    val[~np.isfinite(best)] = 0.2
    val = val.reshape(height, ss, width, ss).mean(axis=(1, 3))
    person = person.reshape(height, ss, width, ss).any(axis=(1, 3))
    depth = best.reshape(height, ss, width, ss).min(axis=(1, 3))
    img = 255.0 * val * gain
    if occluder:
        w0 = int(round(occluder * width))
        img[:, :w0] = 25.0
        person[:, :w0] = False
    rng = np.random.default_rng(seed * 7919 + frame)
    img = img + rng.normal(scale=noise, size=img.shape)
    rgb = np.clip(np.stack([img, img * 0.97, img * 0.92], axis=-1), 0, 255).astype(np.uint8)
    return rgb, person, depth


# ---------------------------------------------------------------- named scenes with known cameras

def build(kind: str, *, frames: int = 24, width: int = 480, height: int = 270, seed: int = 1, lens: float = 30.0,
          **kw) -> dict:
    """A scene description with ground truth per frame: rotation_deg, location, lens; segments; mover settings."""
    base_rot = (90.0 + kw.get("tilt", -4.0), kw.get("roll", 0.0), 0.0)
    loc0 = (0.0, -1.5, kw.get("height", 1.5))
    rot, loc, lenses = [], [], []
    for f in range(frames):
        u = f / max(1, frames - 1)
        r = list(base_rot)
        p = list(loc0)
        ln = lens
        if kind in ("pan", "pan_people", "occluded", "illumination", "missing", "cut"):
            r[2] = kw.get("pan_deg", 8.0) * u
        if kind == "tilt_roll":
            r[0] = base_rot[0] + kw.get("tilt_deg", 5.0) * u
            r[1] = base_rot[1] + kw.get("roll_deg", 3.0) * u
        if kind == "rotation":
            r[2] = kw.get("pan_deg", 8.0) * math.sin(math.pi * u)
            r[0] = base_rot[0] + kw.get("tilt_deg", 4.0) * u
        if kind in ("translation", "rot_trans"):
            p[0] = loc0[0] + kw.get("dolly_m", 0.8) * u
        if kind == "rot_trans":
            r[2] = kw.get("pan_deg", 6.0) * u
        if kind == "zoom":
            ln = lens * (1.0 + kw.get("zoom", 0.5) * u)
            r[2] = kw.get("pan_deg", 4.0) * u
        rot.append(tuple(r))
        loc.append(tuple(p))
        lenses.append(ln)
    segs = [[0, frames - 1]]
    if kind == "cut":
        c = frames // 2
        segs = [[0, c - 1], [c, frames - 1]]
        for f in range(c, frames):
            u = (f - c) / max(1, frames - c - 1)
            rot[f] = (90.0 + kw.get("tilt2", 2.0), 0.0, 30.0 - 6.0 * u)
            loc[f] = (1.0, -1.0, 1.3)
    return {"kind": kind, "frames": frames, "width": width, "height": height, "seed": seed,
            "rotation_deg": rot, "location": loc, "lens": lenses, "sensor_width": 36.0, "segments": segs,
            "people": kind in ("pan_people", "occluded"), "occluder_frames": (list(range(frames // 3, frames // 3 + 4))
                                                                         if kind == "missing" else []),
            "illumination": kind == "illumination", "mask_people": kw.get("mask_people", True),
            "lean_sd": float(kw.get("lean_sd", 0.0))}


def frames_of(scene: dict):
    """Yield (frame, rgb, person mask) for every frame of a scene description."""
    w, h, n = scene["width"], scene["height"], scene["frames"]
    rooms = [room(scene["seed"], lean_sd=scene.get("lean_sd", 0.0))]
    if len(scene["segments"]) > 1:
        rooms.append(room(scene["seed"] + 100, depth=5.0))
    people = []
    if scene["people"]:
        people = [person_quad(scene["seed"] + 50, (-1.5, 3.0, 0), (1.2, 2.6, 0), n),
                  person_quad(scene["seed"] + 51, (1.5, 2.0, 0), (-0.5, 2.2, 0), n, height=1.6)]
        if scene["kind"] == "occluded":
            # a person close to the camera crosses the picture and covers about half of it
            people.append(person_quad(scene["seed"] + 52, (-1.6, 0.2, 0), (1.4, 0.2, 0), n, height=2.6, width=1.3))
    for f in range(n):
        seg = 0 if f <= scene["segments"][0][1] else 1
        quads = rooms[seg] + (people if seg == 0 else [])
        gain = 1.0
        if scene["illumination"]:
            gain = 1.0 - 0.45 * f / max(1, n - 1) + (0.08 if f % 5 == 0 else 0.0)
        occ = 0.92 if f in scene["occluder_frames"] else None
        rgb, person, _ = render(quads, scene["rotation_deg"][f], scene["location"][f], scene["lens"][f], w, h,
                                sensor_width=scene["sensor_width"], frame=f, gain=gain, seed=scene["seed"],
                                occluder=occ)
        yield f, rgb, (person if scene["mask_people"] else np.zeros_like(person))
