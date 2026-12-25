"""Numerical forward kinematics of the 10-part base model (v0.5). Pure Python, no Blender.

Mirrors blender_scripts/build_scene.py exactly (docs/BASE_MODEL_SPEC.md §4):
    root_world  = T(root location) · R_xyz(root rotation_deg)
    torso       = T(torso location, default (0, 0, standing height)) · Rx(+90°) · R_xyz(plan)
    head        = torso · T(offset) · R_xyz(plan)
    upper arm / thigh = torso · T(offset) · Rz(180°) · R_xyz(plan)
    forearm / shin    = parent · T(offset) · R_xyz(plan)
    part world  = root_world · part          (parts are flat-parented to the root with an identity parent inverse)
R_xyz is Blender's Euler 'XYZ' (X applied first): Rz · Ry · Rx. Interpolation between plan keys is the builder's own
(`sample`). Lengths are metres, world +Z up. No armature; the model's proportions come only from the spec.

Transforms are (R, t): R a 3x3 row-major tuple of 9 floats, t a 3-tuple.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from .basemodel import HULL_SCHEMA, PARTS, hull_sidecar_problems

PARENT = {"torso": None, "head": "torso", "left_upper_arm": "torso", "right_upper_arm": "torso",
          "left_thigh": "torso", "right_thigh": "torso", "left_forearm": "left_upper_arm",
          "right_forearm": "right_upper_arm", "left_shin": "left_thigh", "right_shin": "right_thigh"}
LIMBS_ON_TORSO = ("left_upper_arm", "right_upper_arm", "left_thigh", "right_thigh")
IDENTITY = ((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0))


# ---------------------------------------------------------------- small rigid-transform algebra

def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return (1.0, 0.0, 0.0, 0.0, c, -s, 0.0, s, c)


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return (c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c)


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return (c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0)


def mat3_mul(a, b):
    return (a[0] * b[0] + a[1] * b[3] + a[2] * b[6], a[0] * b[1] + a[1] * b[4] + a[2] * b[7],
            a[0] * b[2] + a[1] * b[5] + a[2] * b[8],
            a[3] * b[0] + a[4] * b[3] + a[5] * b[6], a[3] * b[1] + a[4] * b[4] + a[5] * b[7],
            a[3] * b[2] + a[4] * b[5] + a[5] * b[8],
            a[6] * b[0] + a[7] * b[3] + a[8] * b[6], a[6] * b[1] + a[7] * b[4] + a[8] * b[7],
            a[6] * b[2] + a[7] * b[5] + a[8] * b[8])


def mat3_vec(a, v):
    return (a[0] * v[0] + a[1] * v[1] + a[2] * v[2], a[3] * v[0] + a[4] * v[1] + a[5] * v[2],
            a[6] * v[0] + a[7] * v[1] + a[8] * v[2])


def mat3_t(a):
    return (a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8])


def euler_xyz(deg):
    """Blender Euler((x, y, z), 'XYZ').to_matrix(): X first, then Y, then Z."""
    x, y, z = (math.radians(v) for v in deg)
    return mat3_mul(rot_z(z), mat3_mul(rot_y(y), rot_x(x)))


def matrix_to_euler_xyz(r):
    """Inverse of euler_xyz (degrees), the branch with |y| <= 90."""
    sy = -r[6]
    sy = max(-1.0, min(1.0, sy))
    y = math.asin(sy)
    if abs(sy) < 1 - 1e-9:
        x = math.atan2(r[7], r[8])
        z = math.atan2(r[3], r[0])
    else:                                    # gimbal lock: put everything into x
        z = 0.0
        x = math.atan2(-r[5], r[4])
    return [math.degrees(x), math.degrees(y), math.degrees(z)]


def compose(a, b):
    """a · b for (R, t) transforms."""
    ra, ta = a
    rb, tb = b
    v = mat3_vec(ra, tb)
    return mat3_mul(ra, rb), (v[0] + ta[0], v[1] + ta[1], v[2] + ta[2])


def apply(tf, p):
    v = mat3_vec(tf[0], p)
    return (v[0] + tf[1][0], v[1] + tf[1][1], v[2] + tf[1][2])


def inverse(tf):
    rt = mat3_t(tf[0])
    v = mat3_vec(rt, tf[1])
    return rt, (-v[0], -v[1], -v[2])


def translation(v):
    return IDENTITY[0], (float(v[0]), float(v[1]), float(v[2]))


def rotation(r):
    return r, (0.0, 0.0, 0.0)


def to_matrix4(tf):
    r, t = tf
    return [[r[0], r[1], r[2], t[0]], [r[3], r[4], r[5], t[1]], [r[6], r[7], r[8], t[2]], [0.0, 0.0, 0.0, 1.0]]


REST_TORSO = rot_x(math.radians(90.0))
REST_LIMB_ON_TORSO = rot_z(math.radians(180.0))


# ---------------------------------------------------------------- outline points of a spec (v0.7 R4)

HULL_DIR = Path(__file__).resolve().parent.parent / "specs"     # hull sidecars: base-model-hull*.json
_sidecars = None                                                # {spec_sha256: (file name, document)}, read once


def _hull_sidecars() -> dict:
    global _sidecars
    if _sidecars is None:
        found = {}
        for path in sorted(HULL_DIR.glob("base-model-hull*.json")) if HULL_DIR.is_dir() else []:
            try:
                doc = json.loads(path.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError):
                continue
            if isinstance(doc, dict) and doc.get("schema") == HULL_SCHEMA and isinstance(doc.get("spec_sha256"), str):
                found.setdefault(doc["spec_sha256"], (path.name, doc))
        _sidecars = found
    return _sidecars


def _hull_data(spec: dict, actor: str | None = None) -> tuple:
    """(source, {part: points} | None) for one actor of a spec (default: its first). Points are in the spec's
    unit. Nothing is written; sidecar files are read once per process."""
    actors = spec.get("actors") or {}
    actor = actor if actor is not None else next(iter(actors), None)
    parts = (actors.get(actor) or {}).get("parts") or {}
    if parts and all((parts.get(p) or {}).get("hull_vertices") for p in PARTS):
        return "inline", {p: parts[p]["hull_vertices"] for p in PARTS}
    sha = spec.get("spec_sha256")
    entry = _hull_sidecars().get(sha) if isinstance(sha, str) else None
    # the sidecar must fit the spec as it is now (a copy of the spec edited in memory keeps its old spec_sha256)
    if entry and actor in (entry[1].get("actors") or {}) and not hull_sidecar_problems(entry[1], spec):
        return f"sidecar:{entry[0]}", entry[1]["actors"][actor]
    return "bbox", None


def hull_source(spec: dict) -> str:
    """Where `Model.hull` of this spec comes from: "inline" (the spec's own `hull_vertices`), "sidecar:<file name>"
    (a `yb.base-model-hull/1` file in the package's specs folder whose spec_sha256 is the spec's) or "bbox" (no
    outline points: the eight corners of each part's box)."""
    return _hull_data(spec)[0]


# ---------------------------------------------------------------- model

class Model:
    """The base model's geometry from a base-model spec (one template actor).

    `scale` multiplies every length: 1.0 is the spec's own size (for a schema /2 spec its reference height); a
    character with its own `height_m` uses `basemodel.character_scale(spec, height_m)`."""

    def __init__(self, spec: dict, actor: str = "actor01", scale: float = 1.0):
        a = spec["actors"][actor]
        self.actor = actor
        self.scale = float(scale)
        self.spec_sha256 = spec.get("spec_sha256")
        if self.scale == 1.0:                       # exactly the spec's numbers (no float round trip)
            def k(v):
                return float(v)
        else:
            def k(v):
                return float(v) * self.scale
        self.standing = k(a["standing_torso_height"])
        self.offsets = {p: tuple(k(x) for x in a["joints"][p]["offset_in_parent"]) for p in PARTS if p != "torso"}
        self.bbox = {p: (tuple(k(x) for x in a["parts"][p]["local_bbox"]["min"]),
                         tuple(k(x) for x in a["parts"][p]["local_bbox"]["max"])) for p in PARTS}
        # (v0.7 R4) points whose convex hull is the part's outline (corners of the real mesh; the head as support
        # points of its sphere), scaled like bbox: the spec's own `hull_vertices`, else the hull sidecar made for
        # this spec, else the eight corners of the box in the order of box_corners(). `hull_source` says which.
        self.hull_source, hull = _hull_data(spec, actor)
        self.hull = {p: ([tuple(k(x) for x in v) for v in hull[p]] if hull else
                         [(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
                     for p, (lo, hi) in self.bbox.items()}
        self.head_radius = float(self.bbox["head"][1][0])
        r = self.head_radius
        fore_end = float(self.bbox["left_forearm"][1][1])
        shin_end = float(self.bbox["left_shin"][1][1])
        # COCO landmark proxies: (part, point in the part's local frame). Joint centres are exact model joints;
        # wrist/ankle are the block ends (the model has no wrist/ankle joint); face points are on the head sphere
        # and are approximations of a real face, used with lower weight (docs/RECONSTRUCTION_SPEC.md §3).
        self.landmarks = {
            "nose": ("head", (0.0, 0.0, r)),
            "left_eye": ("head", (0.35 * r, 0.25 * r, 0.9 * r)), "right_eye": ("head", (-0.35 * r, 0.25 * r, 0.9 * r)),
            "left_ear": ("head", (r, 0.0, 0.0)), "right_ear": ("head", (-r, 0.0, 0.0)),
            "left_shoulder": ("left_upper_arm", (0.0, 0.0, 0.0)), "right_shoulder": ("right_upper_arm", (0.0, 0.0, 0.0)),
            "left_elbow": ("left_forearm", (0.0, 0.0, 0.0)), "right_elbow": ("right_forearm", (0.0, 0.0, 0.0)),
            "left_wrist": ("left_forearm", (0.0, fore_end, 0.0)), "right_wrist": ("right_forearm", (0.0, fore_end, 0.0)),
            "left_hip": ("left_thigh", (0.0, 0.0, 0.0)), "right_hip": ("right_thigh", (0.0, 0.0, 0.0)),
            "left_knee": ("left_shin", (0.0, 0.0, 0.0)), "right_knee": ("right_shin", (0.0, 0.0, 0.0)),
            "left_ankle": ("left_shin", (0.0, shin_end, 0.0)), "right_ankle": ("right_shin", (0.0, shin_end, 0.0)),
        }
        self.shin_end = shin_end

    # -------------------------------------------------------- poses

    def part_transforms(self, part_rot: dict, torso_loc=None) -> dict:
        """Part transforms in the character-root frame (exactly the builder's m[p])."""
        m = {}
        for p in PARTS:
            r = rotation(euler_xyz(part_rot.get(p, (0.0, 0.0, 0.0))))
            if p == "torso":
                loc = translation(torso_loc if torso_loc is not None else (0.0, 0.0, self.standing))
                m[p] = compose(compose(loc, rotation(REST_TORSO)), r)
            else:
                parent = PARENT[p]
                off = translation(self.offsets[p])
                rest = rotation(REST_LIMB_ON_TORSO) if p in LIMBS_ON_TORSO else IDENTITY
                m[p] = compose(compose(compose(m[parent], off), rest), r)
        return m

    def world_transforms(self, root_loc, root_rot_deg, part_rot: dict, torso_loc=None) -> dict:
        root = compose(translation(root_loc), rotation(euler_xyz(root_rot_deg)))
        return {p: compose(root, tf) for p, tf in self.part_transforms(part_rot, torso_loc).items()}

    def landmarks_world(self, world: dict) -> dict:
        return {name: apply(world[part], pt) for name, (part, pt) in self.landmarks.items()}

    def box_corners(self, world: dict, part: str):
        lo, hi = self.bbox[part]
        pts = [(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
        return [apply(world[part], p) for p in pts]

    def hull_points(self, world: dict, part: str):
        """World positions of the part's outline points (`hull`); like box_corners for the real geometry."""
        return [apply(world[part], p) for p in self.hull[part]]

    def lowest_point(self, world: dict) -> float:
        """Lowest world z of the leg blocks (feet) — for floor contact."""
        return min(min(c[2] for c in self.box_corners(world, p)) for p in ("left_shin", "right_shin"))


def model_for(spec: dict, ch: dict) -> Model:
    """The model of one plan character (or selected track): its template actor at its own `height_m`."""
    from .basemodel import character_scale
    return Model(spec, ch.get("template_actor") or "actor01", scale=character_scale(spec, ch.get("height_m")))


# (v0.7 R4.1-D) Where a person-keypoint detector marks hips, knees and ankles on real people, relative to the L2
# landmarks of the specification (thigh pivot, shin pivot, end of the shin = the sole; the figure has no feet).
# Measured on stored observations of three reference clips (one actor) and against the model geometry
# (_work/v07_r4_1/agent_landmarks/REPORT.md): ankle joint 0.83 of the shin's length from the knee, hip line 1.27 times
# the distance of the thigh pivots, knee 0.89 of the thigh's length from the hip (the knee value is derived from the
# thigh / shin ratio, not measured directly). Fractions of the parts' lengths, so they scale with the figure's height.
# EXPERIMENTAL: applied only with solver.landmark_mapping = "detector"; the specification's landmarks are the default.
DETECTOR_MAPPING = {"ankle_along_shin": 0.83, "hip_width_factor": 1.27, "knee_along_thigh": 0.89}


def detector_landmarks(model: Model) -> dict:
    """Landmarks {name: (part, offset in the part's frame)} with the detector mapping for hips, knees and ankles; the
    other landmarks unchanged. The model itself is not modified."""
    out = dict(model.landmarks)
    for side in ("left", "right"):
        thigh, shin = f"{side}_thigh", f"{side}_shin"
        part, off = model.landmarks[f"{side}_ankle"]
        out[f"{side}_ankle"] = (part, (off[0], off[1] * DETECTOR_MAPPING["ankle_along_shin"], off[2]))
        ko = model.offsets[shin]                                           # knee pivot in the thigh's frame
        f = DETECTOR_MAPPING["knee_along_thigh"]
        out[f"{side}_knee"] = (thigh, (ko[0] * f, ko[1] * f, ko[2] * f))
        hx = model.offsets[thigh][0]                                       # thigh pivot in the torso's frame
        # the thigh's own x axis points to the other side of the body (its rest frame is turned about its length)
        out[f"{side}_hip"] = (thigh, (-(DETECTOR_MAPPING["hip_width_factor"] - 1.0) * hx, 0.0, 0.0))
    return out


def shoulder_landmarks(model: Model, width_factor: float) -> dict:
    """(v0.7 R12-E, EXPERIMENTAL; solver.shoulder_width_factor) The shoulder keypoints compared with a point on the
    TORSO at the upper-arm pivot with its sideways offset scaled by `width_factor` (1.0 = the pivot itself, i.e. the
    specification's landmark). A detector's shoulder lies where the clavicle meets the arm, which on a person with
    narrower shoulders than L2 lies inside L2's pivot. Only the comparison point moves: no geometry, proportion,
    joint offset, eye or chest band of L2 changes."""
    out = dict(model.landmarks)
    for side in ("left", "right"):
        o = model.offsets[f"{side}_upper_arm"]                            # the pivot in the torso's frame
        out[f"{side}_shoulder"] = ("torso", (o[0] * width_factor, o[1], o[2]))
    return out


# ---------------------------------------------------------------- the builder's interpolation (identical)

def channel(keys, field):
    return [(k["frame"], k[field]) for k in keys if field in k and k[field] is not None]


def sample(points, frame, mode, default):
    if not points:
        return list(default)
    if frame <= points[0][0]:
        return list(points[0][1])
    if frame >= points[-1][0]:
        return list(points[-1][1])
    for (fa, va), (fb, vb) in zip(points, points[1:]):
        if fa <= frame <= fb:
            if mode == "CONSTANT":
                return list(va if frame < fb else vb)
            u = (frame - fa) / (fb - fa)
            if mode == "SMOOTH":
                u = u * u * (3.0 - 2.0 * u)
            return [a + (b - a) * u for a, b in zip(va, vb)]
    return list(points[-1][1])


def character_pose(ch: dict, frame: int, model: Model) -> dict:
    """World transforms of one normalised plan character (validate_plan output) on a Blender frame."""
    mode = ch["interpolation"]
    root_loc = sample(channel(ch["root_keys"], "location"), frame, mode, (0.0, 0.0, 0.0))
    root_rot = sample(channel(ch["root_keys"], "rotation_deg"), frame, mode, (0.0, 0.0, 0.0))
    part_rot = {p: sample(channel(ch["part_keys"].get(p, []), "rotation_deg"), frame, mode, (0.0, 0.0, 0.0))
                for p in PARTS}
    torso_loc = sample(channel(ch["part_keys"].get("torso", []), "location"), frame, mode,
                       (0.0, 0.0, model.standing))
    return model.world_transforms(root_loc, root_rot, part_rot, torso_loc)
