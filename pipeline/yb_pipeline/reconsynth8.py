"""(v0.8 R2) Synthetic people for self-collision and landmark-mapping work. Unlike reconsynth4 / 41, the person seen by the
"detector" need not have L2's proportions: `subject()` gives a figure with anthropometric arms (Drillis & Contini:
shoulder - elbow 0.186 H, elbow - wrist 0.146 H) or any shoulder width, so a fit of L2 meets the mismatch it meets on
people. Every true pose is free of self-penetration on L2 (checked by the tests). No scene is made from a real task.

    SCENES            name -> scene for reconsynth41.generate(name, spec, scene=...)
    POSES             known clean and known invalid L2 poses for the detector (no solve)
    evaluate(...)     limb directions in space against the truth, self-penetration, raw and mapped wrist errors
"""
from __future__ import annotations

import copy
import math

from . import kinematics as K
from . import landmarkmap as LMAP
from . import posefit as PF
from . import reconsynth4 as S4
from . import reconsynth41 as S41
from . import selfcollision as SC

UPPER = LMAP.UPPER_ARM_OF_HEIGHT
FORE = LMAP.FOREARM_OF_HEIGHT


def subject(model, *, upper: float | None = UPPER, fore: float | None = FORE, shoulders: float = 1.0):
    """A person's figure from L2: arm segments as shares of the height (None = L2's own), shoulder line x `shoulders`.
    The forearm block keeps at least a fist beyond the wrist. Only synthetic observations are made with it."""
    m = copy.copy(model)
    m.__dict__.pop("_self_rules", None)
    m.offsets, m.bbox, m.hull, m.landmarks = dict(model.offsets), dict(model.bbox), dict(model.hull), dict(model.landmarks)
    h = LMAP.figure_height(model)
    for s in ("left", "right"):
        ua, fa = f"{s}_upper_arm", f"{s}_forearm"
        o = model.offsets[ua]
        m.offsets[ua] = (o[0] * shoulders, o[1], o[2])
        lu = upper * h if upper else model.offsets[fa][1]
        ku = lu / model.offsets[fa][1]
        m.offsets[fa] = (0.0, lu, 0.0)
        lf = fore * h if fore else model.bbox[fa][1][1]
        kf = max(1.0, (lf + 0.04) / model.bbox[fa][1][1]) if fore else 1.0
        for p, k in ((ua, ku), (fa, kf)):
            m.bbox[p] = tuple((c[0], c[1] * k, c[2]) for c in model.bbox[p])
            m.hull[p] = [(c[0], c[1] * k, c[2]) for c in model.hull[p]]
        m.landmarks[f"{s}_wrist"] = (fa, (0.0, lf, 0.0))
    return m


def aim(side: str, upper, fore) -> dict:
    """Arm angles from two directions in the torso's frame (x = outward on either side, y = up, z = forward)."""
    s = 1.0 if side == "left" else -1.0

    def unit(v):
        n = math.sqrt(sum(c * c for c in v))
        return [c / n for c in v]
    y, d = unit((upper[0] * s, upper[1], upper[2])), unit((fore[0] * s, fore[1], fore[2]))
    c = sum(i * j for i, j in zip(y, d))
    perp = [d[i] - c * y[i] for i in range(3)]
    n = math.sqrt(sum(v * v for v in perp))
    z = unit(perp) if n > 1e-6 else unit([-y[2] * y[0], -y[2] * y[1], 1 - y[2] * y[2]])
    xa = (y[1] * z[2] - y[2] * z[1], y[2] * z[0] - y[0] * z[2], y[0] * z[1] - y[1] * z[0])
    r = (xa[0], y[0], z[0], xa[1], y[1], z[1], xa[2], y[2], z[2])
    ex, ey, ez = K.matrix_to_euler_xyz(K.mat3_mul(K.mat3_t(K.rotation(K.REST_LIMB_ON_TORSO)[0]), r))
    return {f"{side}_upper_arm.x": ex, f"{side}_upper_arm.y": ey, f"{side}_upper_arm.z": ez,
            f"{side}_forearm.x": math.degrees(math.atan2(n, c))}


HANG = ((0.21, -1.0, 0.02), (0.20, -1.0, 0.22))


def _a(left=HANG, right=HANG, **more) -> dict:
    return {**aim("left", *left), **aim("right", *right), **more}


REST = _a()
TOUCH = ((0.13, -0.19, 0.135), (-0.28, 0.10, 0.045))                      # the right forearm lies ON the chest
CHEST = _a(right=TOUCH)
OPEN = ((0.09, -0.21, 0.11), (-0.02, 0.25, 0.95))
GESTURE = _a(left=OPEN, right=OPEN)
CROSSED = _a(left=((0.07, -0.24, 0.17), (-0.94, -0.02, 0.10)), right=((0.08, -0.10, 0.21), (-0.94, 0.05, 0.08)))
LAP = {**_a(left=((0.09, -0.21, 0.09), (-0.22, -0.28, 0.93)), right=((0.09, -0.21, 0.09), (-0.22, -0.28, 0.93))),
       "left_thigh.x": 88, "right_thigh.x": 88, "left_shin.x": -88, "right_shin.x": -88}
SIDE = ((1.0, -0.15, 0.0), (1.0, -0.10, 0.12))
CAMERA = ((0.10, -0.10, 1.0), (0.0, 0.05, 1.0))
BEHIND = ((0.30, -0.85, -0.50), (0.05, -0.9, -0.55))
FORWARD_ELBOW = ((0.22, -1.0, -0.06), (0.02, 0.05, 1.0))


def _sway(f, amp=2.0):
    return amp * math.sin(2 * math.pi * f / 16)


def _hold(pose, amp=2.0):
    def fn(f):
        d = dict(pose)
        for k in ("left_upper_arm.x", "right_upper_arm.x"):
            d[k] = d.get(k, 0.0) + _sway(f, amp)
        return d
    return fn


def _to(a=4, b=12, **sides):
    """From the hanging arms to the given arm directions, moving the directions (not the Euler angles)."""
    def fn(f):
        u = S41._ease(min(1.0, max(0.0, (f - a) / (b - a))))
        out = {}
        for s, (up, fo) in sides.items():
            swing = 0.35 * math.sin(math.pi * u)                           # the elbow goes round the body, not through it
            out[s] = tuple(tuple(i / math.hypot(*h) * (1 - u) + j / math.hypot(*g) * u + (swing if k == 0 else 0.0)
                                 for k, (i, j) in enumerate(zip(h, g))) for h, g in zip(HANG, (up, fo)))
        return _a(**out)
    return fn


def _walk(f):
    p = math.sin(2 * math.pi * f / 14)
    arm = lambda q: ((0.23, -1.0, 0.38 * q), (0.20, -1.0, 0.38 * q + 0.30))
    return {**_a(left=arm(p), right=arm(-p)), "left_thigh.x": -20 * p, "right_thigh.x": 20 * p,
            "left_shin.x": -12 - 10 * max(0.0, p), "right_shin.x": -12 - 10 * max(0.0, -p)}


def _wave(f):
    u = 0.5 - 0.5 * math.cos(2 * math.pi * f / 8)
    return _a(right=((0.35, -0.8 + 0.9 * u, 0.25 + 0.5 * u), (0.25 - 0.2 * u, -0.6 + 1.6 * u, 0.5)))


def _weak_wrists(f, kn):
    return "weak" if kn.endswith("wrist") and f >= 4 else None


def scene(fn, *, n=16, yaw=30.0, body: dict | None = {}, **extra) -> dict:
    """body: arguments of `subject` (None = L2 itself)."""
    sd = S41._scene(n, fn, yaw=yaw, raster=(640, 360), **extra)
    base = sd["persons"]

    def persons(model_for):
        out = base(model_for)
        if body is not None:
            for p in out:
                p["subject"] = subject(model_for(None), **body)
        return out
    sd["persons"] = persons
    return sd


SCENES = {
    "arms_hanging": scene(_hold(REST)),
    "arms_sideways": scene(_hold(_a(left=SIDE, right=SIDE))),
    "reach_to_camera": scene(_to(left=CAMERA), yaw=5.0),
    "reach_behind": scene(_to(left=BEHIND)),
    "hand_on_chest": scene(_to(right=TOUCH)),
    "crossed_arms": scene(_hold(CROSSED, 1.0), yaw=10.0),
    "elbow_near_torso": scene(_to(left=FORWARD_ELBOW)),
    "open_gesture": scene(_to(left=OPEN, right=OPEN)),
    "narrow_shoulders": scene(_to(left=OPEN, right=OPEN), body={"shoulders": 0.86}),
    "wide_shoulders": scene(_to(left=OPEN, right=OPEN), body={"shoulders": 1.12}),
    "short_forearms": scene(_to(left=OPEN, right=OPEN), body={"fore": 0.132}),
    "long_forearms": scene(_to(left=OPEN, right=OPEN), body={"fore": 0.165}),
    "l2_proportions": scene(_to(left=OPEN, right=OPEN), body=None),
    "occluded_wrists": scene(_to(left=OPEN, right=OPEN), hide=_weak_wrists),
    "rapid_gesture": scene(_wave, n=24),
    "seated": scene(_hold(LAP, 1.0), posture="seated"),
    "walking": scene(_walk, n=20, posture="walking", ground=True),
}

# (name, posture, angles, expected penetrating pairs beyond the tolerance)
POSES = [
    ("hanging", "standing", REST, []), ("sideways", "standing", _a(left=SIDE, right=SIDE), []),
    ("overhead", "standing", _a(left=((0.12, 1.0, 0.0), (0.10, 1.0, 0.1)), right=((0.12, 1.0, 0.0), (0.10, 1.0, 0.1))), []),
    ("forward", "standing", _a(left=CAMERA, right=CAMERA), []),
    ("behind", "standing", _a(left=BEHIND), []), ("hand on chest", "standing", CHEST, []),
    ("crossed", "standing", CROSSED, []), ("gesture", "standing", GESTURE, []),
    ("elbow at 138", "standing", _a(left=((0.5, -0.5, 0.6), (-0.10, 0.95, -0.25))), []), ("seated", "seated", LAP, []),
    ("walking", "standing", _walk(3), []),
    ("arm straight down", "standing", _a(left=((0.0, -1.0, 0.0), (0.0, -1.0, 0.001))), [("left_upper_arm", "torso"), ("left_forearm", "torso"),
                                                              ("left_forearm", "left_thigh")]),
    ("forearm in chest", "standing", _a(left=((0.16, -1.0, 0.05), (-1.0, 0.1, 0.3))), [("left_forearm", "torso"), ("left_upper_arm", "torso")]),
    ("upper arm through the side", "standing", _a(left=((-0.3, -0.95, 0.0), (0.6, -0.6, 0.6))), [("left_upper_arm", "torso"), ("left_forearm", "torso")]),
    ("upper arm sweeps the chest", "standing", _a(left=((-0.75, -0.3, 0.55), (0.1, 0.4, 0.9))), [("left_upper_arm", "torso")]),
    ("hand through the head", "standing", _a(right=((0.75, 0.65, 0.1), (-0.95, 0.3, 0.0))), [("right_forearm", "head")]),
    ("arms cross through each other", "standing", _a(left=((0.15, -0.3, 0.95), (-0.85, 0.05, 0.4)), right=((0.15, -0.3, 0.95), (-0.85, 0.05, 0.4))),
     [("left_forearm", "right_forearm")]),
    ("folded past the joint", "standing", _a(left=((0.8, 0.0, 0.6), (-0.56, 0.35, -0.66))), [("left_forearm", "left_upper_arm")]),
    ("thighs cross", "standing", {**REST, "left_thigh.z": -5, "right_thigh.z": 5}, [("left_thigh", "right_thigh"), ("left_shin", "right_shin")]),
    ("thigh in the belly", "seated", {**LAP, **_a(left=SIDE, right=SIDE), "left_thigh.x": 130},
     [("left_thigh", "torso")]),
]


def pose_vector(model, posture: str, angles: dict) -> list:
    x = PF.neutral(posture, model)
    for k, v in angles.items():
        x[PF.INDEX[k]] = float(v)
    return x


def generate(name: str, spec: dict, **kw) -> dict:
    return S41.generate(name, spec, scene=SCENES[name], **kw)


def _dir(model, w, part, end):
    a, b = K.apply(w[part], (0.0, 0.0, 0.0)), K.apply(w[part], end)
    n = math.dist(a, b)
    return [(q - p) / n for p, q in zip(a, b)]


def _med(v, q=0.5):
    v = sorted(v)
    return round(v[int(q * (len(v) - 1) + 0.5)], 2) if v else None


def evaluate(result: dict, sc: dict, spec: dict) -> dict:
    """Arm directions in space (deg) and depth signs against the true pose, own-body depth (mm), image errors (‰ of the
    figure's height) of the physical arm end and of the mapped wrist point, on frames with a true detected wrist."""
    from .projection import project
    tr, ch = sc["truth"], result["characters"][0]
    p = tr["persons"][0]
    m, l2 = p["model"], K.Model(spec)
    share = (ch.get("landmark_mapping") or {}).get("wrist_share", 1.0)
    up, fo, raw, mapped, depth, sign, steps, elbow = [], [], [], [], [], 0, [], []
    prev = None
    for d in ch["per_frame"]:
        f = d["frame"]
        x = ch["_x"][f] if "_x" in ch else None
        ws, wt = l2.world_transforms(*PF.to_pose(x, 0.0)), m.world_transforms(*PF.to_pose(p["x"][f], 0.0))
        depth.append(1000 * max(SC.depths(l2, ws).values(), default=0.0))
        size = S41.figure_height_px(m, p["x"][f], tr["cameras"][f], tr["raster"], 0.0)
        cur = {}
        for s in ("left", "right"):
            for part, out in ((f"{s}_upper_arm", up), (f"{s}_forearm", fo)):
                a, b = _dir(l2, ws, part, (0, 1, 0)), _dir(m, wt, part, (0, 1, 0))
                g = math.degrees(math.acos(max(-1, min(1, sum(i * j for i, j in zip(a, b))))))
                out.append(g)
                cur[part] = a
            fa, le = f"{s}_forearm", l2.bbox[f"{s}_forearm"][1][1]
            pt = lambda mod, w, y: project(tr["cameras"][f], tr["raster"], [K.apply(w[fa], (0, y, 0))])[0][:2]
            t = pt(m, wt, m.landmarks[f"{s}_wrist"][1][1])
            raw.append(1000 * math.dist(pt(l2, ws, le), t) / size)
            mapped.append(1000 * math.dist(pt(l2, ws, le * share), t) / size)
            elbow.append(1000 * math.dist(pt(l2, ws, 0), pt(m, wt, 0)) / size)
        if prev:
            steps.append(max(math.degrees(math.acos(max(-1, min(1, sum(i * j for i, j in zip(prev[k], cur[k]))))))
                             for k in cur))
        prev = cur
    return {"wrist_share": share, "upper_arm_deg": [_med(up), _med(up, 0.9)], "forearm_deg": [_med(fo), _med(fo, 0.9)],
            "elbow_permille": _med(elbow), "arm_end_raw_permille": _med(raw), "wrist_mapped_permille": _med(mapped),
            "penetrating_frames": sum(1 for v in depth if v > 1000 * SC.TOLERANCE_M), "frames": len(depth),
            "max_depth_mm": round(max(depth), 1), "largest_step_deg": round(max(steps), 1) if steps else 0.0}
