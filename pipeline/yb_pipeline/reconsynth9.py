"""(v0.8 R3B) Synthetic people for body direction, head direction, single frames and hands on the own body. The person seen by the
"detector" has human faces (drawn at random around an average one, never the template of headpose.py itself), a chosen shoulder and hip
line and human arms, so that nothing here is L2 looking at itself. No scene is made from a real task.

    SCENES          name -> scene for reconsynth41.generate(name, spec, scene=SCENES[name](), noise ...)
    truth(sc)       per frame: heading of the torso, world yaw / pitch / roll of the head
"""
from __future__ import annotations

import dataclasses
import math
import random

from . import headpose as HP
from . import kinematics as K
from . import posefit as PF
from . import reconsynth4 as S4
from . import reconsynth8 as S8
from . import reconsynth41 as S41

HIPS = 1.27                        # detected hip line against L2's hip joints (measured, kinematics.detector_landmarks)


def face(seed: int) -> dict:
    """A head's five points (m) in the axes of L2's head: size +-6 %, every point moved by 6 mm, ears up to 15 mm further back."""
    r = random.Random(f"face:{seed}")
    k, back = r.gauss(1.0, 0.06), r.uniform(0.0, 0.015)
    out = {}
    for side, mirror in (("left", 1.0), ("right", -1.0)):
        for part, (x, y, z) in (("eye", (0.032, 0.012, 0.080)), ("ear", (0.074, -0.014, -0.004 - back))):
            out[f"{side}_{part}"] = (mirror * k * x + r.gauss(0, 0.003), k * y + r.gauss(0, 0.004), k * z + r.gauss(0, 0.004))
    out["nose"] = (r.gauss(0, 0.004), k * -0.027 + r.gauss(0, 0.005), k * 0.103 + r.gauss(0, 0.006))
    return out


def person(model, *, seed: int = 1, hips: float = HIPS, **body):
    m = S8.subject(model, **body)
    for n, (x, y, z) in face(seed).items():
        m.landmarks[n] = ("head", (x, y, z + 0.02))
    for s in ("left", "right"):
        off = m.offsets[f"{s}_thigh"]
        m.landmarks[f"{s}_hip"] = ("torso", (off[0] * hips, off[1], off[2]))
    return m


def scene(fn, *, n=24, seed=1, body=None, cam=None, **extra) -> dict:
    sd = S41._scene(n, fn, yaw=0.0, raster=(1280, 720), cam=cam, **extra)
    base = sd["persons"]

    def persons(model_for):
        out = base(model_for)
        for p in out:
            p["subject"] = person(model_for(None), seed=seed, **(body or {}))
        return out
    sd["persons"] = persons
    return sd


def turn(yaw, head=0.0, pitch=0.0, arms=None):
    """fn(f) of `scene`: yaw, head (relative turn, + = to the own left as root yaw) and pitch (down +) as numbers or functions of the frame."""
    v = lambda q, f: q(f) if callable(q) else q

    def fn(f):
        d = dict(arms(f) if callable(arms) else arms or S8.REST)
        for k in ("left_upper_arm.x", "right_upper_arm.x"):
            d[k] = d.get(k, 0.0) + S8._sway(f, 1.5)
        return {**d, "yaw": v(yaw, f), "head.y": v(head, f), "head.x": v(pitch, f)}
    return fn


def ramp(a, b, f0, f1):
    return lambda f: a + (b - a) * S41._ease(min(1.0, max(0.0, (f - f0) / (f1 - f0))))


def _hips(period):
    return lambda f, kn: "missing" if kn in ("left_hip", "right_hip") and (f // period) % 2 == (kn == "left_hip") else None


def _back(f, kn):
    return "missing" if kn in ("nose", "left_eye", "right_eye") else None


def _pan(k):
    b = S4.BASE_CAMERA
    return [dataclasses.replace(b, rotation_deg=(b.rotation_deg[0], b.rotation_deg[1], b.rotation_deg[2] + 0.6 * (f - k / 2))) for f in range(k)]


SCENES = {
    "front": lambda: scene(turn(0.0), seed=1),
    "three_quarter": lambda: scene(turn(35.0), seed=2),
    "side": lambda: scene(turn(-80.0), seed=3),
    "back": lambda: scene(turn(170.0), seed=4, hide=_back),
    "still_body_turning_head": lambda: scene(turn(20.0, ramp(-45, 45, 4, 20)), seed=5, n=28),
    "turning_body_still_head": lambda: scene(turn(ramp(-40, 45, 4, 24), lambda f: -ramp(-40, 45, 4, 24)(f)), seed=6, n=28),
    "real_turn": lambda: scene(turn(ramp(-50, 60, 3, 25)), seed=7, n=28),
    "narrow_shoulders": lambda: scene(turn(25.0), seed=8, body={"shoulders": 0.85}),
    "broad_shoulders": lambda: scene(turn(-35.0), seed=9, body={"shoulders": 1.1}),
    "hips_come_and_go": lambda: scene(turn(30.0), seed=10, hide=_hips(4), body={"shoulders": 0.93}),
    "moving_camera": lambda: scene(turn(30.0), seed=11, cameras=_pan),
    "head_down": lambda: scene(turn(15.0, 20.0, 25.0), seed=12),
}


def truth(sc: dict, person_index: int = 0) -> dict:
    p = sc["truth"]["persons"][person_index]
    out = {}
    for f, x in enumerate(p["x"]):
        w = p["model"].world_transforms(*PF.to_pose(x, p.get("floor_z", 0.0)))
        t, h = w["torso"][0], w["head"][0]
        out[f] = {"heading": math.degrees(math.atan2(t[3], t[0])), "head": HP.world_angles(h)}
    return out


# ---------------------------------------------------------------- hands on the own body
ON_CHEST = ((0.13, -0.29, -0.03), (-0.20, 0.12, 0.115))           # the wrist lies about 5 cm over the chest: a hand resting on it
IN_FRONT = ((0.02, -0.17, 0.26), (-0.17, 0.07, 0.17))             # about the same place in the picture, 30 cm in front of it
HANG = S8.HANG


def reach_path(*points):
    """Right arm through (frame, arm) points, left arm at rest; directions are blended, with a swing round the body."""
    def fn(f):
        i = max((k for k, p in enumerate(points) if p[0] <= f), default=0)
        if i + 1 >= len(points):
            return S8._a(right=points[i][1])
        (f0, a), (f1, b) = points[i], points[i + 1]
        u = S41._ease((f - f0) / (f1 - f0))
        swing = 0.35 * math.sin(math.pi * u) if a != b else 0.0
        mix = lambda p, q: tuple(c / math.hypot(*p) * (1 - u) + d / math.hypot(*q) * u + (swing if k == 2 else 0.0) for k, (c, d) in enumerate(zip(p, q)))
        return S8._a(right=(mix(a[0], b[0]), mix(a[1], b[1])))
    return fn


SCENES.update({
    "hand_on_chest": lambda: scene(turn(20.0, arms=S8._a(right=ON_CHEST)), seed=21, n=30),
    "hand_to_chest_and_back": lambda: scene(turn(20.0, arms=reach_path((0, HANG), (6, HANG), (14, ON_CHEST), (32, ON_CHEST), (40, HANG), (47, HANG))), seed=22, n=48),
    "hand_before_chest": lambda: scene(turn(10.0, arms=S8._a(right=IN_FRONT)), seed=23, n=30),
    "hand_passes_chest": lambda: scene(turn(10.0, arms=reach_path((0, HANG), (4, HANG), (10, ((0.05, -0.2, 0.2), (-0.2, 0.1, 0.15))), (15, ((0.2, 0.0, 0.2), (0.1, 0.25, 0.1))), (29, ((0.2, 0.0, 0.2), (0.1, 0.25, 0.1))))), seed=24, n=30),
    "arms_hang": lambda: scene(turn(25.0), seed=25, n=30),
})


def palm_height(model, x, side="right", floor=0.0) -> tuple:
    """(height of the wrist over the front of the torso block, its x and y in the torso's axes), m."""
    w = model.world_transforms(*PF.to_pose(x, floor))
    part, p = model.landmarks[f"{side}_wrist"]
    q = K.apply(K.inverse(w["torso"]), K.apply(w[part], p))
    return q[2] - model.bbox["torso"][1][2], q[0], q[1]
