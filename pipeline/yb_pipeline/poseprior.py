"""Posture templates, plausibility bounds and pose-plausibility assessment (v0.6). Pure Python.

Templates are reusable INITIALISATIONS and PRIORS for the 26 frame parameters of posefit (angles in the builder's
plan convention, degrees): a mean and a standard deviation per parameter plus a pelvis-height model. They express
"what a person in this posture usually looks like" and decide only what the image does not show: the solver uses a
template strongly for INFERRED regions (no visible evidence) and weakly for visible ones (docs/RECONSTRUCTION_SPEC.md
§12). Several variants of one posture (e.g. seated upright / reclined / forward) are initialisation HYPOTHESES.

Plausibility (`assess`) is measured on a solved pose, independent of the image:
    limit saturation    parameters on a hard joint limit (a straight elbow/knee hinge is normal, not counted)
    beyond comfort      parameters outside the comfortable range (still inside the hard limits)
    severe twist        torso/head/thigh twist beyond what people do without effort; combined neck + spine twist
    torso collapse      pelvis on its lower bound, extreme lean or side bend, head below the shoulders
    hyperflexion        elbows/knees bent past ~145 deg
    self intersection   knees overlapping or crossing through each other
    contacts            floor penetration, a standing foot floating, pelvis off a KNOWN seat
These are working assumptions about human motion of the 10-part model, not official requirements.
"""
from __future__ import annotations

import math

from . import kinematics as K
from . import posefit as PF

DEFAULT_SIGMA = 30.0

# comfortable ranges (deg): inside the hard limits of reconschema.DEFAULT_LIMITS; the soft barrier acts outside
COMFORT = {
    "torso.x": (-20, 45), "torso.y": (-35, 35), "torso.z": (-20, 20),
    "head.x": (-35, 45), "head.y": (-60, 60), "head.z": (-25, 25),
    "left_upper_arm.x": (-50, 165), "left_upper_arm.y": (-70, 70), "left_upper_arm.z": (-30, 160),
    "right_upper_arm.x": (-50, 165), "right_upper_arm.y": (-70, 70), "right_upper_arm.z": (-160, 30),
    "left_forearm.x": (0, 140), "right_forearm.x": (0, 140),
    "left_thigh.x": (-30, 115), "left_thigh.y": (-30, 30), "left_thigh.z": (-20, 45),
    "right_thigh.x": (-30, 115), "right_thigh.y": (-30, 30), "right_thigh.z": (-45, 20),
    "left_shin.x": (-140, 0), "right_shin.x": (-140, 0),
}
NECK_SPINE_TWIST = 70.0          # |torso.y + head.y| comfortable maximum (deg)
SEATED_PELVIS_NO_SEAT = (0.50, 0.10)   # ASSUMED pelvis height (m) with no known seat: typical seat 0.40-0.48 m + half a
                                       # thigh block (0.08); sigma wide because the true seat is unknown

_ARMS_DOWN = {"left_upper_arm.z": (8, 20), "right_upper_arm.z": (-8, 20), "left_upper_arm.x": (5, 25),
              "right_upper_arm.x": (5, 25), "left_upper_arm.y": (0, 25), "right_upper_arm.y": (0, 25),
              "left_forearm.x": (15, 25), "right_forearm.x": (15, 25)}
_HEAD = {"head.x": (0, 20), "head.y": (0, 30), "head.z": (0, 12)}
_STAND_LEGS = {"left_thigh.x": (0, 10), "right_thigh.x": (0, 10), "left_thigh.y": (0, 8), "right_thigh.y": (0, 8),
               "left_thigh.z": (3, 6), "right_thigh.z": (-3, 6), "left_shin.x": (-3, 8), "right_shin.x": (-3, 8)}
_TORSO_UP = {"torso.x": (0, 10), "torso.y": (0, 12), "torso.z": (0, 6)}


def _seated(torso_x, thigh_x, shin_x, pelvis):
    return {"posture": "seated",
            "params": {**_HEAD, **_ARMS_DOWN, "left_upper_arm.x": (20, 30), "right_upper_arm.x": (20, 30),
                       "left_forearm.x": (40, 30), "right_forearm.x": (40, 30),
                       "torso.x": (torso_x, 10), "torso.y": (0, 12), "torso.z": (0, 6),
                       "left_thigh.x": (thigh_x, 12), "right_thigh.x": (thigh_x, 12),
                       "left_thigh.y": (0, 8), "right_thigh.y": (0, 8),
                       "left_thigh.z": (6, 8), "right_thigh.z": (-6, 8),
                       "left_shin.x": (shin_x, 15), "right_shin.x": (shin_x, 15)},
            "pelvis": pelvis}


TEMPLATES = {
    "standing": {"posture": "standing", "params": {**_HEAD, **_ARMS_DOWN, **_TORSO_UP, **_STAND_LEGS},
                 "pelvis": ("standing", 0.0, 0.04)},
    "walking": {"posture": "walking", "params": {**_HEAD, **_ARMS_DOWN, **_TORSO_UP,
                                                 "left_thigh.x": (0, 22), "right_thigh.x": (0, 22),
                                                 "left_thigh.y": (0, 8), "right_thigh.y": (0, 8),
                                                 "left_thigh.z": (2, 6), "right_thigh.z": (-2, 6),
                                                 "left_shin.x": (-15, 20), "right_shin.x": (-15, 20)},
                "pelvis": ("standing", -0.02, 0.05)},
    "seated.upright": _seated(0, 90, -90, ("seat", 0.50, 0.10)),
    "seated.reclined": _seated(-15, 80, -75, ("seat", 0.47, 0.10)),
    "seated.forward": _seated(20, 95, -100, ("seat", 0.50, 0.10)),
    "leaning": {"posture": "standing", "params": {**_HEAD, **_ARMS_DOWN, **_STAND_LEGS, "torso.x": (18, 10),
                                                  "torso.y": (0, 12), "torso.z": (0, 8)},
                "pelvis": ("standing", -0.01, 0.04)},
    "turning.left": {"posture": "standing", "params": {**_HEAD, **_ARMS_DOWN, **_STAND_LEGS, "torso.x": (0, 10),
                                                       "torso.y": (25, 10), "torso.z": (0, 6), "head.y": (20, 25)},
                     "pelvis": ("standing", 0.0, 0.04)},
    "turning.right": {"posture": "standing", "params": {**_HEAD, **_ARMS_DOWN, **_STAND_LEGS, "torso.x": (0, 10),
                                                        "torso.y": (-25, 10), "torso.z": (0, 6), "head.y": (-20, 25)},
                      "pelvis": ("standing", 0.0, 0.04)},
    "reaching.left": {"posture": "standing", "params": {**_HEAD, **_ARMS_DOWN, **_TORSO_UP, **_STAND_LEGS,
                                                        "left_upper_arm.x": (75, 25), "left_upper_arm.z": (15, 25),
                                                        "left_forearm.x": (15, 20)},
                      "pelvis": ("standing", 0.0, 0.04)},
    "reaching.right": {"posture": "standing", "params": {**_HEAD, **_ARMS_DOWN, **_TORSO_UP, **_STAND_LEGS,
                                                         "right_upper_arm.x": (75, 25), "right_upper_arm.z": (-15, 25),
                                                         "right_forearm.x": (15, 20)},
                       "pelvis": ("standing", 0.0, 0.04)},
    "arm_gesture": {"posture": "standing", "params": {**_HEAD, **_TORSO_UP, **_STAND_LEGS,
                                                      "left_upper_arm.x": (30, 30), "left_upper_arm.z": (35, 25),
                                                      "left_upper_arm.y": (0, 30), "left_forearm.x": (80, 30),
                                                      "right_upper_arm.x": (30, 30), "right_upper_arm.z": (-35, 25),
                                                      "right_upper_arm.y": (0, 30), "right_forearm.x": (80, 30)},
                    "pelvis": ("standing", 0.0, 0.04)},
}
# posture -> template variants tried as initialisation hypotheses (first = default)
VARIANTS = {"standing": ("standing", "arm_gesture", "leaning"), "walking": ("walking",),
            "seated": ("seated.upright", "seated.reclined", "seated.forward"), "unknown": ("standing", "seated.upright")}
TEMPLATE_NAMES = tuple(TEMPLATES)


def template_for(posture: str, name: str | None = None) -> str:
    if name:
        if name not in TEMPLATES:
            raise KeyError(name)
        return name
    return VARIANTS.get(posture, ("standing",))[0]


def prior(name: str, model: K.Model, *, seat_height: float | None = None) -> tuple[list, list, tuple]:
    """(mean x, sigma per parameter (None for root x/y/yaw), pelvis (mean, sigma)) of a template.
    A known seat height sets the pelvis to the seat + half a thigh block; otherwise the template's ASSUMED value."""
    t = TEMPLATES[name]
    x = [0.0] * PF.N
    sig = [None] * 4 + [DEFAULT_SIGMA] * (PF.N - 4)
    for k, (m, s) in t["params"].items():
        if k in PF.INDEX:
            x[PF.INDEX[k]] = float(m)
            sig[PF.INDEX[k]] = float(s)
    kind, a, b = t["pelvis"]
    if kind == "standing":
        pel = (model.standing + a, b)
    elif seat_height is not None:
        lo, hi = model.bbox["left_thigh"]
        pel = (seat_height + (hi[2] - lo[2]) / 2.0, 0.03)
    else:
        pel = (a, b)
    x[3] = pel[0]
    sig[3] = pel[1]
    return x, sig, pel


def comfort_bounds(limits_lo, limits_hi) -> tuple[list, list]:
    """Comfort range per parameter, clipped into the hard limits (root parameters unbounded)."""
    lo, hi = [-1e9] * PF.N, [1e9] * PF.N
    for k, (a, b) in COMFORT.items():
        i = PF.INDEX[k]
        lo[i], hi[i] = max(a, limits_lo[i]), min(b, limits_hi[i])
    return lo, hi


# ---------------------------------------------------------------- plausibility

def assess(x, model: K.Model, lo, hi, *, posture: str, floor_z: float = 0.0, seat_height: float | None = None,
           standing: float | None = None) -> dict:
    """Plausibility of one solved pose. Returns score 0..1, label plausible|questionable|implausible, issues and
    per-component values. Independent of the image (fit quality is measured elsewhere)."""
    issues = []
    sat = []
    for i in range(4, PF.N):
        name = PF.NAMES[i]
        if lo[i] >= hi[i]:
            continue
        if name.split(".")[0] in PF.HINGES and abs(x[i]) < 0.5:
            continue
        if x[i] - lo[i] < 1.0 or hi[i] - x[i] < 1.0:
            sat.append(name)
    comfort = []
    for k, (a, b) in COMFORT.items():
        v = x[PF.INDEX[k]]
        if v < a - 5 or v > b + 5:
            comfort.append(f"{k}={v:.0f} (comfort {a}..{b})")
    tw = []
    ty, hy = x[PF.INDEX["torso.y"]], x[PF.INDEX["head.y"]]
    if abs(ty) > 45:
        tw.append(f"torso twist {ty:.0f}")
    if abs(hy) > 70:
        tw.append(f"head twist {hy:.0f}")
    if abs(ty + hy) > 90:
        tw.append(f"neck + spine twist {ty + hy:.0f}")
    for s in ("left", "right"):
        v = x[PF.INDEX[f"{s}_thigh.y"]]
        if abs(v) > 40:
            tw.append(f"{s} thigh twist {v:.0f}")
    collapse = []
    w = model.world_transforms(*PF.to_pose(x, floor_z))
    lm = model.landmarks_world(w)
    if 3 < len(lo) and x[3] - lo[3] < 0.005 and posture in ("seated", "unknown"):
        collapse.append(f"pelvis on its lower bound ({x[3]:.2f} m)")
    tx, tz = x[PF.INDEX["torso.x"]], x[PF.INDEX["torso.z"]]
    if tx < -25 or tx > 50:
        collapse.append(f"torso lean {tx:.0f}")
    if abs(tz) > 25:
        collapse.append(f"torso side bend {tz:.0f}")
    sh_z = (lm["left_shoulder"][2] + lm["right_shoulder"][2]) / 2
    if lm["nose"][2] < sh_z + 0.05:
        collapse.append("head at or below the shoulders")
    hyper = [f"{p} {x[PF.INDEX[p + '.x']]:.0f}" for p in ("left_forearm", "right_forearm")
             if x[PF.INDEX[p + ".x"]] > 145] + \
            [f"{p} {x[PF.INDEX[p + '.x']]:.0f}" for p in ("left_shin", "right_shin") if x[PF.INDEX[p + ".x"]] < -145]
    selfi = []
    root_inv = K.inverse(K.compose(K.translation((x[0], x[1], floor_z)), K.rotation(K.rot_z(math.radians(x[2])))))
    lk, rk = K.apply(root_inv, lm["left_knee"]), K.apply(root_inv, lm["right_knee"])
    if math.dist(lk, rk) < 0.12:
        selfi.append(f"knees {math.dist(lk, rk):.2f} m apart")
    if lk[0] - rk[0] < -0.05:                    # left is +X in the character frame
        selfi.append("legs cross through each other")
    contact = []
    low = model.lowest_point(w) - floor_z
    if low < -0.01:
        contact.append(f"foot {-low:.2f} m below the floor")
    if posture in ("standing", "walking") and low > 0.05:
        contact.append(f"lowest foot {low:.2f} m above the floor")
    if posture == "seated" and seat_height is not None:
        lo_, hi_ = model.bbox["left_thigh"]
        gap = x[3] - (hi_[2] - lo_[2]) / 2 - seat_height
        if abs(gap) > 0.05:
            contact.append(f"pelvis {gap:+.2f} m from the seat")
    pen = {"limit_saturation": min(0.3, 0.1 * len(sat)), "beyond_comfort": min(0.2, 0.05 * len(comfort)),
           "severe_twist": 0.25 if tw else 0.0, "torso_collapse": 0.35 if collapse else 0.0,
           "hyperflexion": 0.15 if hyper else 0.0, "self_intersection": 0.2 if selfi else 0.0,
           "contact": 0.2 if contact else 0.0}
    score = max(0.0, 1.0 - sum(pen.values()))
    for k, v in (("limit_saturation", sat), ("beyond_comfort", comfort), ("severe_twist", tw),
                 ("torso_collapse", collapse), ("hyperflexion", hyper), ("self_intersection", selfi),
                 ("contact", contact)):
        if v:
            issues.append({"kind": k, "detail": v})
    return {"score": round(score, 3), "label": label(score), "issues": issues,
            "penalties": {k: round(v, 3) for k, v in pen.items()}}


def label(score: float) -> str:
    return "plausible" if score >= 0.8 else "questionable" if score >= 0.5 else "implausible"


def sequence_summary(per_frame: list) -> dict:
    """Aggregate per-frame `plausibility` docs: label counts, mean score, issue counts, worst frames."""
    docs = [(d["frame"], d["plausibility"]) for d in per_frame if d.get("plausibility")]
    if not docs:
        return {"frames": 0}
    labels, kinds = {}, {}
    for _, p in docs:
        labels[p["label"]] = labels.get(p["label"], 0) + 1
        for i in p["issues"]:
            kinds[i["kind"]] = kinds.get(i["kind"], 0) + 1
    worst = sorted(docs, key=lambda t: t[1]["score"])[:5]
    return {"frames": len(docs), "mean_score": round(sum(p["score"] for _, p in docs) / len(docs), 3),
            "labels": labels, "issue_frames": kinds,
            "plausible_fraction": round(labels.get("plausible", 0) / len(docs), 3),
            "worst_frames": [{"frame": f, "score": p["score"], "issues": [i["kind"] for i in p["issues"]]}
                             for f, p in worst]}
