"""Synthetic ground-truth STABILITY scenes for v0.7 R4.1 (temporal stabilisation). Pure Python, no files.

R4 decides its limb recovery per key frame; on real clips that gave single-frame jumps (a knee toggling between its
limit and a deep bend on a small, far figure; a forearm jumping tens of degrees between two frames). These scenes
have exact truth per frame, so a jump of the solver can be told from a movement of the person:

    small_far_walk_*         a full figure walking with a gait cycle, about 150 px tall in a 1920x1080 picture,
                             keypoint noise in proportion to its size; `_person` variants mark hips and ankles where
                             a detector marks them on a real person (not on the figure's own landmarks); `_draft`
                             variants add draft constraints (assumed camera and floor, posture unknown)
    noisy_arm_at_rest_*      arms nearly still; elbow and wrist keypoints 2.5 x as noisy, a few confident outliers
    repeat_bend_*            three bend / straighten cycles of an arm; marching in place; squats
    occluded_then_back_*     elbow + wrist (knee + ankle) keypoints missing or weak for 9 frames of a smooth movement
    rapid_gesture_*          genuinely fast arm movements (25-35 deg per frame) that must NOT be smoothed away
    mirror_competition_*     a limb moving mostly in depth: near and far two-bone solutions look alike in 2D
    lower_body_missing_*     seen from the thighs / the waist up, arms moving; the unseen legs must not flail
    two_shots_independent    one document with two shot segments; pose, place and camera jump at the cut

The scenes reuse `reconsynth4` (documents, masks, constraints, the base evaluation) and replace its keypoints by their
own: noise is a fraction of the figure's height in the picture, per keypoint and frame it can be larger, displaced,
weak or missing. `evaluate` adds stability figures computed on ROTATIONS (the geodesic angle between a part's local
rotations on two consecutive frames), never on Euler parameters, for the solved sequence and for the truth.
Scene names describe the generated motion only; nothing here is a recording or tuned to one.
"""
from __future__ import annotations

import copy
import math
import random

from . import kinematics as K
from . import observations as obs
from . import posefit as PF
from . import reconschema as RSCH
from . import reconsynth4 as S4
from . import shots as SH
from .basemodel import PARTS
from .projection import Raster, project

# ---------------------------------------------------------------- thresholds of the stability figures

FALSE_JUMP_DEG = 25.0      # a part's solved step exceeds its true step by more than this
LOST_TRUE_DEG = 20.0       # a true step larger than this ...
LOST_RATIO = 0.5           # ... of which the solution shows less than this share
STUCK_AWAY_DEG = 15.0      # a hinge on its limit while the truth is farther than this from that limit
LIMIT_TOL_DEG = 0.5
UNSEEN_STEP_DEG = 10.0     # an unseen part (truth: still) turning more than this between two frames
DEFAULT_HINGE_LIMITS = {"left_forearm": (0.0, 150.0), "right_forearm": (0.0, 150.0),
                        "left_shin": (-150.0, 0.0), "right_shin": (-150.0, 0.0)}

NOISE_FRAC = 0.01          # keypoint noise (sigma) as a fraction of the figure's height in the picture
PERSON_LANDMARKS = {"ankle_up": 0.04, "hip_down": 0.035}     # fractions of the body height, along the limb
CUT_CUE = {"state": "unknown", "reason": "too few consistent background correspondences", "confidence": 0.0,
           "cut_candidate": True, "hist_l1": 0.9, "mean_abs_diff": 0.4, "inliers": 0, "matches": 0,
           "background_fraction": 0.5, "phase_shift_px": [0.0, 0.0]}
SHOT_SETTINGS = {"cut_correlation": 0.6, "cut_drop": 0.3, "window": 5, "min_contrast": 4.0, "width": 160,
                 "max_shift": 24}
OFF_STAGE = (0.0, -500.0)  # behind every camera: a person placed here is not in the picture (no detection, no row)

_arm, _other, pose, look = S4._arm, S4._other, S4.pose, S4.look
ROOT, YAW = S4.ARM_ROOT, S4.ARM_YAW


# ---------------------------------------------------------------- scene construction

def _ground(model, x):
    """Lower (or raise) the pelvis so that the lowest foot stands on the floor."""
    x[3] = model.standing
    low = model.lowest_point(model.world_transforms(*PF.to_pose(x, 0.0)))
    x[3] = model.standing - low
    return x


def _xs(model, n, fn, *, posture, root, yaw, ground):
    xs = []
    for f in range(n):
        d = fn(f)
        parts = {k: v for k, v in d.items() if k not in ("root", "yaw")}
        x = pose(model, posture, d.get("root", root), d.get("yaw", yaw), parts)
        xs.append(_ground(model, x) if ground else x)
    return xs


def _scene(n, fn, *, posture="standing", root=ROOT, yaw=YAW, cam=None, ground=False, note="", evaluate=None,
           declared=None, **extra):
    """One figure. fn(frame) -> {parameter name: value, "root"?: (x, y), "yaw"?: deg}.
    extra (all optional): raster (w, h); noise_frac; kp_noise(f, keypoint) -> factor; outliers [(frame, keypoint,
    du, dv)] in fractions of the figure's height; hide(f, keypoint) -> None | "missing" | "weak";
    person_landmarks {ankle_up, hip_down}; assumed_camera, floor_status (as in reconsynth4). `declared` = the
    posture the constraints state, as an assumption (default: the true posture, confirmed)."""
    def persons(model_for):
        p = {"posture": posture, "x": _xs(model_for(None), n, fn, posture=posture, root=root, yaw=yaw, ground=ground)}
        if declared:
            p.update(declared=declared, posture_status="assumed")
        return [p]
    sd = {"frames": n, "persons": persons, "note": note, "eval": {"kind": "stability", **(evaluate or {})}, **extra}
    if cam is not None:
        sd["cameras"] = lambda k: [cam] * k
    return sd


def _cyc(f, period, shift=0.0):
    """0 .. 1 .. 0 over one period (raised cosine); 0 at f = shift."""
    return 0.5 - 0.5 * math.cos(2 * math.pi * (f - shift) / period)


def _ease(u):
    u = min(1.0, max(0.0, u))
    return u * u * (3.0 - 2.0 * u)


# ---- small_far_walk

FAR_RASTER = (1920, 1080)
FAR_CAMERA = look(14.0, 1.4, 0.9, lens=24.0)       # a 1.70 m figure is about 140-160 px tall
FAR_ASSUMED = look(14.0, 1.9, 1.0, lens=24.0)      # what draft constraints might say: half a metre too high
GAIT_FRAMES = 24                                   # one gait cycle (two steps) per second at 24 fps
GAIT_STRIDE_M = 1.25


def _bump(phase, centre, width):
    d = (phase - centre + 0.5) % 1.0 - 0.5
    return math.exp(-0.5 * (d / width) ** 2)


def gait(phase):
    """Leg and arm angles of one side at `phase` of its gait cycle (0 = heel strike, about 0.6 = toe off):
    (thigh.x, shin.x, upper_arm.x, forearm.x). The knee bends 18 deg in early stance and 60 deg in mid swing."""
    c = math.cos(2 * math.pi * phase)
    thigh = 8.0 + 22.0 * c
    knee = 4.0 + 14.0 * _bump(phase, 0.13, 0.07) + 56.0 * _bump(phase, 0.72, 0.085)
    return thigh, -knee, 2.0 - 16.0 * c, 20.0 - 8.0 * c


def _walk(heading, start):
    """Walks straight in the direction it faces (`heading` = root yaw; yaw 0 faces -y, yaw 90 faces +x)."""
    dx, dy = math.sin(math.radians(heading)), -math.cos(math.radians(heading))

    def fn(f):
        ph = f / GAIT_FRAMES
        d = {"torso.x": 4.0, "yaw": heading,
             "root": (start[0] + dx * GAIT_STRIDE_M * ph, start[1] + dy * GAIT_STRIDE_M * ph)}
        for side, p in (("left", ph), ("right", ph + 0.5)):
            th, sh, ua, fa = gait(p % 1.0)
            d[f"{side}_thigh.x"], d[f"{side}_shin.x"] = th, sh
            d[f"{side}_upper_arm.x"], d[f"{side}_forearm.x"] = ua, fa
        return d
    return fn


def _walk_scene(heading, start, *, person=False, assumed=False, noise=0.015, note=""):
    """`assumed`: the constraints are a draft, as for a clip nobody has measured: an assumed camera that is not the
    true one, an assumed floor and the posture `unknown`."""
    draft = dict(assumed_camera=FAR_ASSUMED, floor_status="assumed", declared="unknown") if assumed else {}
    return _scene(48, _walk(heading, start), posture="walking", cam=FAR_CAMERA, ground=True, raster=FAR_RASTER,
                  noise_frac=noise, person_landmarks=dict(PERSON_LANDMARKS) if person else None, note=note, **draft,
                  evaluate={"focus": ["left_shin", "right_shin", "left_forearm", "right_forearm"]})


# ---- noisy_arm_at_rest

def _rest(side, bend):
    def fn(f):
        s = math.sin(f / 5.0)
        return {**_arm(side, ux=5.0 + 1.5 * s, uz=-8.0, fx=bend + 1.5 * s),
                **_arm(_other(side), ux=4.0, uz=-8.0, fx=15.0)}
    return fn


def _rest_scene(side, bend, note):
    arm = (f"{side}_elbow", f"{side}_wrist")
    return _scene(32, _rest(side, bend), yaw=20.0 if side == "right" else -20.0, note=note,
                  kp_noise=lambda f, kn: 2.5 if kn in arm else 1.0,
                  outliers=[(8, arm[1], 0.10, -0.06), (13, arm[1], -0.08, -0.09), (20, arm[0], 0.07, 0.03),
                            (27, arm[1], 0.09, 0.05)],
                  evaluate={"focus": [f"{side}_upper_arm", f"{side}_forearm"]})


# ---- repeat_bend

def _bend_arm(side):
    def fn(f):
        c = _cyc(f, 16)
        return {**_arm(side, ux=10.0 + 30.0 * c, fx=100.0 * c), f"{_other(side)}_forearm.x": 20.0}
    return fn


def _march(f):
    """Marching in place: the left knee is lifted on frames 0-7 of every 16, the right on frames 8-15."""
    t = f % 16
    lift = {"left": math.sin(math.pi * t / 8) ** 2 if t < 8 else 0.0,
            "right": math.sin(math.pi * (t - 8) / 8) ** 2 if t >= 8 else 0.0}
    d = {}
    for side in ("left", "right"):
        d[f"{side}_thigh.x"], d[f"{side}_shin.x"] = 45.0 * lift[side], -60.0 * lift[side]
        d.update(_arm(side, ux=25.0 * lift[_other(side)], fx=20.0 + 30.0 * lift[_other(side)]))
    return d


def _squat(f):
    c = _cyc(f, 16)
    d = {"torso.x": 22.0 * c}
    for side in ("left", "right"):
        d[f"{side}_thigh.x"], d[f"{side}_shin.x"] = 45.0 * c, -90.0 * c
        d.update(_arm(side, ux=10.0 + 50.0 * c, fx=15.0 + 15.0 * c))
    return d


# ---- occluded_then_back

HIDDEN = (14, 22)          # frames first..last (9 frames) on which the limb's middle and end keypoints are not seen


def _hide(names, how, span=HIDDEN):
    return lambda f, kn: how if span[0] <= f <= span[1] and kn in names else None


def _reach(side):
    """A slow reach forward and back: the upper arm rises to 70 deg while the elbow bends to 90 deg and opens."""
    def fn(f):
        c = _cyc(f, 36)
        return {**_arm(side, ux=5.0 + 65.0 * c, fx=15.0 + 75.0 * _cyc(f, 24)), f"{_other(side)}_forearm.x": 20.0}
    return fn


def _knee_lift(side):
    def fn(f):
        c = _cyc(f, 36)
        return {f"{side}_thigh.x": 65.0 * c, f"{side}_shin.x": -95.0 * _cyc(f, 30),
                "left_forearm.x": 20.0, "right_forearm.x": 20.0}
    return fn


# ---- rapid_gesture

def _snap(side):
    """Forearm 0 -> 110 deg in 4 frames (27.5 deg per frame), held, back in 4 frames; twice, upper arm still."""
    def fn(f):
        t = f % 14
        fx = 110.0 * (min(max(t - 2, 0), 4) / 4.0) if t < 9 else 110.0 * (1.0 - min(max(t - 9, 0), 4) / 4.0)
        return {**_arm(side, ux=12.0, fx=fx), f"{_other(side)}_forearm.x": 20.0}
    return fn


def _wave(side):
    """The upper arm held out to the side, the forearm up; it waves by turning about the upper arm (+-40 deg,
    8 frames per wave: up to 31 deg per frame)."""
    def fn(f):
        tw = 40.0 * math.sin(2 * math.pi * f / 8) if 4 <= f < 28 else 0.0
        return {**_arm(side, ux=0.0, uy=tw, uz=-80.0, fx=95.0), f"{_other(side)}_forearm.x": 20.0}
    return fn


def _punch(side):
    """Guard (elbow 130 deg) -> arm stretched forward in 4 frames (elbow 31 deg per frame), held, back in 5; twice."""
    def fn(f):
        t = f % 16
        u = min(max(t - 2, 0), 4) / 4.0 if t < 9 else 1.0 - min(max(t - 9, 0), 5) / 5.0
        return {**_arm(side, ux=20.0 + 65.0 * u, fx=130.0 - 125.0 * u), **_arm(_other(side), ux=20.0, fx=120.0)}
    return fn


# ---- mirror_competition

LEVEL_CAMERA = look(4.5, 1.30, 1.15)               # almost level, at shoulder height: depth is weakly seen


def _depth_arm(side):
    """The upper arm swings forward 6..50 deg (towards the camera) with the elbow 30..60 deg: the limb stays in
    front of the body, and the solution with the arm behind it shows nearly the same picture."""
    def fn(f):
        c = _cyc(f, 20)
        return {**_arm(side, ux=6.0 + 44.0 * c, fx=30.0 + 30.0 * _cyc(f, 20, 3)), f"{_other(side)}_forearm.x": 20.0}
    return fn


def _depth_leg(side):
    def fn(f):
        c = _cyc(f, 20)
        return {f"{side}_thigh.x": 8.0 + 42.0 * c, f"{side}_shin.x": -(15.0 + 45.0 * _cyc(f, 20, 3)),
                "left_forearm.x": 20.0, "right_forearm.x": 20.0}
    return fn


# ---- lower_body_missing

def _upper_only(f):
    c = _cyc(f, 16)
    return {**_arm("right", ux=15.0 + 25.0 * c, fx=20.0 + 80.0 * c),
            **_arm("left", ux=10.0, uz=-10.0 - 50.0 * _cyc(f, 32), fx=25.0 + 20.0 * _cyc(f, 32))}


LEGS = ["left_thigh", "left_shin", "right_thigh", "right_shin"]


# ---- two_shots_independent

CUT = 12                                           # shot A = frames 0..11, shot B = frames 12..27
SHOT_B_CAMERA = look(3.6, 1.2, 1.0)


def _two_shots(variant_a: int = 0):
    """Shot A: a figure on the left, its right arm bending. Shot B (another camera): a figure elsewhere, turned the
    other way, half squatting with the left arm raised. `variant_a` = 1 gives another shot A (shot B identical)."""
    n = CUT + 16

    def shot_a(f):
        c = _cyc(f, 12)
        if variant_a:
            return {**_arm("left", ux=60.0, fx=30.0 + 60.0 * c), "right_forearm.x": 10.0, "torso.x": 10.0}
        return {**_arm("right", ux=15.0 + 20.0 * c, fx=30.0 + 60.0 * c), "left_forearm.x": 20.0}

    def shot_b(f):
        c = _cyc(f - CUT, 16)
        d = {"torso.x": 12.0, **_arm("left", ux=120.0 - 30.0 * c, fx=40.0 + 40.0 * c), **_arm("right", ux=5.0, fx=70.0)}
        for side in ("left", "right"):
            d[f"{side}_thigh.x"], d[f"{side}_shin.x"] = 35.0, -70.0
        return d

    def persons(model_for):
        m = model_for(None)
        off = pose(m, "standing", OFF_STAGE, 0.0)
        a = _xs(m, CUT, shot_a, posture="standing", root=(0.5, 0.2) if variant_a else (-0.6, 0.6),
                yaw=-40.0 if variant_a else 30.0, ground=False)
        b = [_ground(m, pose(m, "standing", (0.5, 1.2), -25.0, shot_b(f))) for f in range(CUT, n)]
        return [{"posture": "standing", "x": a + [list(off) for _ in range(n - CUT)]},
                {"posture": "standing", "x": [list(off) for _ in range(CUT)] + b}]
    return {"frames": n, "persons": persons, "cut": CUT,
            "cameras": lambda k: [S4.BASE_CAMERA] * CUT + [SHOT_B_CAMERA] * (k - CUT),
            "note": "two shots in one document: pose, place and camera jump at the cut (frame 12)",
            "eval": {"kind": "stability", "shots": True}}


def _lr(prefix, make, note):
    return {f"{prefix}_right": make("right", note), f"{prefix}_left": make("left", "mirror: " + note)}


SCENES = {
    "small_far_walk_side": _walk_scene(90.0, (-1.3, 0.0), note="walks across the picture, 2 gait cycles, ~150 px tall"),
    "small_far_walk_oblique": _walk_scene(35.0, (-0.7, 1.0), note="walks towards the camera at 35 deg, ~150 px tall"),
    "small_far_walk_side_person": _walk_scene(90.0, (-1.3, 0.0), person=True,
                                              note="as _side; hips and ankles marked where a detector marks a person"),
    "small_far_walk_oblique_person": _walk_scene(35.0, (-0.7, 1.0), person=True,
                                                 note="as _oblique; hips and ankles marked as on a person"),
    "small_far_walk_oblique_noisy": _walk_scene(35.0, (-0.7, 1.0), noise=0.025,
                                                note="as _oblique with keypoint noise of 2.5 % of the figure's height"),
    "small_far_walk_side_draft": _walk_scene(90.0, (-1.3, 0.0), person=True, assumed=True,
                                             note="as _side_person; assumed camera (0.5 m too high) and floor, posture unknown"),
    "small_far_walk_oblique_draft": _walk_scene(35.0, (-0.7, 1.0), person=True, assumed=True,
                                                note="as _oblique_person; assumed camera and floor, posture unknown"),
    "noisy_arm_at_rest_right": _rest_scene("right", 12.0, "arm at rest (elbow 12 deg); noisy elbow / wrist, 4 outliers"),
    "noisy_arm_at_rest_left": _rest_scene("left", 6.0, "arm at rest (elbow 6 deg, near its limit); noisy, 4 outliers"),
    **_lr("repeat_bend_arm", lambda s, nt: _scene(48, _bend_arm(s), note=nt,
                                                  evaluate={"focus": [f"{s}_upper_arm", f"{s}_forearm"]}),
          "three bend / straighten cycles of 16 frames (elbow 0..100 deg, up to 20 deg per frame)"),
    "repeat_bend_knee_march": _scene(48, _march, yaw=40.0, note="marching in place, three knee lifts per leg",
                                     evaluate={"focus": LEGS}),
    "repeat_bend_knee_squat": _scene(48, _squat, yaw=60.0, ground=True, note="three squats (knees 0..90 deg)",
                                     evaluate={"focus": LEGS}),
    "occluded_then_back_arm_right": _scene(
        36, _reach("right"), hide=_hide(("right_elbow", "right_wrist"), "missing"),
        note="slow reach; elbow and wrist keypoints missing on frames 14-22",
        evaluate={"focus": ["right_upper_arm", "right_forearm"], "unobserved": list(range(HIDDEN[0], HIDDEN[1] + 1))}),
    "occluded_then_back_arm_left": _scene(
        36, _reach("left"), hide=_hide(("left_elbow", "left_wrist"), "weak"),
        note="slow reach; elbow and wrist are weak, scattered guesses on frames 14-22",
        evaluate={"focus": ["left_upper_arm", "left_forearm"], "unobserved": list(range(HIDDEN[0], HIDDEN[1] + 1))}),
    "occluded_then_back_leg_right": _scene(
        36, _knee_lift("right"), yaw=40.0, hide=_hide(("right_knee", "right_ankle"), "missing"),
        note="slow knee lift; knee and ankle keypoints missing on frames 14-22",
        evaluate={"focus": ["right_thigh", "right_shin"], "unobserved": list(range(HIDDEN[0], HIDDEN[1] + 1))}),
    "occluded_then_back_leg_left": _scene(
        36, _knee_lift("left"), yaw=-40.0, hide=_hide(("left_knee", "left_ankle"), "weak"),
        note="slow knee lift; knee and ankle are weak, scattered guesses on frames 14-22",
        evaluate={"focus": ["left_thigh", "left_shin"], "unobserved": list(range(HIDDEN[0], HIDDEN[1] + 1))}),
    **_lr("rapid_gesture_snap", lambda s, nt: _scene(28, _snap(s), yaw=55.0 if s == "right" else -55.0, note=nt,
                                                     evaluate={"focus": [f"{s}_forearm"]}),
          "forearm 0 -> 110 deg in 4 frames and back, twice (27.5 deg per frame)"),
    "rapid_gesture_wave_left": _scene(32, _wave("left"), note="waving: +-40 deg about the upper arm, 31 deg per frame",
                                      evaluate={"focus": ["left_upper_arm", "left_forearm"]}),
    "rapid_gesture_punch_right": _scene(32, _punch("right"), yaw=60.0,
                                        note="guard -> stretched forward in 4 frames (elbow 31 deg per frame), twice",
                                        evaluate={"focus": ["right_upper_arm", "right_forearm"]}),
    **_lr("mirror_competition_arm", lambda s, nt: _scene(32, _depth_arm(s), yaw=0.0, cam=LEVEL_CAMERA, note=nt,
                                                         evaluate={"focus": [f"{s}_upper_arm", f"{s}_forearm"]}),
          "arm swinging towards the camera (6..50 deg) with a bent elbow; it never goes behind the body"),
    "mirror_competition_leg_right": _scene(32, _depth_leg("right"), yaw=0.0, cam=LEVEL_CAMERA,
                                           note="thigh swinging towards the camera (8..50 deg), knee bent 15..60 deg",
                                           evaluate={"focus": ["right_thigh", "right_shin"]}),
    "mirror_competition_leg_left": _scene(32, _depth_leg("left"), yaw=0.0, cam=LEVEL_CAMERA,
                                          note="mirror of mirror_competition_leg_right",
                                          evaluate={"focus": ["left_thigh", "left_shin"]}),
    "lower_body_missing_thighs": _scene(32, _upper_only, root=(0.0, 0.0), yaw=15.0, cam=look(1.7, 1.45, 1.30),
                                        note="seen from the thighs up, both arms moving; knees and feet never in view",
                                        evaluate={"unseen": LEGS}),
    "lower_body_missing_waist": _scene(32, _upper_only, root=(0.0, 0.0), yaw=-20.0, cam=look(1.45, 1.5, 1.42),
                                       note="seen from the waist up, both arms moving; hips and legs never in view",
                                       evaluate={"unseen": LEGS}),
    "two_shots_independent": _two_shots(),
}
KINDS = ("small_far_walk", "noisy_arm_at_rest", "repeat_bend", "occluded_then_back", "rapid_gesture",
         "mirror_competition", "lower_body_missing", "two_shots_independent")


def kind_of(name: str) -> str:
    return next(k for k in KINDS if name.startswith(k))


# ---------------------------------------------------------------- generation

def _person_points(model, landmarks):
    """COCO keypoint -> (part, local point): the figure's own landmarks, or, with `landmarks` = {ankle_up,
    hip_down} (fractions of the body height), ankles above the sole and hips below the hip joint along the limb."""
    pts = dict(model.landmarks)
    if landmarks:
        height = figure_height(model)
        for side in ("left", "right"):
            pts[f"{side}_ankle"] = (f"{side}_shin", (0.0, model.shin_end - landmarks.get("ankle_up", 0.0) * height, 0.0))
            pts[f"{side}_hip"] = (f"{side}_thigh", (0.0, landmarks.get("hip_down", 0.0) * height, 0.0))
    return pts


def figure_height(model) -> float:
    """Height (m) of the standing figure: floor to the top of the head."""
    w = model.world_transforms(*PF.to_pose(PF.neutral("standing", model), 0.0))
    points = getattr(model, "hull_points", None) or model.box_corners        # a solver before R4 has the box only
    return max(p[2] for p in points(w, "head"))


def figure_height_px(model, x, cam, raster, floor=0.0) -> float:
    """Height in the picture of a figure of the model's standing height at the person's place."""
    a, b = project(cam, raster, [(x[0], x[1], floor), (x[0], x[1], floor + figure_height(model))])
    return math.hypot(a[0] - b[0], a[1] - b[1])


def generate(name: str, spec: dict, *, noise_px: float | None = None, seed: int = 0, width: int | None = None,
             height: int | None = None, scene: dict | None = None, noise_scale: float = 1.0,
             person_landmarks=None, variant: int = 0) -> dict:
    """Observations, masks, constraints and truth of one scene, in the shape of `reconsynth4.generate`.

    Keypoint noise: by default the scene's own (`noise_frac`, default 1 % of the figure's height in the picture,
    times the scene's per-keypoint factors), times `noise_scale`; `noise_px` (a number) replaces the scene's
    fraction by that many pixels in the scene's raster; 0 gives exact keypoints (outliers and hidden keypoints of a
    scene stay). `width` / `height` replace the scene's raster (default 320x180; the far scenes 1920x1080).
    `person_landmarks`: None = the scene's own, False = the figure's landmarks, or {ankle_up, hip_down}.
    `variant` (two_shots_independent only): 1 = another shot A with the same shot B.
    For a scene of two shots `constraints` is a `yb.reconstruction-shot-constraints/1` document; `shot_work` gives
    what to solve per shot for every scene."""
    if scene is None:
        scene = _two_shots(variant) if name == "two_shots_independent" and variant else SCENES[name]
    sd = scene
    w, h = sd.get("raster") or (320, 180)
    w, h = width or w, height or h
    sc = S4.generate(name, spec, noise_px=0.0, seed=seed, width=w, height=h, scene=sd)
    truth, doc = sc["truth"], sc["observations"]
    raster: Raster = truth["raster"]
    lmk = sd.get("person_landmarks") if person_landmarks is None else (person_landmarks or None)
    outliers = {(f, kn): (du, dv) for f, kn, du, dv in sd.get("outliers") or []}
    frac = float(sd.get("noise_frac", NOISE_FRAC))
    for t in doc["tracks"]:
        i = int(t["track_id"][1:]) - 1
        p = truth["persons"][i]
        pts = _person_points(p["model"], lmk)
        rnd = random.Random(f"r41:{name}:{seed}:{t['track_id']}")
        for row in t["observations"]:
            f = row["frame"]
            cam = truth["cameras"][f]
            x = p["x"][f]
            world = p["model"].world_transforms(*PF.to_pose(x, p.get("floor_z", 0.0)))
            size = figure_height_px(p["model"], x, cam, raster, p.get("floor_z", 0.0))
            base = (frac * size if noise_px is None else float(noise_px)) * noise_scale
            kps = {}
            for kn in obs.COCO_KEYPOINTS:
                part, pt = pts[kn]
                u, v, d = project(cam, raster, [K.apply(world[part], pt)])[0]
                # the same number of random draws for every keypoint, whatever happens to it
                gu, gv, score = rnd.gauss(0, 1), rnd.gauss(0, 1), round(rnd.uniform(6.0, 14.0), 4)
                su, sv, weak = rnd.gauss(0, 1), rnd.gauss(0, 1), round(rnd.uniform(-3.0, 1.0), 4)
                sigma = base * (sd["kp_noise"](f, kn) if sd.get("kp_noise") else 1.0)
                u, v = u + gu * sigma, v + gv * sigma
                if (f, kn) in outliers:
                    u, v = u + outliers[(f, kn)][0] * size, v + outliers[(f, kn)][1] * size
                how = sd["hide"](f, kn) if sd.get("hide") else None
                if how == "missing" or not (0 <= u < w and 0 <= v < h) or d <= 0:
                    kps[kn] = {"status": "unavailable", "score": None, "px": None, "norm": None}
                elif how == "weak":
                    S4._put(kps, kn, u + su * 0.10 * size, v + sv * 0.10 * size, "low_confidence", weak, w, h)
                else:
                    S4._put(kps, kn, u, v, "detected", score, w, h)
            row["keypoints"] = kps
    doc["run_id"] = f"obs-synthetic-r41-{name}"
    doc["provenance"] = {"synthetic": name, "noise_px": noise_px, "noise_scale": noise_scale, "seed": seed,
                         "generator": "reconsynth41", "variant": variant,
                         "noise_fraction_of_figure_height": frac if noise_px is None else None,
                         "person_landmarks": lmk}
    sc["constraints"]["observations"]["run_id"] = doc["run_id"]
    truth["person_landmarks"] = lmk
    if sd.get("cut"):
        _two_shot_document(sc, sd["cut"])
    return sc


def _two_shot_document(sc, cut):
    """Turn the one-shot document of a scene whose persons change at `cut` into a two-shot document: the cut cue on
    the first frame of shot B, the `segments` block from the pipeline's own shots.resolve, a segment per track, and
    shot constraints with each shot's own camera."""
    doc = sc["observations"]
    n = doc["source"]["frame_count"]
    for fr in doc["frames"]:
        if fr["frame"] == cut:
            fr["camera"] = dict(CUT_CUE)
    blk = SH.resolve(frame_count=n, analysed=list(range(n)),
                     worker_cues={fr["frame"]: fr.get("camera") or {} for fr in doc["frames"]}, steps=None,
                     prm=dict(SHOT_SETTINGS), manual=None, evidence_error="synthetic: no picture",
                     worker_sha256=None, worker_version=None, manual_ref=None)
    for s in blk["segments"]:
        s["tracks"] = [t["track_id"] for t in doc["tracks"] if s["first_frame"] <= t["first_frame"] <= s["last_frame"]]
    for t in doc["tracks"]:
        t["segment"] = SH.segment_of_frame(blk["segments"], t["first_frame"])["id"]
    doc["segments"] = blk
    one = sc["constraints"]
    cams = sc["truth"]["cameras"]
    shots = []
    for s in blk["segments"]:
        sel = [x for x in one["tracks"]["selected"] if x["track_id"] in s["tracks"]]
        cam = cams[s["first_frame"]]
        camera = copy.deepcopy(one["camera"])
        camera["lens"]["value"], camera["sensor_width"]["value"] = cam.lens, cam.sensor_width
        camera["location"]["value"], camera["rotation_deg"]["value"] = list(cam.location), list(cam.rotation_deg)
        shots.append({"segment": s["id"], "tracks": {"selected": sel, "excluded": []}, "camera": camera,
                      "floor": copy.deepcopy(one["floor"]),
                      "characters": {x["character"]: copy.deepcopy(one["characters"][x["character"]]) for x in sel}})
    sc["single_shot_constraints"] = one
    sc["constraints"] = {"schema": RSCH.SHOT_CONSTRAINTS_SCHEMA, "task_id": doc["task_id"],
                         "observations": dict(one["observations"]), "shots": shots}
    sc["segments"] = [(s["id"], s["first_frame"], s["last_frame"]) for s in blk["segments"]]


def shot_work(scenario: dict) -> list:
    """What to solve, per shot: [{"segment", "frames": (first, last), "observations", "constraints"}]. A one-shot
    scene is one entry with the scenario's own documents; a shot of a two-shot scene gets the view of the
    observations with only its frames (shots.view) and its own constraints, as the pipeline solves it."""
    doc = scenario["observations"]
    if not doc.get("segments"):
        n = doc["source"]["frame_count"]
        return [{"segment": "A", "frames": (0, n - 1), "observations": doc, "constraints": scenario["constraints"]}]
    segs = SH.segments_of(doc)
    by = {s["id"]: s for s in segs}
    return [{"segment": sid, "frames": (by[sid]["first_frame"], by[sid]["last_frame"]),
             "observations": SH.view(doc, sid), "constraints": part}
            for sid, part in RSCH.split_shot_constraints(scenario["constraints"], segs)]


# ---------------------------------------------------------------- stability on rotations

def local_rotation(x, part):
    """Local rotation matrix of a part (a hinge turns about its x axis only)."""
    if part in PF.HINGES:
        return K.euler_xyz((x[PF.INDEX[f"{part}.x"]], 0.0, 0.0))
    return K.euler_xyz(tuple(x[PF.INDEX[f"{part}.{a}"]] for a in "xyz"))


def geodesic_deg(ra, rb) -> float:
    """Angle (0..180 deg) of the rotation Ra^T Rb."""
    m = K.mat3_mul(K.mat3_t(ra), rb)
    c = (m[0] + m[4] + m[8] - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def part_steps(xa, xb) -> dict:
    """Per part, how far its local rotation turns from pose xa to pose xb (deg). For a hinge this is the absolute
    difference of its angle; for the other parts it does not depend on the Euler triple that describes them."""
    out = {}
    for p in PARTS:
        if p in PF.HINGES:
            j = PF.INDEX[f"{p}.x"]
            out[p] = abs(xb[j] - xa[j])
        else:
            out[p] = geodesic_deg(local_rotation(xa, p), local_rotation(xb, p))
    return out


def _wrap(d):
    return (d + 180.0) % 360.0 - 180.0


def _bone(model, x, floor):
    """World direction of every part's long axis (its local +y)."""
    w = model.world_transforms(*PF.to_pose(x, floor))
    return {p: (w[p][0][1], w[p][0][4], w[p][0][7]) for p in PARTS}


def _angle(a, b):
    return math.degrees(math.acos(max(-1.0, min(1.0, sum(p * q for p, q in zip(a, b))))))


def stability(solved: dict, truth, frames: list, *, bounds=None, unseen=()) -> dict:
    """Stability of a solved pose sequence against the true one. `solved` and `truth` map a frame to a pose vector;
    `frames` are consecutive frames of ONE shot (pairs are never formed across a gap). `bounds` = (lo, hi) of the
    pose vector (for the hinge limits). See the module constants for the thresholds."""
    pairs = [(a, b) for a, b in zip(frames, frames[1:]) if b == a + 1]
    s_max, t_max, per_s, per_t = [], [], {p: [] for p in PARTS}, {p: [] for p in PARTS}
    false, lost, excess, yaw_s, yaw_t = [], [], (0.0, None, None), [], []
    for a, b in pairs:
        ss, ts = part_steps(solved[a], solved[b]), part_steps(truth[a], truth[b])
        s_max.append(max(ss.values()))
        t_max.append(max(ts.values()))
        yaw_s.append(abs(_wrap(solved[b][2] - solved[a][2])))
        yaw_t.append(abs(_wrap(truth[b][2] - truth[a][2])))
        for p in PARTS:
            per_s[p].append(ss[p])
            per_t[p].append(ts[p])
            d = ss[p] - ts[p]
            if d > excess[0]:
                excess = (d, b, p)
            if d > FALSE_JUMP_DEG:
                false.append({"frame": b, "part": p, "solved": round(ss[p], 1), "truth": round(ts[p], 1)})
            if ts[p] > LOST_TRUE_DEG and ss[p] < LOST_RATIO * ts[p]:
                lost.append({"frame": b, "part": p, "solved": round(ss[p], 1), "truth": round(ts[p], 1)})
    stuck = []
    for f in frames:
        for hinge in PF.HINGES:
            j = PF.INDEX[f"{hinge}.x"]
            lim = (bounds[0][j], bounds[1][j]) if bounds else DEFAULT_HINGE_LIMITS[hinge]
            if any(abs(solved[f][j] - v) < LIMIT_TOL_DEG and abs(truth[f][j] - v) > STUCK_AWAY_DEG for v in lim):
                stuck.append((f, hinge))
    yaw_false = sum(1 for s, t in zip(yaw_s, yaw_t) if s - t > FALSE_JUMP_DEG)
    doc = {"pairs": len(pairs),
           "solved_step_deg": {"p90": _r(S4._pct(s_max, 0.9)), "max": _r(max(s_max, default=None))},
           "truth_step_deg": {"p90": _r(S4._pct(t_max, 0.9)), "max": _r(max(t_max, default=None))},
           "false_jumps": len(false), "false_jump_pairs": len({j["frame"] for j in false}),
           "max_excess_step_deg": round(excess[0], 1), "max_excess_at": {"frame": excess[1], "part": excess[2]},
           "lost_motion": len(lost),
           "stuck_frames": len({f for f, _ in stuck}),
           "stuck_by_hinge": {h: sum(1 for _, x in stuck if x == h) for h in PF.HINGES if any(x == h for _, x in stuck)},
           "root_yaw_step_deg": {"solved_max": _r(max(yaw_s, default=None)), "truth_max": _r(max(yaw_t, default=None)),
                                 "false_jumps": yaw_false},
           "per_part_step_deg": {p: {"solved_p90": _r(S4._pct(per_s[p], 0.9)), "solved_max": _r(max(per_s[p], default=None)),
                                     "truth_p90": _r(S4._pct(per_t[p], 0.9)), "truth_max": _r(max(per_t[p], default=None))}
                                 for p in PARTS},
           "false_jump_list": sorted(false, key=lambda j: j["truth"] - j["solved"])[:20],
           "lost_motion_list": lost[:20],
           "thresholds": {"false_jump_deg": FALSE_JUMP_DEG, "lost_true_deg": LOST_TRUE_DEG, "lost_ratio": LOST_RATIO,
                          "stuck_away_deg": STUCK_AWAY_DEG}}
    if unseen:
        v = [s for p in unseen for s in per_s[p]]
        doc["unseen_parts"] = {"parts": list(unseen), "solved_step_p90": _r(S4._pct(v, 0.9)),
                               "solved_step_max": _r(max(v, default=None)),
                               "steps_over_10deg": sum(1 for s in v if s > UNSEEN_STEP_DEG)}
    return doc


def _r(v, nd=1):
    return None if v is None else round(v, nd)


def evaluate(result: dict, scenario: dict, spec: dict) -> dict:
    """`reconsynth4.evaluate` of a solver result of ONE shot against the truth, per character, plus:
    stability         `stability` of the solved poses (rotations; false jumps, lost motion, stuck hinges)
    joint_error_3d_m  mean over frames and joints, the worst frame's mean, the worst single joint (world), and the
                      mean with each figure seen from its own camera (the figure to read when the scene's
                      constraints assume a camera that is not the true one: the `_draft` scenes)
    limb_angle_error_deg   per part, the angle between the solved and the true direction of its long axis (world)
    hinge_error_deg        per elbow / knee, the error of its angle
    first_frame            the frame's 3D error next to the shot's mean (a pose carried over a cut shows here)"""
    out = S4.evaluate(result, scenario, spec)
    truth, ev = scenario["truth"], (scenario["scene"].get("eval") or {})
    frames = result["frames"]
    for ch in result["characters"]:
        p = truth["persons"][int(ch["character"][1:3]) - 1]
        tm, sm = p["model"], ch["_model"]
        tfloor, sfloor = p.get("floor_z", 0.0), ch.get("_floor", 0.0)
        xs, xt = ch["_x"], p["x"]
        doc = out[ch["character"]]
        doc["stability"] = stability(xs, xt, frames, bounds=ch.get("_bounds"), unseen=ev.get("unseen") or ())
        limb, hinge, frame_mean, worst = {q: [] for q in PARTS}, {q: [] for q in PF.HINGES}, [], 0.0
        for f in frames:
            bt, bs = _bone(tm, xt[f], tfloor), _bone(sm, xs[f], sfloor)
            for q in PARTS:
                limb[q].append(_angle(bt[q], bs[q]))
            for q in PF.HINGES:
                j = PF.INDEX[f"{q}.x"]
                hinge[q].append(abs(xs[f][j] - xt[f][j]))
            lt = tm.landmarks_world(tm.world_transforms(*PF.to_pose(xt[f], tfloor)))
            ls = sm.landmarks_world(sm.world_transforms(*PF.to_pose(xs[f], sfloor)))
            e = [math.dist(lt[k], ls[k]) for k in lt]
            frame_mean.append(sum(e) / len(e))
            worst = max(worst, max(e))
        doc["joint_error_3d_m"] = {"mean": round(sum(frame_mean) / len(frame_mean), 4),
                                   "max_frame_mean": round(max(frame_mean), 4), "max_joint": round(worst, 4),
                                   "camera_space_mean": doc["mpjpe_camera_space_m"]["mean"]}
        doc["limb_angle_error_deg"] = {q: {"mean": _r(sum(v) / len(v)), "max": _r(max(v))} for q, v in limb.items()}
        doc["hinge_error_deg"] = {q: {"mean": _r(sum(v) / len(v)), "max": _r(max(v))} for q, v in hinge.items()}
        doc["first_frame"] = {"frame": frames[0], "joint_error_3d_m": round(frame_mean[0], 4)}
        if ev.get("focus"):
            doc["focus"] = {"parts": ev["focus"],
                            "limb_angle_error_deg_max": _r(max(max(limb[q]) for q in ev["focus"])),
                            "solved_step_deg_max": _r(max(doc["stability"]["per_part_step_deg"][q]["solved_max"]
                                                          for q in ev["focus"]))}
        if ev.get("unobserved"):
            fs = [f for f in ev["unobserved"] if f in xs]
            doc["unobserved_frames"] = {"frames": [fs[0], fs[-1]] if fs else None,
                                        "hinge_error_deg_max": _r(max((abs(xs[f][PF.INDEX[f"{q}.x"]] -
                                                                           xt[f][PF.INDEX[f"{q}.x"]])
                                                                       for f in fs for q in ev.get("focus", ())
                                                                       if q in PF.HINGES), default=None))}
    return out


def evaluate_shots(results: dict, scenario: dict, spec: dict) -> dict:
    """`evaluate` of every shot's result ({segment id: result}); the characters of all shots in one document. No
    pair of frames is formed across a cut: every shot's stability is its own."""
    out = {}
    for sid, res in results.items():
        for root, doc in evaluate(res, scenario, spec).items():
            out[root] = {"segment": sid, **doc}
    return out


def truth_result(scenario: dict, spec: dict, work: dict | None = None) -> dict:
    """The truth of one shot in the shape of a solver result (what `evaluate` reads), for checking the evaluator:
    evaluating it gives zero errors and zero jumps. `work` = one entry of `shot_work` (default: the first)."""
    work = work or shot_work(scenario)[0]
    c = RSCH.validate_constraints(copy.deepcopy(work["constraints"]), observations=work["observations"], spec=spec)
    truth = scenario["truth"]
    frames = list(range(work["frames"][0], work["frames"][1] + 1))
    chars = []
    for sel in c["tracks"]["selected"]:
        p = truth["persons"][int(sel["character"][1:3]) - 1]
        lo, hi = PF.bounds(c["characters"][sel["character"]]["limits"], p["posture"], p["model"])
        chars.append({"character": sel["character"], "track_id": sel["track_id"],
                      "posture": c["characters"][sel["character"]]["posture"], "solver_posture": p["posture"],
                      "_x": {f: list(p["x"][f]) for f in frames}, "_model": p["model"], "_bounds": (lo, hi),
                      "_floor": p.get("floor_z", 0.0), "_seat_h": None})
    return {"solver_version": "truth", "frames": frames, "floor_z": 0.0,
            "camera": {"_cameras": {f: truth["cameras"][f] for f in frames}}, "characters": chars}


def hinge_record(result: dict, scenario: dict) -> dict:
    """Compact per-frame record: solved and true angle of every elbow and knee, per character."""
    out = {}
    for ch in result["characters"]:
        p = scenario["truth"]["persons"][int(ch["character"][1:3]) - 1]
        out[ch["character"]] = {"frames": [result["frames"][0], result["frames"][-1]],
                                "solved": {q: [round(ch["_x"][f][PF.INDEX[f"{q}.x"]], 1) for f in result["frames"]]
                                           for q in PF.HINGES},
                                "truth": {q: [round(p["x"][f][PF.INDEX[f"{q}.x"]], 1) for f in result["frames"]]
                                          for q in PF.HINGES}}
    return out
