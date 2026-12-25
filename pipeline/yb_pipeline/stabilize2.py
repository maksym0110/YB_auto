"""(v0.7 R13-B/C/D/E) Stabilizer profile auto-v2: the R12.1 stabilizer (stabilize.py, profile auto-v1, UNCHANGED and
still the default) plus foot contacts, per-landmark reliability and shot-end handling. Stdlib only.

auto-v1 is kept byte-for-byte so that its records (R12.1 S9) stay reproducible and fresh; this module reuses its
smoother, channels, guard and helpers and changes only what R13 needs (MOTION_STABILIZATION_SPEC.md §17):

1. Foot contacts (footcontact.detect on the solved poses): per seen leg and frame a stance posterior.
   - Grounding of SEEN legs inside a leg IK (_leg_ground): on stance frames whose height is supported (the floor is
     usable and the solved sole is at contact height) the footprint's lowest point is placed on the floor; on
     confident stance frames (posterior >= foot_anchor_p) the footprint's place is held at the run's median (no
     sliding). The IK moves the thigh (3 angles) and the knee within ik_max_dev_deg of their SMOOTHED values: the
     pose is never pulled back toward the input's (R12.1's ground_seen_legs pinned to the input, which brought the
     solver's leg switches back on A21 / A27).
   - The root height is coordinated (_root_ground): a seen sole still below the floor after the IK raises the root
     (an envelope over +-root_ground_ramp_s, so it is smooth); stance feet that all float lower it by at most
     root_lower_max_m. Swing legs are not pulled down.
   - Hidden legs: as auto-v1 (knee envelope; never anchored).
   - Contact transitions (heel strike, toe off of seen legs) CAN release the smoothing of the leg's channels like a
     declared contact event (foot_event_factor < 1, on foot_event_channels) and the leg channels' noise CAN be
     estimated away from them (foot_noise_exclude). Both are OFF by default (factor 1.0, exclusion false): on the
     reference clips the release let the solver's thigh switches through (A21 thigh step 8.9 -> 19.7 deg) and the
     exclusion raised A27's (14.8 -> 15.1 deg); on the synthetic walks neither changed the result measurably
     (R13 report §4).
2. Reliability (landmarkrel, optional: a reliability document of the same observations), per reliability_uses:
   limb keypoints whose fast motion the tracked image patches confirm (class rapid_motion) count as full support for
   their limb's channels (the smoothing is released there); the limb keypoints' guard targets and guard noise leave
   out detections classed noise (reliability_clean_classes: reliable, rapid_motion, ambiguous kept: a fast arm drop
   is often "ambiguous" from motion blur); foot contacts use the same detections. The torso, root and head keep
   auto-v1's evidence exactly: cleaning their support ratios or guard (the first R13 attempt) misread the noise the
   solver passed into the pose (t001 P04 torso 0.056 -> 0.204 deg; R13 report §5).
3. Limb IK targets weighted by their keypoints' evidence (ik_evidence_sigma): an undetected or unreliable wrist no
   longer pulls a detected elbow off its path (R12.1 S9: right-arm IK misses up to 39 mm).
4. Shot ends (endpoint_boost): the first and last k frames of a segment have a one-sided window; their data weight is
   raised by ((2k + 1) / frames in the window)^2 (at most endpoint_max_boost) where the channel has evidence, so a
   motion at a shot's end is not flattened. Never across a boundary; a single-frame shot is unchanged (as auto-v1).
"""
from __future__ import annotations

import copy
import hashlib
import math
import time
from pathlib import Path

from . import footcontact as FC
from . import kinematics as K
from . import landmarkrel as LR
from . import motionquality as MQ
from . import outline as OL
from . import posefit as PF
from . import stabilize as ST
from .basemodel import PARTS

VERSION = "yb.stabilize/2"
STABILIZER_FILES = ("stabilize.py", "stabilize2.py", "motionquality.py", "footcontact.py", "landmarkrel.py")
DEFAULTS = dict(ST.DEFAULTS, **{
    "foot_contacts": True,
    "foot_grounding": True,
    "foot_ground_p": 0.5,
    "foot_anchor_p": 0.75,
    "foot_anchor_min_s": 0.12,
    "foot_end_sigma_m": 0.003,
    "foot_mid_sigma_m": 0.01,
    "foot_penetration_tolerance_m": 0.001,
    "foot_bend_rate_deg_s": 120.0,
    "foot_bend_max_deg": 15.0,
    "foot_anchor_ramp_frames": 2,
    "foot_anchor_max_m": 0.02,
    "root_xy_from_feet": True,
    "root_xy_max_shift_m": 0.03,
    "foot_hinge_sigma_deg": 6.0,
    "foot_event_factor": 1.0,
    "foot_event_channels": ("thigh", "shin", "leg_mid", "leg_end"),
    "foot_event_half_frames": 1,
    "foot_noise_exclude": False,
    "foot_data_weight": 16.0,
    "root_ground_ramp_s": 0.125,
    "root_lower_max_m": 0.02,
    "foot_passes": 2,
    "reliability": True,
    # (R13-D) how the reliability is used: a limb's image-confirmed rapid motion releases its smoothing ("rapid");
    # the limb keypoints' guard targets and noise leave out the detections classed noise ("guard_limbs",
    # "noise_limbs"); foot contacts likewise ("contacts"). Not used: "support" (support ratios on the cleaned, gappy
    # series misread the noise: t001 P04 torso 0.056 -> 0.204 deg), "noise"/"guard" for the shoulders, hips and face
    # (pins the torso to the noisy input: 0.063 deg), "evidence"/"evidence_limbs" (torso 0.083 deg; left wrist worse)
    "reliability_uses": ("rapid", "noise_limbs", "guard_limbs", "contacts"),
    "reliability_clean_classes": ("reliable", "rapid_motion", "ambiguous"),
    "ik_evidence_sigma": True,
    "ik_evidence_limbs": ("left_arm", "right_arm", "left_leg", "right_leg"),
    "ik_unseen_sigma_m": 0.05,
    "endpoint_boost": True,
    "endpoint_max_boost": 4.0,
    "foot_contact_overrides": None,
    # (R14, opt-in) legs never observed in the shot: where the sole is on the floor, hold the footprint planted and
    # move it only by short lifted steps when the body has drifted away (a standing person's unseen feet do not skate)
    "hidden_leg_plant": False,
    "plant_height_m": 0.03,
    "plant_step_m": 0.10,
    "plant_step_s": 0.25,
    "plant_lift_m": 0.03,
    "plant_max_dev_deg": 25.0,
})
PROFILES = {"auto-v2": {}}
_TRACE = None          # diagnostics only: a dict here collects the grounding targets per (pass, side, frame index)
LEG_CHANNELS = {"left": ("left_thigh", "left_shin", "left_leg_mid", "left_leg_end"),
                "right": ("right_thigh", "right_shin", "right_leg_mid", "right_leg_end")}
CLEAN_CLASSES = ("reliable", "rapid_motion")
RELIABILITY_USES = ("support", "noise", "guard", "noise_limbs", "guard_limbs", "evidence", "evidence_limbs",
                    "rapid", "contacts")
LIMB_CHANNELS_ALL = tuple(c for lb, (up, low, _, _) in ST.LIMBS.items()
                          for c in (up, low, f"{lb}_mid", f"{lb}_end"))
LIMB_KEYPOINTS = ("left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_knee", "right_knee", "left_ankle",
                  "right_ankle")


def stabilizer_sha256(files=STABILIZER_FILES) -> str:
    """The same construction as stabilize.stabilizer_sha256, over `files`."""
    h = hashlib.sha256()
    here = Path(__file__).parent
    for name in files:
        h.update(name.encode())
        h.update(hashlib.sha256((here / name).read_bytes()).hexdigest().encode())
    return h.hexdigest()


def resolve_config(profile: str | None = "auto-v2", overrides: dict | None = None) -> dict:
    if profile not in PROFILES:
        raise ValueError(f"unknown stabilization profile {profile!r}; known: {sorted(PROFILES)}")
    cfg = dict(DEFAULTS, **PROFILES[profile], profile=profile)
    for k, v in (overrides or {}).items():
        if k not in DEFAULTS:
            raise ValueError(f"unknown stabilization setting {k!r}")
        cfg[k] = v
    base = {k: v for k, v in cfg.items() if k in ST.DEFAULTS}
    ST.resolve_config("auto-v1", {k: v for k, v in base.items() if v != ST.DEFAULTS[k]})   # same checks as auto-v1
    if not 0.0 < cfg["foot_ground_p"] <= cfg["foot_anchor_p"] < 1.0:
        raise ValueError("0 < foot_ground_p <= foot_anchor_p < 1 required")
    if cfg["ground_seen_legs"]:
        raise ValueError("ground_seen_legs (auto-v1's opt-in floor pins) is replaced by foot_grounding in auto-v2")
    if set(cfg["reliability_clean_classes"] or ()) - {"reliable", "rapid_motion", "ambiguous", "noise"}:
        raise ValueError("reliability_clean_classes: reliable, rapid_motion, ambiguous, noise")
    if min(cfg["plant_height_m"], cfg["plant_step_m"], cfg["plant_step_s"], cfg["plant_max_dev_deg"]) <= 0 \
            or cfg["plant_lift_m"] < 0:
        raise ValueError("plant_height_m, plant_step_m, plant_step_s, plant_max_dev_deg must be > 0; plant_lift_m >= 0")
    bad = set(cfg["reliability_uses"] or ()) - set(RELIABILITY_USES)
    if bad:
        raise ValueError(f"unknown reliability_uses {sorted(bad)}; known: {list(RELIABILITY_USES)}")
    return cfg


# ---------------------------------------------------------------- evidence with reliability

def clean_detections(detections: dict | None, rel: dict | None, keep=CLEAN_CLASSES) -> dict | None:
    """Detections without the keypoints a reliability document classes outside `keep` (default: noise and ambiguous
    left out)."""
    if not detections or not rel:
        return detections
    out = {}
    for f, d in detections.items():
        r = rel.get(f) or {}
        out[f] = {kn: v for kn, v in d.items() if kn not in r or r[kn][1] in keep}
    return out


def mix_detections(raw: dict | None, clean: dict | None, keypoints) -> dict | None:
    """The raw detections with the given keypoints taken from the clean ones (absent where the clean ones drop them)."""
    if not raw or clean is None or clean is raw:
        return raw
    kp = set(keypoints)
    out = {}
    for f, d in raw.items():
        c = clean.get(f) or {}
        out[f] = {kn: v for kn, v in d.items() if kn not in kp or kn in c}
    return out


def evidence_weights2(name: str, fs: list, detections: dict | None, rel: dict | None, floor_w: float):
    """As stabilize.evidence_weights, each detected keypoint counted with its reliability weight."""
    kps = ST.EVIDENCE_KEYPOINTS.get(name)
    if not detections or not kps:
        return None
    fr = []
    for f in fs:
        d = detections.get(f) or {}
        r = (rel or {}).get(f) or {}
        fr.append(sum((r[kn][0] if kn in r else 1.0) for kn in kps if kn in d) / len(kps))
    if not any(fr):
        return None
    return [floor_w + (1.0 - floor_w) * v for v in fr]


def noise_sigma_excluding(ys: list, fps: float, floor: float, exclude: set) -> float:
    """stabilize.noise_sigma over the frames (indices) not in `exclude`, when enough remain."""
    k = MQ.half_window(fps)
    w = MQ.sg_weights(k)
    n, dim = len(ys), len(ys[0]) if ys else 1
    idx = [i for i in range(k, n - k) if i not in exclude]
    if len(idx) < max(2 * k + 2, 0.3 * (n - 2 * k)):
        return ST.noise_sigma(ys, fps, floor)
    res = []
    for i in idx:
        for c in range(dim):
            res.append(ys[i][c] - sum(w[j + k] * ys[i + j][c] for j in range(-k, k + 1)))
    med = sorted(res)[len(res) // 2]
    mad = sorted(abs(r - med) for r in res)[len(res) // 2]
    return max(floor, 1.4826 * mad / math.sqrt(max(1e-9, 1.0 - w[k])))


def endpoint_factors(n: int, k: int, max_boost: float) -> list:
    """((2k + 1) / frames of the +-k window inside the segment)^2, capped: 1 in the interior."""
    out = []
    for i in range(n):
        avail = min(i, k) + min(n - 1 - i, k) + 1
        out.append(min(max_boost, ((2 * k + 1) / avail) ** 2))
    return out


# ---------------------------------------------------------------- grounding of seen legs (R13-B)

def _foot_state(model, x, floor, side):
    """(lowest outline point z, footprint centre, ankle landmark) of one leg (world)."""
    shin = FC.LEGS[side][1]
    w = model.world_transforms(*PF.to_pose(x, floor))
    z, c = FC.sole_state(model, w, shin, FC.footprint_local(model, shin))
    return z, c, model.landmarks_world(w)[FC.LEGS[side][3]]


def _envelope(v: list, r: int) -> list:
    """Running maximum over +-r, then a moving mean over +-r: smooth, never below v."""
    n = len(v)
    mx = [max(v[max(0, i - r):i + r + 1]) for i in range(n)]
    return [sum(mx[max(0, i - r):i + r + 1]) / len(mx[max(0, i - r):i + r + 1]) for i in range(n)]


def _bend_signed(model, x: list, floor: float, chain: tuple, bend_deg: float, limits: dict, sb: float | None) -> float:
    """stabilize._apply_bend with the thigh's turning sense `sb` fixed (None: the better one, as _apply_bend, which
    then returns it). One sense for a whole correction run: the per-frame choice flips between frames near a tie
    (reference A21: a 19.7 deg thigh step)."""
    up, low, _, _ = chain
    hip, knee, sole, _ = ST._leg_state(model, x, floor, chain)
    l1, l2, d = MQ.vnorm(MQ.vsub(knee, hip)), MQ.vnorm(MQ.vsub(sole, knee)), MQ.vnorm(MQ.vsub(sole, hip))
    th0 = math.acos(max(-1.0, min(1.0, (d * d - l1 * l1 - l2 * l2) / (2.0 * l1 * l2))))
    th1 = min(math.pi * 0.9, th0 + math.radians(bend_deg))
    beta = lambda t: math.atan2(l2 * math.sin(t), l1 + l2 * math.cos(t))
    dbeta = math.degrees(beta(th1) - beta(th0))
    ih = PF.INDEX[f"{low}.x"]
    lo_h, hi_h = limits[low][0]
    s_h = -1.0 if abs(lo_h) > abs(hi_h) else 1.0
    thigh = ST._part(x, up)
    axis = MQ.vsub(sole, hip)
    best = None
    for sg in ((sb,) if sb is not None else (1.0, -1.0)):
        xx = list(x)
        xx[ih] = min(hi_h, max(lo_h, x[ih] + s_h * bend_deg))
        e = ST._euler_near(K.mat3_mul(K.euler_xyz(thigh), K.euler_xyz((sg * dbeta, 0.0, 0.0))), thigh)
        for j, ax in enumerate("xyz"):
            a0, a1 = limits[up][j]
            xx[PF.INDEX[f"{up}.{ax}"]] = min(a1, max(a0, e[j]))
        _, _, s2, _ = ST._leg_state(model, xx, floor, chain)
        v = MQ.vsub(s2, hip)
        t = sum(a * b for a, b in zip(v, axis)) / max(1e-12, sum(a * a for a in axis))
        off = MQ.vnorm(MQ.vsub(v, [t * a for a in axis]))
        if best is None or off < best[0]:
            best = (off, xx, sg)
    x[:] = best[1]
    return best[2]


def _rate_envelope(v: list, rate: float) -> list:
    """The smallest curve >= v whose change per frame is at most `rate`: max_j (v_j - rate |i - j|)."""
    n = len(v)
    out = list(v)
    for i in range(1, n):
        out[i] = max(out[i], out[i - 1] - rate)
    for i in range(n - 2, -1, -1):
        out[i] = max(out[i], out[i + 1] - rate)
    return out


def _ramp(p: float, lo: float, hi: float) -> float:
    return max(0.0, min(1.0, (p - lo) / max(1e-9, hi - lo)))


def ground_plan(contacts: dict, seen_legs: set, n: int, cfg: dict, fps: float = 24.0) -> dict:
    """Per seen leg: the grounding weight per frame (0 = free, 1 = full; ramped by the stance posterior between
    foot_ground_p - 0.15 and foot_anchor_p, only where the height is supported) and the anchored runs."""
    plans = {}
    for side in sorted(seen_legs):
        L = contacts["legs"][side]["_internal"]
        p, seen, hs = L["p"], L["seen"], L["height_supported"]
        g = [(_ramp(p[i], cfg["foot_ground_p"] - 0.15, cfg["foot_anchor_p"]) if (seen[i] and hs[i]) else 0.0)
             for i in range(n)]
        anchor = [bool(seen[i] and hs[i] and p[i] >= cfg["foot_anchor_p"]) for i in range(n)]
        # a planted place needs a few frames: shorter anchored runs (e.g. two frames at a shot's start) are only
        # grounded in height
        mlen = max(2, int(round(cfg["foot_anchor_min_s"] * fps)))
        for sgn, a, b in FC.runs_of(anchor):
            if sgn and b - a + 1 < mlen:
                for i in range(a, b + 1):
                    anchor[i] = False
        plans[side] = {"g": g, "anchor": anchor}
    return plans


def _root_xy_from_feet(model, out: list, base_out: list, setup: dict, floor: float, plans: dict, cfg: dict,
                       fps: float, cams: list | None = None) -> float:
    """(R13-B coordination) On anchored stance frames the planted foot implies where the root is: anchor - (footprint -
    root) of the current pose. Those implied places enter the root_xy smoothing as data (weight foot_data_weight x the
    share of anchored legs), the other frames keep the image-based root. With cameras only the part of the change
    along the horizontal viewing direction is kept (the feet decide the depth a single camera cannot measure; the
    picture keeps deciding the sideways place). The change is capped at root_xy_max_shift_m and applied to out and
    base_out (the whole figure moves; limb targets are relative). Returns the largest shift."""
    n = len(out)
    s = setup["root_xy"]
    implied = [[] for _ in range(n)]
    for side, pl in plans.items():
        st = [_foot_state(model, x, floor, side)[1] for x in out]
        for sgn, a, b in FC.runs_of(pl["anchor"]):
            if not sgn:
                continue
            xs_ = sorted(st[i][0] for i in range(a, b + 1))
            ys_ = sorted(st[i][1] for i in range(a, b + 1))
            ax, ay = xs_[len(xs_) // 2], ys_[len(ys_) // 2]
            for i in range(a, b + 1):
                implied[i].append((ax - (st[i][0] - out[i][0]), ay - (st[i][1] - out[i][1])))
    if not any(implied):
        return 0.0
    ys = [[out[i][0], out[i][1]] for i in range(n)]
    a_w = list(s["a"])
    for i, im in enumerate(implied):
        if im:
            ys[i] = [sum(v[0] for v in im) / len(im), sum(v[1] for v in im) / len(im)]
            a_w[i] = max(a_w[i], cfg["foot_data_weight"] * len(im) / max(1, len(plans)))
    sm = ST.robust_smooth(ys, a_w, s["lam"], s["sigma"], data_knee=cfg["data_knee"], accel_knee=cfg["accel_knee"],
                          iterations=cfg["iterations"], local_half=MQ.half_window(fps))
    cap = cfg["root_xy_max_shift_m"]
    mx = 0.0
    for i in range(n):
        dx, dy = sm[i][0] - out[i][0], sm[i][1] - out[i][1]
        if cams is not None and cams[i] is not None:
            ux, uy = out[i][0] - cams[i].location[0], out[i][1] - cams[i].location[1]
            un = math.hypot(ux, uy)
            if un > 1e-6:
                ux, uy = ux / un, uy / un
                t = dx * ux + dy * uy
                dx, dy = t * ux, t * uy
        d = math.hypot(dx, dy)
        if d > cap:
            dx, dy = dx * cap / d, dy * cap / d
        mx = max(mx, min(d, cap))
        for x in (out[i], base_out[i]):
            x[0] += dx
            x[1] += dy
    return mx


def ground_seen_legs(model, out: list, base_out: list, setup: dict, sm: dict, fs: list, floor: float, plans: dict,
                     limits: dict, cfg: dict, fps: float, cameras: dict | None = None) -> dict:
    """In place on `out` (after the limb IK). For each seen leg the stance targets (footprint on the floor; on
    anchored runs the run's median footprint place) enter the smoother as DATA of the leg's end-point channel
    (hip-relative ankle position) with weight foot_data_weight x the grounding weight; the re-smoothed path is reached
    by the limb IK from the smoothed angles (base_out), the knee target moved with the ankle and the hinge freer on
    grounded frames. A sole below the floor on any other frame (a swing or hidden foot pushed through the floor by
    the smoothing, e.g. where it blends a solver's two-solution switch) is lifted by bending that knee (stabilize's
    closed-form bend; the bend is ramped in and out at most foot_bend_rate_deg_s, so the correction itself adds no
    step larger than that, and capped at foot_bend_max_deg: a deeper dip, e.g. a solver's switch blended by the
    smoothing, is left partly in the floor and reported rather than turned into a flip; the body does not move). Then the root height is
    coordinated: a sole still below the floor raises the root (an envelope), stance feet that all float lower it (at
    most root_lower_max_m). Returns a report."""
    n = len(out)
    tol = cfg["foot_penetration_tolerance_m"]
    rep = {"legs": {}, "root": {}}
    lifts = [0.0] * n
    passes = max(1, int(cfg["foot_passes"]))
    shift_max = 0.0
    for ps in range(passes):
        if cfg["root_xy_from_feet"] and "root_xy" in setup:
            shift_max = max(shift_max, _root_xy_from_feet(model, out, base_out, setup, floor, plans, cfg, fps,
                                                               [cameras.get(f) for f in fs] if cameras else None))
        for side, pl in plans.items():
            lb = f"{side}_leg"
            chain = ST.LIMBS[lb]
            up = chain[0]
            st = [_foot_state(model, x, floor, side) for x in out]
            wo = [model.world_transforms(*PF.to_pose(x, floor)) for x in out]
            base = [K.apply(w[up], (0.0, 0.0, 0.0)) for w in wo]
            knees = [model.landmarks_world(w)[chain[2]] for w in wo]
            # anchors: the median footprint place of each confident stance run on the current solution, ramped in
            # over the run's first and last foot_anchor_ramp_frames (a landing or lifting foot is still moving) and
            # pulling at most foot_anchor_max_m (farther: the solve slides there; the anchor is not credible)
            xy_t = [None] * n
            ramp = max(0, int(cfg["foot_anchor_ramp_frames"]))
            for s, a, b in FC.runs_of(pl["anchor"]):
                if s:
                    xs_ = sorted(st[i][1][0] for i in range(a, b + 1))
                    ys_ = sorted(st[i][1][1] for i in range(a, b + 1))
                    for i in range(a, b + 1):
                        w_ = min(1.0, (min(i - a, b - i) + 1) / (ramp + 1))
                        xy_t[i] = (xs_[len(xs_) // 2], ys_[len(ys_) // 2], w_)
            s_end, s_mid_ch = setup[f"{lb}_end"], setup[f"{lb}_mid"]
            ys = [list(v) for v in s_end["ys"]]
            a_w = list(s_end["a"])
            ys_m = [list(v) for v in s_mid_ch["ys"]]
            a_m = list(s_mid_ch["a"])
            gw = list(pl["g"])
            for i in range(n):
                z0, c0, ank = st[i]
                g = gw[i]
                if g <= 0.0:
                    continue
                d = [0.0, 0.0, floor - z0]
                if xy_t[i] is not None:
                    dx, dy = xy_t[i][0] - c0[0], xy_t[i][1] - c0[1]
                    dl = math.hypot(dx, dy)
                    sc = xy_t[i][2] * (min(1.0, cfg["foot_anchor_max_m"] / dl) if dl > 1e-9 else 1.0)
                    d[0], d[1] = dx * sc, dy * sc
                tgt = [ank[c] + d[c] - base[i][c] for c in range(3)]
                if _TRACE is not None:
                    _TRACE.setdefault((ps, side), {})[i] = {"g": g, "d": list(d), "z0": z0, "anchor": xy_t[i]}
                ys[i] = tgt
                a_w[i] = max(a_w[i], cfg["foot_data_weight"] * g)
                # the knee moves with the ankle in proportion to its place along the hip-ankle line (the leg's
                # swivel stays where the smoothing put it)
                ha = MQ.vsub(ank, base[i])
                hk = MQ.vsub(knees[i], base[i])
                al = max(0.0, min(1.0, sum(u * v for u, v in zip(hk, ha)) / max(1e-9, sum(u * u for u in ha))))
                ys_m[i] = [knees[i][c] + al * d[c] - base[i][c] for c in range(3)]
                a_m[i] = max(a_m[i], cfg["foot_data_weight"] * g)
            sm_end = ST.robust_smooth(ys, a_w, s_end["lam"], s_end["sigma"], data_knee=cfg["data_knee"],
                                      accel_knee=cfg["accel_knee"], iterations=cfg["iterations"],
                                      local_half=MQ.half_window(fps))
            sm_mid = ST.robust_smooth(ys_m, a_m, s_mid_ch["lam"], s_mid_ch["sigma"], data_knee=cfg["data_knee"],
                                      accel_knee=cfg["accel_knee"], iterations=cfg["iterations"],
                                      local_half=MQ.half_window(fps))
            # the leg from its smoothed angles toward the new targets
            idx = [PF.INDEX[f"{chain[0]}.{c}"] for c in "xyz"] + [PF.INDEX[f"{chain[1]}.x"]]
            for i in range(n):
                for j in idx:
                    out[i][j] = base_out[i][j]
            wo = [model.world_transforms(*PF.to_pose(x, floor)) for x in out]
            bo = [K.apply(w[up], (0.0, 0.0, 0.0)) for w in wo]
            tm = [MQ.vadd(v, b) for v, b in zip(sm_mid, bo)]
            te = [MQ.vadd(v, b) for v, b in zip(sm_end, bo)]
            base_mid = [cfg["ik_position_sigma_m"]] * n
            base_e = [cfg["ik_position_sigma_m"]] * n
            s_mid = [math.exp(math.log(bm) + g * (math.log(max(bm, cfg["foot_mid_sigma_m"])) - math.log(bm)))
                     for bm, g in zip(base_mid, gw)]
            s_e = [math.exp(math.log(be) + g * (math.log(cfg["foot_end_sigma_m"]) - math.log(be)))
                   for be, g in zip(base_e, gw)]
            hinge = [cfg["ik_hinge_sigma_deg"] + g * (cfg["foot_hinge_sigma_deg"] - cfg["ik_hinge_sigma_deg"])
                     for g in gw]
            miss = _limb_ik2(model, out, floor, chain, tm, te, limits, cfg, s_mid, s_e, hinge=hinge)
            if _TRACE is not None:
                for i in range(n):
                    _TRACE.setdefault((ps, side), {}).setdefault(i, {}).update(
                        miss=miss[i][1], knee=out[i][PF.INDEX[f"{chain[1]}.x"]],
                        knee_base=base_out[i][PF.INDEX[f"{chain[1]}.x"]],
                        te=[te[i][c] - bo[i][c] for c in range(3)], raw_end=list(s_end["ys"][i]))
            gm = [m[1] for m, g in zip(miss, gw) if g >= 0.5]
            # soles below the floor elsewhere: bend the knee (envelope in angle space), the body stays
            z1 = [_foot_state(model, x, floor, side)[0] for x in out]
            need = [min(cfg["foot_bend_max_deg"], ST._knee_bend_needed(model, out[i], floor, chain, floor, limits))
                    if z1[i] < floor - tol else 0.0 for i in range(n)]
            bend = _rate_envelope(need, cfg["foot_bend_rate_deg_s"] / fps) if any(need) else need
            for sgn, a, b in FC.runs_of([b_ > 0.0 for b_ in bend]):
                if not sgn:
                    continue
                pk = max(range(a, b + 1), key=lambda i: bend[i])
                sb = _bend_signed(model, list(out[pk]), floor, chain, bend[pk], limits, None)
                for i in range(a, b + 1):
                    _bend_signed(model, out[i], floor, chain, bend[i], limits, sb)
            rep["legs"][side] = {"frames_grounded": sum(1 for g in gw if g >= 0.5),
                                 "frames_anchored": sum(pl["anchor"]),
                                 "ik_end_miss_mm_on_grounded": {
                                     "median": round(1000 * MQ.quantile(gm, 0.5), 2) if gm else None,
                                     "max": round(1000 * max(gm), 2) if gm else None},
                                 "knee_bend_frames": sum(1 for b_ in bend if b_ > 0.0),
                                 "knee_bend_max_deg": round(max(bend + [0.0]), 2)}
        # root coordination
        up_ = [0.0] * n
        down = [0.0] * n
        for i in range(n):
            zs = {side: _foot_state(model, out[i], floor, side)[0] for side in plans}
            pen = max([floor - z - tol for z in zs.values()] + [0.0])
            up_[i] = pen
            g = [side for side, pl in plans.items() if pl["g"][i] >= 0.5]
            if g and pen <= 0.0:
                fl = min(zs[s] - floor for s in g)
                if fl > tol:
                    down[i] = min(fl - tol, min(zs.values()) - floor, cfg["root_lower_max_m"])
        r = max(1, int(round(cfg["root_ground_ramp_s"] * fps)))
        upe = _envelope(up_, r)
        # lowering: the minimum over +-r (never more than any neighbour allows), then a moving mean
        mn = [min(down[max(0, i - r):i + r + 1]) for i in range(n)]
        dn = [sum(mn[max(0, i - r):i + r + 1]) / len(mn[max(0, i - r):i + r + 1]) for i in range(n)]
        for i in range(n):
            dz = upe[i] - dn[i]
            out[i][3] += dz
            base_out[i][3] += dz
            lifts[i] += dz
    rep["root"] = {"xy_shift_max_mm": round(1000 * shift_max, 2),
                   "raised_frames": sum(1 for v in lifts if v > 1e-4),
                   "lowered_frames": sum(1 for v in lifts if v < -1e-4),
                   "max_raise_mm": round(1000 * max(lifts + [0.0]), 2),
                   "max_lower_mm": round(-1000 * min(lifts + [0.0]), 2)}
    for side, pl in plans.items():
        st = [_foot_state(model, x, floor, side)[1] for x in out]
        slide = []
        for s, a, b in FC.runs_of(pl["anchor"]):
            if s and b > a:
                slide.append(max(math.hypot(st[i][0] - st[j][0], st[i][1] - st[j][1])
                                 for i in range(a, b + 1) for j in range(a, b + 1)))
        rep["legs"].setdefault(side, {})["anchored_run_travel_mm_max"] = round(1000 * max(slide), 2) if slide else None
    return rep


# ---------------------------------------------------------------- limb IK with per-target evidence

def plant_hidden_leg(model, out: list, floor: float, chain: tuple, limits: dict, cfg: dict, fps: float) -> dict:
    """(R14) Plant an unobserved leg: on frames where its sole is within plant_height_m of the floor the footprint
    target is held at a plant point; when the natural footprint has moved more than plant_step_m from it, the foot
    steps there over plant_step_s with a lift of plant_lift_m (eased). A sole below the floor is lifted to it. The
    leg's thigh and shin angles are then solved by the bounded limb IK (joint limits kept, at most plant_max_dev_deg
    from the input); the root, torso and other limbs are not touched. Changes `out` in place."""
    up, low, jm, je = chain
    fp = FC.footprint_local(model, low)
    n = len(out)
    nat = []
    for x in out:
        w = model.world_transforms(*PF.to_pose(x, floor))
        lm = model.landmarks_world(w)
        nat.append((K.apply(w[low], fp), OL.lowest_point(model, w, parts=(low,)) - floor, lm[je], lm[jm]))
    h, step, lift = cfg["plant_height_m"], cfg["plant_step_m"], cfg["plant_lift_m"]
    ramp = max(2, int(round(cfg["plant_step_s"] * fps)))
    target, lifts = [None] * n, [0.0] * n
    plant, steps, i = None, 0, 0
    while i < n:
        if nat[i][1] > h:
            plant = None
            i += 1
            continue
        cur = nat[i][0][:2]
        if plant is None:
            plant = list(cur)
        if math.hypot(cur[0] - plant[0], cur[1] - plant[1]) > step and i + 1 < n:
            j1 = min(n - 1, i + ramp - 1)
            new = list(nat[j1][0][:2])
            for j in range(i, j1 + 1):
                t = (j - i + 1) / (j1 - i + 1)
                e = 0.5 - 0.5 * math.cos(math.pi * t)
                target[j] = [plant[0] + e * (new[0] - plant[0]), plant[1] + e * (new[1] - plant[1])]
                lifts[j] = lift * math.sin(math.pi * t)
            plant, steps, i = new, steps + 1, j1 + 1
            continue
        target[i] = list(plant)
        i += 1
    c2 = dict(cfg, ik_max_dev_deg=cfg["plant_max_dev_deg"])
    base = [list(x) for x in out]
    extra = [0.0] * n
    for _pass in range(4):      # later passes raise any target whose solved sole ended below the floor
        out[:] = [list(x) for x in base]
        mid, end, s_mid, s_end, shift = [], [], [], [], []
        for k_, (fpw, gap, ank, kne) in enumerate(nat):
            if target[k_] is None:
                mid.append(kne); end.append(ank); s_mid.append(1.0); s_end.append(1.0); shift.append(0.0)
                continue
            dz = lifts[k_] + max(0.0, -gap) + extra[k_]
            d = (target[k_][0] - fpw[0], target[k_][1] - fpw[1], dz)
            end.append([ank[c] + d[c] for c in range(3)])
            mid.append([kne[c] + 0.5 * d[c] for c in range(3)])
            s_mid.append(0.05); s_end.append(0.003); shift.append(math.hypot(d[0], d[1]))
        miss = _limb_ik2(model, out, floor, chain, mid, end, limits, c2, s_mid, s_end)
        below = 0
        for k_ in range(n):
            if target[k_] is None:
                continue
            z = OL.lowest_point(model, model.world_transforms(*PF.to_pose(out[k_], floor)), parts=(low,)) - floor
            if z < 0.0:
                extra[k_] += -z + 0.001
                below += 1
        if not below:
            break
    planted = [k_ for k_ in range(n) if target[k_] is not None]
    return {"planted_frames": len(planted), "steps": steps,
            "shift_mm_max": round(1000 * max(shift), 1) if shift else 0.0,
            "ik_end_miss_mm_max": round(1000 * max((miss[k_][1] for k_ in planted), default=0.0), 1)}


def _limb_ik2(model, out: list, floor: float, chain: tuple, mid: list, end: list, limits: dict, cfg: dict,
              s_mid: list, s_end: list, hinge: list | None = None) -> list:
    """stabilize._limb_ik with per-frame target sigmas (m) for the middle joint and the end point (and optionally
    per-frame hinge sigmas, deg)."""
    up, low, jm, je = chain
    idx = [PF.INDEX[f"{up}.x"], PF.INDEX[f"{up}.y"], PF.INDEX[f"{up}.z"], PF.INDEX[f"{low}.x"]]
    lo0 = [limits[up][0][0], limits[up][1][0], limits[up][2][0], limits[low][0][0]]
    hi0 = [limits[up][0][1], limits[up][1][1], limits[up][2][1], limits[low][0][1]]
    sa = cfg["ik_angle_sigma_deg"]
    sig = (sa, sa, sa, cfg["ik_hinge_sigma_deg"])
    dev = cfg["ik_max_dev_deg"]
    miss = []
    for i, x in enumerate(out):
        ref = [x[j] for j in idx]
        lo = [max(a, r_ - dev) for a, r_ in zip(lo0, ref)] if dev else lo0
        hi = [min(b, r_ + dev) for b, r_ in zip(hi0, ref)] if dev else hi0
        sm_, se_ = s_mid[i], s_end[i]
        if hinge is not None:
            sig = (sa, sa, sa, hinge[i])

        def resid(th):
            xx = list(x)
            for j, v in zip(idx, th):
                xx[j] = v
            lm = model.landmarks_world(model.world_transforms(*PF.to_pose(xx, floor)))
            return ([(lm[jm][c] - mid[i][c]) / sm_ for c in range(3)] + [(lm[je][c] - end[i][c]) / se_ for c in range(3)]
                    + [(t - r_) / s_ for t, r_, s_ in zip(th, ref, sig)])

        th = list(ref)
        r0 = resid(th)
        c0 = sum(v * v for v in r0)
        mu = 1e-3
        for _ in range(int(cfg["ik_iterations"])):
            jac = []
            for q in range(4):
                t2 = list(th)
                h = 0.05 if t2[q] + 0.05 <= hi[q] else -0.05
                t2[q] += h
                rq = resid(t2)
                jac.append([(b - a) / h for a, b in zip(r0, rq)])
            jtj = [[sum(jac[a][m] * jac[b][m] for m in range(len(r0))) for b in range(4)] for a in range(4)]
            jtr = [sum(jac[a][m] * r0[m] for m in range(len(r0))) for a in range(4)]
            improved, step = False, None
            for _t in range(6):
                A = [[jtj[a][b] + (mu * (1.0 + jtj[a][a]) if a == b else 0.0) for b in range(4)] for a in range(4)]
                step = ST._solve4(A, [-v for v in jtr])
                if step is None:
                    break
                t2 = [min(hi[q], max(lo[q], th[q] + step[q])) for q in range(4)]
                r2 = resid(t2)
                c2 = sum(v * v for v in r2)
                if c2 < c0:
                    th, r0, c0, mu = t2, r2, c2, max(1e-6, mu / 3.0)
                    improved = True
                    break
                mu *= 4.0
            if not improved or max(abs(v) for v in step or [0.0]) < 1e-3:
                break
        for j, v in zip(idx, th):
            x[j] = v
        miss.append((math.sqrt(sum(v * v for v in r0[0:3])) * sm_, math.sqrt(sum(v * v for v in r0[3:6])) * se_))
    return miss


def _target_sigmas(ev: list | None, cfg: dict) -> list:
    base, unseen = cfg["ik_position_sigma_m"], cfg["ik_unseen_sigma_m"]
    if not ev or not cfg["ik_evidence_sigma"]:
        return [base] * (len(ev) if ev else 0)
    lo = cfg["evidence_floor"]
    out = []
    for v in ev:
        t = max(0.0, min(1.0, (v - lo) / max(1e-9, 1.0 - lo)))      # 0 = no evidence, 1 = full
        out.append(math.exp(math.log(unseen) + t * (math.log(base) - math.log(unseen))))
    return out


# ---------------------------------------------------------------- one character in one shot

def stabilize_track(model, xs: dict, *, fps: float, floor: float = 0.0, limits: dict | None = None,
                    detections: dict | None = None, cameras: dict | None = None, raster=None,
                    constraints_shot: dict | None = None, root: str = "", fitted: dict | None = None,
                    config: dict | None = None, reliability: dict | None = None) -> dict:
    """auto-v2 for one character in one shot (see the module docstring). reliability: {frame: {keypoint: (weight,
    class)}} of this track (landmarkrel.weights_for) or None."""
    from . import projection as P
    cfg = config or resolve_config()
    t0 = time.time()
    fs = sorted(xs)
    k = MQ.half_window(fps)
    rep = {"frames": [fs[0], fs[-1]] if fs else None, "fps": fps, "config_profile": cfg.get("profile"),
           "version": VERSION}
    if len(fs) < 2 * k + 2 or any(b != a + 1 for a, b in zip(fs, fs[1:])):
        rep["note"] = ("unchanged: a single-frame or very short shot (fewer than 2 x the window + 2 frames)"
                       if len(fs) < 2 * k + 2 else "unchanged: the frames are not consecutive")
        return {"x": {f: list(xs[f]) for f in fs}, "report": rep, "changed": False}
    rel = reliability if cfg["reliability"] else None
    uses = set(cfg["reliability_uses"] or ()) if rel else set()
    det_all = detections
    det_clean = clean_detections(detections, rel, tuple(cfg["reliability_clean_classes"]))
    det = det_clean if "support" in uses else detections           # support ratios
    det_noise = det_clean if "noise" in uses else (mix_detections(detections, det_clean, LIMB_KEYPOINTS)
                                                   if "noise_limbs" in uses else detections)   # keypoint noise (guard)
    det_guard = det_clean if "guard" in uses else (mix_detections(detections, det_clean, LIMB_KEYPOINTS)
                                                   if "guard_limbs" in uses else detections)   # guard targets
    det_fc = det_clean if "contacts" in uses else detections       # foot contact evidence
    rel_ev = rel if "evidence" in uses else None                   # evidence weights (IK sigmas)
    X = [list(xs[f]) for f in fs]
    n = len(fs)
    chans = ST._channels(model, X, floor)
    sel = set(cfg["parts"]) if cfg["parts"] else set(ST.CHANNELS)
    height_px, static_point = None, None
    if cameras and raster is not None:
        hs = []
        for f, x in zip(fs, X):
            w = model.world_transforms(*PF.to_pose(x, floor))
            uv = [q for p in PARTS for q in P.project(cameras[f], raster, model.box_corners(w, p)) if q is not None]
            if uv:
                hs.append(max(q[1] for q in uv) - min(q[1] for q in uv))
        height_px = MQ.quantile(hs, 0.5)
        pel = [model.world_transforms(*PF.to_pose(x, floor))["torso"][1] for x in X]
        static_point = [sum(p[i] for p in pel) / n for i in range(3)]
    sup = MQ.support_ratios(det, fs, fps, height_px or 1000.0, cameras=cameras, raster=raster,
                            static_point=static_point)[0] if det else {}
    if "rapid" in uses:
        # (R13-D) a limb keypoint whose fast motion the image confirms (reliability class rapid_motion: the tracked
        # patches follow it) counts as full support for its limb's channels (dilated as any support by cutoffs)
        for ch, pairs in MQ.SUPPORT_KEYPOINTS.items():
            if ch in ("torso", "head"):
                continue
            for f in fs:
                r = rel.get(f) or {}
                if any((r.get(kp) or (0.0, ""))[1] == "rapid_motion" for kp, _ in pairs):
                    cur = sup.setdefault(ch, {})
                    cur[f] = max(cur.get(f, 0.0), cfg["support_hi"])
    events, contact_list = ST.contact_events(constraints_shot, root, fs)
    ev_channels = {}
    for ev, parts in events.items():
        chs = set(ST.ROOT_CHANNELS)
        for p in parts:
            chs.update(ST._chain(p))
            chs.update(c for c, (up, low) in ST.LIMB_POS.items() if p in (up, low))
        for d in range(-int(cfg["event_half_frames"]), int(cfg["event_half_frames"]) + 1):
            ev_channels.setdefault(ev + d, {})
            for c in chs:
                ev_channels[ev + d][c] = cfg["event_factor"]
    # ---- foot contacts (R13-A) on the solved poses
    contacts, seen_legs, foot_tr = None, set(), {}
    if cfg["foot_contacts"]:
        contacts = FC.detect(model, xs, fps=fps, floor=floor, floor_status_=FC.floor_status(constraints_shot),
                             detections=det_fc, cameras=cameras, raster=raster, height_px=height_px,
                             config=FC.resolve_config(cfg.get("foot_contact_overrides")))
        foot_tr = FC.transitions(contacts)
    excl = {}
    for side, evs in foot_tr.items():
        for f, kind in evs:
            i = fs.index(f)
            for c in LEG_CHANNELS[side]:
                excl.setdefault(c, set()).update(range(i - k, i + k + 1))
                if not any(c.endswith(t) for t in (cfg["foot_event_channels"] or ())):
                    continue
                for d in range(-int(cfg["foot_event_half_frames"]), int(cfg["foot_event_half_frames"]) + 1):
                    cur = ev_channels.setdefault(f + d, {})
                    cur[c] = min(cur.get(c, 1.0), cfg["foot_event_factor"])
    efac = endpoint_factors(n, k, cfg["endpoint_max_boost"]) if cfg["endpoint_boost"] else [1.0] * n
    # ---- per channel setup
    setup = {}

    def make(name, kind, ys, unit_floor, csup):
        if cfg["foot_noise_exclude"] and name in excl:
            sigma = noise_sigma_excluding(ys, fps, unit_floor, excl[name])
        else:
            sigma = ST.noise_sigma(ys, fps, unit_floor)
        observed = csup is not None
        fc = ST.cutoffs(fs, csup, observed, cfg, fps)
        lam = [ST.lam_of(c, fps) for c in fc]
        for i, f in enumerate(fs):
            fac = ev_channels.get(f, {}).get(name)
            if fac is not None:
                lam[i] *= fac
        a = [1.0 if (fitted is None or fitted.get(f, True)) else cfg["unfitted_data_weight"] for f in fs]
        ev = evidence_weights2(name, fs, det_all, rel_ev if (rel_ev is not None or "evidence_limbs" not in uses
                                                            or name not in LIMB_CHANNELS_ALL) else rel,
                               cfg["evidence_floor"])
        if ev:
            a = [u * v for u, v in zip(a, ev)]
        a = [u * (e if u >= 0.5 else 1.0) for u, e in zip(a, efac)]
        return {"kind": kind, "ys": ys, "sigma": sigma, "fc": fc, "lam": lam, "a": a, "observed": observed,
                "released_by_guard": set(), "evidence": ev, "evidence_low_frames": sum(1 for v in (ev or []) if v < 0.5)}

    for name, (kind, vals) in chans.items():
        if name not in sel:
            continue
        ys = ST._chart(vals) if kind == "rot" else [list(v) for v in vals]
        uf = cfg["noise_floor_m"] if ST._unit(name) == "m" else cfg["noise_floor_deg"]
        setup[name] = make(name, kind, ys, uf, ST._channel_support(name, sup))
    limbs = {lb: v for lb, v in ST.LIMBS.items() if cfg["limb_ik"] and v[0] in sel and v[1] in sel}
    lim = limits or ST._limits_for(constraints_shot, root)
    ground = {}
    if cfg["ground_guard"]:
        w_in = [model.world_transforms(*PF.to_pose(x, floor)) for x in X]
        for lb, (up, low, _, _) in ST.LIMBS.items():
            if low.endswith("_shin"):
                ground[lb] = [OL.lowest_point(model, w, parts=(low,)) for w in w_in]
    if limbs:
        wx = [model.world_transforms(*PF.to_pose(x, floor)) for x in X]
        lmw = [model.landmarks_world(w) for w in wx]
        for lb, (up, low, jm, je) in limbs.items():
            base = [K.apply(w[up], (0.0, 0.0, 0.0)) for w in wx]
            for j, kn in (("mid", jm), ("end", je)):
                name = f"{lb}_{j}"
                ys = [MQ.vsub(lm[kn], b) for lm, b in zip(lmw, base)]
                setup[name] = make(name, "pos", ys, cfg["noise_floor_m"], ST._channel_support(name, sup))
    if contacts:
        for side in ("left", "right"):
            lb = f"{side}_leg"
            if lb in limbs and setup.get(f"{lb}_end", {}).get("observed") and contacts["legs"][side]["seen_frames"]:
                seen_legs.add(side)
    # ---- guard evidence from the clean detections
    kp_noise = {}
    if det_noise and cameras and raster is not None:
        for kn in ST.LANDMARK_CHANNELS:
            ser = {f: list(det_noise[f][kn][:2]) for f in fs if kn in (det_noise.get(f) or {})}
            if len(ser) >= 2 * k + 2:
                c0 = MQ.sg_weights(k)[k]
                hfd = MQ.point_series_metrics(ser, fps, k)["hf"]
                g = MQ.noise_of(hfd.values(), c0)
                kp_noise[kn] = {"global": g, "local": MQ.local_noise(hfd, ser, fps, g, c0)}
    guard_log = []
    out = X
    iters = int(cfg["guard_iterations"]) if cfg["guard"] else 0
    foot_rep = {}
    for it in range(iters + 1):
        sm = {name: ST.robust_smooth(s["ys"], s["a"], s["lam"], s["sigma"], data_knee=cfg["data_knee"],
                                     accel_knee=cfg["accel_knee"], iterations=cfg["iterations"], local_half=k)
              for name, s in setup.items()}
        out = ST._assemble(X, chans, setup, sm, lim)
        base_out = [list(x) for x in out]
        ik_miss, ground_lift = {}, {}
        wo = [model.world_transforms(*PF.to_pose(x, floor)) for x in out] if limbs else None
        for lb, chain in limbs.items():
            bo = [K.apply(w[chain[0]], (0.0, 0.0, 0.0)) for w in wo]
            tm = [MQ.vadd(v, b) for v, b in zip(sm[f"{lb}_mid"], bo)]
            te = [MQ.vadd(v, b) for v, b in zip(sm[f"{lb}_end"], bo)]
            # (R13-D) evidence-weighted targets (ik_evidence_limbs; default all four limbs). With the contact-
            # transition release on the legs (foot_event_factor < 1) the relaxed leg targets let a solver's
            # two-solution switch through (reference A27: left thigh step 14.8 -> 30 deg); without it they do not
            evl = lb in (cfg["ik_evidence_limbs"] or ())
            s_mid = (_target_sigmas(setup[f"{lb}_mid"]["evidence"], cfg) if evl else None) or [cfg["ik_position_sigma_m"]] * n
            s_end = (_target_sigmas(setup[f"{lb}_end"]["evidence"], cfg) if evl else None) or [cfg["ik_position_sigma_m"]] * n
            ik_miss[lb] = _limb_ik2(model, out, floor, chain, tm, te, lim, cfg, s_mid, s_end)
            seen = setup[f"{lb}_end"]["observed"] if f"{lb}_end" in setup else False
            if lb in ground and not seen:
                low = chain[1]
                z0 = [OL.lowest_point(model, model.world_transforms(*PF.to_pose(x, floor)), parts=(low,)) for x in out]
                tg = ST.ground_targets(ground[lb], z0, floor, cfg["ground_tolerance_m"], k)
                need = [0.0 if t is None or t <= z else ST._knee_bend_needed(model, out[i], floor, chain, t, lim)
                        for i, (t, z) in enumerate(zip(tg, z0))]
                kr = max(1, int(round(cfg["ground_ramp_s"] * fps)))
                bend = _envelope(need, kr)
                for i, b in enumerate(bend):
                    if b > 0.0:
                        ST._apply_bend(model, out[i], floor, chain, b, lim)
                ground_lift[lb] = [b if b > 0.0 else None for b in bend]
        if it == iters:
            break
        boosts = ST._guard(model, X, out, fs, floor, cfg, det_guard, cameras, raster, height_px, kp_noise,
                           contact_list, k=k)
        if not boosts:
            break
        guard_log.append({"iteration": it + 1, "frames": sorted({f for f, _, _ in boosts}),
                          "channels": sorted({c for _, cs, _ in boosts for c in cs}),
                          "contact_frames": sorted({f for f, _, kd in boosts if kd == "contact"})})
        lam_min = ST.lam_of(cfg["motion_cutoff_hz"], fps)
        for f, cs, kind in boosts:
            i = fs.index(f)
            for c in cs:
                if c not in setup:
                    continue
                if cfg["guard_mode"] == "release" and kind == "image":
                    for j in range(max(0, i - k), min(n, i + k + 1)):
                        setup[c]["lam"][j] = max(min(lam_min, setup[c]["lam"][j]), setup[c]["lam"][j] / cfg["guard_boost"])
                        setup[c]["released_by_guard"].add(j)
                else:
                    for j in (i - 1, i, i + 1):
                        if 0 <= j < n and (j == i or setup[c]["a"][j] >= 0.5):
                            setup[c]["a"][j] = min(64.0, setup[c]["a"][j] * cfg["guard_boost"])
    # ---- seen legs on the floor (R13-B), once on the final solution
    if cfg["foot_grounding"] and seen_legs:
        foot_rep = ground_seen_legs(model, out, base_out, setup, sm, fs, floor,
                                    ground_plan(contacts, seen_legs, n, cfg, fps), lim, cfg, fps, cameras=cameras)
    # ---- (R14, opt-in) unobserved legs planted on the floor
    plant_rep = {}
    if cfg["hidden_leg_plant"]:
        for side in ("left", "right"):
            lb = f"{side}_leg"
            if side in seen_legs or lb not in limbs or setup.get(f"{lb}_end", {}).get("observed"):
                continue
            plant_rep[side] = plant_hidden_leg(model, out, floor, ST.LIMBS[lb], lim, cfg, fps)
    # ---- report
    ground_rep = {}
    if ground:
        w_out = [model.world_transforms(*PF.to_pose(x, floor)) for x in out]
        tol_g = cfg["ground_tolerance_m"]
        for lb, zs in ground.items():
            low = ST.LIMBS[lb][1]
            zo = [OL.lowest_point(model, w, parts=(low,)) for w in w_out]
            g_in = [i for i, z in enumerate(zs) if abs(z - floor) <= tol_g]
            side = lb.split("_")[0]
            ground_rep[lb] = {
                "mode": "seen" if side in seen_legs else "hidden",
                "lowest_above_floor_mm": {"input_min": round(1000 * (min(zs) - floor), 2),
                                          "output_min": round(1000 * (min(zo) - floor), 2)},
                "grounded_input_frames": len(g_in),
                "grounded_frames_lifted_or_sunk": sum(1 for i in g_in if abs(zo[i] - zs[i]) > tol_g),
                "frames_below_floor": {"input": sum(1 for z in zs if z < floor - tol_g),
                                       "output": sum(1 for z in zo if z < floor - tol_g)}}
    changes = {}
    for name in setup:
        d = ST._channel_change(name, X, out, model, floor)
        changes[name] = {"max": round(max(d), 4), "median": round(sorted(d)[len(d) // 2], 4),
                         "frames_over_0_5": sum(1 for v in d if v > (0.005 if ST._unit(name) == "m" else 0.5)),
                         "unit": ST._unit(name)}
    rep.update({
        "channels": {name: {"noise_sigma": round(s["sigma"], 5), "unit": ST._unit(name), "observed": s["observed"],
                            "cutoff_hz": {"min": round(min(s["fc"]), 3), "median": round(sorted(s["fc"])[n // 2], 3),
                                          "max": round(max(s["fc"]), 3)},
                            "frames_released": sum(1 for c in s["fc"] if c > cfg["rest_cutoff_hz"] + 1e-9),
                            "guard_boosted_frames": sum(1 for v in s["a"] if v > 1.0 + 1e-9),
                            "evidence_low_frames": s.get("evidence_low_frames", 0),
                            "change": changes[name]} for name, s in setup.items()},
        "events": {str(f): sorted(v) for f, v in sorted(events.items())},
        "foot_events": {side: [[f, kd] for f, kd in evs] for side, evs in foot_tr.items()},
        "foot_contacts": FC.public(contacts) if contacts else None,
        "foot_grounding": foot_rep, "seen_legs": sorted(seen_legs),
        "reliability_used": bool(rel),
        "hidden_leg_plant": plant_rep or None,
        "guard": guard_log, "figure_height_px": round(height_px, 1) if height_px else None,
        "limb_ik_miss_mm": {lb: {"mid": {"median": round(1000 * MQ.quantile([a for a, _ in v], 0.5), 2),
                                         "max": round(1000 * max(a for a, _ in v), 2)},
                                 "end": {"median": round(1000 * MQ.quantile([b for _, b in v], 0.5), 2),
                                         "max": round(1000 * max(b for _, b in v), 2)}}
                            for lb, v in (ik_miss if limbs else {}).items()},
        "ground": ground_rep, "seconds": round(time.time() - t0, 3)})
    return {"x": {f: out[i] for i, f in enumerate(fs)}, "report": rep, "changed": True,
            "cutoff_per_frame": {name: dict(zip(fs, [round(c, 3) for c in s["fc"]])) for name, s in setup.items()}}


# ---------------------------------------------------------------- whole records

def stabilize_record(record: dict, plan: dict, constraints: dict, observations: dict, spec: dict, *,
                     config: dict | None = None, characters=None, frame_start: int = 1,
                     reliability: dict | None = None) -> dict:
    """As stabilize.stabilize_record, with auto-v2 per track (reliability: a landmarkrel document or None)."""
    from . import projection as P
    from .sceneplan import validate_plan
    cfg = config or resolve_config()
    t0 = time.time()
    src = observations["source"]
    fps = float(src["fps"]["value"]) if isinstance(src.get("fps"), dict) else float(src.get("fps") or 24.0)
    raster = P.Raster(src["width"], src["height"], tuple(src.get("pixel_aspect") or (1.0, 1.0)))
    norm = validate_plan(copy.deepcopy(plan), spec=spec)
    new_rec = copy.deepcopy(record)
    new_plan = copy.deepcopy(plan)
    shots_c = {s.get("segment"): s for s in (constraints or {}).get("shots") or []}
    report = {"segments": {}}
    by_root = {c["root"]: c for c in new_plan["characters"]}
    for seg in new_rec.get("segments") or []:
        sr = seg.get("solver_result") or {}
        cams = MQ.segment_cameras(seg, norm, frame_start)
        srep = {"source_frames": seg.get("source_frames"), "single_frame": seg.get("single_frame"), "characters": {}}
        for ch in sr.get("characters") or []:
            root = ch["character"]
            if characters and root not in characters:
                srep["characters"][root] = {"note": "not selected (--character)"}
                continue
            xs = {d["frame"]: MQ.vector(d["x"]) for d in ch["per_frame"]}
            model = MQ.model_of(spec, ch)
            det = MQ.detections_of(observations, ch["track_id"]) if ch.get("track_id") else None
            relw = LR.weights_for(reliability, ch["track_id"]) if ch.get("track_id") else None
            fitted = {d["frame"]: d.get("source") in ("refined", "key_refined", "key", "fitted") or
                      d.get("status") in ("converged", "stalled") for d in ch["per_frame"]}
            res = stabilize_track(model, xs, fps=fps, floor=sr.get("floor_z") or 0.0,
                                  limits=ST._limits_for(shots_c.get(seg["id"]), root), detections=det, cameras=cams,
                                  raster=raster, constraints_shot=shots_c.get(seg["id"]), root=root, fitted=fitted,
                                  config=cfg, reliability=relw)
            srep["characters"][root] = res["report"]
            if not res["changed"]:
                continue
            for d in ch["per_frame"]:
                old = d["x"]
                d["x"] = MQ.x_dict(res["x"][d["frame"]])
                d["stabilized"] = {"from_x": old}
            ch["stabilization"] = {"version": VERSION, "report": res["report"],
                                   "cutoff_hz_per_frame": res["cutoff_per_frame"]}
            pc = by_root.get(root)
            if pc is not None:
                lo, hi = seg["source_frames"]
                keep_r = [kk for kk in pc["root_keys"] if not lo + frame_start <= kk["frame"] <= hi + frame_start]
                rk, pk = ST.plan_character_keys({f: MQ.vector(MQ.x_dict(v)) for f, v in res["x"].items()},
                                                sr.get("floor_z") or 0.0, frame_start)
                pc["root_keys"] = sorted(keep_r + rk, key=lambda q: q["frame"])
                for p in PARTS:
                    keep = [kk for kk in pc["part_keys"].get(p, []) if not lo + frame_start <= kk["frame"] <= hi + frame_start]
                    pc["part_keys"][p] = sorted(keep + pk[p], key=lambda q: q["frame"])
        report["segments"][seg["id"]] = srep
    report["seconds"] = round(time.time() - t0, 3)
    report["fps"] = fps
    return {"record": new_rec, "plan": new_plan, "report": report}
