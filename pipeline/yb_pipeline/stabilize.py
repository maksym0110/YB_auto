"""(v0.7 R12.1-C/D/E/F) Adaptive temporal stabilization of solved characters: a post-solve stage. Stdlib only.

Why (R12.1 report §3): the solver refines every in-between frame on its own, pulled only weakly (sigma 12 deg) toward
the line between its key frames, so the keypoint detector's frame-to-frame noise passes into the 3D pose with a gain
of about one (synthetic: exact keypoints -> 0.03 deg high-frequency residual, 0.5 % keypoint noise -> 0.85 deg torso,
1.5-1.9 deg upper arms). The stage removes motion that the detections do not support and keeps what they show.

What it does, per shot segment and per character (never across a shot boundary; a shot shorter than the window is
left unchanged):
1. Channels (MOTION_STABILIZATION_SPEC.md §4):
   - root: horizontal position (m), pelvis height (m), yaw (deg, unwrapped);
   - torso: its WORLD rotation (what the chest band shows), so root yaw and torso twist cannot trade noise;
   - every other part: its rotation relative to the parent (ball joints) or its hinge angle (forearms, shins);
   - limb joints (elbow / knee and wrist / ankle landmarks, limb_ik): their positions relative to the limb's base
     joint (shoulder / hip) in world axes (m); after smoothing they are placed on the stabilized body's base joint
     and reached by a per-frame limb IK (upper part 3 angles + hinge, the hinge held near its own smoothed angle
     by ik_hinge_sigma_deg, every angle within ik_max_dev_deg of its smoothed value: a target the limb cannot reach
     must not twist it), so hands and feet follow smoothed paths.
   Rotations are smoothed in the increment chart: theta_f = theta_{f-1} + log(R_f R_{f-1}^T) (deg vectors). The
   smoothed chart s gives the correction delta_f = s_f - theta_f, applied as R'_f = exp(delta_f) R_f. No Euler angle
   and no quaternion sign enters the smoother, so wrap-around and sign flips cannot occur.
2. Smoother: per channel, a robust Whittaker (second-difference) smoother, non-causal (no delay):
       min  sum_f a_f h_d(|s_f - y_f| / sigma)  +  sum_f lambda_f a~ h_a(|s_{f-1} - 2 s_f + s_{f+1}| / (sigma sqrt 6))
   h_d, h_a Huber (knees `data_knee`, `accel_knee`); sigma = the channel's own noise, estimated robustly from its
   quadratic Savitzky-Golay residual; solved by iteratively reweighted least squares on the pentadiagonal system.
   lambda_f = 1 / (2 sin(pi fc_f / fps))^4: the smoother's half-power cutoff is fc_f (Hz), so the strength is
   frame-rate independent.
3. Automatic strength (no per-task setting): fc_f per channel and frame from the DETECTIONS of the part's own
   keypoints relative to its parent's (motionquality.PART_KEYPOINTS; the root: the body centre relative to a static
   world point, which removes the camera's motion): support ratio r = low-passed speed / keypoint noise. r <= support_lo
   -> rest_cutoff_hz (resting limb, strong); r >= support_hi -> motion_cutoff_hz (rapid supported motion, nearly
   untouched); linear in between; dilated by support_dilate_s so onsets and ends are kept. A part never seen ->
   unobserved_cutoff_hz; frames without its keypoints -> rest_cutoff_hz (continuity).
4. Contact events (declared contacts of the character in the shot's constraints): at the onset and the release the
   acceleration term of the contacting chain is released (x event_factor) for +-event_half_frames, so a fast release
   stays fast.
5. Guards, iterated up to guard_iterations times: a confident keypoint whose mean residual against its detections
   over +-the window grows by more than max(guard_noise_factor x its local noise / sqrt(samples), guard_min_frac_h
   x figure height) beyond the input's, or which the stabilization moves (window RMS) by more than
   guard_rms_factor x its noise while its error grows (a systematic departure or a smoothed-away fast motion, not
   one noisy detection) relaxes the smoothing (lambda / guard_boost, not below motion_cutoff_hz's) of the channels that
   move it, over +-the window around that frame (guard_mode "release"; "pin" raises the input's data weight
   instead); a declared contact whose proxy leaves its region (or penetrates the solid) by more than
   contact_tolerance_m beyond the input raises the input's data weight of the contacting chain (pinned: the input
   met the contact).
6. Back to the solver vector: Euler XYZ on the branch nearest the input, angles unwrapped to the input, clamped to the
   joint limits (the shot's constraints or reconschema.DEFAULT_LIMITS).
7. Ground (hidden legs, ground_guard): after the leg IK, for a leg without detection support of its knee and ankle
   (ground_observed_legs False), a target height per frame for the shin's lowest outline point: the input's where the
   input's sole was grounded (within ground_tolerance_m of the floor), never lower than min(input, floor), smoothed
   in time (ground_targets). Soles are only RAISED: per frame the extra knee bend that reaches the target
   (_knee_bend_needed: closed form from the triangle hip - knee - sole, secant-refined), then an envelope of those
   bends over +-ground_ramp_s (running maximum, then moving mean: never less than needed, ramped in and out), applied
   with the thigh turned so that the sole rises along its line from the hip (_apply_bend). Only the height: the
   foot's place on the floor follows the smoothing, so a hidden foot is not anchored. Every leg's sole heights are
   reported (report["ground"]). R12.1: without this t001's smoothed hidden legs went 11-13.5 mm into the floor; a
   per-frame hold inside the IK made hidden thighs jump 11-38 deg between frames; a per-frame knee correction without
   the envelope made hidden knees jump 15 deg (near straight, the first millimetres of lift need the most bend); the
   envelope on SEEN legs bent walking knees (synthetic walking rotation error 6.6 -> 11.0 deg).
8. Ground (seen legs; OPT-IN, ground_seen_legs False by default): a leg WITH detection support is never bent; with
   ground_seen_legs a frame where its sole is more than ground_tolerance_m below min(input, floor) becomes guard
   evidence (_ground_boosts, pin mode) for the leg's channels and the root height, so the smoother follows the input
   there. R12.1 validation: on synthetic walking the smoothed soles went 12.4 mm into the floor on 19 of 48 frames
   (march 8.1 mm on 28); with the option 10.1 mm on 7 and 5.9 mm on 12 (the rest comes from the smoothed torso and
   hips; more guard rounds or a stronger pull did not change it). But on the real reference clips the pins bring
   the solver's own leg errors back: A21 gained a 27.4 deg thigh step, A27 kept its 43 deg thigh switch (without the
   option: 21.7 and 20.9 deg max), also when the thigh itself was left out of the pinned channels. So it stays off.
   Raising the IK targets instead did not work: a near-straight stance leg rises only by bending the knee, which the
   hinge prior holds.

Nothing here changes the camera, the environment, L2's geometry or proportions; joints stay attached because only
the solver vector changes and the plan is regenerated from it."""
from __future__ import annotations

import copy
import hashlib
import math
import time
from pathlib import Path

from . import contacts as CT
from . import kinematics as K
from . import motionquality as MQ
from . import outline as OL
from . import posefit as PF
from .basemodel import PARTS
from .headtrack import _band_solve

VERSION = "yb.stabilize/1"
STABILIZER_FILES = ("stabilize.py", "motionquality.py")
DEFAULTS = {
    "rest_cutoff_hz": 1.6,
    "motion_cutoff_hz": 8.0,
    "unobserved_cutoff_hz": 1.0,
    "support_lo": 1.5,
    "support_hi": 4.0,
    "support_dilate_s": 0.125,
    "data_knee": 3.0,
    "accel_knee": 3.0,
    "event_half_frames": 1,
    "event_factor": 0.02,
    "guard": True,
    "guard_noise_factor": 1.5,
    "guard_min_frac_h": 0.002,
    "guard_rms_factor": 1.5,    # ... or the stabilization moves it (window RMS) by more than this x its noise
    "guard_boost": 4.0,
    "guard_iterations": 3,
    "guard_mode": "pin",        # pin: raise the input's data weight there; release: relax the smoothing around it
    "contact_tolerance_m": 0.003,
    "noise_floor_deg": 0.02,
    "noise_floor_m": 0.0002,
    "unfitted_data_weight": 0.25,
    "evidence_floor": 0.1,      # data weight of a frame where none of the channel's own keypoints is detected
    "limb_ik": True,
    "limb_targets": "relative",  # limb joint positions smoothed from the limb's base joint (shoulder / hip): "relative";
                                 # "world" (R12.1 S1/S2) let a smoothed root or torso stretch a near-straight limb
    "ground_guard": True,       # leg IK: a sole never lower than the input's (or the floor); a grounded one stays grounded
    "ground_tolerance_m": 0.003,  # an input sole within this of the floor counts as grounded on that frame
    "ground_ramp_s": 0.25,      # knee corrections are ramped in and out over +- this (an envelope in angle space)
    "ground_seen_legs": False,  # opt-in: a seen leg's sole more than ground_tolerance_m below min(input, floor) is
                                # guard evidence (its leg channels and the root height pinned toward the input there).
                                # R12.1: fewer synthetic walking soles in the floor, but on the real references the
                                # pins brought the solver's leg flips back (A21 27.4 deg, A27 43 deg steps)
    "ground_observed_legs": False,  # False: only legs without detection support (hidden legs) are corrected; a seen
                                    # leg is held by its detections (R12.1: the envelope bent walking knees)
    "ik_position_sigma_m": 0.005,
    "ik_angle_sigma_deg": 8.0,
    "ik_hinge_sigma_deg": 1.0,  # the hinge's pull toward its own smoothed angle: a near-straight hinge barely moves the
                                # end point (0.6 mm/deg), so position targets alone swung t001's resting elbow by 10 deg
    "ik_max_dev_deg": 12.0,     # the IK moves no angle more than this from its smoothed value (1.5 x ik_angle_sigma_deg;
                                # R12.1: t001, S01, A21 need <= 11.1 deg; on A27 unreachable leg targets twisted the
                                # thigh by 45 deg into implausible poses); 0 = joint limits only
    "ik_iterations": 8,
    "iterations": 6,
    "parts": None,              # None = every part and the root; or a list of channel names
}
PROFILES = {"auto-v1": {}}      # the defaults above; a profile only names a reproducible set of values
CHANNELS = ("root_xy", "root_z", "root_yaw", "torso") + tuple(p for p in PARTS if p != "torso")
# limb chains: (upper part, lower part (hinge), middle joint keypoint, end keypoint)
LIMBS = {"left_arm": ("left_upper_arm", "left_forearm", "left_elbow", "left_wrist"),
         "right_arm": ("right_upper_arm", "right_forearm", "right_elbow", "right_wrist"),
         "left_leg": ("left_thigh", "left_shin", "left_knee", "left_ankle"),
         "right_leg": ("right_thigh", "right_shin", "right_knee", "right_ankle")}
# position channels of the limb joints (m; relative to the limb's base joint, world axes): smoothed like the
# rotations, reached by the per-frame limb IK
LIMB_POS = {f"{lb}_{j}": (up, low) for lb, (up, low, _, _) in LIMBS.items() for j in ("mid", "end")}
ROOT_CHANNELS = ("root_xy", "root_z", "root_yaw")
# channel -> the keypoints whose detection on a frame makes that frame's solved value evidence (the data weight
# falls to evidence_floor where none of them is detected: the smoother then bridges from the detected neighbours
# instead of following the solver's unsupported guess)
_BODY = ("left_shoulder", "right_shoulder", "left_hip", "right_hip")
EVIDENCE_KEYPOINTS = {
    "root_xy": _BODY, "root_z": _BODY, "root_yaw": _BODY, "torso": _BODY,
    "head": ("nose", "left_eye", "right_eye", "left_ear", "right_ear"),
    "left_upper_arm": ("left_elbow", "left_wrist"), "right_upper_arm": ("right_elbow", "right_wrist"),
    "left_forearm": ("left_wrist",), "right_forearm": ("right_wrist",),
    "left_thigh": ("left_knee", "left_ankle"), "right_thigh": ("right_knee", "right_ankle"),
    "left_shin": ("left_ankle",), "right_shin": ("right_ankle",),
    "left_arm_mid": ("left_elbow",), "right_arm_mid": ("right_elbow",),
    "left_arm_end": ("left_wrist",), "right_arm_end": ("right_wrist",),
    "left_leg_mid": ("left_knee",), "right_leg_mid": ("right_knee",),
    "left_leg_end": ("left_ankle",), "right_leg_end": ("right_ankle",),
}
# keypoint -> channels whose change moves it (the guard raises their data weight)
LANDMARK_CHANNELS = {
    "nose": ("head", "torso"), "left_eye": ("head", "torso"), "right_eye": ("head", "torso"),
    "left_ear": ("head", "torso"), "right_ear": ("head", "torso"),
    "left_shoulder": ("torso",) + ROOT_CHANNELS, "right_shoulder": ("torso",) + ROOT_CHANNELS,
    # a limb keypoint raises only its own limb's channels: the torso is held by the shoulders and hips (R12.1: letting
    # the arms pull the torso back toward the input brought the torso's vibration back)
    "left_elbow": ("left_upper_arm", "left_arm_mid"), "right_elbow": ("right_upper_arm", "right_arm_mid"),
    "left_wrist": ("left_forearm", "left_upper_arm", "left_arm_end"),
    "right_wrist": ("right_forearm", "right_upper_arm", "right_arm_end"),
    "left_hip": ("torso",) + ROOT_CHANNELS, "right_hip": ("torso",) + ROOT_CHANNELS,
    "left_knee": ("left_thigh", "left_leg_mid"), "right_knee": ("right_thigh", "right_leg_mid"),
    "left_ankle": ("left_shin", "left_thigh", "left_leg_end"), "right_ankle": ("right_shin", "right_thigh", "right_leg_end"),
}


def stabilizer_sha256() -> str:
    h = hashlib.sha256()
    here = Path(__file__).parent
    for name in STABILIZER_FILES:
        h.update(name.encode())
        h.update(hashlib.sha256((here / name).read_bytes()).hexdigest().encode())
    return h.hexdigest()


def resolve_config(profile: str | None = "auto-v1", overrides: dict | None = None) -> dict:
    if profile not in PROFILES:
        raise ValueError(f"unknown stabilization profile {profile!r}; known: {sorted(PROFILES)}")
    cfg = dict(DEFAULTS, **PROFILES[profile], profile=profile)
    for k, v in (overrides or {}).items():
        if k not in DEFAULTS:
            raise ValueError(f"unknown stabilization setting {k!r}")
        cfg[k] = v
    if not 0 < cfg["rest_cutoff_hz"] <= cfg["motion_cutoff_hz"]:
        raise ValueError("rest_cutoff_hz must be > 0 and <= motion_cutoff_hz")
    if cfg["guard_mode"] not in ("release", "pin"):
        raise ValueError("guard_mode must be 'release' or 'pin'")
    if cfg["limb_targets"] not in ("relative", "world"):
        raise ValueError("limb_targets must be 'relative' or 'world'")
    if cfg["support_hi"] <= cfg["support_lo"]:
        raise ValueError("support_hi must be > support_lo")
    if cfg["parts"] is not None and not set(cfg["parts"]) <= set(CHANNELS):
        raise ValueError(f"unknown channels {sorted(set(cfg['parts']) - set(CHANNELS))}; known: {list(CHANNELS)}")
    return cfg


# ---------------------------------------------------------------- the smoother

def lam_of(cutoff_hz: float, fps: float) -> float:
    """Whittaker penalty whose half-power cutoff is cutoff_hz at this frame rate (cutoff kept below 0.45 fps)."""
    w = math.pi * min(cutoff_hz, 0.45 * fps) / fps
    return 1.0 / (2.0 * math.sin(w)) ** 4


def noise_sigma(ys: list, fps: float, floor: float) -> float:
    """Robust per-axis noise of a vector series: MAD of its quadratic Savitzky-Golay residual, de-biased."""
    k = MQ.half_window(fps)
    w = MQ.sg_weights(k)
    n, dim = len(ys), len(ys[0]) if ys else 1
    res = []
    for i in range(k, n - k):
        for c in range(dim):
            res.append(ys[i][c] - sum(w[j + k] * ys[i + j][c] for j in range(-k, k + 1)))
    if not res:
        return floor
    med = sorted(res)[len(res) // 2]
    mad = sorted(abs(r - med) for r in res)[len(res) // 2]
    return max(floor, 1.4826 * mad / math.sqrt(max(1e-9, 1.0 - w[k])))


def robust_smooth(ys: list, a: list, lam: list, sigma: float, *, data_knee: float, accel_knee: float,
                  iterations: int, local_half: int = 3) -> list:
    """ys: n vectors; a: n data weights; lam: n acceleration weights (used at 1..n-2); local_half: half window
    (frames) of the local residual scale (MotionQuality.half_window(fps)). Returns n vectors."""
    n = len(ys)
    if n < 3:
        return [list(y) for y in ys]
    dim = len(ys[0])
    s = [list(y) for y in ys]
    acc_scale = sigma * math.sqrt(6.0)
    # data-term scale per frame: max(sigma, the local median residual of the first (least-squares) pass): an isolated
    # spike stands out against its neighbours and is down-weighted; the smoother's own systematic bias at the turning
    # points of a large motion raises its neighbours' residuals too and is NOT treated as an outlier (otherwise the
    # down-weighting flattens the peaks further: R12.1 synthetic head turn, amplitude 0.86)
    m_dim = {1: 0.6745, 2: 1.1774, 3: 1.5382}.get(dim, math.sqrt(dim))
    hw = max(1, int(local_half))
    scale = [sigma] * n
    for it in range(max(1, iterations)):
        if it == 1:
            r = [MQ.vnorm(MQ.vsub(s[i], ys[i])) for i in range(n)]
            scale = [max(sigma, sorted(r[max(0, i - hw):i + hw + 1])[len(r[max(0, i - hw):i + hw + 1]) // 2] / m_dim)
                     for i in range(n)]
        wd = []
        for i in range(n):
            e = MQ.vnorm(MQ.vsub(s[i], ys[i])) / scale[i]
            wd.append(a[i] * (1.0 if e <= data_knee else data_knee / e))
        wa = [0.0] * n
        for i in range(1, n - 1):
            acc = MQ.vnorm([s[i - 1][c] - 2 * s[i][c] + s[i + 1][c] for c in range(dim)]) / acc_scale
            wa[i] = lam[i] * (1.0 if acc <= accel_knee else accel_knee / acc)
        dg, o1, o2 = [0.0] * n, [0.0] * (n - 1), [0.0] * (n - 2)
        for i in range(n):
            dg[i] += wd[i]
        for i in range(1, n - 1):
            w = wa[i]
            dg[i - 1] += w
            dg[i] += 4 * w
            dg[i + 1] += w
            o1[i - 1] += -2 * w
            o1[i] += -2 * w
            o2[i - 1] += w
        new = [[0.0] * dim for _ in range(n)]
        for c in range(dim):
            col = _band_solve(dg, o1, o2, [wd[i] * ys[i][c] for i in range(n)])
            for i in range(n):
                new[i][c] = col[i]
        done = max(MQ.vnorm(MQ.vsub(p, q)) for p, q in zip(new, s)) < 1e-6 * max(1.0, sigma)
        s = new
        if done:
            break
    return s


# ---------------------------------------------------------------- channels of one character

def _unwrap(vals):
    out = []
    for v in vals:
        if out:
            while v - out[-1] > 180.0:
                v -= 360.0
            while v - out[-1] < -180.0:
                v += 360.0
        out.append(v)
    return out


def _channels(model, xs: list, floor: float) -> dict:
    """{channel: ("vec", [vectors]) | ("rot", [rotation matrices])} of consecutive frames."""
    ch = {"root_xy": ("vec", [[x[0], x[1]] for x in xs]), "root_z": ("vec", [[x[3]] for x in xs]),
          "root_yaw": ("vec", [[y] for y in _unwrap([x[2] for x in xs])])}
    tors = []
    for x in xs:
        r = K.euler_xyz((0.0, 0.0, x[2]))
        tors.append(K.mat3_mul(K.mat3_mul(r, K.REST_TORSO), K.euler_xyz(_part(x, "torso"))))
    ch["torso"] = ("rot", tors)
    for p in PARTS:
        if p == "torso":
            continue
        if p in PF.HINGES:
            ch[p] = ("vec", [[x[PF.INDEX[f"{p}.x"]]] for x in xs])
        else:
            ch[p] = ("rot", [K.euler_xyz(_part(x, p)) for x in xs])
    return ch


def _part(x, p):
    return tuple(x[PF.INDEX[f"{p}.{a}"]] for a in "xyz")


def _chart(rots: list) -> list:
    th = [[0.0, 0.0, 0.0]]
    for a, b in zip(rots, rots[1:]):
        th.append(MQ.vadd(th[-1], MQ.log_rot(K.mat3_mul(b, K.mat3_t(a)))))
    return th


def _euler_near(r, ref) -> list:
    """Euler XYZ (deg) of r on the branch nearest `ref`, each angle unwrapped to ref."""
    e = K.matrix_to_euler_xyz(r)
    alt = [e[0] + 180.0, 180.0 - e[1], e[2] + 180.0]
    best = None
    for cand in (e, alt):
        c = []
        for v, rv in zip(cand, ref):
            while v - rv > 180.0:
                v -= 360.0
            while v - rv < -180.0:
                v += 360.0
            c.append(v)
        d = sum((u - v) ** 2 for u, v in zip(c, ref))
        if best is None or d < best[0]:
            best = (d, c)
    return best[1]


def _limits_for(constraints_shot: dict | None, root: str) -> dict:
    from .reconschema import DEFAULT_LIMITS
    lim = copy.deepcopy(DEFAULT_LIMITS)
    ch = ((constraints_shot or {}).get("characters") or {}).get(root) or {}
    for p, v in (ch.get("limits") or {}).items():
        if p in lim:
            lim[p] = v
    return lim


# ---------------------------------------------------------------- evidence

def cutoffs(frames: list, support: dict | None, observed: bool, cfg: dict, fps: float) -> list:
    """Cutoff (Hz) per frame of one channel from its support ratios (None = never observed)."""
    if not observed or support is None:
        return [cfg["unobserved_cutoff_hz"]] * len(frames)
    lo, hi = cfg["support_lo"], cfg["support_hi"]
    raw = []
    for f in frames:
        r = support.get(f)
        t = 0.0 if r is None else min(1.0, max(0.0, (r - lo) / (hi - lo)))
        raw.append(cfg["rest_cutoff_hz"] + t * (cfg["motion_cutoff_hz"] - cfg["rest_cutoff_hz"]))
    d = max(0, int(round(cfg["support_dilate_s"] * fps)))
    return [max(raw[max(0, i - d):i + d + 1]) for i in range(len(raw))]


def _channel_support(ch: str, sup: dict):
    if ch in ROOT_CHANNELS or ch == "torso":
        cands = [c for c in (sup.get("centre"), sup.get("torso")) if c]
    elif ch in LIMB_POS:
        up, low = LIMB_POS[ch]
        cands = [c for c in (sup.get(up), sup.get(low)) if c]
    else:
        cands = [c for c in (sup.get(ch),) if c]
    if not cands:
        return None
    fs = set().union(*[set(c) for c in cands])
    return {f: max(c.get(f, 0.0) for c in cands) for f in fs}


def contact_events(constraints_shot: dict | None, root: str, frames: list) -> tuple:
    """(events {frame: [parts]}, contact list [(part, frames set, surface_contact)]) of the character's declared
    contacts; entries of one contact (same id and proxy part) are merged; an event inside the shot only."""
    ch = ((constraints_shot or {}).get("characters") or {}).get(root) or {}
    groups = {}
    for c in ch.get("contacts") or []:
        sc = c.get("surface_contact") or {}
        part = (sc.get("proxy") or {}).get("part") or c.get("part")
        fr = c.get("frames")
        if not part or not fr:
            continue
        key = (sc.get("contact_id") or c.get("id") or "?", part)
        g = groups.setdefault(key, {"part": part, "frames": set(), "entries": []})
        g["frames"].update(range(fr[0], fr[1] + 1))
        if sc.get("region"):
            g["entries"].append((set(range(fr[0], fr[1] + 1)), sc))
    lo, hi = frames[0], frames[-1]
    events, lst = {}, []
    for g in groups.values():
        fs = sorted(g["frames"])
        runs, cur = [], [fs[0]]
        for f in fs[1:]:
            if f == cur[-1] + 1:
                cur.append(f)
            else:
                runs.append(cur)
                cur = [f]
        runs.append(cur)
        for r in runs:
            for ev in (r[0], r[-1] + 1):
                if lo < ev <= hi:
                    events.setdefault(ev, []).append(g["part"])
        lst.append((g["part"], g["frames"], g["entries"]))
    return events, lst


def evidence_weights(name: str, fs: list, detections: dict | None, floor_w: float) -> list | None:
    """Per frame data weight of a channel from the presence of its own keypoints' detections: 1 with all of them,
    evidence_floor with none, linear in between. None (= no change) when the channel's keypoints are never detected
    (an unobserved part keeps the solver's values as data) or there are no detections."""
    kps = EVIDENCE_KEYPOINTS.get(name)
    if not detections or not kps:
        return None
    fr = [sum(1 for kn in kps if kn in (detections.get(f) or {})) / len(kps) for f in fs]
    if not any(fr):
        return None
    return [floor_w + (1.0 - floor_w) * v for v in fr]


def _chain(part: str) -> list:
    out = []
    p = part
    while p is not None:
        out.append(p)
        p = K.PARENT.get(p)
    return out


# ---------------------------------------------------------------- one character in one shot

def stabilize_track(model, xs: dict, *, fps: float, floor: float = 0.0, limits: dict | None = None,
                    detections: dict | None = None, cameras: dict | None = None, raster=None,
                    constraints_shot: dict | None = None, root: str = "", fitted: dict | None = None,
                    config: dict | None = None) -> dict:
    """Stabilize one character in one shot. xs: frame -> solver vector (consecutive frames). Returns
    {"x": {frame: vector}, "report": {...}}; a too-short track comes back unchanged with a note."""
    from . import projection as P
    cfg = config or resolve_config()
    t0 = time.time()
    fs = sorted(xs)
    k = MQ.half_window(fps)
    rep = {"frames": [fs[0], fs[-1]] if fs else None, "fps": fps, "config_profile": cfg.get("profile")}
    if len(fs) < 2 * k + 2 or any(b != a + 1 for a, b in zip(fs, fs[1:])):
        rep["note"] = ("unchanged: a single-frame or very short shot (fewer than 2 x the window + 2 frames)"
                       if len(fs) < 2 * k + 2 else "unchanged: the frames are not consecutive")
        return {"x": {f: list(xs[f]) for f in fs}, "report": rep, "changed": False}
    X = [list(xs[f]) for f in fs]
    n = len(fs)
    chans = _channels(model, X, floor)
    sel = set(cfg["parts"]) if cfg["parts"] else set(CHANNELS)
    # ---- figure height in the picture and evidence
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
    sup = MQ.support_ratios(detections, fs, fps, height_px or 1000.0, cameras=cameras, raster=raster,
                            static_point=static_point)[0] if detections else {}
    events, contact_list = contact_events(constraints_shot, root, fs)
    ev_channels = {}
    for ev, parts in events.items():
        chs = set(ROOT_CHANNELS)
        for p in parts:
            chs.update(_chain(p))
            chs.update(c for c, (up, low) in LIMB_POS.items() if p in (up, low))
        for d in range(-int(cfg["event_half_frames"]), int(cfg["event_half_frames"]) + 1):
            ev_channels.setdefault(ev + d, set()).update(chs)
    # ---- per channel setup
    setup = {}
    for name, (kind, vals) in chans.items():
        if name not in sel:
            continue
        ys = _chart(vals) if kind == "rot" else [list(v) for v in vals]
        floor_n = cfg["noise_floor_m"] if _unit(name) == "m" else cfg["noise_floor_deg"]
        sigma = noise_sigma(ys, fps, floor_n)
        csup = _channel_support(name, sup)
        observed = csup is not None
        fc = cutoffs(fs, csup, observed, cfg, fps)
        lam = [lam_of(c, fps) for c in fc]
        for i, f in enumerate(fs):
            if name in ev_channels.get(f, ()):
                lam[i] *= cfg["event_factor"]
        a = [1.0 if (fitted is None or fitted.get(f, True)) else cfg["unfitted_data_weight"] for f in fs]
        ev = evidence_weights(name, fs, detections, cfg["evidence_floor"])
        if ev:
            a = [u * v for u, v in zip(a, ev)]
        setup[name] = {"kind": kind, "ys": ys, "sigma": sigma, "fc": fc, "lam": lam, "a": a, "observed": observed,
                       "released_by_guard": set(),
                       "evidence_low_frames": sum(1 for v in (ev or []) if v < 0.5)}
    limbs = {lb: v for lb, v in LIMBS.items() if cfg["limb_ik"] and v[0] in sel and v[1] in sel}
    lim = limits or _limits_for(constraints_shot, root)
    # ---- ground (R12.1-E): the input's sole height per leg and frame (lowest outline point of the shin)
    ground = {}
    if cfg["ground_guard"]:
        w_in = [model.world_transforms(*PF.to_pose(x, floor)) for x in X]
        for lb, (up, low, _, _) in LIMBS.items():
            if low.endswith("_shin"):
                ground[lb] = [OL.lowest_point(model, w, parts=(low,)) for w in w_in]
    rel = cfg["limb_targets"] == "relative"
    if limbs:
        wx = [model.world_transforms(*PF.to_pose(x, floor)) for x in X]
        lmw = [model.landmarks_world(w) for w in wx]
        for lb, (up, low, jm, je) in limbs.items():
            base = [K.apply(w[up], (0.0, 0.0, 0.0)) for w in wx]      # the limb's base joint (shoulder / hip)
            for j, kn in (("mid", jm), ("end", je)):
                name = f"{lb}_{j}"
                ys = [MQ.vsub(lm[kn], b) if rel else list(lm[kn]) for lm, b in zip(lmw, base)]
                sigma = noise_sigma(ys, fps, cfg["noise_floor_m"])
                csup = _channel_support(name, sup)
                fc = cutoffs(fs, csup, csup is not None, cfg, fps)
                lam = [lam_of(c, fps) * (cfg["event_factor"] if name in ev_channels.get(f, ()) else 1.0)
                       for c, f in zip(fc, fs)]
                a = [1.0 if (fitted is None or fitted.get(f, True)) else cfg["unfitted_data_weight"] for f in fs]
                ev = evidence_weights(name, fs, detections, cfg["evidence_floor"])
                if ev:
                    a = [u * v for u, v in zip(a, ev)]
                setup[name] = {"kind": "pos", "ys": ys, "sigma": sigma, "fc": fc, "lam": lam, "a": a,
                               "released_by_guard": set(),
                               "observed": csup is not None,
                               "evidence_low_frames": sum(1 for v in (ev or []) if v < 0.5)}
    # ---- evidence for the guard: keypoint noise per keypoint
    kp_noise = {}
    if detections and cameras and raster is not None:
        for kn in LANDMARK_CHANNELS:
            ser = {f: list(detections[f][kn][:2]) for f in fs if kn in (detections.get(f) or {})}
            if len(ser) >= 2 * k + 2:
                c0 = MQ.sg_weights(k)[k]
                hfd = MQ.point_series_metrics(ser, fps, k)["hf"]
                g = MQ.noise_of(hfd.values(), c0)
                kp_noise[kn] = {"global": g, "local": MQ.local_noise(hfd, ser, fps, g, c0)}
    guard_log, ground_boosted = [], {}
    out = X
    iters = int(cfg["guard_iterations"]) if cfg["guard"] else 0
    for it in range(iters + 1):
        sm = {name: robust_smooth(s["ys"], s["a"], s["lam"], s["sigma"], data_knee=cfg["data_knee"],
                                  accel_knee=cfg["accel_knee"], iterations=cfg["iterations"], local_half=k)
              for name, s in setup.items()}
        out = _assemble(X, chans, setup, sm, lim)
        ik_miss, ground_lift = {}, {}
        wo = [model.world_transforms(*PF.to_pose(x, floor)) for x in out] if (limbs and rel) else None
        for lb, chain in limbs.items():
            tm, te = sm[f"{lb}_mid"], sm[f"{lb}_end"]
            if rel:
                # targets = the smoothed limb vectors placed on the stabilized body's base joint: a smoothed root or
                # torso moves the whole limb instead of stretching it (R12.1: near-straight elbows swung 10 deg)
                bo = [K.apply(w[chain[0]], (0.0, 0.0, 0.0)) for w in wo]
                tm = [MQ.vadd(v, b) for v, b in zip(tm, bo)]
                te = [MQ.vadd(v, b) for v, b in zip(te, bo)]
            ik_miss[lb] = _limb_ik(model, out, floor, chain, tm, te, lim, cfg)
            seen = setup[f"{lb}_end"]["observed"] if f"{lb}_end" in setup else False
            if lb in ground and (cfg["ground_observed_legs"] or not seen):
                # (R12.1-E) the soles: smooth height targets from this solution, reached by bending the knee in closed
                # form (a per-frame hard hold inside the IK made hidden thighs jump 11-38 deg between frames)
                low = chain[1]
                z0 = [OL.lowest_point(model, model.world_transforms(*PF.to_pose(x, floor)), parts=(low,)) for x in out]
                tg = ground_targets(ground[lb], z0, floor, cfg["ground_tolerance_m"], k)
                # only raised (a lowered sole needs a straighter knee: near straight that is a sudden angle change)
                need = [0.0 if t is None or t <= z else _knee_bend_needed(model, out[i], floor, chain, t, lim)
                        for i, (t, z) in enumerate(zip(tg, z0))]
                # envelope in angle space over +-ramp frames: never less bend than needed, ramped in and out
                kr = max(1, int(round(cfg["ground_ramp_s"] * fps)))
                mx = [max(need[max(0, i - kr):i + kr + 1]) for i in range(n)]
                bend = [sum(mx[max(0, i - kr):i + kr + 1]) / len(mx[max(0, i - kr):i + kr + 1]) for i in range(n)]
                for i, b in enumerate(bend):
                    if b > 0.0:
                        _apply_bend(model, out[i], floor, chain, b, lim)
                ground_lift[lb] = [b if b > 0.0 else None for b in bend]
        if it == iters:
            break
        boosts = _guard(model, X, out, fs, floor, cfg, detections, cameras, raster, height_px, kp_noise,
                        contact_list, k=k)
        gb = _ground_boosts(model, out, fs, floor, ground, setup, cfg)
        for f, cs, _ in gb:
            ground_boosted.setdefault(cs[0], set()).add(f)
        boosts = boosts + gb
        if not boosts:
            break
        guard_log.append({"iteration": it + 1, "frames": sorted({f for f, _, _ in boosts}),
                          "channels": sorted({c for _, cs, _ in boosts for c in cs}),
                          "contact_frames": sorted({f for f, _, kd in boosts if kd == "contact"}),
                          "ground_frames": sorted({f for f, _, kd in boosts if kd == "ground"})})
        lam_min = lam_of(cfg["motion_cutoff_hz"], fps)
        for f, cs, kind in boosts:
            i = fs.index(f)
            for c in cs:
                if c not in setup:
                    continue
                if cfg["guard_mode"] == "release" and kind == "image":
                    # relax the smoothing around the frame (its cutoff x guard_boost^(1/4) per round, at most
                    # motion_cutoff_hz): the curve may follow a motion the support measure missed, band-limited,
                    # instead of being pinned to the input's (noisy) value on that frame
                    for j in range(max(0, i - k), min(n, i + k + 1)):
                        setup[c]["lam"][j] = max(min(lam_min, setup[c]["lam"][j]),
                                                 setup[c]["lam"][j] / cfg["guard_boost"])
                        setup[c]["released_by_guard"].add(j)
                else:
                    for j in (i - 1, i, i + 1):
                        # a neighbour without evidence of its own is not pulled toward the solver's guess
                        if 0 <= j < n and (j == i or setup[c]["a"][j] >= 0.5):
                            setup[c]["a"][j] = min(64.0, setup[c]["a"][j] * cfg["guard_boost"])
    # ---- report
    ground_rep = {}
    if ground:
        w_out = [model.world_transforms(*PF.to_pose(x, floor)) for x in out]
        tol_g = cfg["ground_tolerance_m"]
        for lb, zs in ground.items():
            low = LIMBS[lb][1]
            zo = [OL.lowest_point(model, w, parts=(low,)) for w in w_out]
            g_in = [i for i, z in enumerate(zs) if abs(z - floor) <= tol_g]
            gl = [v for v in ground_lift.get(lb, []) if v is not None]
            ground_rep[lb] = {
                "mode": "hidden" if lb in ground_lift else "seen",
                "lowest_above_floor_mm": {"input_min": round(1000 * (min(zs) - floor), 2),
                                          "output_min": round(1000 * (min(zo) - floor), 2)},
                "grounded_input_frames": len(g_in),
                "grounded_frames_lifted_or_sunk": sum(1 for i in g_in if abs(zo[i] - zs[i]) > tol_g),
                "frames_corrected": len(gl),
                "knee_bend_added_max_deg": round(max(gl or [0.0]), 2),
                "seen_guard_frames": len(ground_boosted.get(LIMBS[lb][0], ())),
                "frames_below_floor": {"input": sum(1 for z in zs if z < floor - tol_g),
                                       "output": sum(1 for z in zo if z < floor - tol_g)}}
    changes = {}
    for name in setup:
        d = _channel_change(name, X, out, model, floor)
        changes[name] = {"max": round(max(d), 4), "median": round(sorted(d)[len(d) // 2], 4),
                         "frames_over_0_5": sum(1 for v in d if v > (0.005 if _unit(name) == "m" else 0.5)),
                         "unit": _unit(name)}
    rep.update({
        "channels": {name: {"noise_sigma": round(s["sigma"], 5),
                            "unit": _unit(name),
                            "observed": s["observed"],
                            "cutoff_hz": {"min": round(min(s["fc"]), 3), "median": round(sorted(s["fc"])[n // 2], 3),
                                          "max": round(max(s["fc"]), 3)},
                            "frames_released": sum(1 for c in s["fc"] if c > cfg["rest_cutoff_hz"] + 1e-9),
                            "guard_boosted_frames": sum(1 for v in s["a"] if v > 1.0 + 1e-9),
                            "guard_released_frames": len(s["released_by_guard"]),
                            "evidence_low_frames": s.get("evidence_low_frames", 0),
                            "change": changes[name]} for name, s in setup.items()},
        "events": {str(f): sorted(set(p)) for f, p in sorted(events.items())},
        "guard": guard_log, "figure_height_px": round(height_px, 1) if height_px else None,
        "limb_ik_miss_mm": {lb: {"mid": {"median": round(1000 * MQ.quantile([a for a, _ in v], 0.5), 2),
                                         "max": round(1000 * max(a for a, _ in v), 2)},
                                 "end": {"median": round(1000 * MQ.quantile([b for _, b in v], 0.5), 2),
                                         "max": round(1000 * max(b for _, b in v), 2)}}
                            for lb, v in (ik_miss if limbs else {}).items()},
        "ground": ground_rep,
        "seconds": round(time.time() - t0, 3)})
    return {"x": {f: out[i] for i, f in enumerate(fs)}, "report": rep, "changed": True,
            "cutoff_per_frame": {name: dict(zip(fs, [round(c, 3) for c in s["fc"]])) for name, s in setup.items()}}


def _limb_ik(model, out: list, floor: float, chain: tuple, mid: list, end: list, limits: dict, cfg: dict) -> list:
    """Per frame, in place: the limb's upper-part rotation (3 angles) and hinge (1) that bring its middle joint and end
    point to the smoothed positions `mid`, `end` (world, m), held near the smoothed angles already in `out` (the
    twist of a straight limb is decided by them). Damped Gauss-Newton, numerical derivatives; bounds: the joint limits
    and at most ik_max_dev_deg from the smoothed angles (targets the limb cannot reach, e.g. beyond a limit or across
    a two-solution switch, would otherwise twist it: R12.1 reference A27, thigh twisted 45 deg); the hinge is held
    near its smoothed angle with ik_hinge_sigma_deg."""
    up, low, jm, je = chain
    idx = [PF.INDEX[f"{up}.x"], PF.INDEX[f"{up}.y"], PF.INDEX[f"{up}.z"], PF.INDEX[f"{low}.x"]]
    lo0 = [limits[up][0][0], limits[up][1][0], limits[up][2][0], limits[low][0][0]]
    hi0 = [limits[up][0][1], limits[up][1][1], limits[up][2][1], limits[low][0][1]]
    sp, sa = cfg["ik_position_sigma_m"], cfg["ik_angle_sigma_deg"]
    sig = (sa, sa, sa, cfg["ik_hinge_sigma_deg"])
    dev = cfg["ik_max_dev_deg"]
    miss = []
    for i, x in enumerate(out):
        ref = [x[j] for j in idx]
        lo = [max(a, r_ - dev) for a, r_ in zip(lo0, ref)] if dev else lo0
        hi = [min(b, r_ + dev) for b, r_ in zip(hi0, ref)] if dev else hi0

        def resid(th):
            xx = list(x)
            for j, v in zip(idx, th):
                xx[j] = v
            lm = model.landmarks_world(model.world_transforms(*PF.to_pose(xx, floor)))
            return ([(lm[jm][c] - mid[i][c]) / sp for c in range(3)] + [(lm[je][c] - end[i][c]) / sp for c in range(3)]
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
            improved = False
            for _t in range(6):
                A = [[jtj[a][b] + (mu * (1.0 + jtj[a][a]) if a == b else 0.0) for b in range(4)] for a in range(4)]
                step = _solve4(A, [-v for v in jtr])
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
        miss.append((math.sqrt(sum(v * v for v in r0[0:3])) * sp, math.sqrt(sum(v * v for v in r0[3:6])) * sp))
    return miss


def _ground_boosts(model, out: list, fs: list, floor: float, ground: dict, setup: dict, cfg: dict) -> list:
    """(R12.1-E2) Guard evidence from the floor for SEEN legs: on a frame where a seen leg's sole (the shin's lowest
    outline point) is more than ground_tolerance_m lower than min(input's, floor), the leg's channels and the root
    height are boosted like an image-guard frame (pin mode), so the smoother follows the input there. The solver had
    put that sole on the floor; the smoothing rounded the heel strike (R12.1: walking soles 8-12 mm into the floor).
    Hidden legs are corrected by the knee envelope instead (they have no detections to follow)."""
    if not cfg["ground_seen_legs"] or cfg["ground_observed_legs"] or not ground:
        return []
    tol = cfg["ground_tolerance_m"]
    w, boosts = None, []
    for lb, zin in ground.items():
        if not (setup.get(f"{lb}_end") or {}).get("observed"):
            continue
        up, low, _, _ = LIMBS[lb]
        if w is None:
            w = [model.world_transforms(*PF.to_pose(x, floor)) for x in out]
        chs = (up, low, f"{lb}_mid", f"{lb}_end", "root_z")
        for i, f in enumerate(fs):
            if OL.lowest_point(model, w[i], parts=(low,)) < min(zin[i], floor) - tol:
                boosts.append((f, chs, "ground"))
    return boosts


def _leg_state(model, x, floor, chain):
    up, low, _, je = chain
    w = model.world_transforms(*PF.to_pose(x, floor))
    return (K.apply(w[up], (0.0, 0.0, 0.0)), K.apply(w[low], (0.0, 0.0, 0.0)), model.landmarks_world(w)[je],
            OL.lowest_point(model, w, parts=(low,)))


def _apply_bend(model, x: list, floor: float, chain: tuple, bend_deg: float, limits: dict) -> None:
    """(R12.1-E) In place: bend the leg's knee by bend_deg more (toward its limit's bent side) and turn the thigh
    about the knee axis by the change of the hip angle of the triangle hip - knee - sole, so that the sole moves
    along its line from the hip (up) instead of sideways. Closed form, a smooth function of bend_deg; the thigh's
    sense is the one that keeps the sole nearer its line."""
    up, low, _, _ = chain
    hip, knee, sole, _ = _leg_state(model, x, floor, chain)
    l1, l2, d = MQ.vnorm(MQ.vsub(knee, hip)), MQ.vnorm(MQ.vsub(sole, knee)), MQ.vnorm(MQ.vsub(sole, hip))
    th0 = math.acos(max(-1.0, min(1.0, (d * d - l1 * l1 - l2 * l2) / (2.0 * l1 * l2))))   # 0 = straight
    th1 = min(math.pi * 0.9, th0 + math.radians(bend_deg))
    beta = lambda t: math.atan2(l2 * math.sin(t), l1 + l2 * math.cos(t))
    dbeta = math.degrees(beta(th1) - beta(th0))
    ih = PF.INDEX[f"{low}.x"]
    lo_h, hi_h = limits[low][0]
    s_h = -1.0 if abs(lo_h) > abs(hi_h) else 1.0                       # the bent side of the hinge
    thigh = _part(x, up)
    axis = MQ.vsub(sole, hip)
    best = None
    for sb in (1.0, -1.0):
        xx = list(x)
        xx[ih] = min(hi_h, max(lo_h, x[ih] + s_h * bend_deg))
        e = _euler_near(K.mat3_mul(K.euler_xyz(thigh), K.euler_xyz((sb * dbeta, 0.0, 0.0))), thigh)
        for j, ax in enumerate("xyz"):
            a0, a1 = limits[up][j]
            xx[PF.INDEX[f"{up}.{ax}"]] = min(a1, max(a0, e[j]))
        _, _, s2, _ = _leg_state(model, xx, floor, chain)
        # distance of the new sole from the old hip-sole line
        v = MQ.vsub(s2, hip)
        t = sum(a * b for a, b in zip(v, axis)) / max(1e-12, sum(a * a for a in axis))
        off = MQ.vnorm(MQ.vsub(v, [t * a for a in axis]))
        if best is None or off < best[0]:
            best = (off, xx)
    x[:] = best[1]


def _knee_bend_needed(model, x: list, floor: float, chain: tuple, target_z: float, limits: dict) -> float:
    """(R12.1-E) The extra knee bend (deg, >= 0) that raises the shin's lowest outline point to target_z with
    _apply_bend: a closed-form first guess from the triangle hip - knee - sole, refined by secant steps on a copy;
    0 when the sole is already high enough."""
    z0 = _leg_state(model, x, floor, chain)[3]
    if target_z <= z0:
        return 0.0

    def lift(b):
        xx = list(x)
        _apply_bend(model, xx, floor, chain, b, limits)
        return _leg_state(model, xx, floor, chain)[3] - z0

    want = target_z - z0
    hip, knee, sole, _ = _leg_state(model, x, floor, chain)
    l1, l2, d = MQ.vnorm(MQ.vsub(knee, hip)), MQ.vnorm(MQ.vsub(sole, knee)), MQ.vnorm(MQ.vsub(sole, hip))
    cphi = max(0.3, (hip[2] - sole[2]) / d)
    dn = max(abs(l1 - l2) + 1e-4, d - want / cphi)
    bend = lambda dd: math.acos(max(-1.0, min(1.0, (dd * dd - l1 * l1 - l2 * l2) / (2.0 * l1 * l2))))
    b1 = max(0.5, math.degrees(bend(dn) - bend(d)))
    b0, f0 = 0.0, 0.0
    f1 = lift(b1)
    for _ in range(6):
        if abs(f1 - want) < 2e-4 or abs(f1 - f0) < 1e-9:
            break
        b2 = max(0.0, min(120.0, b1 + (want - f1) * (b1 - b0) / (f1 - f0)))
        b0, f0, b1, f1 = b1, f1, b2, lift(b2)
    return b1


def ground_targets(z_in: list, z0: list, floor: float, tol: float, k: int) -> list:
    """(R12.1-E) Target heights of one leg's lowest outline point per frame, or None where none is needed.
    z_in: the input's, z0: the smoothed solution's. Wanted: a sole grounded in the input (within tol of the floor)
    at the input's height; no sole lower than min(input, floor). The corrections are made smooth in time: the
    grounded part by a moving mean over +-k frames, the penetration part by an envelope (running maximum over +-k,
    then a moving mean over +-k: never below the deficit it covers); the larger of the two applies."""
    n = len(z0)
    allowed = [min(z, floor) for z in z_in]
    gr = [(z_in[i] - z0[i]) if abs(z_in[i] - floor) <= tol else 0.0 for i in range(n)]
    pen = [max(0.0, allowed[i] - z0[i]) for i in range(n)]

    def mean(v):
        return [sum(v[max(0, i - k):i + k + 1]) / len(v[max(0, i - k):i + k + 1]) for i in range(n)]

    g_s = mean(gr)
    env = mean([max(pen[max(0, i - k):i + k + 1]) for i in range(n)])
    need = [max(g, e) if e > 0.0 else g for g, e in zip(g_s, env)]
    return [z0[i] + need[i] if abs(need[i]) > 0.1 * tol else None for i in range(n)]


def _solve4(a, b):
    """Gaussian elimination with partial pivoting (small dense system); None if singular."""
    n = len(b)
    m = [list(r) + [v] for r, v in zip(a, b)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(m[r][c]))
        if abs(m[piv][c]) < 1e-12:
            return None
        m[c], m[piv] = m[piv], m[c]
        for r in range(c + 1, n):
            f = m[r][c] / m[c][c]
            for q in range(c, n + 1):
                m[r][q] -= f * m[c][q]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (m[r][n] - sum(m[r][q] * x[q] for q in range(r + 1, n))) / m[r][r]
    return x


def _assemble(X: list, chans: dict, setup: dict, sm: dict, limits: dict) -> list:
    """New solver vectors from the smoothed channels (channels not smoothed keep their input)."""
    n = len(X)
    out = [list(x) for x in X]
    if "root_xy" in sm:
        for i in range(n):
            out[i][0], out[i][1] = sm["root_xy"][i]
    if "root_z" in sm:
        for i in range(n):
            out[i][3] = sm["root_z"][i][0]
    if "root_yaw" in sm:
        for i in range(n):
            out[i][2] = X[i][2] + (sm["root_yaw"][i][0] - setup["root_yaw"]["ys"][i][0])
    for name, s in setup.items():
        if name in ROOT_CHANNELS or s["kind"] == "pos":
            continue
        if s["kind"] == "vec":                                    # hinge
            idx = PF.INDEX[f"{name}.x"]
            lo, hi = limits[name][0]
            for i in range(n):
                out[i][idx] = min(hi, max(lo, sm[name][i][0]))
            continue
        rots = chans[name][1]
        for i in range(n):
            delta = MQ.vsub(sm[name][i], s["ys"][i])
            r = K.mat3_mul(MQ.exp_rot(delta), rots[i])
            if name == "torso":                                   # world -> local under the (new) root yaw
                ry = K.euler_xyz((0.0, 0.0, out[i][2]))
                r = K.mat3_mul(K.mat3_t(K.REST_TORSO), K.mat3_mul(K.mat3_t(ry), r))
            ref = _part(X[i], name)
            e = _euler_near(r, ref)
            for j, ax in enumerate("xyz"):
                lo, hi = limits[name][j]
                out[i][PF.INDEX[f"{name}.{ax}"]] = min(hi, max(lo, e[j]))
    if "torso" not in sm and "root_yaw" in sm:                    # keep the torso's world rotation
        for i in range(n):
            r = K.mat3_mul(K.mat3_mul(K.euler_xyz((0.0, 0.0, X[i][2])), K.REST_TORSO), K.euler_xyz(_part(X[i], "torso")))
            ry = K.euler_xyz((0.0, 0.0, out[i][2]))
            r = K.mat3_mul(K.mat3_t(K.REST_TORSO), K.mat3_mul(K.mat3_t(ry), r))
            e = _euler_near(r, _part(X[i], "torso"))
            for j, ax in enumerate("xyz"):
                lo, hi = limits["torso"][j]
                out[i][PF.INDEX[f"torso.{ax}"]] = min(hi, max(lo, e[j]))
    return out


def _unit(name: str) -> str:
    return "m" if name in ("root_xy", "root_z") or name in LIMB_POS else "deg"


def _channel_change(name: str, X: list, out: list, model=None, floor: float = 0.0) -> list:
    if name in LIMB_POS:
        lb, j = name.rsplit("_", 1)
        kn = LIMBS[lb][2 if j == "mid" else 3]
        res = []
        for a, b in zip(X, out):
            la = model.landmarks_world(model.world_transforms(*PF.to_pose(a, floor)))[kn]
            lb_ = model.landmarks_world(model.world_transforms(*PF.to_pose(b, floor)))[kn]
            res.append(MQ.vnorm(MQ.vsub(la, lb_)))
        return res
    if name == "root_xy":
        return [math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(X, out)]
    if name == "root_z":
        return [abs(a[3] - b[3]) for a, b in zip(X, out)]
    if name == "root_yaw":
        return [abs(a[2] - b[2]) for a, b in zip(X, out)]
    if name == "torso":
        res = []
        for a, b in zip(X, out):
            ra = K.mat3_mul(K.euler_xyz((0.0, 0.0, a[2])), K.euler_xyz(_part(a, "torso")))
            rb = K.mat3_mul(K.euler_xyz((0.0, 0.0, b[2])), K.euler_xyz(_part(b, "torso")))
            res.append(MQ.vnorm(MQ.log_rot(K.mat3_mul(K.mat3_t(ra), rb))))
        return res
    if name in PF.HINGES:
        i = PF.INDEX[f"{name}.x"]
        return [abs(a[i] - b[i]) for a, b in zip(X, out)]
    return [MQ.vnorm(MQ.log_rot(K.mat3_mul(K.mat3_t(K.euler_xyz(_part(a, name))), K.euler_xyz(_part(b, name)))))
            for a, b in zip(X, out)]


def _guard(model, X, out, fs, floor, cfg, detections, cameras, raster, height_px, kp_noise, contact_list,
           k: int = 3) -> list:
    """[(frame, channels, "image" | "contact")] where the stabilized pose departs from a confident detection or a
    declared contact (a contact is always pinned to the input, which met it; an image departure is handled per
    guard_mode)."""
    from . import projection as P
    hits = []
    if detections and cameras and raster is not None and height_px:
        floor_px = cfg["guard_min_frac_h"] * height_px
        # residuals (detection - projection) of the input and of the stabilized pose, per keypoint and frame
        res0, res1 = {}, {}
        for i, f in enumerate(fs):
            d = detections.get(f) or {}
            names = [kn for kn in d if kn in LANDMARK_CHANNELS and kn in model.landmarks]
            if not names:
                continue
            l0 = model.landmarks_world(model.world_transforms(*PF.to_pose(X[i], floor)))
            l1 = model.landmarks_world(model.world_transforms(*PF.to_pose(out[i], floor)))
            p0 = P.project(cameras[f], raster, [l0[kn] for kn in names])
            p1 = P.project(cameras[f], raster, [l1[kn] for kn in names])
            for kn, a, b in zip(names, p0, p1):
                if a is not None and b is not None:
                    res0.setdefault(kn, {})[f] = (d[kn][0] - a[0], d[kn][1] - a[1])
                    res1.setdefault(kn, {})[f] = (d[kn][0] - b[0], d[kn][1] - b[1])
        # a SYSTEMATIC departure: the window mean of the residual (+-k frames with a detection) grew by more than
        # guard_noise_factor x noise / sqrt(samples) (single-frame detector noise averages out; R12.1: comparing
        # single frames pinned the pose to the detector's worst frames and put the noise back)
        for kn, r1 in res1.items():
            r0 = res0[kn]
            nz = kp_noise.get(kn) or {}
            for f in r1:
                win = [g for g in range(f - k, f + k + 1) if g in r1]
                m0 = [sum(r0[g][c] for g in win) / len(win) for c in (0, 1)]
                m1 = [sum(r1[g][c] for g in win) / len(win) for c in (0, 1)]
                noise = (nz.get("local") or {}).get(f, nz.get("global", 0.0))
                tol = max(cfg["guard_noise_factor"] * noise / math.sqrt(len(win)), floor_px)
                # ... or the stabilization moved the keypoint (RMS over the window) by more than removing the noise
                # explains and that made the error larger (a smoothed-away fast motion leaves residuals of opposite
                # signs before and after it: their mean cancels, the displacement's RMS does not)
                q0 = sum(r0[g][0] ** 2 + r0[g][1] ** 2 for g in win) / len(win)
                q1 = sum(r1[g][0] ** 2 + r1[g][1] ** 2 for g in win) / len(win)
                dq = sum((r1[g][0] - r0[g][0]) ** 2 + (r1[g][1] - r0[g][1]) ** 2 for g in win) / len(win)
                rms_tol = max(cfg["guard_rms_factor"] * noise, floor_px)
                if math.hypot(*m1) - math.hypot(*m0) > tol or (q1 > q0 and dq > rms_tol ** 2):
                    hits.append((f, set(LANDMARK_CHANNELS[kn]), "image"))
    for part, frames, entries in contact_list:
        for i, f in enumerate(fs):
            if f not in frames:
                continue
            for fr_set, sc in entries:
                if f not in fr_set:
                    continue
                w0 = model.world_transforms(*PF.to_pose(X[i], floor))
                w1 = model.world_transforms(*PF.to_pose(out[i], floor))
                b = CT.bounds_of(sc)
                e0 = MQ.vnorm(CT.excess(CT.proxy_coords(model, w0, sc), b))
                e1 = MQ.vnorm(CT.excess(CT.proxy_coords(model, w1, sc), b))
                pen0 = pen1 = 0.0
                if sc.get("solid"):
                    for q in CT.proxy_local_points(model, sc["proxy"]):
                        pen0 = max(pen0, CT.penetration_depth(K.apply(w0[part], q), sc["solid"]))
                        pen1 = max(pen1, CT.penetration_depth(K.apply(w1[part], q), sc["solid"]))
                if e1 + max(0.0, pen1) > e0 + max(0.0, pen0) + cfg["contact_tolerance_m"]:
                    chs = set(_chain(part)) | set(ROOT_CHANNELS)
                    chs.update(c for c, (up, low) in LIMB_POS.items() if part in (up, low))
                    hits.append((f, chs, "contact"))
    merged = {}
    for f, chs, kind in hits:
        merged.setdefault((f, kind), set()).update(chs)
    return sorted((f, chs, kind) for (f, kind), chs in merged.items())


# ---------------------------------------------------------------- whole records

def plan_character_keys(xs: dict, floor: float, frame_start: int) -> tuple:
    """(root_keys, part_keys) of a scene-plan character from solver vectors, exactly as recon_plan.build_plan writes
    them (LINEAR keys on every frame, yaw kept continuous, rounding)."""
    r = lambda v, nd=5: [round(float(a), nd) for a in v]
    root_keys, part_keys = [], {p: [] for p in PARTS}
    prev = None
    for f in sorted(xs):
        x = xs[f]
        yaw = x[2]
        if prev is not None:
            while yaw - prev > 180:
                yaw -= 360
            while yaw - prev < -180:
                yaw += 360
        prev = yaw
        bf = frame_start + f
        root_keys.append({"frame": bf, "location": r([x[0], x[1], floor]), "rotation_deg": r([0.0, 0.0, yaw], 4)})
        _, _, pr, tl = PF.to_pose(x, floor)
        for p in PARTS:
            kk = {"frame": bf, "rotation_deg": r(pr[p], 4)}
            if p == "torso":
                kk["location"] = r(tl)
            part_keys[p].append(kk)
    return root_keys, part_keys


def stabilize_record(record: dict, plan: dict, constraints: dict, observations: dict, spec: dict, *,
                     config: dict | None = None, characters=None, frame_start: int = 1) -> dict:
    """Stabilize every character of every shot segment of a record. Returns {"record": new record body (segments
    with new per-frame x), "plan": new scene plan, "report": per segment / character reports, "quality": before /
    after diagnostics}. The inputs are not modified."""
    from . import projection as P
    cfg = config or resolve_config()
    t0 = time.time()
    src = observations["source"]
    fps = float(src["fps"]["value"]) if isinstance(src.get("fps"), dict) else float(src.get("fps") or 24.0)
    raster = P.Raster(src["width"], src["height"], tuple(src.get("pixel_aspect") or (1.0, 1.0)))
    from .sceneplan import validate_plan
    norm = validate_plan(copy.deepcopy(plan), spec=spec)          # cameras as Blender evaluates them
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
            fitted = {d["frame"]: d.get("source") in ("refined", "key_refined", "key", "fitted") or
                      d.get("status") in ("converged", "stalled") for d in ch["per_frame"]}
            res = stabilize_track(model, xs, fps=fps, floor=sr.get("floor_z") or 0.0,
                                  limits=_limits_for(shots_c.get(seg["id"]), root), detections=det, cameras=cams,
                                  raster=raster, constraints_shot=shots_c.get(seg["id"]), root=root, fitted=fitted,
                                  config=cfg)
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
                rk, pk = plan_character_keys({f: MQ.vector(MQ.x_dict(v)) for f, v in res["x"].items()},
                                             sr.get("floor_z") or 0.0, frame_start)
                pc["root_keys"] = sorted(keep_r + rk, key=lambda q: q["frame"])
                for p in PARTS:
                    keep = [kk for kk in pc["part_keys"].get(p, []) if not lo + frame_start <= kk["frame"] <= hi + frame_start]
                    pc["part_keys"][p] = sorted(keep + pk[p], key=lambda q: q["frame"])
        report["segments"][seg["id"]] = srep
    report["seconds"] = round(time.time() - t0, 3)
    report["fps"] = fps
    return {"record": new_rec, "plan": new_plan, "report": report}
