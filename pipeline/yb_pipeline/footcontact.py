"""(v0.7 R13-A) Automatic foot-contact (stance phase) detection, per character, leg and frame. Stdlib only.

L2 has no foot mesh. The foot proxy is the END of the shin block, taken from the supplied model without changing it:
- sole height: the lowest outline (hull) point of the shin, minus the floor (outline.lowest_point, as in R12.1);
- sole place: the centroid of the shin's outline points within FOOTPRINT_M of the block's end (the footprint).

Evidence per leg and frame (FOOT_CONTACT_SPEC.md §3):
- the solved sole height above the floor (weighted by the floor's confidence: a floor that is only assumed counts
  half, and a floor that the solved stance soles disagree with counts less);
- the solved sole's horizontal speed (m/s) and vertical speed;
- the detected ankle's image motion with the camera's motion removed (the image motion a static world point at the
  solved ankle would have between the neighbouring frames is subtracted), divided by that keypoint's own noise
  (a support ratio, as motionquality.support_ratios); only where the ankle is detected (score, picture edge);
- motion evidence alone (a still ankle) is capped: a still foot is not necessarily on the floor (a dangling foot,
  a foot on a rung). Only the height can make contact confident.

Temporal model: a two-state hidden Markov model (stance / swing) with a per-frame switch probability
1 - exp(-1 / (fps x phase_s)) (frame-rate aware), solved by forward-backward: the posterior p(stance) is the contact
confidence. The most likely state per frame is cleaned of runs shorter than min_run_s.

Labels per frame: planted (a stance run longer than planted_min_s), heel_strike / toe_off (the first / last
transition_s of a stance run that follows / precedes a swing), mid_stance, swing, airborne (both legs in swing and
both seen), uncertain (posterior inside the uncertain band), hidden (no detection of the ankle or knee within
+-hidden_window_s: the leg's state then comes from the solved pose only and is never used to anchor a foot).

Nothing here changes a pose; the stabilizer (stabilize2, profile auto-v2) uses the result."""
from __future__ import annotations

import math

from . import motionquality as MQ
from . import outline as OL
from . import posefit as PF

VERSION = "yb.foot-contact/1"
FOOTPRINT_M = 0.02
LEGS = {"left": ("left_thigh", "left_shin", "left_knee", "left_ankle", "left_hip"),
        "right": ("right_thigh", "right_shin", "right_knee", "right_ankle", "right_hip")}
DEFAULTS = {
    "height_contact_m": 0.03,     # sole height where the height evidence is neutral (lower: contact)
    "height_scale_m": 0.01,       # ... and its scale (1 unit of log-likelihood per 1 cm)
    "height_llr_max": 3.0,        # strongest height evidence FOR contact
    "height_llr_min": -8.0,       # strongest height evidence AGAINST contact (a foot 11 cm up)
    "speed3d_contact_m_s": 0.30,  # solved sole horizontal speed where that evidence is neutral
    "speed3d_scale_m_s": 0.10,
    "speed3d_full_m_s": 1.5,      # a solved sole moving faster than this is not standing, whatever its height: its
                                  # speed evidence counts in full (a solver that slides a lifted foot along the floor,
                                  # e.g. a march seen from the front, would otherwise read as a planted foot)
    "image_ratio_mid": 3.0,       # camera-compensated ankle image speed / its noise where that evidence is neutral
    "image_ratio_scale": 0.75,
    "motion_llr_max": 3.0,        # a still foot alone never makes contact confident
    "motion_llr_min": -8.0,
    "llr_clip": 8.0,
    "phase_s": 0.3,               # expected length of a stance or swing phase (the switch prior)
    "min_run_s": 0.08,            # shorter runs of one state are merged into their neighbours
    "transition_s": 0.06,         # heel strike / toe off: this much of a stance run's start / end
    "planted_min_s": 0.8,         # a stance run at least this long is "planted" (standing, shifting weight)
    "uncertain_lo": 0.25,
    "uncertain_hi": 0.75,
    "hidden_window_s": 0.125,     # no ankle / knee detection within +- this: the leg is hidden on that frame
    "floor_weight": {"confirmed": 1.0, "measured": 1.0, "estimated": 0.7, "assumed": 0.5, "unknown": 0.3},
    "floor_disagree_m": 0.03,     # still soles whose median height is farther than this from an assumed floor: the
                                  # floor and the solve disagree; the height evidence is weighted down
    "height_support_min": 0.5,    # a stance frame counts as confident only where the floor weight is at least this
                                  # and the solved sole is at contact height (else it is labelled uncertain)
}


def resolve_config(overrides: dict | None = None) -> dict:
    cfg = dict(DEFAULTS)
    for k, v in (overrides or {}).items():
        if k not in DEFAULTS:
            raise ValueError(f"unknown foot-contact setting {k!r}")
        cfg[k] = v
    if not 0.0 < cfg["uncertain_lo"] < 0.5 < cfg["uncertain_hi"] < 1.0:
        raise ValueError("uncertain_lo < 0.5 < uncertain_hi required")
    return cfg


# ---------------------------------------------------------------- geometry (proxies from the supplied model)

def footprint_local(model, shin: str) -> tuple:
    """Local centroid of the shin's outline points within FOOTPRINT_M of the block's end (the sole proxy)."""
    pts = model.hull[shin]
    ymax = max(p[1] for p in pts)
    near = [p for p in pts if p[1] >= ymax - FOOTPRINT_M] or pts
    return tuple(sum(p[i] for p in near) / len(near) for i in range(3))


def sole_state(model, world: dict, shin: str, fp_local) -> tuple:
    """(sole height z of the lowest outline point, footprint centre in the world) of one leg."""
    from . import kinematics as K
    return OL.lowest_point(model, world, parts=(shin,)), K.apply(world[shin], fp_local)


def floor_status(constraints_shot: dict | None) -> str:
    z = ((constraints_shot or {}).get("floor") or {}).get("z") or {}
    return str(z.get("status") or "unknown") if isinstance(z, dict) else "unknown"


# ---------------------------------------------------------------- temporal model

def hmm_posterior(llr: list, p_switch: float) -> list:
    """Posterior p(stance) per frame of a two-state chain with symmetric switch probability; llr = log
    P(obs | stance) - log P(obs | swing) per frame (None = no evidence)."""
    n = len(llr)
    if n == 0:
        return []
    stay, sw = 1.0 - p_switch, p_switch
    em = []
    for v in llr:
        v = 0.0 if v is None else max(-30.0, min(30.0, v))
        a = math.exp(0.5 * v)
        em.append((a, 1.0 / a))
    fw = []
    prev = (0.5, 0.5)
    for i in range(n):
        if i:
            prev = (fw[-1][0] * stay + fw[-1][1] * sw, fw[-1][0] * sw + fw[-1][1] * stay)
        a = (prev[0] * em[i][0], prev[1] * em[i][1])
        s = a[0] + a[1]
        fw.append((a[0] / s, a[1] / s))
    bw = [(1.0, 1.0)] * n
    for i in range(n - 2, -1, -1):
        b1 = (em[i + 1][0] * bw[i + 1][0], em[i + 1][1] * bw[i + 1][1])
        b = (stay * b1[0] + sw * b1[1], sw * b1[0] + stay * b1[1])
        s = b[0] + b[1]
        bw[i] = (b[0] / s, b[1] / s)
    out = []
    for (a0, a1), (b0, b1) in zip(fw, bw):
        s = a0 * b0 + a1 * b1
        out.append(a0 * b0 / s if s > 0 else 0.5)
    return out


def runs_of(states: list) -> list:
    """[(state, first index, last index)] of consecutive equal states."""
    out = []
    for i, s in enumerate(states):
        if out and out[-1][0] == s:
            out[-1][2] = i
        else:
            out.append([s, i, i])
    return [tuple(r) for r in out]


def clean_runs(states: list, min_len: int) -> list:
    """Runs shorter than min_len (not at the ends) take their neighbours' state; repeated until stable."""
    st = list(states)
    for _ in range(10):
        rs = runs_of(st)
        changed = False
        for j, (s, a, b) in enumerate(rs):
            if 0 < j < len(rs) - 1 and b - a + 1 < min_len:
                for i in range(a, b + 1):
                    st[i] = rs[j - 1][0]
                changed = True
                break
        if not changed:
            break
    return st


# ---------------------------------------------------------------- one character in one shot

def _llr_lin(v, mid, scale, lo, hi):
    return max(lo, min(hi, (mid - v) / scale))


def detect(model, xs: dict, *, fps: float, floor: float = 0.0, floor_status_: str = "unknown",
           detections: dict | None = None, cameras: dict | None = None, raster=None, config: dict | None = None,
           height_px: float | None = None) -> dict:
    """Stance detection for both legs of one character in one shot. xs: frame -> solver vector (consecutive frames;
    the solved, not yet stabilized poses). Returns {"legs": {side: {...}}, "airborne_frames": [...], ...}."""
    from . import projection as P
    cfg = config or resolve_config()
    fs = sorted(xs)
    n = len(fs)
    out = {"version": VERSION, "fps": fps, "frames": [fs[0], fs[-1]] if fs else None, "floor_status": floor_status_,
           "legs": {}, "airborne_frames": [], "config": cfg}
    if n == 0:
        return out
    k = MQ.half_window(fps)
    c0 = MQ.sg_weights(k)[k]
    worlds = [model.world_transforms(*PF.to_pose(xs[f], floor)) for f in fs]
    if height_px is None and cameras and raster is not None:
        hs = []
        for f, w in zip(fs, worlds):
            uv = [q for p in model.hull for q in P.project(cameras[f], raster, model.hull_points(w, p)) if q is not None]
            if uv:
                hs.append(max(q[1] for q in uv) - min(q[1] for q in uv))
        height_px = MQ.quantile(hs, 0.5) if hs else None
    w_floor0 = cfg["floor_weight"].get(floor_status_, cfg["floor_weight"]["unknown"])
    p_switch = 1.0 - math.exp(-1.0 / max(1e-6, fps * cfg["phase_s"]))
    hw = max(1, int(round(cfg["hidden_window_s"] * fps)))
    min_run = max(2, int(round(cfg["min_run_s"] * fps)))
    trans = max(1, int(round(cfg["transition_s"] * fps)))
    legs = {}
    for side, (thigh, shin, knee, ankle, hip) in LEGS.items():
        fp = footprint_local(model, shin)
        sole_h, sole_p, ank_w = [], [], []
        for w in worlds:
            z, c = sole_state(model, w, shin, fp)
            sole_h.append(z - floor)
            sole_p.append(c)
            ank_w.append(model.landmarks_world(w)[ankle])
        # solved sole speed (horizontal and vertical) from a light low-pass of the footprint path
        lp = MQ.smooth_points({f: list(p) for f, p in zip(fs, sole_p)}, fps, k)
        v3, vz = [], []
        for i, f in enumerate(fs):
            a, b = fs[max(0, i - 1)], fs[min(n - 1, i + 1)]
            dt = (b - a) / fps if b != a else 1.0 / fps
            d = MQ.vsub(lp[b], lp[a])
            v3.append(math.hypot(d[0], d[1]) / dt)
            vz.append(d[2] / dt)
        # image evidence: the detected ankle's motion with the camera's motion removed, over its own noise
        seen_kp = {f: (detections or {}).get(f, {}) for f in fs}
        ser = {f: list(seen_kp[f][ankle][:2]) for f in fs if ankle in seen_kp[f]}
        ratio, noise_px = {}, None
        if len(ser) >= 2 * k + 2 and cameras and raster is not None:
            m = MQ.point_series_metrics(ser, fps, k)
            noise_px = MQ.noise_of(m["hf"].values(), c0)
            loc = MQ.local_noise(m["hf"], ser, fps, noise_px, c0)
            sm = MQ.smooth_points(ser, fps, k)
            for i, f in enumerate(fs):
                if f not in sm:
                    continue
                a = f - 1 if f - 1 in sm else f
                b = f + 1 if f + 1 in sm else f
                if a == b:
                    continue
                vimg = MQ.vscale(MQ.vsub(sm[b], sm[a]), 1.0 / (b - a))
                ca, cb = cameras.get(a), cameras.get(b)
                cam = [0.0, 0.0]
                if ca is not None and cb is not None:
                    pa, pb = P.project(ca, raster, [ank_w[i]])[0], P.project(cb, raster, [ank_w[i]])[0]
                    if pa is not None and pb is not None:
                        cam = MQ.vscale(MQ.vsub(pb[:2], pa[:2]), 1.0 / (b - a))
                mv = MQ.vsub(vimg, cam)
                ratio[f] = MQ.vnorm(mv) / max(1e-9, loc.get(f, noise_px))
        seen = []
        for f in fs:
            win = range(f - hw, f + hw + 1)
            seen.append(any(ankle in ((detections or {}).get(g) or {}) or knee in ((detections or {}).get(g) or {})
                            for g in win))
        llr_h, llr_v, llr_i, llr = [], [], [], []
        for i, f in enumerate(fs):
            lh = _llr_lin(sole_h[i], cfg["height_contact_m"], cfg["height_scale_m"], cfg["height_llr_min"],
                          cfg["height_llr_max"])
            lv = _llr_lin(v3[i], cfg["speed3d_contact_m_s"], cfg["speed3d_scale_m_s"], -cfg["llr_clip"], cfg["llr_clip"])
            li = (_llr_lin(ratio[f], cfg["image_ratio_mid"], cfg["image_ratio_scale"], -cfg["llr_clip"], cfg["llr_clip"])
                  if f in ratio else None)
            # the solved speed is the solver's guess where the leg is not seen: it counts less there
            w3 = 0.5 if li is not None else (0.5 if seen[i] else 0.25)
            if v3[i] >= cfg["speed3d_full_m_s"]:
                w3 = 1.0
            mot = (li if li is not None else 0.0) + w3 * lv
            mot = max(cfg["motion_llr_min"], min(cfg["motion_llr_max"], mot))
            llr_h.append(lh)
            llr_v.append(lv)
            llr_i.append(li)
            llr.append((mot, lh))
        legs[side] = {"sole_h": sole_h, "sole_p": sole_p, "v3": v3, "vz": vz, "ratio": ratio, "seen": seen,
                      "noise_px": noise_px, "llr_parts": llr, "llr_h": llr_h, "llr_v": llr_v, "llr_i": llr_i}
    # floor confidence: the solved soles' median height where the motion evidence alone says "still". A floor that is
    # confirmed or measured is trusted (a still foot far above it is NOT in contact: a dangling foot); an assumed or
    # unknown floor that the still soles disagree with is weighted down (the floor, not the foot, may be wrong)
    still_h = [L["sole_h"][i] for L in legs.values() for i in range(n) if L["llr_parts"][i][0] >= 2.0]
    floor_med = MQ.quantile(still_h, 0.5) if still_h else None
    w_floor = w_floor0
    trusted = floor_status_ in ("confirmed", "measured")
    if not trusted and floor_med is not None and abs(floor_med) > cfg["floor_disagree_m"]:
        w_floor *= max(0.0, 1.0 - (abs(floor_med) - cfg["floor_disagree_m"]) / cfg["floor_disagree_m"])
    out["ground_plane"] = {"status": floor_status_, "trusted": trusted, "weight": round(w_floor, 3),
                           "still_sole_median_mm": round(1000 * floor_med, 1) if floor_med is not None else None,
                           "usable_for_height": w_floor >= cfg["height_support_min"]}
    states_all = {}
    for side, L in legs.items():
        total = [max(-cfg["llr_clip"], min(cfg["llr_clip"], mot + w_floor * lh)) for mot, lh in L["llr_parts"]]
        post = hmm_posterior(total, p_switch)
        st = clean_runs([p >= 0.5 for p in post], min_run)
        states_all[side] = st
        L["llr"] = total
        L["p"] = post
        L["stance"] = st
    # phases
    # airborne: both legs in swing, both seen, and the figure moving (a still figure with both feet off the floor, e.g.
    # seated with hanging feet, is "swing" on both legs, not airborne)
    both_swing = [not states_all["left"][i] and not states_all["right"][i] and legs["left"]["seen"][i]
                  and legs["right"]["seen"][i] and max(legs["left"]["v3"][i], legs["right"]["v3"][i])
                  > cfg["speed3d_contact_m_s"] for i in range(n)]
    out["airborne_frames"] = [fs[i] for i in range(n) if both_swing[i]]
    for side, L in legs.items():
        st, post = L["stance"], L["p"]
        phase = ["swing"] * n
        rs = runs_of(st)
        for j, (s, a, b) in enumerate(rs):
            if not s:
                for i in range(a, b + 1):
                    phase[i] = "airborne" if both_swing[i] else "swing"
                continue
            dur = (b - a + 1) / fps
            if dur >= cfg["planted_min_s"]:
                for i in range(a, b + 1):
                    phase[i] = "planted"
                continue
            for i in range(a, b + 1):
                phase[i] = "mid_stance"
            if j > 0:
                for i in range(a, min(b, a + trans - 1) + 1):
                    phase[i] = "heel_strike"
            if j < len(rs) - 1:
                for i in range(max(a, b - trans + 1), b + 1):
                    if phase[i] == "mid_stance":
                        phase[i] = "toe_off"
        hs = [w_floor >= cfg["height_support_min"] and L["llr_h"][i] > 0.0 for i in range(n)]
        for i in range(n):
            if not L["seen"][i]:
                phase[i] = "hidden"
            elif cfg["uncertain_lo"] < post[i] < cfg["uncertain_hi"] or (st[i] and not hs[i]):
                phase[i] = "uncertain"
        L["height_supported"] = hs
        stance_runs = []
        for s, a, b in rs:
            if s:
                pm = sum(post[a:b + 1]) / (b - a + 1)
                seen_frac = sum(1 for i in range(a, b + 1) if L["seen"][i]) / (b - a + 1)
                xy = [L["sole_p"][i] for i in range(a, b + 1)]
                travel = max(math.hypot(p[0] - q[0], p[1] - q[1]) for p in xy for q in xy) if len(xy) > 1 else 0.0
                stance_runs.append({"frames": [fs[a], fs[b]], "confidence": round(pm, 3),
                                    "seen_fraction": round(seen_frac, 3), "solved_travel_mm": round(1000 * travel, 1),
                                    "solved_sole_median_mm": round(1000 * MQ.quantile(L["sole_h"][a:b + 1], 0.5), 1)})
        out["legs"][side] = {
            "per_frame": {fs[i]: {"p_stance": round(post[i], 4), "stance": bool(st[i]), "phase": phase[i],
                                  "seen": bool(L["seen"][i]), "sole_mm": round(1000 * L["sole_h"][i], 2),
                                  "sole_speed_m_s": round(L["v3"][i], 4),
                                  "image_ratio": (round(L["ratio"][fs[i]], 3) if fs[i] in L["ratio"] else None),
                                  "height_supported": bool(L["height_supported"][i]),
                                  "llr": round(L["llr"][i], 3)} for i in range(n)},
            "stance_runs": stance_runs,
            "seen_frames": sum(1 for v in L["seen"] if v),
            "ankle_noise_px": round(L["noise_px"], 3) if L["noise_px"] is not None else None,
            "counts": {ph: phase.count(ph) for ph in ("planted", "heel_strike", "mid_stance", "toe_off", "swing",
                                                      "airborne", "uncertain", "hidden")},
            "_internal": {"sole_p": L["sole_p"], "sole_h": L["sole_h"], "p": post, "stance": st, "seen": L["seen"],
                          "height_supported": L["height_supported"],
                          "phase": phase, "fp_local": footprint_local(model, LEGS[side][1])}}
    out["height_px"] = round(height_px, 1) if height_px else None
    return out


def public(doc: dict) -> dict:
    """The JSON-safe part of a detect() result (without the internal arrays)."""
    o = {k: v for k, v in doc.items() if k != "legs"}
    o["legs"] = {s: {k: (v if k != "per_frame" else {str(f): d for f, d in v.items()}) for k, v in L.items()
                     if k != "_internal"} for s, L in doc.get("legs", {}).items()}
    return o


def transitions(doc: dict) -> dict:
    """{side: [(frame, "heel_strike" | "toe_off")]} of seen legs: the frames where the stance state switches."""
    out = {}
    for side, L in doc.get("legs", {}).items():
        it = L["_internal"]
        fs = sorted(L["per_frame"])
        ev = []
        for i in range(1, len(fs)):
            if it["stance"][i] != it["stance"][i - 1] and (it["seen"][i] or it["seen"][i - 1]):
                ev.append((fs[i], "heel_strike" if it["stance"][i] else "toe_off"))
        out[side] = ev
    return out


# ---------------------------------------------------------------- evaluation against a known truth (tests, synthetic)

def truth_stance(model, xs: dict, floor: float, fps: float, *, height_m: float = 0.01, speed_m_s: float = 0.5) -> dict:
    """{side: {frame: bool}} of a TRUE pose series: sole within height_m of the floor and its footprint slower than
    speed_m_s (central difference)."""
    fs = sorted(xs)
    out = {}
    for side, (thigh, shin, *_r) in LEGS.items():
        fp = footprint_local(model, shin)
        st = [sole_state(model, model.world_transforms(*PF.to_pose(xs[f], floor)), shin, fp) for f in fs]
        res = {}
        for i, f in enumerate(fs):
            a, b = max(0, i - 1), min(len(fs) - 1, i + 1)
            d = MQ.vsub(st[b][1], st[a][1])
            v = math.hypot(d[0], d[1]) * fps / max(1, b - a)
            res[f] = (st[i][0] - floor) <= height_m and v < speed_m_s
        out[side] = res
    return out


def score_against(doc: dict, truth: dict, *, only_seen: bool = True) -> dict:
    """Frame accuracy, stance precision / recall and transition timing error (frames) against truth_stance()."""
    o = {}
    for side, L in doc["legs"].items():
        it = L["_internal"]
        fs = sorted(L["per_frame"])
        idx = [i for i in range(len(fs)) if (it["seen"][i] or not only_seen) and fs[i] in truth[side]]
        if not idx:
            o[side] = {"n": 0}
            continue
        tp = sum(1 for i in idx if it["stance"][i] and truth[side][fs[i]])
        fp_ = sum(1 for i in idx if it["stance"][i] and not truth[side][fs[i]])
        fn = sum(1 for i in idx if not it["stance"][i] and truth[side][fs[i]])
        acc = sum(1 for i in idx if it["stance"][i] == truth[side][fs[i]]) / len(idx)
        tt = [fs[i] for i in range(1, len(fs)) if truth[side].get(fs[i]) != truth[side].get(fs[i - 1])]
        dt = [fs[i] for i in range(1, len(fs)) if it["stance"][i] != it["stance"][i - 1]]
        err = [min(abs(a - b) for b in dt) for a in tt] if dt else []
        o[side] = {"n": len(idx), "accuracy": round(acc, 3),
                   "precision": round(tp / (tp + fp_), 3) if tp + fp_ else None,
                   "recall": round(tp / (tp + fn), 3) if tp + fn else None,
                   "truth_transitions": len(tt), "detected_transitions": len(dt),
                   "transition_error_frames_median": MQ.quantile(err, 0.5) if err else None,
                   "transition_error_frames_max": max(err) if err else None}
    return o
