"""(v0.8 R2-A) Observation mapping: WHERE on L2 a detected keypoint is compared. L2 itself never changes: no mesh, part
length, joint offset, eye or chest band. Only comparison points move, and they move once per track, never per frame.

Why. A keypoint detector marks a person's joints; L2's joints lie elsewhere on a person of the same height:
    segment             person (Drillis & Contini)    L2 (specification)
    shoulder - elbow    0.186 H                        0.149 H
    elbow - wrist       0.146 H                        0.177 H  (to the end of the block; L2 has no hand)
    shoulder - wrist    0.332 H                        0.326 H
L2's whole arm has a person's shoulder-to-wrist length, but its elbow sits higher. Comparing the detected elbow with L2's
pivot AND the detected wrist with the end of L2's forearm asks for a forearm that is too long for its picture; the fit can
only answer by turning the forearm towards or away from the camera.

Modes (solver.subject_mapping):
    off        the specification's landmarks (all profiles before v0.8r2)
    fixed      wrist at the anthropometric share of L2's forearm
    estimated  the share is estimated once per track from its own reliable frames, else the existing mapping stays

What an image can and cannot say. A segment's projected length is at most its true length, so a SHORT projection says
nothing (it may point at the camera) and only the LONGEST reliable projections bound the true length from below. The
estimate is the anthropometric prior cut off below that bound. When the bound lies below the prior's band, the longest
projection is explained as well by foreshortening as by a short limb: the existing mapping is kept and
`ambiguous_landmark_mapping` is reported. Shoulder width is never estimated from the picture alone: a narrow projected
shoulder line and a turned body are the same picture; it is measured and reported as not separable.
"""
from __future__ import annotations

import math

VERSION = "yb.landmark-mapping/1"
FOREARM_OF_HEIGHT = 0.146        # Drillis & Contini (1966), elbow - wrist
UPPER_ARM_OF_HEIGHT = 0.186      # shoulder - elbow
PRIOR_SD = 0.05                  # of the wrist share: spread between people and of the detector's wrist
MIN_FRAMES = 12                  # reliable frames needed for an estimate
QUANTILE = 0.95
MODES = ("off", "fixed", "estimated")


def anatomical_wrist_share(model) -> float:
    """Elbow - wrist of an average adult of the model's height, as a share of L2's forearm block."""
    return min(1.0, FOREARM_OF_HEIGHT * figure_height(model) / model.bbox["left_forearm"][1][1])


def figure_height(model) -> float:
    """Sole to crown of the straight standing figure (m)."""
    return model.standing + model.offsets["head"][1] + model.bbox["head"][1][1]


def apply(model, wrist_share: float = 1.0, shoulder_width: float = 1.0, shoulder_up_m: float = 0.0,
          elbow_offset_m: float = 0.0, upper_share: float = 1.0, hip_width: float = 1.0) -> dict:
    """Landmarks with the mapped comparison points; the identity mapping returns the specification's landmarks.
    elbow_offset_m: the elbow keypoint compared with a point this far along the forearm (experimental).
    (v0.8 R3B) upper_share: the elbow keypoint compared with a point at this share of L2's upper arm, on its own axis (a person's elbow
    lies further from the shoulder than L2's); hip_width: the hip keypoints compared with points x this from the middle."""
    out = dict(model.landmarks)
    for s in ("left", "right"):
        if wrist_share != 1.0:
            part, off = model.landmarks[f"{s}_wrist"]
            out[f"{s}_wrist"] = (part, (off[0], off[1] * wrist_share, off[2]))
        if elbow_offset_m:
            part, off = model.landmarks[f"{s}_elbow"]
            out[f"{s}_elbow"] = (part, (off[0], off[1] + elbow_offset_m, off[2]))
        if upper_share != 1.0:
            off = model.offsets[f"{s}_forearm"]
            out[f"{s}_elbow"] = (f"{s}_upper_arm", (off[0], off[1] * upper_share, off[2]))
        if hip_width != 1.0:
            o = model.offsets[f"{s}_thigh"]
            out[f"{s}_hip"] = ("torso", (o[0] * hip_width, o[1], o[2]))
        if shoulder_width != 1.0 or shoulder_up_m:
            o = model.offsets[f"{s}_upper_arm"]
            out[f"{s}_shoulder"] = ("torso", (o[0] * shoulder_width, o[1] + shoulder_up_m, o[2]))
    return out


def _q(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * (len(v) - 1) + 0.5))]


def _bounded_mean(mean: float, sd: float, low: float, low_sd: float) -> float:
    """Mean of N(mean, sd) given that the value is at least `low` (known to low_sd)."""
    s = math.hypot(sd, low_sd)
    z = (low - mean) / s
    pdf = math.exp(-z * z / 2) / math.sqrt(2 * math.pi)
    tail = 0.5 * math.erfc(z / math.sqrt(2))
    return low if tail < 1e-6 else mean + sd * (sd / s) * pdf / tail


def samples(inputs: dict, scale_px_per_m, model, min_weight: float) -> dict:
    """{ratio name: [(frame, projected length / L2's length lying flat at the solved depth)]} from frames where both
    joints of a segment carry full evidence. `scale_px_per_m(frame, a, b)`: at the segment's own depth in a first fit
    with the existing mapping."""
    up = math.sqrt(sum(c * c for c in model.offsets["left_forearm"]))
    fo = abs(model.landmarks["left_wrist"][1][1])
    sh = 2 * abs(model.offsets["left_upper_arm"][0])
    segs = {"left_forearm": ("left_elbow", "left_wrist", fo), "right_forearm": ("right_elbow", "right_wrist", fo),
            "left_upper_arm": ("left_shoulder", "left_elbow", up), "right_upper_arm": ("right_shoulder", "right_elbow", up),
            "shoulder_line": ("left_shoulder", "right_shoulder", sh)}
    out = {k: [] for k in segs}
    for f, inp in inputs.items():
        for name, (a, b, length) in segs.items():
            ka, kb = (inp["used"].get(a), inp["used"].get(b)) if inp else (None, None)
            s = scale_px_per_m(f, a, b) if ka and kb else None
            if s and min(ka[2], kb[2]) >= min_weight:
                out[name].append((f, math.dist(ka[:2], kb[:2]) / (s * length)))
    return out


def estimate(obs: dict, model, sigma_share: float) -> dict:
    """The track's mapping from its `samples`. sigma_share = one keypoint sigma as a share of the forearm's length."""
    prior = anatomical_wrist_share(model)
    doc = {"version": VERSION, "mode": "estimated", "prior_wrist_share": round(prior, 4), "prior_sd": PRIOR_SD,
           "segments": {}, "wrist_share": 1.0, "status": "existing_mapping", "shoulder_width": 1.0, "findings": []}
    for k, v in obs.items():
        r = [x for _, x in v]
        doc["segments"][k] = {"frames": len(r), **({"median": round(_q(r, 0.5), 3), "q95": round(_q(r, QUANTILE), 3),
                                                    "max": round(max(r), 3)} if r else {})}
    fore = {k: [x for _, x in obs[k]] for k in ("left_forearm", "right_forearm")}
    good = {k: v for k, v in fore.items() if len(v) >= MIN_FRAMES}
    if not good:
        doc["reason"] = f"fewer than {MIN_FRAMES} frames with a reliable elbow and wrist"
        doc["findings"].append("insufficient_observations")
    else:
        # one person, two arms of the same length: the arm that was seen longest decides
        side = max(good, key=lambda k: _q(good[k], QUANTILE))
        low = _q(good[side], QUANTILE)
        low_sd = max(0.02, sigma_share / math.sqrt(max(1.0, (1 - QUANTILE) * len(good[side]))))
        doc["lower_bound"] = {"share": round(low, 4), "sd": round(low_sd, 4), "from": side}
        if low < prior - 2 * math.hypot(PRIOR_SD, low_sd):
            doc["reason"] = "the longest projection is shorter than any likely forearm: foreshortening cannot be told apart"
            doc["findings"].append("ambiguous_landmark_mapping")
        else:
            w = min(1.0, _bounded_mean(prior, PRIOR_SD, low, low_sd))
            doc.update(wrist_share=round(w, 4), status="estimated", reason="prior bounded below by the longest projections")
    # (v0.8 R3B) the elbow: L2's upper arm is shorter than a person's. Only the length that the picture itself shows is used (the longest
    # reliable projections, at most the anthropometric length): a longer one would have to be explained by turning the arm in depth
    ups = {k: [x for _, x in obs[k]] for k in ("left_upper_arm", "right_upper_arm") if len(obs[k]) >= MIN_FRAMES}
    top = min(UPPER_ARM_OF_HEIGHT * figure_height(model) / math.sqrt(sum(c * c for c in model.offsets["left_forearm"])),
              max((_q(v, QUANTILE) for v in ups.values()), default=1.0))
    doc["upper_arm_share"] = round(max(1.0, top), 4)
    sh = [x for _, x in obs["shoulder_line"]]
    doc["shoulder"] = {"used": False, "reason": "a narrow shoulder line and a turned body give the same picture"
                       if sh else "no frame with both shoulders"}
    if len(sh) >= MIN_FRAMES and _q(sh, QUANTILE) < 0.9:
        doc["findings"].append("shoulder_width_not_separable_from_heading")
        doc["shoulder"]["smallest_turn_if_l2_width_deg"] = round(math.degrees(math.acos(min(1.0, _q(sh, QUANTILE)))), 1)
    return doc
