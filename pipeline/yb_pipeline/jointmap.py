"""Semantic mapping from COCO 2D keypoints to the 10-part base model (v0.4) — motion EVIDENCE, not a scene plan.

For each body part the mapping names the two image points that bound it, and reports what a single 2D view shows:
the image-plane direction, the apparent length, the length relative to the apparent torso, and the model's own
length ratio (from the base-model spec). A part that looks shorter than the model ratio predicts is foreshortened
(rotated out of the image plane) OR the pose estimate is off; 2D evidence cannot tell which, nor the sign of the
out-of-plane component. Nothing here produces a 3D rotation, an armature or changes to the model.
Specification: docs/JOINT_MAPPING_SPEC.md.
"""
from __future__ import annotations

import math

# Built-in model geometry, measured from character-base.blend (docs/BASE_MODEL_SPEC.md §2-3); overridden by the
# base-model spec JSON when one is supplied (model_from_spec), so a changed model cannot silently disagree.
BUILTIN_MODEL = {
    "joints": {  # child pivot in parent local frame (m)
        "head": ("torso", (0.0, 0.784923, 0.0)),
        "left_upper_arm": ("torso", (0.293, 0.595846, 0.0)),
        "right_upper_arm": ("torso", (-0.293, 0.595846, 0.0)),
        "left_thigh": ("torso", (0.089908, -0.00346, 0.002125)),
        "right_thigh": ("torso", (-0.089908, 0.00346, -0.002125)),
        "left_forearm": ("left_upper_arm", (0.0, 0.315, 0.0)),
        "right_forearm": ("right_upper_arm", (0.0, 0.315, 0.0)),
        "left_shin": ("left_thigh", (0.0, 0.423, 0.0)),
        "right_shin": ("right_thigh", (0.0, 0.423, 0.0)),
    },
    "lengths": {"torso": 0.611846, "left_upper_arm": 0.307, "right_upper_arm": 0.307, "left_forearm": 0.307,
                "right_forearm": 0.307, "left_thigh": 0.415, "right_thigh": 0.415, "left_shin": 0.419,
                "right_shin": 0.419},
    "source": "builtin (docs/BASE_MODEL_SPEC.md)",
    "spec_sha256": None,
}

# part -> (from point, to point, model length basis)
PART_POINTS = {
    "torso": ("mid_hip", "mid_shoulder"),
    "head": ("mid_shoulder", "head_centre"),
    "left_upper_arm": ("left_shoulder", "left_elbow"),
    "left_forearm": ("left_elbow", "left_wrist"),
    "right_upper_arm": ("right_shoulder", "right_elbow"),
    "right_forearm": ("right_elbow", "right_wrist"),
    "left_thigh": ("left_hip", "left_knee"),
    "left_shin": ("left_knee", "left_ankle"),
    "right_thigh": ("right_hip", "right_knee"),
    "right_shin": ("right_knee", "right_ankle"),
}
HEAD_POINTS = ("nose", "left_eye", "right_eye", "left_ear", "right_ear")
PARTS = tuple(PART_POINTS)


def model_from_spec(spec: dict | None) -> dict:
    if not spec:
        return BUILTIN_MODEL
    actor = (spec.get("actors") or {}).get("actor01") or next(iter((spec.get("actors") or {}).values()), None)
    if not actor:
        return BUILTIN_MODEL
    joints = {k: (v["parent"], tuple(v["offset_in_parent"])) for k, v in actor["joints"].items()}
    lengths = {k: v["length_along_y"] for k, v in actor["parts"].items() if v.get("length_along_y") is not None}
    return {"joints": joints, "lengths": lengths, "source": "base-model spec", "spec_sha256": spec.get("spec_sha256")}


def model_segments(model: dict) -> dict:
    """Model length of each mapped segment (m) and its basis, comparable to the 2D segments in PART_POINTS."""
    j, ln = model["joints"], model["lengths"]
    sh_l, sh_r = j["left_upper_arm"][1], j["right_upper_arm"][1]
    hip_l, hip_r = j["left_thigh"][1], j["right_thigh"][1]
    mid_sh = [(a + b) / 2 for a, b in zip(sh_l, sh_r)]
    mid_hip = [(a + b) / 2 for a, b in zip(hip_l, hip_r)]
    seg = {"torso": (math.dist(mid_sh, mid_hip), "hip-joint midpoint to shoulder-joint midpoint"),
           "head": (math.dist(j["head"][1], mid_sh), "shoulder-joint midpoint to head centre (head origin)")}
    for side in ("left", "right"):
        seg[f"{side}_upper_arm"] = (math.dist((0, 0, 0), j[f"{side}_forearm"][1]), "shoulder joint to elbow joint")
        seg[f"{side}_forearm"] = (ln[f"{side}_forearm"], "elbow joint to forearm block end (no wrist joint in model)")
        seg[f"{side}_thigh"] = (math.dist((0, 0, 0), j[f"{side}_shin"][1]), "hip joint to knee joint")
        seg[f"{side}_shin"] = (ln[f"{side}_shin"], "knee joint to shin block end (no ankle joint in model)")
    seg["_shoulder_width"] = (math.dist(sh_l, sh_r), "between shoulder joints")
    seg["_hip_width"] = (math.dist(hip_l, hip_r), "between hip joints")
    return seg


def spec_document(model: dict) -> dict:
    """The mapping specification embedded in every observations file."""
    seg = model_segments(model)
    torso = seg["torso"][0]
    parts = {}
    for part, (a, b) in PART_POINTS.items():
        parts[part] = {"from": a, "to": b, "model_length_m": round(seg[part][0], 6), "model_basis": seg[part][1],
                       "model_ratio_to_torso": round(seg[part][0] / torso, 6),
                       "parent": None if part == "torso" else model["joints"][part][0],
                       "joint_offset_in_parent_m": None if part == "torso" else list(model["joints"][part][1])}
    return {"version": 1, "model_source": model["source"], "spec_sha256": model.get("spec_sha256"),
            "points": {"mid_hip": "mean of left_hip and right_hip", "mid_shoulder": "mean of left_shoulder and "
                       "right_shoulder", "head_centre": "mean of the usable head keypoints (nose, eyes, ears); "
                       "needs the nose or at least two of them"},
            "model_axes": {"limb_direction": "+Y (local)", "front": "+Z (local)", "torso_left": "+X (local)",
                           "rest_pose": "torso Rx(+90) (local +Y up, +Z front); head identity; limbs on the torso "
                                        "Rz(180) hanging down; forearms/shins identity"},
            "sides": "left/right are the subject's own sides in both COCO and the model",
            "shoulder_width_ratio_model": round(seg["_shoulder_width"][0] / torso, 6),
            "hip_width_ratio_model": round(seg["_hip_width"][0] / torso, 6),
            "parts": parts,
            "limits": ["2D image directions and lengths only; the out-of-plane angle and its sign are not "
                       "determined", "apparent_shortening < 1 means foreshortening OR pose error OR proportion "
                       "differences between the person and the block model", "COCO hip keypoints sit at the hip "
                       "joints of a real body, which do not coincide exactly with the model's hip pivots",
                       "no armature is created and the base model is not modified"]}


def _point(kps: dict, name: str, use_low: bool):
    ok = ("detected", "low_confidence") if use_low else ("detected",)
    if name in ("mid_hip", "mid_shoulder"):
        side = "hip" if name == "mid_hip" else "shoulder"
        a, b = kps[f"left_{side}"], kps[f"right_{side}"]
        if a["status"] in ok and b["status"] in ok:
            return [(a["px"][0] + b["px"][0]) / 2, (a["px"][1] + b["px"][1]) / 2], [a, b]
        return None, [a, b]
    if name == "head_centre":
        used = [kps[n] for n in HEAD_POINTS if kps[n]["status"] in ok]
        if kps["nose"]["status"] in ok or len(used) >= 2:
            return [sum(k["px"][0] for k in used) / len(used), sum(k["px"][1] for k in used) / len(used)], used
        return None, [kps[n] for n in HEAD_POINTS]
    k = kps[name]
    return (k["px"] if k["status"] in ok else None), [k]


def evidence(kps: dict, model: dict) -> dict:
    """Per-part 2D evidence for one person in one frame. kps: {coco name: {"status", "px", "score"}}."""
    seg = model_segments(model)
    out = {}
    torso_len = None
    for part in ("torso",) + tuple(p for p in PARTS if p != "torso"):
        a, b = PART_POINTS[part]
        pa, ka = _point(kps, a, use_low=False)
        pb, kb = _point(kps, b, use_low=False)
        status = "observed"
        if pa is None or pb is None:
            pa, ka = _point(kps, a, use_low=True)
            pb, kb = _point(kps, b, use_low=True)
            status = "low_confidence" if pa is not None and pb is not None else "unavailable"
        scores = [k["score"] for k in ka + kb if k.get("score") is not None]
        if status == "unavailable":
            out[part] = {"status": "unavailable"}
            continue
        dx, dy = pb[0] - pa[0], pb[1] - pa[1]
        length = math.hypot(dx, dy)
        rec = {"status": status, "from_px": [round(v, 3) for v in pa], "to_px": [round(v, 3) for v in pb],
               "length_px": round(length, 3),
               "direction_image": None if length == 0 else [round(dx / length, 6), round(dy / length, 6)],
               "angle_image_deg": round(math.degrees(math.atan2(dy, dx)), 3),
               "min_keypoint_score": round(min(scores), 4) if scores else None}
        if part == "torso":
            torso_len = length if status == "observed" and length > 0 else None
            ls, rs = kps["left_shoulder"], kps["right_shoulder"]
            if ls["px"] is not None and rs["px"] is not None and length > 0:
                lx, ly = ls["px"][0] - rs["px"][0], ls["px"][1] - rs["px"][1]
                width = math.hypot(lx, ly)
                rec["lateral_axis_image"] = None if width == 0 else [round(lx / width, 6), round(ly / width, 6)]
                rec["shoulder_width_ratio"] = round(width / length, 6)
                rel = lx / length
                # only from a fully observed torso: with uncertain hips/shoulders (seated, rear or profile views)
                # COCO left/right assignments are unreliable and the hint would be misleading
                rec["facing_hint"] = ("not_assessed" if status != "observed" else
                                      "toward_camera" if rel > 0.25 else "away_from_camera" if rel < -0.25
                                      else "sideways_or_ambiguous")
        elif torso_len:
            ratio = length / torso_len
            model_ratio = seg[part][0] / seg["torso"][0]
            rec["length_ratio_to_torso"] = round(ratio, 6)
            rec["model_ratio_to_torso"] = round(model_ratio, 6)
            rec["apparent_shortening"] = round(ratio / model_ratio, 6)
        out[part] = rec
    return out
