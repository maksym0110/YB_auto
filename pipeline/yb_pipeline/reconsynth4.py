"""Synthetic ground-truth scenes for v0.7 R4 (docs/PIPELINE_v0.7_R4_REPORT.md). Pure Python, no files.

A scene is a list of posed L2 figures per frame and a TRUE camera track. It is projected into a valid
`yb.video-observations/1` document with exact or noisy keypoints and masks, together with the constraints a person
would write for it. Unlike `reconsynth` (v0.5-v0.6.1, kept unchanged), a scene here may differ from its constraints on
purpose, because that is what R4 is about:
    assumed camera     the constraints' camera (height, tilt, lens; status `assumed`) is not the true one
    person height      the true person is taller or shorter than the figure the solver uses
    posture            the constraints say `unknown`
    image evidence     keypoints dropped, displaced or weak on chosen frames; an occluder that hides part of the mask
The truth stays outside the observations and constraints; `evaluate` measures a solver result against it.
Scene names describe the generated motion only; nothing here is a recording.
"""
from __future__ import annotations

import hashlib
import math
import random

from . import kinematics as K
from . import observations as obs
from . import posefit as PF
from . import poseprior as PP
from . import silhouette as SIL
from .basemodel import character_scale
from .projection import Camera, Raster, camera_transform, intrinsics, panned, project, ray

BASE_CAMERA = Camera((0.0, -4.0, 1.5), (83.0, 0.0, 0.0), 35.0)
_DRAW = {"pixel_sigma_fraction": 0.02, "loss": "linear", "loss_scale": 1.5, "bbox_weight": 0.0,
         "contact_weight": 0.0, "contact_sigma_m": 0.02, "pose_prior_weight": 0.0}
ARM_SIGN = {"right": -1.0, "left": 1.0}          # sign of the upper arm's twist (y) and side swing (z) channels


def pose(model, posture, root, yaw, parts=None, torso_z=None):
    x = PF.neutral(posture, model)
    x[0], x[1], x[2] = root[0], root[1], yaw
    if torso_z is not None:
        x[3] = torso_z
    for k, v in (parts or {}).items():
        x[PF.INDEX[k]] = v
    return x


# ---------------------------------------------------------------- R4-A: arm scenes (joint-limit recovery)

ARM_ROOT, ARM_YAW = (0.0, 0.8), 10.0


def _arm(side, *, ux=0.0, uy=0.0, uz=0.0, fx=0.0):
    """Angles of one arm. `uy` (twist) and `uz` (side swing) are given for the RIGHT arm and mirrored for the left."""
    s = -ARM_SIGN[side]                      # right: +1 (as given), left: mirrored
    return {f"{side}_upper_arm.x": ux, f"{side}_upper_arm.y": uy * s, f"{side}_upper_arm.z": uz * s,
            f"{side}_forearm.x": fx}


def _other(side):
    return "left" if side == "right" else "right"


def _arm_scene(frames_fn, n, *, side="right", both=False, corrupt=None, evaluate=None, note=""):
    def persons(model_for):
        model = model_for(None)
        xs = []
        for f in range(n):
            parts = {}
            if both:
                parts.update(_arm("right", **frames_fn(f)))
                parts.update(_arm("left", **frames_fn(max(0, f - 3))))       # the left arm follows three frames later
            else:
                parts.update(_arm(side, **frames_fn(f)))
                parts[f"{_other(side)}_forearm.x"] = 20.0
            xs.append(pose(model, "standing", ARM_ROOT, ARM_YAW, parts))
        return [{"posture": "standing", "x": xs}]
    return {"frames": n, "persons": persons, "corrupt": corrupt, "note": note,
            "eval": {"kind": "arm", "sides": ["right", "left"] if both else [side], **(evaluate or {})}}


def _cut(f):          # frame 0 straight; frames 1.. bent across the body (as after an undetected cut)
    return {} if f == 0 else {"ux": 10.0, "uy": -80.0, "fx": 100.0 + 10.0 * math.sin(f / 3)}


def _onset(f):        # straight on frames 0-1, then the elbow bends by 12 deg per frame up to 96 deg
    return {"ux": 10.0, "fx": min(96.0, max(0.0, (f - 1) * 12.0))}


def _release(f):      # bent 100 deg on frames 0-2, then straightens by 12.5 deg per frame; straight from frame 10
    return {"ux": 10.0, "fx": max(0.0, min(100.0, 100.0 - (f - 2) * 12.5))}


def _repeat(f):       # two full bend / straighten cycles of 12 frames; the upper arm swings forward with the bend
    c = 0.5 - 0.5 * math.cos(2 * math.pi * f / 12)
    return {"ux": 10.0 + 30.0 * c, "fx": 100.0 * c}


def _hide_arm(side, first, last):
    """Elbow and wrist of one arm are weak guesses (low confidence, scattered) on frames first..last."""
    def corrupt(f, i, kps, rnd, width, height):
        if first <= f <= last:
            for kn in (f"{side}_elbow", f"{side}_wrist"):
                k = kps.get(kn)
                if k and k["px"] is not None:
                    u, v = k["px"][0] + rnd.gauss(0, 12), k["px"][1] + rnd.gauss(0, 12)
                    _put(kps, kn, u, v, "low_confidence", round(rnd.uniform(-3, 1), 4), width, height)
    return corrupt


def _wrong_first(side):
    """Frame 0 only: the detector reports the arm hanging straight (elbow and wrist below the shoulder), confidently,
    although the arm is bent on every frame."""
    def corrupt(f, i, kps, rnd, width, height):
        if f == 0:
            sh = kps[f"{side}_shoulder"]["px"]
            hip = kps[f"{side}_hip"]["px"]
            if sh and hip:
                dv = hip[1] - sh[1]
                _put(kps, f"{side}_elbow", sh[0], sh[1] + 0.55 * dv, "detected", 9.0, width, height)
                _put(kps, f"{side}_wrist", sh[0], sh[1] + 1.15 * dv, "detected", 9.0, width, height)
    return corrupt


def _put(kps, kn, u, v, status, score, width, height):
    u, v = round(min(max(u, 0.0), width - 1e-3), 3), round(min(max(v, 0.0), height - 1e-3), 3)
    kps[kn] = {"status": status, "score": score, "px": [u, v], "norm": obs.norm_point(u, v, width, height)}


def _bent(f):
    return {"ux": 10.0, "uy": -80.0, "fx": 100.0 + 10.0 * math.sin(f / 3)}


ARM_SCENES = {
    # name: scene. `bent` = frames on which the arm must be recovered (checked by tests and counted by `evaluate`)
    "arm_cut_right": _arm_scene(_cut, 9, evaluate={"frames": list(range(1, 9))},
                                note="straight on frame 0, bent 103-110 deg across the body on frames 1-8"),
    "arm_cut_left": _arm_scene(_cut, 9, side="left", evaluate={"frames": list(range(1, 9))}, note="mirror of arm_cut_right"),
    "arm_onset_right": _arm_scene(_onset, 13, evaluate={"frames": list(range(9, 13))},
                                  note="straight, then bends 12 deg per frame to 96 deg; one continuous shot"),
    "arm_onset_left": _arm_scene(_onset, 13, side="left", evaluate={"frames": list(range(9, 13))},
                                 note="mirror of arm_onset_right"),
    "arm_release_right": _arm_scene(_release, 17, evaluate={"frames": list(range(10, 17))},
                                    note="bent 100 deg, then straightens; straight from frame 10"),
    "arm_release_left": _arm_scene(_release, 17, side="left", evaluate={"frames": list(range(10, 17))},
                                   note="mirror of arm_release_right"),
    "arm_repeat_right": _arm_scene(_repeat, 25, evaluate={"frames": list(range(0, 25))},
                                   note="two bend / straighten cycles of 12 frames"),
    "arm_repeat_left": _arm_scene(_repeat, 25, side="left", evaluate={"frames": list(range(0, 25))},
                                  note="mirror of arm_repeat_right"),
    "arm_occluded_right": _arm_scene(_onset, 17, corrupt=_hide_arm("right", 4, 8),
                                     evaluate={"frames": list(range(10, 17)), "unobserved": list(range(4, 9))},
                                     note="as arm_onset, elbow and wrist are weak guesses on frames 4-8"),
    "arm_occluded_left": _arm_scene(_onset, 17, side="left", corrupt=_hide_arm("left", 4, 8),
                                    evaluate={"frames": list(range(10, 17)), "unobserved": list(range(4, 9))},
                                    note="mirror of arm_occluded_right"),
    "arm_wrong_start_right": _arm_scene(_bent, 9, corrupt=_wrong_first("right"),
                                        evaluate={"frames": list(range(2, 9))},
                                        note="bent on every frame; frame 0 reports a straight hanging arm"),
    "arm_wrong_start_left": _arm_scene(_bent, 9, side="left", corrupt=_wrong_first("left"),
                                       evaluate={"frames": list(range(2, 9))}, note="mirror of arm_wrong_start_right"),
    "arm_both_onset": _arm_scene(_onset, 16, both=True, evaluate={"frames": list(range(12, 16))},
                                 note="both arms bend, the left three frames after the right"),
}


# ---------------------------------------------------------------- R4-C / R4-D: placement and posture scenes

ASSUMED_CAMERA = Camera((0.0, -4.0, 1.4), (82.0, 0.0, 0.0), 35.0)      # the draft constraints' camera


def look(distance, cam_height, look_height, lens=35.0, at_y=0.0):
    """A camera `distance` in front of the point (0, at_y), at `cam_height`, aimed at `look_height`."""
    tilt = 90.0 - math.degrees(math.atan2(cam_height - look_height, distance))
    return Camera((0.0, at_y - distance, cam_height), (round(tilt, 4), 0.0, 0.0), lens)


def _sway(f):
    s = math.sin(f / 2.5)
    return {**_arm("right", ux=12.0 + 10.0 * s, fx=35.0 + 20.0 * s), **_arm("left", ux=8.0 - 6.0 * s, fx=25.0)}


def _walk(f, n):
    ph = 2 * math.pi * f / 12
    a = 24.0 * math.sin(ph)
    return {"left_thigh.x": a, "right_thigh.x": -a, "left_shin.x": -18.0 * max(0.0, -math.sin(ph)) - 4.0,
            "right_shin.x": -18.0 * max(0.0, math.sin(ph)) - 4.0,
            **_arm("right", ux=0.8 * a, fx=20.0), **_arm("left", ux=-0.8 * a, fx=20.0)}


def _place_scene(cam, n=12, *, kind="standing", true_height=None, lean=0.0, yaw=15.0, declared="unknown",
                 assumed=ASSUMED_CAMERA, second=None, note=""):
    def one(model, kind, f, root, yaw, lean):
        if kind == "seated":
            parts = dict(_sway(f))
            parts["torso.x"] = lean
            return pose(model, "seated", root, yaw, parts)
        if kind == "walking":
            x0 = -0.9 + 1.8 * f / max(1, n - 1)
            return pose(model, "walking", (root[0] + x0, root[1]), yaw, _walk(f, n))
        parts = dict(_sway(f))
        parts["torso.x"] = lean
        return pose(model, "standing", root, yaw, parts)

    def persons(model_for):
        m = model_for(true_height)
        out = [{"posture": kind, "declared": declared, "posture_status": "assumed", "height_m": true_height,
                "x": [one(m, kind, f, (0.0, 0.0), -90.0 if kind == "walking" else yaw, lean) for f in range(n)]}]
        if second:
            m2 = model_for(None)
            out.append({"posture": second, "declared": declared, "posture_status": "assumed",
                        "x": [one(m2, second, f, (0.9, 0.6), -20.0, 0.0) for f in range(n)]})
        return out
    return {"frames": n, "persons": persons, "cameras": lambda k: [cam] * k, "assumed_camera": assumed,
            "floor_status": "assumed", "note": note,
            "eval": {"kind": "place", "postures": [kind] + ([second] if second else [])}}


PLACE_SCENES = {
    "place_exact": _place_scene(ASSUMED_CAMERA, note="the assumed camera is the true one: the floor must stay"),
    "place_far_low": _place_scene(look(7.0, 1.0, 0.95), note="true camera low, level and far (as S01's approved scene)"),
    "place_high_near": _place_scene(look(3.2, 2.1, 0.9), note="true camera high, looking down, near"),
    "place_tall": _place_scene(look(7.0, 1.0, 0.95), true_height=1.86,
                               note="as place_far_low; the true person is 1.86 m, the solver's figure 1.70 m"),
    "place_short": _place_scene(look(5.0, 1.3, 0.9), true_height=1.55,
                                note="true person 1.55 m, the solver's figure 1.70 m"),
    "place_lean": _place_scene(look(7.0, 1.0, 0.95), lean=20.0, yaw=75.0,
                               note="a figure that really leans 20 deg forward, seen from the side: must stay leaning"),
    "place_half": _place_scene(look(1.7, 1.45, 1.30), n=16,
                               note="seen from the thighs up (legs never in view), camera near and level"),
    "place_seated": _place_scene(look(4.5, 1.1, 0.7), kind="seated", yaw=35.0,
                                 note="a seated figure fully in view, posture declared unknown"),
    "place_walk": _place_scene(look(6.0, 1.2, 0.9), n=24, kind="walking",
                               note="walks across the picture, posture declared unknown"),
    "place_two": _place_scene(look(5.5, 1.2, 0.8), second="seated",
                              note="one standing and one seated figure, both declared unknown"),
}

SCENES = {**ARM_SCENES, **PLACE_SCENES}


# ---------------------------------------------------------------- generation

def _track(tid, rs):
    return {"track_id": tid, "temporary": True, "first_frame": rs[0]["frame"], "last_frame": rs[-1]["frame"],
            "observed_frames": len(rs), "missing_frames": 0, "mean_detection_confidence": 0.99,
            "observations": rs, "interpolated_keypoints": []}


def _score(rnd):
    return round(rnd.uniform(6.0, 14.0), 4)


def generate(name: str, spec: dict, *, noise_px: float = 0.0, seed: int = 0, width: int = 320, height: int = 180,
             scene: dict | None = None) -> dict:
    """Observations, masks, constraints and truth of one scene (`scene` overrides the registry entry `name`).

    Scene keys: frames; persons(model_for) -> [{posture, x, height_m?, declared?, posture_status?}] where
    model_for(height_m) gives the true figure; cameras(n) -> [Camera] (default: the static base camera);
    assumed_camera (what the constraints say; default: the true first camera, confirmed); camera_mode;
    corrupt(f, person, kps, rnd, width, height); occluder(f) -> [u0, v0, u1, v1] | None (hides mask and keypoints);
    solver (constraints.solver overrides); eval (what `evaluate` reports)."""
    sd = scene or SCENES[name]
    n = sd["frames"]
    rnd = random.Random(f"r4:{name}:{seed}")
    raster = Raster(width, height)
    ref_model = K.Model(spec)
    models = {}

    def model_for(height_m=None):
        key = None if height_m is None else round(float(height_m), 4)
        if key not in models:
            models[key] = ref_model if key is None else K.Model(spec, scale=character_scale(spec, key))
        return models[key]
    persons = sd["persons"](model_for)
    for p in persons:
        p["model"] = p.get("subject") or model_for(p.get("height_m"))      # (v0.8 R2) a person whose limbs are not L2's
    cams = sd["cameras"](n) if sd.get("cameras") else [BASE_CAMERA] * n
    sha = hashlib.sha256(f"synthetic-r4:{name}:{seed}".encode()).hexdigest()
    frames_doc, dets, masks = [], [], {}
    rows = {i: [] for i in range(len(persons))}
    for f in range(n):
        cam = cams[f]
        k = intrinsics(cam, raster)
        cam_doc = None
        if f > 0:
            o, d = ray(cams[f - 1], raster, k["cx"], k["cy"])
            far = [o[j] + d[j] * 1000.0 for j in range(3)]
            u, v, _ = project(cam, raster, [far])[0]
            dx, dy = u - k["cx"], v - k["cy"]
            st = "moving" if math.hypot(dx, dy) >= 0.5 else "static"
            cam_doc = {"state": st, "background_motion_px": [round(dx, 4), round(dy, 4)],
                       "background_motion_mag_px": round(math.hypot(dx, dy), 4), "cut_candidate": False,
                       "inliers": 100, "confidence": 0.9, "synthetic": True}
        frames_doc.append({"frame": f, "time_s": round(f / 24, 6), "time_basis": "index/fps", "status": "analyzed",
                           "device": "cpu", "timings_ms": {}, "errors": [], "camera": cam_doc,
                           "camera_measurement": None, "unassigned_poses": 0, "low_score_poses_ignored": 0})
        occ = sd["occluder"](f) if sd.get("occluder") else None
        occ_cells = set()
        if occ:
            occ_cells = {(r, c) for r in range(max(0, int(occ[1])), min(height, int(occ[3])))
                         for c in range(max(0, int(occ[0])), min(width, int(occ[2])))}
        grids, depth = {}, {}
        for i, p in enumerate(persons):
            prob = PF.FrameProblem(p["model"], cam, raster, keypoints={}, scale_px=100, solver=_DRAW,
                                   posture=p["posture"], floor_z=p.get("floor_z", 0.0))
            grids[i] = SIL.model_grid(prob, p["x"][f], 1)
            depth[i] = math.dist(cam.location, (p["x"][f][0], p["x"][f][1], 1.0))
        order = sorted(grids, key=lambda i: depth[i])
        covered: set = set(occ_cells)
        for di, i in enumerate(order):
            p = persons[i]
            vis = grids[i] - covered
            occluders = [j for j in order[:di] if grids[i] & grids[j]]
            covered |= grids[i]
            if len(vis) < 30:
                continue
            us = [c for _, c in vis]
            vs = [r for r, _ in vis]
            box = [float(min(us)), float(min(vs)), float(max(us) + 1), float(max(vs) + 1)]
            did = f"F{f:06d}.d{len([d for d in dets if d['frame'] == f])}"
            rle = SIL.grid_to_rle(vis, 1, width, height)
            masks[(f, did)] = rle
            area, bbox = obs.rle_area_bbox(rle)
            dets.append({"id": did, "frame": f, "time_s": round(f / 24, 6), "score": 0.99, "confidence_class": "high",
                         "box_px": box, "box_norm": obs.norm_box(box, width, height), "track_id": f"T{i + 1:03d}",
                         "segmentation": {"file": f"segmentation/{f:06d}.json", "key": did.split(".")[1],
                                          "format": obs.RLE_FORMAT, "size": [height, width], "area_px": area,
                                          "bbox_px": bbox, "mask_sha256": obs.rle_fingerprint(rle),
                                          "mean_probability": 0.95, "threshold": 0.5}})
            w = p["model"].world_transforms(*PF.to_pose(p["x"][f], p.get("floor_z", 0.0)))
            lmk = p["model"].landmarks_world(w)
            kps = {}
            for kn in obs.COCO_KEYPOINTS:
                u, v, d = project(cam, raster, [lmk[kn]])[0]
                if noise_px:
                    u += rnd.gauss(0, noise_px)
                    v += rnd.gauss(0, noise_px)
                if not (0 <= u < width and 0 <= v < height) or d <= 0:
                    kps[kn] = {"status": "unavailable", "score": None, "px": None, "norm": None}
                    continue
                hidden = any((int(v), int(u)) in grids[j] for j in order[:di]) or (int(v), int(u)) in occ_cells
                status, score = "detected", _score(rnd)
                if hidden:
                    status, score = "low_confidence", round(rnd.uniform(-3, 1), 4)
                    u, v = u + rnd.gauss(0, 15), v + rnd.gauss(0, 15)
                _put(kps, kn, u, v, status, score, width, height)
            if sd.get("corrupt"):
                sd["corrupt"](f, i, kps, rnd, width, height)
            edges = [e for e, cond in (("left", box[0] <= width * 0.01), ("top", box[1] <= height * 0.01),
                                       ("right", box[2] >= width * 0.99), ("bottom", box[3] >= height * 0.99)) if cond]
            occl = ([f"overlaps:T{j + 1:03d}" for j in occluders] + (["truncated:" + ",".join(edges)] if edges else [])
                    ) or ["none"]
            rows[i].append({"frame": f, "time_s": round(f / 24, 6), "detection": did, "predicted": False,
                            "box_px": box, "box_norm": obs.norm_box(box, width, height),
                            "detection_confidence": 0.99, "association_iou": 0.9, "association_stage": "high",
                            "tracking_confidence": 0.9,
                            "visibility": "partially_occluded" if occl != ["none"] else "visible", "occlusion": occl,
                            "pose": {"pose_id": "p0", "score": 0.99, "association_iou": 0.9}, "keypoints": kps,
                            "motion_evidence": None, "image_velocity_px_per_frame": None,
                            "camera_compensated_velocity_px_per_frame": None})
    tracks = [_track(f"T{i + 1:03d}", rs) for i, rs in rows.items() if rs]
    dets.sort(key=lambda d: (d["frame"], d["id"]))
    doc = {
        "schema": obs.SCHEMA, "task_id": "p0a1b2c3d_t001-1", "run_id": f"obs-synthetic-r4-{name}",
        "created_at": "2026-01-01T00:00:00Z", "pipeline_version": "synthetic",
        "source": {"path": "synthetic", "sha256": sha, "width": width, "height": height, "sample_aspect_ratio": "1:1",
                   "fps": {"num": 24, "den": 1, "value": 24.0}, "frame_count": n, "frame_count_in_state": n,
                   "first_pts_s": 0.0, "timestamps": "synthetic", "frame_index_base": 0},
        "request": {"start": None, "end": None, "every_n": 1, "frames": None, "device": "cpu"},
        "config": {"keypoint_min_score": 2.0, "synthetic": True},
        "models": {"detector": {"provider": "mock_detector"}, "pose": {"provider": "mock_pose"}},
        "cache": {}, "coordinates": {}, "frames": frames_doc, "detections": dets, "tracks": tracks,
        "events": [], "camera": {"calibrated": False, "synthetic": True}, "uncertainty": {}, "errors": [],
        "provenance": {"synthetic": name, "noise_px": noise_px, "seed": seed, "generator": "reconsynth4"}}
    truth = {"cameras": cams, "persons": persons, "raster": raster}
    return {"name": name, "observations": doc, "masks": masks, "truth": truth, "scene": sd,
            "constraints": _constraints(sd, doc, cams, persons, tracks)}


def _constraints(sd, doc, cams, persons, tracks) -> dict:
    assumed = sd.get("assumed_camera")
    base = assumed or cams[0]
    status = "assumed" if assumed else "confirmed"
    sel, chars = [], {}
    for i, p in enumerate(persons):
        tid = f"T{i + 1:03d}"
        if not any(t["track_id"] == tid for t in tracks):
            continue
        root = f"P{i + 1:02d}_root"
        s = {"track_id": tid, "character": root, "mapping_status": "confirmed",
             "confirmed_by": "synthetic scene (known truth)"}
        if p.get("solver_height_m") is not None:
            s["height_m"] = p["solver_height_m"]
        sel.append(s)
        chars[root] = {"posture": {"value": p.get("declared", p["posture"]),
                                   "status": p.get("posture_status", "confirmed")}}
        if p.get("seat") is not None:
            chars[root]["seat"] = {"height": {"value": p["seat"], "status": "confirmed"}}
    mode = sd.get("camera_mode", "static")
    c = {"schema": "yb.reconstruction-constraints/1", "task_id": doc["task_id"],
         "observations": {"sha256": "0" * 64, "run_id": doc["run_id"]},
         "tracks": {"selected": sel, "excluded": []},
         "camera": {"mode": mode, "lens": {"value": base.lens, "status": status},
                    "sensor_width": {"value": base.sensor_width, "status": status},
                    "location": {"value": list(base.location), "status": status},
                    "rotation_deg": {"value": list(base.rotation_deg), "status": status}},
         "floor": {"z": {"value": 0.0, "status": sd.get("floor_status", "confirmed")}},
         "characters": chars}
    if mode == "pan":
        c["camera"]["pan"] = {"source": "background_motion", "status": status}
    if sd.get("solver"):
        c["solver"] = dict(sd["solver"])
    return c


# ---------------------------------------------------------------- evaluation

def _pct(v, q):
    s = sorted(v)
    return s[min(len(s) - 1, int(q * (len(s) - 1) + 0.5))] if s else None


def _st(v, nd=4):
    if not v:
        return None
    return {"mean": round(sum(v) / len(v), nd), "median": round(_pct(v, 0.5), nd), "p90": round(_pct(v, 0.9), nd),
            "max": round(max(v), nd)}


def torso_pitch_deg(model, x, floor=0.0) -> float:
    """Elevation of the torso's long axis above the horizontal (90 = upright)."""
    w = model.world_transforms(*PF.to_pose(x, floor))
    r = w["torso"][0]
    return math.degrees(math.asin(max(-1.0, min(1.0, r[7]))))


def evaluate(result: dict, scenario: dict, spec: dict) -> dict:
    """Errors of a solver result against the truth of a `generate` scene, per character:
    3D joint error (m; the two figures may differ in height), per-joint 3D error, 2D error against the true
    projection (px: median, p90, per joint), camera distance (true, solved, ratio), root path, heading, torso pitch,
    plausibility, frame-to-frame angle steps, joint-limit failures of the elbows and knees (a hinge held on its limit
    where the true angle is more than 20 deg away), and, for arm scenes, the arm figures the tests use."""
    truth, sd = scenario["truth"], scenario["scene"]
    raster = truth["raster"]
    out = {}
    for ch in result["characters"]:
        i = int(ch["character"][1:3]) - 1
        p = truth["persons"][i]
        tm, sm = p["model"], ch["_model"]
        tfloor, sfloor = p.get("floor_z", 0.0), ch.get("_floor", 0.0)
        frames = result["frames"]
        per_joint3, per_joint2 = {}, {}
        mp, rep, dist_t, dist_s, yaw, pitch_t, pitch_s, steps, pl, stuck = [], [], [], [], [], [], [], [], [], []
        rootd, mpc = [], []
        scams = (result.get("camera") or {}).get("_cameras") or truth["cameras"]
        prev = None
        for f in frames:
            xt, xs = p["x"][f], ch["_x"][f]
            lt = tm.landmarks_world(tm.world_transforms(*PF.to_pose(xt, tfloor)))
            ls = sm.landmarks_world(sm.world_transforms(*PF.to_pose(xs, sfloor)))
            cam = truth["cameras"][f]
            pt = dict(zip(lt, project(cam, raster, [lt[n] for n in lt])))
            ps = dict(zip(ls, project(scams[f], raster, [ls[n] for n in ls])))
            e3 = {n: math.dist(lt[n], ls[n]) for n in lt}
            e2 = {n: math.hypot(pt[n][0] - ps[n][0], pt[n][1] - ps[n][1]) for n in lt}
            for n in lt:
                per_joint3.setdefault(n, []).append(e3[n])
                per_joint2.setdefault(n, []).append(e2[n])
            mp.append(sum(e3.values()) / len(e3))
            # camera space: each figure seen from its own camera (the solver's camera may be an assumed one)
            it, isv = K.inverse(camera_transform(cam)), K.inverse(camera_transform(scams[f]))
            mpc.append(sum(math.dist(K.apply(it, lt[n]), K.apply(isv, ls[n])) for n in lt) / len(lt))
            rep.append(sum(e2.values()) / len(e2))
            pel_t = (xt[0], xt[1], tfloor + xt[3])
            pel_s = (xs[0], xs[1], sfloor + xs[3])
            dist_t.append(math.dist(cam.location, pel_t))
            dist_s.append(math.dist(scams[f].location, pel_s))
            rootd.append(math.dist(pel_t, pel_s))
            yaw.append(abs(((xt[2] - xs[2] + 180) % 360) - 180))
            pitch_t.append(torso_pitch_deg(tm, xt, tfloor))
            pitch_s.append(torso_pitch_deg(sm, xs, sfloor))
            if prev is not None:
                steps.append(max(abs(a - b) for a, b in zip(xs[4:], prev[4:])))
            prev = xs
            if "_bounds" in ch:
                pl.append(PP.assess(xs, sm, *ch["_bounds"], posture=ch["posture"]["value"], floor_z=sfloor,
                                    seat_height=ch.get("_seat_h")))
            lo, hi = ch["_bounds"] if "_bounds" in ch else (None, None)
            for hinge in PF.HINGES:
                j = PF.INDEX[f"{hinge}.x"]
                if lo is not None and abs(xt[j]) > 20.0 and min(abs(xs[j] - lo[j]), abs(xs[j] - hi[j])) < 0.5:
                    stuck.append((f, hinge))
        ratio = [s / t for s, t in zip(dist_s, dist_t)]
        doc = {"frames": len(frames),
               "mpjpe_m": _st(mp), "mpjpe_camera_space_m": _st(mpc), "joint_error_m": {n: round(sum(v) / len(v), 4) for n, v in per_joint3.items()},
               "reprojection_vs_truth_px": _st(rep, 2),
               "joint_error_px": {n: round(sum(v) / len(v), 2) for n, v in per_joint2.items()},
               "pelvis_error_m": _st(rootd),
               "camera_distance_m": {"truth_median": round(_pct(dist_t, 0.5), 3),
                                     "solved_median": round(_pct(dist_s, 0.5), 3),
                                     "ratio_median": round(_pct(ratio, 0.5), 4),
                                     "ratio_min": round(min(ratio), 4), "ratio_max": round(max(ratio), 4)},
               "yaw_error_deg": _st(yaw, 2),
               "torso_pitch_deg": {"truth_median": round(_pct(pitch_t, 0.5), 2),
                                   "solved_median": round(_pct(pitch_s, 0.5), 2),
                                   "abs_error_median": round(_pct([abs(a - b) for a, b in zip(pitch_t, pitch_s)], 0.5), 2)},
               "angle_step_deg": _st(steps, 2),
               "joint_limit_failures": {"frames": len({f for f, _ in stuck}),
                                        "by_hinge": {h: sum(1 for _, x in stuck if x == h) for h in PF.HINGES
                                                     if any(x == h for _, x in stuck)}}}
        if pl:
            doc["plausibility"] = {"mean_score": round(sum(q["score"] for q in pl) / len(pl), 3),
                                   "implausible_frames": sum(q["label"] == "implausible" for q in pl),
                                   "questionable_frames": sum(q["label"] == "questionable" for q in pl),
                                   "issues": sorted({k["kind"] for q in pl for k in q["issues"]})}
        ev = sd.get("eval") or {}
        if ev.get("kind") == "place":
            ps = ch.get("posture_selection") or {}
            doc["posture"] = {"truth": p["posture"], "declared": p.get("declared", p["posture"]),
                              "selected": ps.get("selected"), "solver_posture": ch.get("solver_posture"),
                              "ambiguous": ps.get("ambiguous"), "template": ch.get("template")}
            doc["floor_offset_m"] = round(sfloor - tfloor, 4)
        if ev.get("kind") == "arm":
            arm = {}
            for side in ev["sides"]:
                j = PF.INDEX[f"{side}_forearm.x"]
                rows = {}
                for f in ev["frames"]:
                    xt, xs = p["x"][f], ch["_x"][f]
                    lt = tm.landmarks_world(tm.world_transforms(*PF.to_pose(xt, tfloor)))
                    ls = sm.landmarks_world(sm.world_transforms(*PF.to_pose(xs, sfloor)))
                    cam = truth["cameras"][f]
                    px = {}
                    for n in (f"{side}_elbow", f"{side}_wrist"):
                        a, b = project(cam, raster, [lt[n]])[0], project(cam, raster, [ls[n]])[0]
                        px[n] = math.hypot(a[0] - b[0], a[1] - b[1])
                    rows[f] = {"forearm": round(xs[j], 2), "truth": round(xt[j], 2),
                               "elbow_px": round(px[f"{side}_elbow"], 2), "wrist_px": round(px[f"{side}_wrist"], 2),
                               "wrist_3d_m": round(math.dist(lt[f"{side}_wrist"], ls[f"{side}_wrist"]), 4)}
                arm[side] = {"frames": rows,
                             "forearm_abs_error_deg_max": round(max(abs(r["forearm"] - r["truth"])
                                                                    for r in rows.values()), 2),
                             "elbow_px_max": max(r["elbow_px"] for r in rows.values()),
                             "wrist_px_max": max(r["wrist_px"] for r in rows.values()),
                             "wrist_3d_m_max": max(r["wrist_3d_m"] for r in rows.values())}
            doc["arm"] = arm
        out[ch["character"]] = doc
    return out
