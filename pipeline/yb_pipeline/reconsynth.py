"""Synthetic reconstruction scenarios with known 3D truth (v0.5 tests and benchmarks). Pure Python.

A scenario is a camera track and one or more posed base-model characters per frame. They are projected with
projection.py into a valid `yb.video-observations/1` document (keypoints with v0.4 statuses and logit-like scores,
boxes, silhouette masks, tracks, camera background motion), plus a matching constraints document. Truth stays
separate, so the solver never sees it. `evaluate()` measures 2D and 3D errors against the truth.
Nothing here is a real recording; scenario names describe the synthetic motion only.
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
from .projection import Camera, Raster, intrinsics, panned, project, ray

SCENARIOS = ("static_standing", "arm_motion", "walking", "seated", "camera_pan", "partial_occlusion",
             "missing_keypoints", "noise", "false_detection", "ambiguous_depth")


def _pose(model, posture, root, yaw, parts=None, torso_z=None):
    x = PF.neutral(posture, model)
    x[0], x[1], x[2] = root[0], root[1], yaw
    if torso_z is not None:
        x[3] = torso_z
    for k, v in (parts or {}).items():
        x[PF.INDEX[k]] = v
    return x


def persons_for(name: str, model: K.Model, n: int):
    """Per-person {track_id, posture, x: [frame -> params]}."""
    s = lambda f: math.sin(2 * math.pi * f / max(n, 2))   # noqa: E731
    if name in ("static_standing", "noise", "missing_keypoints", "false_detection"):
        return [{"posture": "standing", "x": [_pose(model, "standing", (0.2, 0.8), 20,
                                                    {"left_upper_arm.z": 20, "right_upper_arm.z": -15,
                                                     "left_forearm.x": 30}) for f in range(n)]}]
    if name == "arm_motion":
        return [{"posture": "standing", "x": [_pose(model, "standing", (-0.2, 0.6), -15, {
            "left_upper_arm.x": 60 + 50 * s(f), "left_upper_arm.z": 30, "left_forearm.x": 40 + 30 * s(f),
            "right_upper_arm.z": -40 - 40 * s(f), "right_forearm.x": 20, "head.y": 15 * s(f)}) for f in range(n)]}]
    if name == "walking":
        out = []
        for f in range(n):
            ph = 2 * math.pi * f / 12
            out.append(_pose(model, "walking", (-0.8 + 0.055 * f, 1.0), 90, {
                "left_thigh.x": 25 * math.sin(ph), "right_thigh.x": -25 * math.sin(ph),
                "left_shin.x": -30 * max(0.0, -math.sin(ph)) - 5, "right_shin.x": -30 * max(0.0, math.sin(ph)) - 5,
                "left_upper_arm.x": -20 * math.sin(ph), "right_upper_arm.x": 20 * math.sin(ph),
                "left_forearm.x": 15, "right_forearm.x": 15}))
        return [{"posture": "walking", "x": out}]
    if name == "seated":
        return [{"posture": "seated", "x": [_pose(model, "seated", (0.3, 0.5), 25, {
            "left_thigh.x": 85, "right_thigh.x": 90, "left_shin.x": -85, "right_shin.x": -95, "torso.x": 5,
            "left_upper_arm.x": 40, "left_forearm.x": 50 + 20 * s(f), "right_upper_arm.x": 30, "right_forearm.x": 60},
            torso_z=0.55) for f in range(n)]}]
    if name == "camera_pan":
        return [{"posture": "standing", "x": [_pose(model, "standing", (0.0, 1.2), 10, {
            "right_upper_arm.z": -60, "right_forearm.x": 30}) for f in range(n)]},
                {"posture": "seated", "x": [_pose(model, "seated", (1.3, 1.8), -30, {
                    "left_forearm.x": 45, "right_forearm.x": 45, "left_upper_arm.x": 30, "right_upper_arm.x": 30},
                    torso_z=0.55) for f in range(n)]}]
    if name == "partial_occlusion":
        return [{"posture": "standing", "x": [_pose(model, "standing", (-0.25, 1.6), 0,
                                                    {"left_upper_arm.z": 30}) for f in range(n)]},
                {"posture": "walking", "x": [_pose(model, "walking", (-1.1 + 0.055 * f, 0.5), 90, {
                    "left_thigh.x": 20 * math.sin(f), "right_thigh.x": -20 * math.sin(f)}) for f in range(n)]}]
    # ---- v0.6 scenarios: unreliable observations with a known pose
    if name in ("seated_truncated", "seated_truncated_edge"):   # rear three-quarter view, hips and legs below the frame, no seat known
        return [{"posture": "seated", "x": [_pose(model, "seated", (0.0, 0.6), 150, {
            "left_thigh.x": 90, "right_thigh.x": 88, "left_shin.x": -90, "right_shin.x": -92, "torso.x": 10,
            "left_upper_arm.x": 35, "right_upper_arm.x": 30, "left_forearm.x": 55 + 15 * s(f),
            "right_forearm.x": 60}, torso_z=0.52) for f in range(n)]}]
    if name == "occluded_arm":               # right elbow and wrist hidden: low-confidence guesses scattered by ~25 px
        return [{"posture": "standing", "x": [_pose(model, "standing", (0.1, 0.7), 10, {
            "left_upper_arm.z": 25, "left_forearm.x": 20 + 20 * s(f), "right_upper_arm.z": -20,
            "right_forearm.x": 30}) for f in range(n)]}]
    if name == "invalid_hips":               # every third frame: hips reported confidently at shoulder height
        return [{"posture": "standing", "x": [_pose(model, "standing", (0.0, 0.8), 25, {
            "left_upper_arm.z": 15, "right_upper_arm.z": -15, "left_forearm.x": 25,
            "right_forearm.x": 25}) for f in range(n)]}]
    if name == "lr_swap":                    # every fourth frame: left/right keypoint labels swapped
        return [{"posture": "standing", "x": [_pose(model, "standing", (0.0, 0.8), 30, {
            "left_upper_arm.x": 70, "left_forearm.x": 30, "right_upper_arm.z": -10,
            "right_forearm.x": 15}) for f in range(n)]}]
    # ---- v0.6.1 scenarios: orientation and spurious-limb evidence (known truth)
    if name in FACING_SCENARIOS:
        yaw = FACING_SCENARIOS[name]
        return [{"posture": "standing", "x": [_pose(model, "standing", (0.0, 0.8), yaw, dict(_ASYM))
                                              for f in range(n)]}]
    if name == "turning":                    # turns from facing the camera to facing away over the clip
        return [{"posture": "standing", "x": [_pose(model, "standing", (0.0, 0.8), 10 + 160 * f / max(n - 1, 1),
                                                    dict(_ASYM)) for f in range(n)]}]
    if name == "ambiguous_facing":           # far, symmetric, face unseen: yaw and its depth mirror look the same
        return [{"posture": "standing", "x": [_pose(model, "standing", (0.0, 3.0), 55, {}) for f in range(n)]}]
    if name == "seated_spurious_knee":
        return persons_for("seated_truncated", model, n)
    if name == "walking_missing":
        return persons_for("walking", model, n)
    # ---- v0.7 R6 scenarios: body pitch in depth, facing with weak face / shoulder evidence (known truth)
    if name in ("counter_lean", "counter_lean_tilt_err"):   # bent over a counter toward the camera, straightening
        return [{"posture": "standing", "x": [_pose(model, "standing", (0.0, 0.2), 5, {
            "torso.x": 25.0 * (1.0 - f / max(n - 1, 1)), "left_upper_arm.x": 35, "left_forearm.x": 45,
            "right_upper_arm.x": 30, "right_forearm.x": 50}) for f in range(n)]}]
    if name == "back_lean":                  # leaning back (a genuine backward pitch, inside the comfortable range)
        return [{"posture": "standing", "x": [_pose(model, "standing", (0.0, 0.2), 5, {
            "torso.x": -15.0, "left_upper_arm.z": 15, "right_upper_arm.z": -15}) for f in range(n)]}]
    if name in R6_FACING:
        return [{"posture": "standing", "x": [_pose(model, "standing", (0.0, 0.8), R6_FACING[name], dict(_ASYM))
                                              for f in range(n)]}]
    if name == "ambiguous_depth":
        return [{"posture": "standing", "x": [_pose(model, "standing", (0.0, 0.5), 0, {
            "right_upper_arm.x": 80, "right_forearm.x": 10, "left_upper_arm.x": -40}) for f in range(n)]}]
    raise ValueError(name)


def camera_for(name: str, n: int):
    base = Camera((0.0, -4.0, 1.5), (83.0, 0.0, 0.0), 35.0)
    if name in ("seated_truncated", "seated_truncated_edge", "seated_spurious_knee"):
        cam = Camera((0.0, -2.2, 1.4), (90.0, 0.0, 0.0), 35.0)
        return [cam] * n, cam
    if name == "camera_pan":
        return [panned(base, -12.0 * f / max(n - 1, 1), 1.5 * f / max(n - 1, 1)) for f in range(n)], base
    if name in ("counter_lean", "counter_lean_tilt_err", "back_lean"):  # thighs-up framing from 2.6 m, tilt -4.5 deg
        cam = Camera((0.0, -2.4, 1.55), (85.5, 0.0, 0.0), 35.0)
        return [cam] * n, cam
    return [base] * n, base


def _score(rnd):
    return round(rnd.uniform(6.0, 14.0), 4)


def generate(name: str, spec: dict, *, frames: int = 24, width: int = 320, height: int = 180, noise_px: float = 1.0,
             seed: int = 0) -> dict:
    rnd = random.Random(f"{name}:{seed}")
    model = K.Model(spec)
    raster = Raster(width, height)
    cams, base = camera_for(name, frames)
    persons = persons_for(name, model, frames)
    if name == "noise":
        noise_px = 4.0
    sha = hashlib.sha256(f"synthetic:{name}:{seed}".encode()).hexdigest()
    frames_doc, dets, masks = [], [], {}
    rows = {i: [] for i in range(len(persons))}
    for f in range(frames):
        cam = cams[f]
        k = intrinsics(cam, raster)
        cam_doc = None
        if f > 0:
            # image displacement of distant background at the previous image centre (what v0.4 measures)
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
        # silhouettes with depth order (nearer persons occlude farther ones)
        grids, depth = {}, {}
        for i, p in enumerate(persons):
            prob = PF.FrameProblem(model, cam, raster, keypoints={}, scale_px=100, solver=_SOLVER, posture=p["posture"],
                                   floor_z=0.0)
            grids[i] = SIL.model_grid(prob, p["x"][f], 1)
            depth[i] = math.dist(cam.location, (p["x"][f][0], p["x"][f][1], 1.0))
        order = sorted(grids, key=lambda i: depth[i])
        covered: set = set()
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
            w = model.world_transforms(*PF.to_pose(p["x"][f]))
            lmk = model.landmarks_world(w)
            kps = {}
            for kn in obs.COCO_KEYPOINTS:
                u, v, d = project(cam, raster, [lmk[kn]])[0]
                u += rnd.gauss(0, noise_px)
                v += rnd.gauss(0, noise_px)
                hidden_by_other = any((int(v), int(u)) in grids[j] for j in order[:di])
                status, score = "detected", _score(rnd)
                if not (0 <= u < width and 0 <= v < height):
                    kps[kn] = {"status": "unavailable", "score": None, "px": None, "norm": None}
                    continue
                if hidden_by_other:
                    status, score = "low_confidence", round(rnd.uniform(-3, 1), 4)
                    u, v = u + rnd.gauss(0, 15), v + rnd.gauss(0, 15)
                if name == "missing_keypoints" and kn in ("left_wrist", "left_elbow", "right_ankle") and f % 2 == 0:
                    kps[kn] = {"status": "unavailable", "score": None, "px": None, "norm": None}
                    continue
                if name == "missing_keypoints" and kn in ("left_hip", "right_hip", "left_knee") and f % 3 == 0:
                    status, score = "low_confidence", round(rnd.uniform(-3, 1), 4)
                    u, v = width * 0.5, height - 2.0          # collapsed prediction, all on one pixel
                u = min(max(u, 0.0), width - 1e-3)
                v = min(max(v, 0.0), height - 1e-3)
                kps[kn] = {"status": status, "score": score, "px": [round(u, 3), round(v, 3)],
                           "norm": obs.norm_point(round(u, 3), round(v, 3), width, height)}
            _corrupt(name, f, kps, rnd, width, height, yaw=p["x"][f][2])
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
    tracks = []
    for i, rs in rows.items():
        if rs:
            tracks.append(_track(f"T{i + 1:03d}", rs))
    if name == "false_detection":                          # a short spurious track (3 frames, small, low scores)
        rs = []
        for f in range(frames // 2 - 1, frames // 2 + 2):
            box = [20.0 + f, 100.0, 48.0 + f, 150.0]
            did = f"F{f:06d}.d{len([d for d in dets if d['frame'] == f])}"
            cells = {(r, c) for r in range(100, 150) for c in range(20 + f, 48 + f)}
            rle = SIL.grid_to_rle(cells, 1, width, height)
            masks[(f, did)] = rle
            area, bbox = obs.rle_area_bbox(rle)
            dets.append({"id": did, "frame": f, "time_s": round(f / 24, 6), "score": 0.62, "confidence_class": "low",
                         "box_px": box, "box_norm": obs.norm_box(box, width, height), "track_id": "T099",
                         "segmentation": {"file": f"segmentation/{f:06d}.json", "key": did.split(".")[1],
                                          "format": obs.RLE_FORMAT, "size": [height, width], "area_px": area,
                                          "bbox_px": bbox, "mask_sha256": obs.rle_fingerprint(rle),
                                          "mean_probability": 0.6, "threshold": 0.5}})
            kps = {}
            for kn in obs.COCO_KEYPOINTS:
                u, v = 34.0 + f + rnd.uniform(-8, 8), 125.0 + rnd.uniform(-20, 20)
                kps[kn] = {"status": "low_confidence", "score": round(rnd.uniform(-2, 1.5), 4), "px": [u, v],
                           "norm": obs.norm_point(u, v, width, height)}
            rs.append({"frame": f, "time_s": round(f / 24, 6), "detection": did, "predicted": False, "box_px": box,
                       "box_norm": obs.norm_box(box, width, height), "detection_confidence": 0.62,
                       "association_iou": 0.5, "association_stage": "low", "tracking_confidence": 0.3,
                       "visibility": "visible", "occlusion": ["none"], "pose": {"pose_id": "p9", "score": 0.6,
                                                                                "association_iou": 0.5},
                       "keypoints": kps, "motion_evidence": None, "image_velocity_px_per_frame": None,
                       "camera_compensated_velocity_px_per_frame": None})
        tracks.append(_track("T099", rs))
    dets.sort(key=lambda d: (d["frame"], d["id"]))
    doc = {
        "schema": obs.SCHEMA, "task_id": "p0a1b2c3d_t001-1", "run_id": f"obs-synthetic-{name}",
        "created_at": "2026-01-01T00:00:00Z", "pipeline_version": "synthetic",
        "source": {"path": "synthetic", "sha256": sha, "width": width, "height": height, "sample_aspect_ratio": "1:1",
                   "fps": {"num": 24, "den": 1, "value": 24.0}, "frame_count": frames, "frame_count_in_state": frames,
                   "first_pts_s": 0.0, "timestamps": "synthetic", "frame_index_base": 0},
        "request": {"start": None, "end": None, "every_n": 1, "frames": None, "device": "cpu"},
        "config": {"keypoint_min_score": 2.0, "synthetic": True},
        "models": {"detector": {"provider": "mock_detector"}, "pose": {"provider": "mock_pose"}},
        "cache": {}, "coordinates": {}, "frames": frames_doc, "detections": dets, "tracks": tracks,
        "events": [], "camera": {"calibrated": False, "synthetic": True}, "uncertainty": {}, "errors": [],
        "provenance": {"synthetic": name, "noise_px": noise_px, "seed": seed}}
    truth = {"cameras": cams, "persons": persons, "raster": raster}
    return {"name": name, "observations": doc, "masks": masks, "truth": truth,
            "constraints": constraints_for(name, doc, base, persons, tracks, model)}


V06_SCENARIOS = ("seated_truncated", "seated_truncated_edge", "occluded_arm", "invalid_hips", "lr_swap")
# v0.6.1: root yaw of the person (camera_yaw of the synthetic camera is 0 = facing the camera)
FACING_SCENARIOS = {"facing_front": 15.0, "facing_side": 95.0, "facing_back": 170.0, "facing_back_oblique": -130.0,
                    "facing_front_oblique": -50.0}
V061_SCENARIOS = tuple(FACING_SCENARIOS) + ("turning", "ambiguous_facing", "seated_spurious_knee", "walking_missing")
# v0.7 R6: facing with weak evidence (root yaw; 0 = facing the camera) and body pitch in depth
R6_FACING = {"facing_front_face_hidden": 10.0, "facing_back_face_hidden": 175.0, "facing_oblique_shoulders_noisy": 40.0}
R6_SCENARIOS = ("counter_lean", "counter_lean_tilt_err", "back_lean") + tuple(R6_FACING)
_ASYM = {"left_upper_arm.x": 35, "left_forearm.x": 40, "right_upper_arm.z": -20, "right_forearm.x": 20}


def _corrupt(name, f, kps, rnd, width, height, yaw=None):
    """v0.6 detector failure modes (only for the v0.6 scenarios; the random stream of the others is untouched)."""
    def put(kn, u, v, status, score):
        u, v = round(min(max(u, 0.0), width - 1e-3), 3), round(min(max(v, 0.0), height - 1e-3), 3)
        kps[kn] = {"status": status, "score": score, "px": [u, v], "norm": obs.norm_point(u, v, width, height)}

    def low(kn, jitter):
        k = kps.get(kn)
        if k and k["px"] is not None:
            put(kn, k["px"][0] + rnd.gauss(0, jitter), k["px"][1] + rnd.gauss(0, jitter), "low_confidence",
                round(rnd.uniform(-3, 1), 4))

    if name in FACING_SCENARIOS or name == "turning":
        # facing away (more than 100 deg from the camera): the face is not seen (low-confidence guesses)
        if yaw is not None and abs(((yaw + 180) % 360) - 180) > 100:
            for kn in ("nose", "left_eye", "right_eye"):
                low(kn, 3)
    if name in ("facing_front_face_hidden", "facing_back_face_hidden"):   # face covered (hair, hand): no face cue
        for kn in ("nose", "left_eye", "right_eye", "left_ear", "right_ear"):
            low(kn, 6)
    if name == "facing_oblique_shoulders_noisy":   # shoulder keypoints weak and scattered (clothing, hair)
        for kn in ("left_shoulder", "right_shoulder"):
            low(kn, 8)
    if name == "ambiguous_facing":            # only shoulders and hips seen: no front/back cue at all
        for kn in ("nose", "left_eye", "right_eye", "left_ear", "right_ear"):
            kps[kn] = {"status": "unavailable", "score": None, "px": None, "norm": None}
        for kn in ("left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_knee", "right_knee",
                   "left_ankle", "right_ankle"):
            low(kn, 4)
    if name == "walking_missing" and rnd.random() < 0.5:     # legs: dropped or low-confidence guesses
        for kn in ("left_knee", "right_knee", "left_ankle", "right_ankle"):
            if rnd.random() < 0.5:
                kps[kn] = {"status": "unavailable", "score": None, "px": None, "norm": None}
            else:
                low(kn, 8)
    if name == "seated_spurious_knee" and f % 4 != 0:
        # the detector places a weak 'left knee' on the upper body (lap / forearm) although the legs are below the
        # frame, and the right knee on the same pixel (low confidence); frames 0, 4, 8: no such guess
        wr = kps.get("left_wrist") or {}
        el = kps.get("left_elbow") or {}
        if wr.get("px") and el.get("px"):
            u = (wr["px"][0] + el["px"][0]) / 2 + rnd.gauss(0, 2)
            v = (wr["px"][1] + el["px"][1]) / 2 + rnd.gauss(0, 2)
            put("left_knee", u, v, "detected", round(rnd.uniform(2.2, 4.0), 4))
            put("right_knee", u, v, "low_confidence", round(rnd.uniform(-2, 0.5), 4))
    if name.startswith("seated_truncated") or name == "seated_spurious_knee":   # seen from behind: no face
        for kn in ("nose", "left_eye", "right_eye"):
            low(kn, 6)
    if name == "seated_truncated_edge":       # the t002 failure: out-of-frame hips/legs guessed at the bottom edge
        sh = [kps[k]["px"] for k in ("left_shoulder", "right_shoulder") if kps.get(k) and kps[k]["px"]]
        cx = sum(p[0] for p in sh) / len(sh) if sh else width / 2
        for kn, du in (("left_hip", 12), ("right_hip", -12)):
            if kps[kn]["px"] is None:
                put(kn, cx + du + rnd.gauss(0, 3), height - 1.5, "detected", round(rnd.uniform(2.5, 5.0), 4))
        for kn in ("left_knee", "right_knee", "left_ankle", "right_ankle"):
            if kps[kn]["px"] is None:
                put(kn, cx + rnd.gauss(0, 4), height - 1.0, "low_confidence", round(rnd.uniform(-2, 1.5), 4))
    elif name == "occluded_arm":
        for kn in ("right_elbow", "right_wrist"):
            low(kn, 25)
    elif name == "invalid_hips" and f % 3 == 1:
        for side in ("left", "right"):
            sh = kps.get(f"{side}_shoulder")
            if sh and sh["px"] is not None:
                put(f"{side}_hip", sh["px"][0] + rnd.gauss(0, 2), sh["px"][1] - 2.0, "detected", _score(rnd))
    elif name == "lr_swap" and f % 4 == 2:
        for kn in [k for k in kps if k.startswith("left_")]:
            r = "right_" + kn[5:]
            kps[kn], kps[r] = kps[r], kps[kn]


_SOLVER = {"pixel_sigma_fraction": 0.02, "loss": "linear", "loss_scale": 1.5, "bbox_weight": 0.0,
           "contact_weight": 0.0, "contact_sigma_m": 0.02, "pose_prior_weight": 0.0}


def _track(tid, rs):
    return {"track_id": tid, "temporary": True, "first_frame": rs[0]["frame"], "last_frame": rs[-1]["frame"],
            "observed_frames": len(rs), "missing_frames": 0, "mean_detection_confidence": 0.99,
            "observations": rs, "interpolated_keypoints": []}


def constraints_for(name, doc, base: Camera, persons, tracks, model: K.Model) -> dict:
    sel = []
    chars = {}
    for i, p in enumerate(persons):
        tid = f"T{i + 1:03d}"
        if not any(t["track_id"] == tid for t in tracks):
            continue
        root = f"P{i + 1:02d}_root"
        sel.append({"track_id": tid, "character": root, "mapping_status": "confirmed",
                    "confirmed_by": "synthetic scenario (known truth)"})
        chars[root] = {"posture": {"value": p["posture"], "status": "confirmed"}}
        if p["posture"] == "seated" and not name.startswith("seated_truncated") and name != "seated_spurious_knee":
            lo, hi = model.bbox["left_thigh"]
            chars[root]["seat"] = {"height": {"value": round(p["x"][0][3] - (hi[2] - lo[2]) / 2, 5),
                                              "status": "confirmed"}}
    c = {"schema": "yb.reconstruction-constraints/1", "task_id": doc["task_id"],
         "observations": {"sha256": "0" * 64, "run_id": doc["run_id"]},
         "tracks": {"selected": sel,
                    "excluded": [{"track_id": "T099", "reason": "synthetic false detection", "status": "confirmed"}]
                    if name == "false_detection" else []},
         "camera": {"mode": "pan" if name == "camera_pan" else "static",
                    "lens": {"value": base.lens, "status": "confirmed"},
                    "sensor_width": {"value": base.sensor_width, "status": "confirmed"},
                    "location": {"value": list(base.location), "status": "confirmed"},
                    "rotation_deg": {"value": list(base.rotation_deg), "status": "confirmed"}},
         "floor": {"z": {"value": 0.0, "status": "confirmed"}},
         "characters": chars}
    if name == "camera_pan":
        c["camera"]["pan"] = {"source": "background_motion", "status": "confirmed"}
    if name == "counter_lean_tilt_err":          # (R6-A) the camera is believed 3.5 deg more downward than it is
        c["camera"]["rotation_deg"] = {"value": [82.0, 0.0, 0.0], "status": "assumed"}
    return c


def evaluate(result: dict, scenario: dict, spec: dict) -> dict:
    """3D and 2D errors of a solver result against the scenario truth."""
    truth = scenario["truth"]
    out = {}
    for ch in result["characters"]:
        i = int(ch["character"][1:3]) - 1
        p = truth["persons"][i]
        model = ch["_model"]
        mp, root, yaw, rep, up, pl, pitch = [], [], [], [], [], [], []
        upper = [n for n in model.landmarks if not n.endswith(("hip", "knee", "ankle"))]
        for f in result["frames"]:
            xt, xs = p["x"][f], ch["_x"][f]
            lt = model.landmarks_world(model.world_transforms(*PF.to_pose(xt)))
            ls = model.landmarks_world(model.world_transforms(*PF.to_pose(xs)))
            mp.append(sum(math.dist(lt[n], ls[n]) for n in lt) / len(lt))
            up.append(sum(math.dist(lt[n], ls[n]) for n in upper) / len(upper))
            if "_bounds" in ch:
                pl.append(PP.assess(xs, model, *ch["_bounds"], posture=ch["posture"]["value"],
                                    floor_z=ch["_floor"], seat_height=ch["_seat_h"]))
            root.append(math.hypot(xt[0] - xs[0], xt[1] - xs[1]))
            yaw.append(abs(((xt[2] - xs[2] + 180) % 360) - 180))
            pitch.append(abs(xt[PF.INDEX["torso.x"]] - xs[PF.INDEX["torso.x"]]))
            cam = truth["cameras"][f]
            pt = project(cam, truth["raster"], [lt[n] for n in lt])
            ps = project(cam, truth["raster"], [ls[n] for n in ls])
            rep.append(sum(math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(pt, ps)) / len(pt))

        def st(v):
            s = sorted(v)
            return {"mean": round(sum(v) / len(v), 4), "median": round(s[len(s) // 2], 4), "max": round(s[-1], 4)}
        out[ch["character"]] = {"mpjpe_m": st(mp), "root_error_m": st(root), "yaw_error_deg": st(yaw),
                                "reprojection_vs_truth_px": st(rep), "mpjpe_upper_body_m": st(up),
                                "torso_pitch_error_deg": st(pitch)}
        if pl:
            out[ch["character"]]["plausibility"] = {
                "mean_score": round(sum(p["score"] for p in pl) / len(pl), 3),
                "min_score": round(min(p["score"] for p in pl), 3),
                "implausible_frames": sum(p["label"] == "implausible" for p in pl),
                "issues": sorted({i["kind"] for p in pl for i in p["issues"]})}
    return out
