"""Calibration of one shot from its background tracks and vertical segments (v0.7 R5-C / R5-D). numpy only.

`calibrate_shot` returns a JSON-ready document (see docs/CAMERA_CALIBRATION_SPEC.md). Every value carries a status:
measured (from this shot's evidence, with its uncertainty), assumed (an input), not_determined (the evidence does
not fix it; the assumption is used and the alternatives are listed).
"""
from __future__ import annotations

import math

import numpy as np

import calib
import lines as L

HOLDOUT_MOD = 5          # tracks with id % 5 == 0 are held out of the fit and used only for evaluation


def holdout_ids(tracks, *, min_tracks=40):
    if len(tracks) < min_tracks:
        return set()
    return {t["id"] for t in tracks if t["id"] % HOLDOUT_MOD == 0}


def _r(x, n=4):
    return None if x is None else round(float(x), n)


def evaluate_holdout(tracks, ids, frames, rots, statuses, f, width, height, *, sigma=None):
    """Prediction of held-out tracks: the direction from each track's FIRST observation, carried through the camera
    rotations to its later frames, against where the track was observed. Residual per observation, terminal error
    per track (at its last observation). With `sigma`, a held-out track counts as static background only when the
    best direction over ALL its observations explains them within max(3 sigma, 1 px) (median); the others (moving
    objects the masks missed) are counted and left out of the static figures."""
    cx, cy = width / 2.0, height / 2.0
    fidx = {fr: i for i, fr in enumerate(frames)}
    fr_f = np.broadcast_to(np.asarray(f, float), (len(frames),)) if np.ndim(f) else np.full(len(frames), float(f))
    per, term, spans = [], [], []
    moving = 0
    for t in tracks:
        if t["id"] not in ids:
            continue
        obs = [o for o in t["obs"] if o[0] in fidx]
        if len(obs) < 2:
            continue
        if sigma is not None:
            bs = np.array([rots[fidx[o[0]]].T @ calib.bearings(np.array([[o[1], o[2]]]), fr_f[fidx[o[0]]], cx, cy)[0]
                           for o in obs])
            dd = bs.sum(0)
            dd /= np.linalg.norm(dd)
            pr = np.array([calib.project_f((rots[fidx[o[0]]] @ dd)[None], fr_f[fidx[o[0]]], cx, cy)[0][0]
                           for o in obs])
            if np.median(np.hypot(pr[:, 0] - [o[1] for o in obs], pr[:, 1] - [o[2] for o in obs])) > \
                    max(3 * sigma, 1.0):
                moving += 1
                continue
        f0, x0, y0 = obs[0]
        b0 = calib.bearings(np.array([[x0, y0]]), fr_f[fidx[f0]], cx, cy)[0]
        d = rots[fidx[f0]].T @ b0
        last = None
        for fr, x, y in obs[1:]:
            pred, front = calib.project((rots[fidx[fr]] @ d)[None], fr_f[fidx[fr]], cx, cy)
            e = float(np.hypot(pred[0, 0] - x, pred[0, 1] - y)) if front[0] else float("nan")
            per.append((fr, e, statuses[fidx[fr]]))
            last = e
        term.append(last)
        spans.append(obs[-1][0] - f0)
    errs = np.array([e for _, e, _ in per if np.isfinite(e)])
    out = {"tracks": len(term), "observations": len(per), "not_static_tracks": moving}
    if len(errs):
        out.update(median_px=_r(np.median(errs), 3), p90_px=_r(np.percentile(errs, 90), 3),
                   max_px=_r(errs.max(), 3))
        t = np.array([x for x in term if x is not None and np.isfinite(x)])
        out.update(terminal_median_px=_r(np.median(t), 3), terminal_p90_px=_r(np.percentile(t, 90), 3),
                   span_median_frames=int(np.median(spans)))
        by = {}
        for fr, e, st in per:
            if np.isfinite(e):
                by.setdefault(fr, []).append(e)
        out["per_frame_median_px"] = {str(k): _r(np.median(v), 3) for k, v in sorted(by.items())}
    return out


def calibrate_shot(tracks, frames, width, height, *, lens_assumed_mm, sensor_width_mm, segments_by_frame=None,
                   min_tracks_frame=6, orientation_checks=False):
    frames = list(frames)
    f0 = lens_assumed_mm / sensor_width_mm * (width if width >= height else height)
    cx, cy = width / 2.0, height / 2.0
    doc = {"frames": [frames[0], frames[-1]], "picture": [width, height],
           "principal_point_px": [cx, cy], "principal_point_status": "assumed (picture centre; Blender shift 0)",
           "assumed_focal_px": round(f0, 3), "assumed_lens_mm": lens_assumed_mm, "sensor_width_mm": sensor_width_mm}
    held = holdout_ids(tracks)
    doc["holdout"] = {"rule": f"track id % {HOLDOUT_MOD} == 0", "track_ids": sorted(held)}
    obs = calib.Obs(tracks, frames, exclude_ids=held)
    if len(frames) == 1 or obs.nt == 0:
        doc["motion"] = {"status": "single_frame" if len(frames) == 1 else "no_tracks",
                         "note": "no temporal evidence: rotation, focal length from motion and the motion model are "
                                 "not determined"}
        rots = [np.eye(3) for _ in frames]
        st = ["reference" if len(frames) == 1 else "unavailable" for _ in frames]
        doc["focal"] = {"status": "not_determined", "focal_px": round(f0, 3), "reason": "no motion evidence"}
        f_use = f0
        fit = None
    else:
        fit = calib.fit_rotation(obs, f0, cx, cy, huber_px=2.0)
        if fit is None:
            doc["motion"] = {"status": "no_linked_frames", "note": "no frame has enough background tracks"}
            rots = [np.eye(3) for _ in frames]
            st = ["unavailable" for _ in frames]
            f_use, fit = f0, None
            doc["focal"] = {"status": "not_determined", "focal_px": round(f0, 3), "reason": "no motion evidence"}
        else:
            sigma = max(calib.robust_sigma(fit["res"][fit["used"]]), 0.05)
            bad = calib.reject_tracks(obs, fit, sigma=sigma)
            for _ in range(2):
                w = (~bad[obs.ti]).astype(float)
                fit = calib.fit_rotation(obs, f0, cx, cy, huber_px=2.0 * sigma, weights=w)
                sigma = max(calib.robust_sigma(fit["res"][fit["used"] & (w > 0)]), 0.05)
                bad = calib.reject_tracks(obs, fit, sigma=sigma) | bad
            keep_obs = ~bad[obs.ti]
            clean = obs.subset(keep_obs)
            rejected = [obs.track_ids[i] for i in np.flatnonzero(bad)]
            # amount of rotation (evidence for the focal length)
            rot_range = float(max(calib.rot_angle_deg(fit["R"][i]) for i in np.flatnonzero(fit["linked"])))
            # the focal search on every k-th frame (about 40 frames): the perspective evidence is in the tracks'
            # whole span; the final fit below uses every frame
            fstep = max(1, int(math.ceil(len(frames) / 40.0)))
            fobs = clean.every(fstep)
            prof = calib.focal_profile(fobs, width, height, f0=f0, sigma=sigma)
            halves = calib.split_focal(fobs, width, height, f0=f0, sigma=sigma,
                                       f_est=None if prof["at_grid_edge"] else prof["focal_px"])
            lo, hi = prof["interval_px"]
            spread = [h for h in halves if h is not None]
            if len(spread) == 2:
                lo = min(lo, min(spread))
                hi = max(hi, max(spread))
            syst = [] if prof["at_grid_edge"] else calib.focal_systematic(fobs, width, height, f=prof["focal_px"],
                                                                         sigma=sigma)
            syst_ok = [x for x in syst if x is not None]
            if syst_ok:
                lo = min(lo, min(syst_ok))
                hi = max(hi, max(syst_ok))
            ratio = hi / max(lo, 1e-9)
            measured = (not prof["at_grid_edge"]) and ratio < 1.3
            f_est = prof["focal_px"]
            doc["focal"] = {"status": "measured" if measured else "not_determined",
                            "focal_px": round(f_est if measured else f0, 3),
                            "estimate_px": round(f_est, 3), "interval_px": [round(lo, 2), round(hi, 2)],
                            "interval_ratio": round(ratio, 4), "profile_interval_px": [round(x, 2) for x in
                                                                                      prof["interval_px"]],
                            "split_half_px": [None if h is None else round(h, 2) for h in halves],
                            "systematic_px": {"phase_bias_px": calib.PHASE_BIAS_PX,
                                              "focal_px": [None if x is None else round(x, 2) for x in syst],
                                              "note": "focal length with the tracker's sub-pixel phase bias at -/+ "
                                                      "phase_bias_px per step; the interval includes these"},
                            "at_grid_edge": prof["at_grid_edge"], "rotation_range_deg": round(rot_range, 3),
                            "frame_step": fstep,
                            "profile": {"focal_px": prof["grid_px"], "cost": prof["grid_cost"]},
                            "lens_mm_equivalent": round((f_est if measured else f0) / (width if width >= height
                                                                                     else height) * sensor_width_mm,
                                                        3),
                            "evidence": "perspective of the camera rotation over the shot (rotation-only model)",
                            **({} if measured else {"reason": "the residual hardly changes with the focal length "
                                                    "(too little rotation, or the model is not a pure rotation): "
                                                    "the assumed lens is used",
                                                    "assumed_px": round(f0, 3)})}
            f_use = f_est if measured else f0
            fit = calib.fit_rotation(clean, f_use, cx, cy, huber_px=2.0 * sigma)
            sigma = max(calib.robust_sigma(fit["res"][fit["used"]]), 0.05)
            zoom = calib.zoom_test(clean, fit, f_use, width, height, sigma=sigma)
            models = calib.motion_models(tracks, frames, f_use, width, height, sigma=max(sigma, 0.2),
                                         bad_ids=set(rejected) | held)
            zoom_unconfirmed = False
            if models["chosen"] in ("translation", "rotation_translation"):
                doc["focal"].update(status="not_determined", focal_px=round(f0, 3), assumed_px=round(f0, 3),
                                    reason="the camera translates: the focal length from the rotation model does not "
                                           "apply; the assumed lens is used")
                f_use = f0
                fit = calib.fit_rotation(clean, f_use, cx, cy, huber_px=2.0 * sigma)
            elif zoom["zoom"] and models["chosen"] == "rotation_zoom":
                f_ref = f0
                for _ in range(2):
                    scales, zgaps = calib.chain_zoom(clean, f_ref, width, height)
                    pz = calib.focal_profile(clean, width, height, f0=f_ref, sigma=sigma, scales=scales)
                    f_ref = pz["focal_px"] if not pz["at_grid_edge"] else f0
                fz = calib.fit_rotation(clean, f_ref * scales, cx, cy, huber_px=2.0 * sigma)
                zz = calib.zoom_test(clean, fz, f_ref, width, height, sigma=sigma) if fz is not None else zoom
                lo, hi = pz["interval_px"]
                zsyst = [] if pz["at_grid_edge"] else calib.focal_systematic(clean, width, height, f=f_ref,
                                                                            sigma=sigma, scales=scales)
                zs_ok = [x for x in zsyst if x is not None]
                if zs_ok:
                    lo, hi = min(lo, min(zs_ok)), max(hi, max(zs_ok))
                zmeasured = (not pz["at_grid_edge"]) and hi / max(lo, 1e-9) < 1.3
                doc["focal"].update(status="measured" if zmeasured else "not_determined",
                                    zoom=True, reference_focal_px=round(f_ref, 3),
                                    interval_px=[round(lo, 2), round(hi, 2)],
                                    systematic_px={"phase_bias_px": calib.PHASE_BIAS_PX,
                                                   "focal_px": [None if x is None else round(x, 2) for x in zsyst],
                                                   "note": "reference focal length with the tracker's sub-pixel phase "
                                                           "bias at -/+ phase_bias_px per step; the interval includes "
                                                           "these"},
                                    focal_px_per_frame=[round(float(f_ref * x), 2) for x in scales],
                                    relative_zoom={"scale_per_frame": [round(float(x), 5) for x in scales],
                                                   "status": "measured", "frames_without_link": [frames[i] for i in
                                                                                                 zgaps],
                                                   "evidence": "scale ratio between consecutive frames"},
                                    evidence="perspective of the camera rotation, with a focal length per frame "
                                             "(zoom)")
                f_use = f_ref * scales if zmeasured else f0 * scales
                fit = calib.fit_rotation(clean, f_use, cx, cy, huber_px=2.0 * sigma)
                zoom = zz
            elif models["chosen"] == "rotation_zoom" or zoom["zoom"]:
                # the frame-pair selection (GRIC) and the whole-shot zoom test disagree about a change of scale: the
                # evidence conflicts, so the focal length of the pure-rotation model is not claimed
                doc["focal"].update(status="not_determined", focal_px=round(f0, 3), assumed_px=round(f0, 3),
                                    reason=f"conflicting evidence: the frame pairs select {models['chosen']} (GRIC), "
                                           f"the per-frame zoom test over the shot says zoom={bool(zoom['zoom'])}; the "
                                           "focal length of the pure-rotation model does not apply; the assumed lens "
                                           "is used")
                zoom_unconfirmed = True
                f_use = f0
                fit = calib.fit_rotation(clean, f_use, cx, cy, huber_px=2.0 * sigma)
            traj = calib.trajectory(fit, frames)
            rots = [r for r, _ in traj]
            st = [s for _, s in traj]
            res = fit["res"][fit["used"]]
            doc["motion"] = {"status": "estimated", "model": models["chosen"], "models": models,
                             **({"zoom_unconfirmed": True} if zoom_unconfirmed else {}),
                             "zoom": zoom, "noise_sigma_px": round(sigma, 4),
                             "fit_residual_px": {"median": _r(np.median(res), 3), "p90": _r(np.percentile(res, 90), 3),
                                                 "max": _r(res.max(), 3)},
                             "tracks_total": len(tracks), "tracks_fitted": obs.nt - len(rejected),
                             "tracks_rejected": rejected, "tracks_held_out": len(held),
                             "rotation_range_deg": round(rot_range, 3)}
            if models["chosen"] in ("translation", "rotation_translation"):
                doc["motion"]["translation"] = {
                    "status": "direction_only",
                    "note": "the camera translates: its direction is measured per frame pair (see models.pairs), its "
                            "length is not (monocular scale). The rotation trajectory below assumes no translation and "
                            "is NOT applied automatically."}
    vel, acc = calib.smoothness(rots) if len(rots) > 2 else ([], [])
    fl = (lambda i: None) if not np.ndim(f_use) else (lambda i: round(float(f_use[i]), 3))
    doc["trajectory"] = [{"frame": fr, "status": s, "R_cv": [[round(float(v), 9) for v in row] for row in r],
                          **({"focal_px": fl(i)} if np.ndim(f_use) else {})}
                         for i, (fr, r, s) in enumerate(zip(frames, rots, st))]
    doc["trajectory_summary"] = {
        "measured": st.count("measured"), "interpolated": st.count("interpolated"),
        "extrapolated": st.count("extrapolated"), "unavailable": st.count("unavailable"),
        "reference": st.count("reference"),
        "angular_velocity_deg_per_frame": {"median": _r(np.median(vel), 4) if vel else None,
                                           "max": _r(max(vel), 4) if vel else None},
        "angular_acceleration_deg_per_frame2": {"median": _r(np.median(acc), 4) if acc else None,
                                                "p90": _r(np.percentile(acc, 90), 4) if acc else None}}
    # tilt and roll from vertical segments
    if segments_by_frame:
        rel = {fr: rots[frames.index(fr)] for fr in segments_by_frame if fr in frames}
        segs = [(fr, s) for fr, ss in segments_by_frame.items() for s in ss]
        f_lines = float(f_use) if not np.ndim(f_use) else float(f_use[0])
        tr = L.tilt_roll(segs, f_lines, width, height, rel_rot=rel, checks=orientation_checks)
        inl = tr.pop("_inliers", [])
        tr["frames_used"] = sorted(segments_by_frame)
        tr["inlier_segments"] = [{"frame": segs[i][0], "p0": [round(v, 1) for v in segs[i][1]["p0"]],
                                  "p1": [round(v, 1) for v in segs[i][1]["p1"]]} for i in inl]
        doc["orientation"] = tr
    else:
        doc["orientation"] = {"status": "not_determined", "reason": "no vertical segments were searched"}
    sig = (doc.get("motion") or {}).get("noise_sigma_px")
    doc["holdout"]["evaluation"] = (evaluate_holdout(tracks, held, frames, rots, st, f_use, width, height, sigma=sig)
                                    if held else {"tracks": 0, "note": "too few tracks to hold any out"})
    doc["focal_used_px"] = (round(float(f_use), 3) if not np.ndim(f_use)
                            else [round(float(x), 3) for x in f_use])
    return doc
