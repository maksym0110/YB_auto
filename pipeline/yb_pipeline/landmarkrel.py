"""(v0.7 R13-C) Per-landmark reliability of the keypoint detections: derived evidence, stored separately from the
raw observations (never modified), with provenance. Stdlib only; the image tracking runs in the isolated vision venv
(reliability_worker/, numpy, the camera worker's Lucas-Kanade tracker; nothing installed).

Evidence per track, keypoint and frame (LANDMARK_RELIABILITY_SPEC.md):
- the detector's own status and score; the picture edge (a keypoint within border_px of the edge is clamped);
- temporal consistency: the detection against a local polynomial through its neighbours (leave-one-out), in units
  of the keypoint's local noise (z_temporal);
- image motion: a ring of points around the detection on each frame is tracked to the next frame and back (forward-
  backward checked optical flow). Each neighbour g within +-k frames predicts the detection on f as det(g) plus the
  tracked displacements between g and f; the residual of det(f) against the median prediction, in noise units, is
  z_image. A detector jump that the image does not show stands out; a fast real motion is followed by the patches;
- limb-length consistency: a sudden change of the 2D length to the parent keypoint against its local median
  (z_length); foreshortening changes slowly;
- segmentation support: whether the keypoint lies in the track's person mask (dilated);
- camera motion: the background's median flow outside the person boxes; the keypoint's speed relative to it says
  whether a fast detection motion is a body motion or the camera's.

Classes: reliable, rapid_motion (fast, and the image motion agrees), noise (probable detection noise: the image does
not show the jump), ambiguous (the evidence is weak or conflicting), occluded (not detected: low confidence or
unavailable), out_of_frame (at or beyond the picture's edge). Weights (for the stabilizer, profile auto-v2): reliable
1, rapid_motion 1, ambiguous 0.5, noise 0.1, occluded and out_of_frame 0. Neither measurement is assumed correct by
itself: a detection is called noise only when the tracked patches agree with each other (neighbours' predictions)
and disagree with it, and the tracking passed its own checks."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from . import motionquality as MQ
from .fsutil import read_json, sha256_file, stamp, utc_now, write_json_new

VERSION = "yb.landmark-reliability/1"
SCHEMA = "yb.landmark-reliability/1"
WORKER_DIR = Path(__file__).resolve().parent / "reliability_worker"
MODULE_FILES = ("landmarkrel.py",)
TRACKER_DEFAULTS = {"levels": 4, "half": 7, "fb_max": 1.0, "ncc_min": 0.7, "ring_frac": 0.012, "ring_n": 8,
                    "bg_cell": 32, "bg_max": 300}
DEFAULTS = {
    "border_px": 6.0,
    "noise_z": 4.0,              # z_image at least this (and the neighbours' predictions agree): noise
    "ambiguous_z": 2.5,          # z_image at least this, or z_temporal >= temporal_ambiguous_z without tracking
    "coherent_factor": 2.5,      # the neighbours' predictions spread more than this x the image noise: the detector is
                                 # unstable there (e.g. it alternates between two points of a hand): ambiguous
    "temporal_noise_z": 5.0,     # without image evidence: z_temporal >= this AND z_length >= length_z -> noise
    "temporal_ambiguous_z": 3.5,
    "length_z": 3.0,
    "rapid_ratio": 3.0,          # smoothed speed relative to the background >= this x the noise per frame: rapid motion
    "min_predictions": 2,        # neighbours whose tracked chain reaches the frame
    "min_points": 3,             # tracked ring points that passed the checks
    "noise_floor_px": 1.0,
    "mask_factor": 8, "mask_dilate_cells": 2,
    "weights": {"reliable": 1.0, "rapid_motion": 1.0, "ambiguous": 0.5, "noise": 0.1, "occluded": 0.0,
                "out_of_frame": 0.0},
}
PARENT_KP = {"left_wrist": "left_elbow", "right_wrist": "right_elbow", "left_elbow": "left_shoulder",
             "right_elbow": "right_shoulder", "left_ankle": "left_knee", "right_ankle": "right_knee",
             "left_knee": "left_hip", "right_knee": "right_hip"}


def worker_sha256() -> str:
    h = hashlib.sha256()
    for p in sorted(WORKER_DIR.glob("*.py")) + [WORKER_DIR.parent / "camera_worker" / "klt.py"]:
        h.update(p.name.encode())
        h.update(hashlib.sha256(p.read_bytes()).hexdigest().encode())
    return h.hexdigest()


def module_sha256() -> str:
    h = hashlib.sha256()
    for name in MODULE_FILES:
        h.update(name.encode())
        h.update(hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest().encode())
    return h.hexdigest()


# ---------------------------------------------------------------- inputs

def track_points(observations: dict, tracks=None) -> tuple:
    """({track: {keypoint: {frame: (u, v, status, score)}}}, {track: height px}, {frame: [boxes]})."""
    pts, heights, boxes = {}, {}, {}
    for t in observations.get("tracks", []):
        tid = t["track_id"]
        hs = []
        for o in t["observations"]:
            if o.get("box_px"):
                b = o["box_px"]
                boxes.setdefault(o["frame"], []).append(list(b))
                hs.append(b[3] - b[1])
            if tracks and tid not in tracks:
                continue
            for kn, kp in (o.get("keypoints") or {}).items():
                if kp.get("px"):
                    pts.setdefault(tid, {}).setdefault(kn, {})[o["frame"]] = (kp["px"][0], kp["px"][1],
                                                                              kp.get("status"), kp.get("score"))
        if hs and (not tracks or tid in tracks):
            heights[tid] = MQ.quantile(hs, 0.5)
    return pts, heights, boxes


def segments(observations: dict) -> list:
    from .shots import segments_of
    out = []
    for s in segments_of(observations):
        out.append({"name": s.get("id") or s.get("name"), "frames": [s["first_frame"], s["last_frame"]]})
    return out


def build_job(observations: dict, video: Path, ffmpeg: str, folder: Path, *, tracks=None, tracker=None) -> dict:
    from .camcalib import tracking_factor
    src = observations["source"]
    pts, heights, boxes = track_points(observations, tracks)
    detected = {t: {kn: {str(f): [round(v[0], 3), round(v[1], 3)] for f, v in ser.items() if v[2] == "detected"}
                    for kn, ser in kps.items()} for t, kps in pts.items()}
    return {"source": {"path": str(video), "ffmpeg": str(ffmpeg), "width": src["width"], "height": src["height"]},
            "segments": segments(observations), "points": detected,
            "heights": {t: round(h, 1) for t, h in heights.items()},
            "exclude_boxes": {str(f): b for f, b in boxes.items()},
            "tracker": {**TRACKER_DEFAULTS, "factor": tracking_factor(src["height"]), **(tracker or {})},
            "out": str(folder / "tracking.json"), "report": str(folder / "worker-report.json")}


def run_worker(job: dict, folder: Path, *, python, runner=None, timeout_s: float = 7200) -> dict:
    from .errors import ToolError
    from .proc import run_tool
    write_json_new(folder / "job.json", job)
    argv = [python, "-I", "-B", WORKER_DIR / "worker.py", folder / "job.json"]
    res = run_tool(argv, timeout=timeout_s, check=False, runner=runner)
    with open(folder / "worker.log", "x", encoding="utf-8", newline="\n") as fh:
        fh.write(f"argv: {json.dumps([str(a) for a in argv])}\nexit: {res.returncode}\n"
                 f"duration_s: {res.duration_s:.2f}\n--- stdout ---\n{res.stdout[-20000:]}\n"
                 f"--- stderr ---\n{res.stderr[-20000:]}")
    rep = read_json(folder / "worker-report.json") if (folder / "worker-report.json").is_file() else {}
    if res.returncode != 0 or rep.get("status") != "ok":
        raise ToolError(f"reliability worker failed: {rep.get('error') or res.stderr[-400:]}",
                        code="reliability_worker_failed")
    return read_json(folder / "tracking.json")


# ---------------------------------------------------------------- classification (stdlib)

def _mask_cells(observations: dict, obs_dir: Path, track_id: str, factor: int, dilate: int) -> dict:
    """{frame: set of grid cells} of the track's person masks (dilated), where available."""
    from .silhouette import decode_grid
    det_by_id = {d["id"]: d for d in observations.get("detections", []) if d.get("id")}
    out = {}
    cache = {}
    for t in observations.get("tracks", []):
        if t["track_id"] != track_id:
            continue
        for o in t["observations"]:
            d = det_by_id.get(o.get("detection"))
            seg = (d or {}).get("segmentation")
            if not seg:
                continue
            p = obs_dir / seg["file"]
            if p not in cache:
                cache[p] = read_json(p) if p.is_file() else {}
            rle = cache[p].get(seg["key"]) if isinstance(cache[p], dict) else None
            if rle is None and isinstance(cache[p], dict):
                rle = (cache[p].get("masks") or {}).get(seg["key"])
            if not rle:
                continue
            try:
                cells = decode_grid(rle, factor)
            except Exception:  # noqa: BLE001 - an unreadable mask is no evidence
                continue
            if dilate:
                grown = set()
                for (cx, cy) in cells:
                    for dx in range(-dilate, dilate + 1):
                        for dy in range(-dilate, dilate + 1):
                            grown.add((cx + dx, cy + dy))
                cells = grown
            out[o["frame"]] = cells
    return out


def classify_track(series: dict, pairs: dict, background: dict, *, fps: float, width: int, height: int,
                   seg_of: dict, parent_series: dict | None = None, masks: dict | None = None,
                   mask_factor: int = 8, cfg: dict | None = None) -> dict:
    """One keypoint of one track. series: frame -> (u, v, status, score) (every frame with a position);
    pairs: "frame" -> [dx, dy, n_ok, fb, ncc, spread] (tracked f -> f + 1); background: "frame" -> [dx, dy, n].
    Returns {"noise_px", "per_frame": {f: {...}}, "counts": {...}}."""
    cfg = cfg or DEFAULTS
    k = MQ.half_window(fps)
    c0 = MQ.sg_weights(k)[k]
    b = cfg["border_px"]
    det = {f: (v[0], v[1]) for f, v in series.items() if v[2] == "detected" and b < v[0] < width - b
           and b < v[1] < height - b}
    # noise of the detected series (global and local), per segment
    noise_g = None
    loc = {}
    if len(det) >= 2 * k + 2:
        m = MQ.point_series_metrics({f: list(p) for f, p in det.items()}, fps, k)
        noise_g = max(cfg["noise_floor_px"], MQ.noise_of(m["hf"].values(), c0))
        loc = MQ.local_noise(m["hf"], {f: list(p) for f, p in det.items()}, fps, noise_g, c0)
    noise_g = noise_g or cfg["noise_floor_px"] * 3.0

    def tracked(h):
        q = pairs.get(str(h))
        if q is None or q[0] is None or (q[2] or 0) < cfg["min_points"]:
            return None
        return (q[0], q[1])

    per, counts = {}, {}
    for f in sorted(series):
        u, v, st, sc = series[f]
        e = {"status": st, "score": sc}
        sig = max(cfg["noise_floor_px"], loc.get(f, noise_g))
        if not (b < u < width - b and b < v < height - b):
            cls = "out_of_frame"
        elif st != "detected":
            cls = "occluded"
        else:
            seg = seg_of.get(f)
            # temporal: leave-one-out local fit through the neighbours' detections
            nb = {g: list(det[g]) for g in range(f - k, f + k + 1) if g != f and g in det and seg_of.get(g) == seg}
            zt = None
            if len(nb) >= 3:
                pred = _loo_fit(nb, f)
                if pred is not None:
                    zt = math.hypot(u - pred[0], v - pred[1]) / sig
            # image motion: neighbours' detections carried to f by the tracked displacements
            preds = []
            for g in range(f - k, f + k + 1):
                if g == f or g not in det or seg_of.get(g) != seg:
                    continue
                acc = [0.0, 0.0]
                ok = True
                if g < f:
                    for h in range(g, f):
                        d = tracked(h)
                        if d is None or seg_of.get(h + 1) != seg:
                            ok = False
                            break
                        acc = [acc[0] + d[0], acc[1] + d[1]]
                    p = (det[g][0] + acc[0], det[g][1] + acc[1])
                else:
                    for h in range(f, g):
                        d = tracked(h)
                        if d is None or seg_of.get(h + 1) != seg:
                            ok = False
                            break
                        acc = [acc[0] + d[0], acc[1] + d[1]]
                    p = (det[g][0] - acc[0], det[g][1] - acc[1])
                if ok:
                    preds.append(p)
            if len(preds) >= cfg["min_predictions"]:
                cu = sorted(p[0] for p in preds)[len(preds) // 2]
                cv = sorted(p[1] for p in preds)[len(preds) // 2]
                # the neighbours' own spread: their detection noise + tracking drift; a large spread means the
                # neighbours disagree among themselves (an unstable detector), judged in the second pass
                e["image_pred_px"] = [round(cu, 1), round(cv, 1)]
                e["image_residual_px"] = round(math.hypot(u - cu, v - cv), 2)
                e["image_spread_px"] = round(sorted(math.hypot(p[0] - cu, p[1] - cv) for p in preds)[len(preds) // 2], 2)
            # limb length
            zl = None
            if parent_series:
                ln = {g: math.hypot(det[g][0] - parent_series[g][0], det[g][1] - parent_series[g][1])
                      for g in range(f - 2 * k, f + 2 * k + 1) if g in det and g in parent_series
                      and seg_of.get(g) == seg}
                if f in ln and len(ln) >= 5:
                    med = sorted(ln.values())[len(ln) // 2]
                    zl = abs(ln[f] - med) / (math.sqrt(2.0) * sig + 0.05 * med)
            # mask support
            mk = None
            if masks is not None and f in masks:
                mk = (int(u) // mask_factor, int(v) // mask_factor) in masks[f]
            # speed relative to the background (camera motion removed): smoothed detection velocity
            rel = None
            if f - 1 in det and f + 1 in det and seg_of.get(f - 1) == seg == seg_of.get(f + 1):
                vu = (det[f + 1][0] - det[f - 1][0]) / 2.0
                vv = (det[f + 1][1] - det[f - 1][1]) / 2.0
                bg = [background.get(str(h)) for h in (f - 1, f)]
                bgs = [q for q in bg if q and q[0] is not None]
                if bgs:
                    vu -= sum(q[0] for q in bgs) / len(bgs)
                    vv -= sum(q[1] for q in bgs) / len(bgs)
                rel = math.hypot(vu, vv) / sig
            e.update(z_temporal=round(zt, 2) if zt is not None else None,
                     z_length=round(zl, 2) if zl is not None else None, in_mask=mk,
                     speed_rel_noise=round(rel, 2) if rel is not None else None, noise_px=round(sig, 2),
                     predictions=len(preds))
            cls = None
        e["class"] = cls
        per[f] = e
    # second pass: the image-consistency noise of this keypoint (lower quartile of the residuals against the
    # neighbours' tracked predictions, as motionquality.noise_of), then the classes
    res_all = [e["image_residual_px"] for e in per.values() if e.get("image_residual_px") is not None]
    noise_img = max(cfg["noise_floor_px"], MQ.noise_of(res_all, 0.0) / math.sqrt(1.0 + 1.0 / 3.0)) if res_all else None
    for f, e in per.items():
        if e["class"] is None:
            zt, zl, mk, rel = e.get("z_temporal"), e.get("z_length"), e.get("in_mask"), e.get("speed_rel_noise")
            zi = None
            coherent = None
            if e.get("image_residual_px") is not None and noise_img:
                zi = e["image_residual_px"] / noise_img
                coherent = e["image_spread_px"] <= cfg["coherent_factor"] * noise_img
            e["z_image"] = round(zi, 2) if zi is not None else None
            e["coherent"] = coherent
            # incoherent neighbour predictions (tracking drift on low-texture clothing, a long chain) are no image
            # evidence: the temporal rules decide, and a large image residual counts only when the detection also
            # leaves its own temporal path (R13: T004's left shoulder on 19-43 was "ambiguous" from drift alone)
            img_ok = zi is not None and coherent
            if img_ok and zi >= cfg["noise_z"]:
                cls = "noise"
            elif not img_ok and zt is not None and zt >= cfg["temporal_noise_z"] and (zl or 0.0) >= cfg["length_z"]:
                cls = "noise"
            elif (img_ok and zi >= cfg["ambiguous_z"]) \
                    or (not img_ok and zt is not None and zt >= cfg["temporal_ambiguous_z"]) \
                    or (zi is not None and not coherent and zi >= cfg["ambiguous_z"] and (zt or 0.0) >= cfg["ambiguous_z"]) \
                    or (mk is False and (zt or 0.0) >= cfg["ambiguous_z"]):
                cls = "ambiguous"
            elif rel is not None and rel >= cfg["rapid_ratio"]:
                cls = "rapid_motion"
            else:
                cls = "reliable"
            e["class"] = cls
        e["weight"] = cfg["weights"][e["class"]]
        counts[e["class"]] = counts.get(e["class"], 0) + 1
    return {"noise_px": round(noise_g, 3), "image_noise_px": round(noise_img, 3) if noise_img else None,
            "per_frame": per, "counts": counts}


def _loo_fit(nb: dict, f: int):
    """Least-squares quadratic (>= 5 samples on both sides, else linear) through the neighbours, evaluated at f."""
    js = sorted(g - f for g in nb)
    if len(js) < 3:
        return None
    deg = 2 if (len(js) >= 5 and min(js) < 0 < max(js)) else 1
    m = deg + 1
    a = [[0.0] * m for _ in range(m)]
    bb = [[0.0, 0.0] for _ in range(m)]
    for j in js:
        pw = [float(j) ** e for e in range(m)]
        for r in range(m):
            for c in range(m):
                a[r][c] += pw[r] * pw[c]
            for d in range(2):
                bb[r][d] += pw[r] * nb[f + j][d]
    for i in range(m):
        piv = max(range(i, m), key=lambda r: abs(a[r][i]))
        if abs(a[piv][i]) < 1e-12:
            return None
        a[i], a[piv] = a[piv], a[i]
        bb[i], bb[piv] = bb[piv], bb[i]
        for r in range(m):
            if r != i:
                q = a[r][i] / a[i][i]
                a[r] = [x - q * y for x, y in zip(a[r], a[i])]
                bb[r] = [x - q * y for x, y in zip(bb[r], bb[i])]
    return [bb[0][d] / a[0][0] for d in range(2)]


def classify(observations: dict, tracking: dict, *, obs_dir: Path | None = None, tracks=None,
             config: dict | None = None) -> dict:
    """Reliability of every keypoint of the given tracks (default: every track with tracked points)."""
    cfg = dict(DEFAULTS, **(config or {}))
    src = observations["source"]
    fps = float(src["fps"]["value"]) if isinstance(src.get("fps"), dict) else float(src.get("fps") or 24.0)
    pts, heights, _ = track_points(observations, tracks)
    seg_of = {}
    for s in segments(observations):
        for f in range(s["frames"][0], s["frames"][1] + 1):
            seg_of[f] = s["name"]
    out = {}
    for tid, kps in pts.items():
        if tid not in (tracking.get("pairs") or {}):
            continue
        masks = _mask_cells(observations, obs_dir, tid, cfg["mask_factor"], cfg["mask_dilate_cells"]) \
            if obs_dir is not None else None
        kout = {}
        for kn, ser in kps.items():
            par = PARENT_KP.get(kn)
            ps = None
            if par and par in kps:
                ps = {f: (v[0], v[1]) for f, v in kps[par].items() if v[2] == "detected"}
            kout[kn] = classify_track(ser, tracking["pairs"][tid].get(kn) or {}, tracking.get("background") or {},
                                      fps=fps, width=src["width"], height=src["height"], seg_of=seg_of,
                                      parent_series=ps, masks=masks, mask_factor=cfg["mask_factor"], cfg=cfg)
        tot = {}
        for v in kout.values():
            for c, n in v["counts"].items():
                tot[c] = tot.get(c, 0) + n
        out[tid] = {"height_px": round(heights.get(tid, 0.0), 1), "counts": tot, "keypoints": kout}
    return {"config": cfg, "tracks": out}


def weights_for(doc: dict | None, track_id: str) -> dict | None:
    """{frame: {keypoint: (weight, class)}} of one track from a reliability document (None without one)."""
    if not doc:
        return None
    t = (doc.get("tracks") or {}).get(track_id)
    if not t:
        return None
    out = {}
    for kn, k in t["keypoints"].items():
        for f, e in k["per_frame"].items():
            out.setdefault(int(f), {})[kn] = (e["weight"], e["class"])
    return out


# ---------------------------------------------------------------- the stored record

def make_record(observations_path: Path, video: Path, *, python, ffmpeg: str, out_root: Path, tracks=None,
                task_id: str | None = None, runner=None, timeout_s: float = 7200, progress=None) -> dict:
    """Run the worker and write a reliability record <out_root>/rel-<stamp>/ (reliability.json, tracking.json,
    job.json, worker.log); every file read-only. The observations are read only."""
    import time
    from .fsutil import make_read_only
    t0 = time.time()
    observations = read_json(observations_path)
    folder = out_root / f"rel-{stamp()}"
    folder.mkdir(parents=True, exist_ok=False)
    job = build_job(observations, video, ffmpeg, folder, tracks=tracks)
    if progress:
        progress(f"tracking {sum(len(k) for k in job['points'].values())} keypoint series of "
                 f"{len(job['points'])} track(s) through the source video")
    tracking = run_worker(job, folder, python=python, runner=runner, timeout_s=timeout_s)
    t1 = time.time()
    cls = classify(observations, tracking, obs_dir=observations_path.parent, tracks=tracks)
    doc = {"schema": SCHEMA, "version": VERSION, "task_id": task_id or observations.get("task_id"),
           "created_at": utc_now(),
           "inputs": {"observations": {"path": str(observations_path),
                                       "sha256": sha256_file(observations_path), "run_id": observations.get("run_id")},
                      "source": {"path": str(video), "sha256": observations["source"].get("sha256")},
                      "worker_sha256": worker_sha256(), "module_sha256": module_sha256(),
                      "tracking_file_sha256": sha256_file(folder / "tracking.json"),
                      "tracker": job["tracker"], "tracks": sorted(job["points"])},
           "config": cls["config"], "tracks": cls["tracks"],
           "seconds": {"tracking": round(t1 - t0, 2), "classification": round(time.time() - t1, 2)},
           "note": "derived evidence; the raw observations are unchanged. Classes: reliable, rapid_motion, noise "
                   "(probable detection noise), ambiguous, occluded, out_of_frame"}
    write_json_new(folder / "reliability.json", doc)
    for f in folder.iterdir():
        if f.is_file():
            make_read_only(f)
    return {"folder": folder, "document": doc}


def freshness(doc: dict, observations_path: Path) -> dict:
    reasons = []
    if not observations_path.is_file() or sha256_file(observations_path) != doc["inputs"]["observations"]["sha256"]:
        reasons.append("the observations changed")
    if worker_sha256() != doc["inputs"].get("worker_sha256"):
        reasons.append("the reliability worker changed")
    if module_sha256() != doc["inputs"].get("module_sha256"):
        reasons.append("the reliability classification code changed")
    return {"status": "stale" if reasons else "fresh", "reasons": reasons}
