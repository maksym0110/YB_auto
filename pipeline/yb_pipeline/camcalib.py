"""Camera calibration from the source video (v0.7 R5). Pure Python side; the measurements run in the isolated vision
interpreter (`camera_worker/`, numpy).

`yb camera calibrate` tracks static background features through each shot (people and black bars excluded), fits the
camera's rotation per frame (rotation model, bundle adjustment), its focal length where the rotation's perspective
fixes it, its tilt and roll from vertical lines, and compares camera-motion models (static / rotation / rotation +
zoom / translation / rotation + translation). Everything is written to an immutable record
`<task>/camera/cal-<stamp>/` (`yb.camera-calibration/1`). Nothing is tracked or interpolated across a shot boundary.

`apply_to_constraints` turns a shot's calibration into constraints for `yb reconstruct fit` (camera mode `keys`, one
key per frame, every value with its status and method), keeping the camera's position: absolute height and metric
scale are not measured by a camera that only rotates. `background_metrics` measures how well any camera track (an
old record's or a new one) predicts held-out background tracks: the same measure for before and after.

Specification: docs/CAMERA_CALIBRATION_SPEC.md.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

from . import kinematics as K
from .errors import StateError, ToolError
from .fsutil import read_json, write_json_new
from .projection import Camera, Raster, project

SCHEMA = "yb.camera-calibration/1"
CALIB_VERSION = "yb.camera-calib/1"
# (v0.7 R6) calibration profiles: v0.7r6 = orientation confidence checks (camera_worker/lines.py, R6-C);
# v0.7r5 = the R5 calibration exactly (no checks; also every job written before R6, which has no such key)
CALIB_PROFILES = ("v0.7r6", "v0.7r5")
WORKER_DIR = Path(__file__).resolve().parent / "camera_worker"
WORKER_FILES = ("worker.py", "klt.py", "track.py", "calib.py", "lines.py", "shot.py", "synth.py")
TRACKER_DEFAULTS = {"factor": 2, "levels": 4, "half": 7, "cell": 16, "fb_max": 0.5, "ncc_min": 0.8, "border": 10,
                    "target": 400, "min_live": 24, "max_gap": 48}
CV = (1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0)


def worker_sha256() -> str:
    h = hashlib.sha256()
    for name in WORKER_FILES:
        h.update(name.encode())
        h.update(hashlib.sha256((WORKER_DIR / name).read_bytes()).hexdigest().encode())
    return h.hexdigest()


def stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


# ---------------------------------------------------------------- job

def exclusion_spec(observations: dict, obs_dir: Path, *, margin_px: int | None = None) -> dict:
    """Every detection of the observations (people of every track, also excluded tracks: a detected object is not
    trusted as static background) with its mask file and box. Margin: 1.5 % of the picture height, at least 8 px."""
    h = observations["source"]["height"]
    frames = {}
    for d in observations["detections"]:
        seg = d.get("segmentation") or {}
        frames.setdefault(str(d["frame"]), []).append({
            "box": d["box_px"], "mask_file": str(obs_dir / seg["file"]) if seg.get("file") else None,
            "mask_key": seg.get("key")})
    return {"frames": frames, "margin_px": int(margin_px if margin_px is not None else max(8, round(0.015 * h))),
            "bars": "auto"}


def segments_of(observations: dict) -> list:
    segs = (observations.get("segments") or {}).get("segments") or []
    if not segs:
        n = observations["source"]["frame_count"]
        return [{"name": "A", "frames": [0, n - 1], "status": "single"}]
    return [{"name": s.get("id") or chr(65 + i), "frames": [s["first_frame"], s["last_frame"]],
             "status": "single_frame" if s.get("single_frame") else None} for i, s in enumerate(segs)]


def tracking_factor(height: int) -> int:
    """Working resolution of the tracker: pictures of 900 rows or more are halved (2 x 2 mean), smaller ones are
    tracked at full size (a 720 x 360 clip would otherwise be tracked at 360 x 180)."""
    return 2 if height >= 900 else 1


def build_job(observations: dict, obs_dir: Path, video: Path, ffmpeg: str, folder: Path, *,
              lens_mm: float = 35.0, sensor_mm: float = 36.0, tracker: dict | None = None, line_frames: int = 8,
              overlay_frames: list | None = None, segments: list | None = None, profile: str = "v0.7r6") -> dict:
    if profile not in CALIB_PROFILES:
        raise StateError(f"Unknown calibration profile {profile!r} (one of {CALIB_PROFILES})")
    src = observations["source"]
    segs = segments or segments_of(observations)
    if overlay_frames is None:
        overlay_frames = []
        for s in segs:
            a, b = s["frames"]
            overlay_frames += sorted({a, (a + b) // 2, b, a + (b - a) // 4, a + 3 * (b - a) // 4})
    return {"mode": "calibrate",
            "source": {"kind": "video", "path": str(video), "ffmpeg": str(ffmpeg), "width": src["width"],
                       "height": src["height"]},
            "segments": [{"name": s["name"], "frames": s["frames"]} for s in segs],
            "exclusion": exclusion_spec(observations, obs_dir),
            "tracker": {**TRACKER_DEFAULTS, "factor": tracking_factor(src["height"]), **(tracker or {})},
            "lens_assumed_mm": lens_mm,
            "sensor_width_mm": sensor_mm, "line_frames": line_frames,
            "profile": profile, "orientation_checks": profile != "v0.7r5",
            "overlays": {"dir": str(folder / "overlays"), "frames": overlay_frames},
            "tracks_out": str(folder / "tracks.json"), "out": str(folder / "worker-out.json"),
            "report": str(folder / "report.json")}


def run(observations_path: Path, video: Path, *, python: Path, ffmpeg: str, out_root: Path, runner=None,
        timeout_s: float = 7200, lens_mm: float = 35.0, sensor_mm: float = 36.0, tracker: dict | None = None,
        task_id: str | None = None, segments: list | None = None, profile: str = "v0.7r6") -> dict:
    """Run the worker and write the calibration record. Returns {"folder", "calibration"}."""
    from .proc import run_tool
    from .fsutil import sha256_file
    observations = read_json(observations_path)
    folder = out_root / f"cal-{stamp()}"
    folder.mkdir(parents=True, exist_ok=False)
    job = build_job(observations, observations_path.parent, video, ffmpeg, folder, lens_mm=lens_mm,
                    sensor_mm=sensor_mm, tracker=tracker, segments=segments, profile=profile)
    write_json_new(folder / "job.json", job)
    argv = [python, "-I", "-B", WORKER_DIR / "worker.py", folder / "job.json"]
    res = run_tool(argv, timeout=timeout_s, check=False, runner=runner)
    with open(folder / "worker.log", "x", encoding="utf-8", newline="\n") as fh:
        fh.write(f"argv: {json.dumps([str(a) for a in argv])}\nexit: {res.returncode}\n"
                 f"duration_s: {res.duration_s:.2f}\n--- stdout ---\n{res.stdout[-20000:]}\n"
                 f"--- stderr ---\n{res.stderr[-20000:]}")
    rep = read_json(folder / "report.json") if (folder / "report.json").is_file() else {}
    if res.returncode != 0 or rep.get("status") != "ok":
        raise ToolError(f"camera worker failed: {rep.get('error') or res.stderr[-400:]}", code="camera_worker_failed")
    out = read_json(folder / "worker-out.json")
    doc = {"schema": SCHEMA, "version": CALIB_VERSION, "task_id": task_id or observations.get("task_id"),
           "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "inputs": {"observations": {"path": str(observations_path), "sha256": sha256_file(observations_path),
                                       "run_id": observations.get("run_id")},
                      "source": {"path": str(video), "sha256": observations["source"].get("sha256")},
                      "worker_sha256": worker_sha256(), "settings": {k: job[k] for k in (
                          "tracker", "lens_assumed_mm", "sensor_width_mm", "line_frames", "profile", "orientation_checks")},
                      "margin_px": job["exclusion"]["margin_px"]},
           "picture": out["picture"], "shots": out["shots"], "seconds": out["seconds"],
           "frames_read": out["frames_read"],
           "frame_convention": "source frames, 0-based; Blender frame = frame_start + source frame",
           "statuses": {"measured": "from this shot's evidence, with its uncertainty",
                        "assumed": "an input, not measured", "not_determined": "the evidence does not fix it",
                        "interpolated": "between measured frames (rotation slerp), flagged",
                        "extrapolated": "held from the nearest measured frame, flagged"}}
    write_json_new(folder / "calibration.json", doc)
    return {"folder": folder, "calibration": doc}


run_worker = run      # (the task commands take a parameter called `run`, the observations run)


# ---------------------------------------------------------------- calibration -> Blender cameras

def _m(rows):
    return tuple(float(v) for r in rows for v in r)


def _compatible(e, prev):
    out = []
    for a, b in zip(e, prev):
        while a - b > 180.0:
            a -= 360.0
        while a - b < -180.0:
            a += 360.0
        out.append(a)
    return out


def shot_doc(cal: dict, name: str) -> dict:
    for s in cal["shots"]:
        if s["name"] == name:
            return s
    raise StateError(f"the calibration has no shot {name!r} (shots: {[s['name'] for s in cal['shots']]})")


def focal_to_lens(fpx: float, width: int, height: int, sensor_mm: float) -> float:
    return fpx / (width if width >= height else height) * sensor_mm


def shot_cameras(cal: dict, name: str, *, location, sensor_mm: float = 36.0, tilt_deg: float | None = None,
                 roll_deg: float | None = None, yaw_deg: float = 0.0, focal_px: float | None = None,
                 use_focal: bool = True, use_orientation: bool = True, default_tilt: float = -8.0,
                 default_roll: float = 0.0) -> dict:
    """{source frame: {"rotation_deg", "lens", "status", "focal_px"}} for one shot. Orientation of the shot's
    reference frame: (90 + tilt, roll, yaw), tilt and roll from the calibration when measured (or given; a "weak"
    orientation is not used), else the defaults (assumed); later frames: reference orientation composed with the measured relative rotation."""
    s = shot_doc(cal, name)
    w, h = cal["picture"]
    o = s.get("orientation") or {}
    if tilt_deg is None:
        tilt_deg = o["tilt_deg"] if (use_orientation and o.get("status") == "measured") else default_tilt
    if roll_deg is None:
        roll_deg = o["roll_deg"] if (use_orientation and o.get("status") == "measured") else default_roll
    fstat = (s.get("focal") or {}).get("status")
    per_frame_f = (s.get("focal") or {}).get("focal_px_per_frame")
    rz = (s.get("focal") or {}).get("relative_zoom") or {}
    scales = rz.get("scale_per_frame") if rz.get("status") == "measured" else None
    m0 = K.euler_xyz((90.0 + tilt_deg, roll_deg, yaw_deg))
    out = {}
    prev = None
    for i, t in enumerate(s["trajectory"]):
        r = _m(t["R_cv"])
        mt = K.mat3_mul(m0, K.mat3_mul(CV, K.mat3_mul(K.mat3_t(r), CV)))
        e = K.matrix_to_euler_xyz(mt)
        e = e if prev is None else _compatible(e, prev)
        prev = e
        if use_focal and fstat == "measured" and focal_px is None:
            f = per_frame_f[i] if per_frame_f else s["focal"]["focal_px"]
        else:
            # absolute focal length given (hypothesis) or assumed; a measured relative zoom still applies
            f = (focal_px if focal_px is not None else s["assumed_focal_px"]) * (scales[i] if scales else 1.0)
        out[t["frame"]] = {"rotation_deg": [round(v, 6) for v in e], "lens": round(focal_to_lens(f, w, h, sensor_mm), 6),
                           "status": t["status"], "focal_px": round(f, 4)}
    return out


def apply_to_constraints(constraints: dict, cal: dict, cal_path: Path, cal_sha: str, *, shot: str,
                         segment: str | None = None, hypothesis: dict | None = None) -> dict:
    """A copy of a constraints document (single-shot, or the block of `segment` in a shot document) whose camera
    is the calibrated camera of `shot`. `hypothesis` overrides (tilt_deg, roll_deg, focal_px, lens_mm, use_focal,
    use_orientation, rotation_only, label; rotation_only applies the rotation of a shot whose camera also translates,
    recorded as an approximation) give the alternative camera hypotheses (R5-E D). The location is kept (status as before):
    a rotating camera does not measure its height or the metric scale."""
    doc = copy.deepcopy(constraints)
    block = doc
    if "shots" in doc:
        block = next((b for b in doc["shots"] if b.get("segment") == (segment or shot)), None)
        if block is None:
            raise StateError(f"the constraints have no shot block for segment {segment or shot!r}")
    hyp = dict(hypothesis or {})
    model = (shot_doc(cal, shot).get("motion") or {}).get("model")
    translating = model in ("translation", "rotation_translation")
    if translating and not hyp.get("rotation_only"):
        raise StateError(f"shot {shot}: the camera translates ({model}); its length is not measured, so the "
                         "calibration is not applied automatically (an explicit rotation-only approximation: "
                         "--rotation-only)")
    if translating and model == "translation":
        raise StateError(f"shot {shot}: the camera translates without rotating; a rotation-only approximation "
                         "does not describe it")
    ev = (shot_doc(cal, shot).get("holdout") or {}).get("evaluation") or {}
    cam = block["camera"]
    sensor = float(cam.get("sensor_width", {}).get("value", 36.0))
    loc = cam.get("location", {}).get("value", [0.0, -4.0, 1.4])
    s = shot_doc(cal, shot)
    w, h = cal["picture"]
    focal_px = hyp.get("focal_px")
    if hyp.get("lens_mm") is not None:
        focal_px = hyp["lens_mm"] / sensor * (w if w >= h else h)
    fdoc = s.get("focal") or {}
    focal_measured = focal_px is None and hyp.get("use_focal", True) and fdoc.get("status") == "measured"
    lens_before = (cam.get("lens") or {}).get("value")
    # not measured and no hypothesis: the constraints' own (assumed) lens, unchanged
    focal_in = focal_px if (focal_px is not None or focal_measured or lens_before is None) else \
        float(lens_before) / sensor * (w if w >= h else h)
    base_rot = (cam.get("rotation_deg") or {}).get("value") or [82.0, 0.0, 0.0]
    cams = shot_cameras(cal, shot, location=loc, sensor_mm=sensor, tilt_deg=hyp.get("tilt_deg"),
                        roll_deg=hyp.get("roll_deg"), focal_px=focal_in, use_focal=hyp.get("use_focal", True),
                        use_orientation=hyp.get("use_orientation", True), default_tilt=base_rot[0] - 90.0,
                        default_roll=base_rot[1])
    o = s.get("orientation") or {}
    first = min(cams)
    orient_measured = hyp.get("tilt_deg") is None and hyp.get("use_orientation", True) and \
        o.get("status") == "measured"
    lens0 = cams[first]["lens"]
    hyp_text = hyp.get("label") or ", ".join(f"{k} {v}" for k, v in hyp.items() if k in (
        "lens_mm", "focal_px", "tilt_deg", "roll_deg")) or "given"
    cam["mode"] = "keys"
    cam.pop("pan", None)
    cam["lens"] = ({"value": lens0, "status": "estimated",
                    "method": f"camera calibration {cal_path.parent.name} shot {shot}: focal length from the "
                              f"perspective of the measured rotation ({fdoc.get('focal_px')} px, interval "
                              f"{fdoc.get('interval_px')} px)"} if focal_measured else
                   {"value": lens0, "status": "assumed",
                    "note": (f"hypothesis: {hyp_text}" if focal_px is not None else
                             f"focal length not determined by shot {shot}: {fdoc.get('reason', 'see calibration')}")})
    rot0 = cams[first]["rotation_deg"]
    cam["rotation_deg"] = ({"value": rot0, "status": "estimated",
                            "method": f"camera calibration {cal_path.parent.name} shot {shot}: tilt "
                                      f"{o.get('tilt_deg')} +- {o.get('tilt_sd_deg')} deg and roll {o.get('roll_deg')} "
                                      f"+- {o.get('roll_sd_deg')} deg from {o.get('inliers')} vertical segments; "
                                      "heading 0 (the scene's heading is arbitrary)"} if orient_measured else
                           {"value": rot0, "status": "assumed",
                            "note": (f"hypothesis: {hyp_text}" if hyp.get("tilt_deg") is not None else
                                     f"tilt and roll not measured for shot {shot}: {o.get('reason', o.get('status'))}")})
    cam.pop("look_at", None)
    keys = []
    approx = " (rotation-only approximation: the camera also translates)" if translating else ""
    for f in sorted(cams):
        c = cams[f]
        keys.append({"frame": f, "rotation_deg": c["rotation_deg"], "status": "estimated",
                     "note": f"rotation {c['status']}{approx}",
                     **({"lens": c["lens"]} if (fdoc.get("relative_zoom") or {}).get("status") == "measured"
                        else {})})
    cam["keys"] = keys
    cam["calibration"] = {"file": str(cal_path), "sha256": cal_sha, "shot": shot, "version": cal.get("version"),
                          "motion_model": (s.get("motion") or {}).get("model"),
                          "hypothesis": hyp.get("label") or "calibrated",
                          "applied": {"rotation_per_frame": True, "focal": bool(focal_measured),
                                      "orientation": bool(orient_measured), "location": False,
                                      **({"translation_ignored": True} if translating else {})},
                          "note": "location (height, distance) kept as before: a rotating camera does not measure "
                                  "it; metric scale follows the character height" + (
                                      f"; the shot's camera translates ({model}): applied as a rotation-only "
                                      f"approximation, held-out static background predicted with terminal median "
                                      f"{ev.get('terminal_median_px')} px, p90 {ev.get('terminal_p90_px')} px"
                                      if translating else "")}
    return doc


def record_cameras(plan: dict, frames) -> dict:
    """{source frame: Camera} of a record's scene plan as written (normalised first: shot cameras, keys, defaults;
    source frame n is Blender frame frame_start + n)."""
    from .projection import plan_camera
    from .sceneplan import validate_plan
    norm = validate_plan(plan)
    fs = int((norm.get("scene") or {}).get("frame_start", 1))
    return {f: plan_camera(norm, f + fs) for f in frames}


# ---------------------------------------------------------------- background prediction (same measure for any camera)

def background_metrics(tracks: list, held_ids, cameras: dict, raster: Raster, *, frames=None,
                       static_ids=None) -> dict:
    """Held-out background tracks predicted through a camera track {source frame: Camera}: the ray of each track's
    first observation is taken far away (static distant background, or a camera that only rotates) and projected
    on the later frames. Per observation residual, terminal error per track, per frame median, and the error
    relative to the picture width. `static_ids` restricts to tracks classified static by the calibration."""
    from .projection import intrinsics, ray
    held = set(held_ids)
    per, term, by = [], [], {}
    for t in tracks:
        if t["id"] not in held or (static_ids is not None and t["id"] not in static_ids):
            continue
        obs = [o for o in t["obs"] if o[0] in cameras and (frames is None or o[0] in frames)]
        if len(obs) < 2:
            continue
        f0, x0, y0 = obs[0]
        c0 = cameras[f0]
        o_, d = ray(c0, raster, x0, y0)
        far = [o_[i] + d[i] * 1e4 for i in range(3)]
        last = None
        for fr, x, y in obs[1:]:
            p = project(cameras[fr], raster, [far])[0]
            if p is None:
                continue
            e = math.hypot(p[0] - x, p[1] - y)
            per.append(e)
            by.setdefault(fr, []).append(e)
            last = e
        if last is not None:
            term.append(last)

    def q(v, p):
        if not v:
            return None
        v = sorted(v)
        return round(v[min(len(v) - 1, int(p * (len(v) - 1) + 0.5))], 3)
    return {"tracks": len(term), "observations": len(per), "median_px": q(per, 0.5), "p90_px": q(per, 0.9),
            "terminal_median_px": q(term, 0.5), "terminal_p90_px": q(term, 0.9),
            "terminal_median_pct_width": None if not term else round(100 * q(term, 0.5) / raster.width, 3),
            "per_frame_median_px": {fr: q(v, 0.5) for fr, v in sorted(by.items())}}


def static_holdout_ids(tracks: list, held_ids, cal_shot: dict, raster: Raster, *, factor=3.0) -> set:
    """Held-out tracks that the CALIBRATED camera explains as static background (best direction over all their
    observations within max(factor sigma, 1 px), median): the same rule as the worker. Used so that both the old
    and the new camera are measured on the same static tracks."""
    w, h = raster.width, raster.height
    cx, cy = w / 2.0, h / 2.0
    sigma = ((cal_shot.get("motion") or {}).get("noise_sigma_px")) or 0.5
    fused = cal_shot.get("focal_used_px")
    tr = {t["frame"]: (_m(t["R_cv"]), (t.get("focal_px") or (fused if not isinstance(fused, list) else None)))
          for t in cal_shot["trajectory"]}
    out = set()
    for t in tracks:
        if t["id"] not in held_ids:
            continue
        obs = [o for o in t["obs"] if o[0] in tr]
        if len(obs) < 2:
            continue
        acc = [0.0, 0.0, 0.0]
        for fr, x, y in obs:
            r, f = tr[fr]
            b = ((x - cx) / f, (y - cy) / f, 1.0)
            n = math.sqrt(sum(v * v for v in b))
            v = K.mat3_vec(K.mat3_t(r), tuple(c / n for c in b))
            acc = [a + c for a, c in zip(acc, v)]
        n = math.sqrt(sum(v * v for v in acc))
        d = [v / n for v in acc]
        errs = []
        for fr, x, y in obs:
            r, f = tr[fr]
            p = K.mat3_vec(r, d)
            if p[2] <= 0:
                errs.append(1e3)
                continue
            errs.append(math.hypot(cx + f * p[0] / p[2] - x, cy + f * p[1] / p[2] - y))
        errs.sort()
        if errs[len(errs) // 2] <= max(factor * sigma, 1.0):
            out.add(t["id"])
    return out


def cameras_from_constraints_shot(cams: dict, location, sensor_mm: float = 36.0) -> dict:
    return {f: Camera(location=tuple(location), rotation_deg=tuple(c["rotation_deg"]), lens=c["lens"],
                      sensor_width=sensor_mm) for f, c in cams.items()}


# ---------------------------------------------------------------- task-level commands (yb camera ...)

class CameraCalibration:
    """`yb camera calibrate | show | apply | evaluate` on the active task (or a reference case's workspace)."""

    def __init__(self, pipeline):
        self.p = pipeline
        self.cfg = pipeline.cfg
        self.runner = pipeline.runner

    def _load(self, command: str):
        from .production import Production
        return Production(self.p)._load(command)

    def _observations(self, task_dir: Path, state: dict, run: str | None) -> Path:
        if run:
            path = Path(run)
            if not path.is_absolute():
                path = task_dir / "vision" / run
            if path.is_dir():
                path = path / "observations.json"
        else:
            rec = state.get("vision")
            if not rec:
                raise StateError("No video observations recorded; run: yb vision analyze")
            path = task_dir / rec["observations"]
        if not path.is_file():
            raise StateError(f"Observations not found: {path}")
        return path

    def calibrate(self, *, run: str | None = None, lens_mm: float = 35.0, progress=None,
                  profile: str = "v0.7r6") -> dict:
        task_id, state, task_dir = self._load("camera calibrate")
        obs = self._observations(task_dir, state, run)
        doc = read_json(obs)
        video = task_dir / doc["source"]["path"]
        if not video.is_file():
            raise StateError(f"Source video not found: {video}")
        if progress:
            progress(f"camera calibration of {obs.parent.name} ({len(segments_of(doc))} shot(s)); this reads the "
                     "whole clip")
        return run_worker(obs, video, python=self.cfg.vision_python(), ffmpeg=str(self.p._tool("ffmpeg")),
                   out_root=task_dir / "camera", runner=self.runner, timeout_s=self.cfg.vision.timeout_s,
                   lens_mm=lens_mm, task_id=task_id, profile=profile)

    def find(self, cal: str | None = None) -> Path:
        task_id, state, task_dir = self._load("camera")
        if cal:
            p = Path(cal)
            if not p.is_absolute() and not p.exists():
                p = task_dir / "camera" / cal
            if p.is_dir():
                p = p / "calibration.json"
        else:
            cands = sorted((task_dir / "camera").glob("cal-*/calibration.json"))
            if not cands:
                raise StateError("No camera calibration recorded; run: yb camera calibrate")
            p = cands[-1]
        if not p.is_file():
            raise StateError(f"Camera calibration not found: {p}")
        return p

    def apply(self, *, calibration: str | None, constraints: Path, out: Path, shots: list | None = None,
              hypothesis: dict | None = None) -> dict:
        from .fsutil import sha256_file
        cp = self.find(calibration)
        cal = read_json(cp)
        doc = read_json(constraints)
        names = shots or [s["name"] for s in cal["shots"]]
        applied, skipped = [], []
        for name in names:
            try:
                doc = apply_to_constraints(doc, cal, cp, sha256_file(cp), shot=name, segment=name,
                                           hypothesis=hypothesis)
                applied.append(name)
            except StateError as e:
                skipped.append({"shot": name, "reason": str(e)})
        if not applied:
            raise StateError("no shot of the calibration could be applied: " + "; ".join(s["reason"] for s in skipped))
        doc["description"] = (doc.get("description", "") + f" | (v0.7 R5) camera from calibration {cp.parent.name}"
                              f" ({(hypothesis or {}).get('label') or 'calibrated'}) for shot(s) {applied}")[:4000]
        write_json_new(out, doc)
        return {"constraints": str(out), "calibration": str(cp), "applied": applied, "skipped": skipped}

    def evaluate(self, *, calibration: str | None, records: list, shot: str | None = None) -> dict:
        """Background prediction of the calibrated camera and of each record's planned camera, on the same held-out
        static tracks of each shot."""
        cp = self.find(calibration)
        cal = read_json(cp)
        tracks = read_json(cp.parent / "tracks.json")["shots"]
        w, h = cal["picture"]
        ras = Raster(w, h)
        task_id, state, task_dir = self._load("camera evaluate")
        out = {"calibration": str(cp), "shots": []}
        for s in cal["shots"]:
            if shot and s["name"] != shot:
                continue
            held = set(s["holdout"]["track_ids"])
            tr = tracks.get(s["name"], [])
            static = static_holdout_ids(tr, held, s, ras)
            frames = set(range(s["frames"][0], s["frames"][1] + 1))
            row = {"shot": s["name"], "frames": s["frames"], "held_out_tracks": len(held),
                   "static_held_out_tracks": len(static), "cameras": {}}
            cams = shot_cameras(cal, s["name"], location=(0.0, -4.0, 1.4))
            row["cameras"]["calibrated"] = background_metrics(
                tr, held, {f: Camera(location=(0.0, -4.0, 1.4), rotation_deg=tuple(c["rotation_deg"]), lens=c["lens"])
                           for f, c in cams.items()}, ras, frames=frames, static_ids=static)
            for rec in records:
                rp = Path(rec)
                if not rp.is_absolute() and not rp.exists():
                    rp = task_dir / "reconstruction" / rec
                rc = record_cameras(read_json(rp / "scene_plan.json"), frames)
                row["cameras"][rp.name] = background_metrics(tr, held, rc, ras, frames=frames, static_ids=static)
            out["shots"].append(row)
        return out
