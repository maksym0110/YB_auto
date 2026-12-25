"""Pipeline v0.4: video observations — `yb vision doctor | analyze | inspect | preview`.

The main pipeline stays standard-library only. Model inference runs in a separate worker process
(`vision_worker/worker.py`) under an isolated vision interpreter: [vision] python (CPU, default the QC vision venv) or,
since v0.5.1, [vision] python_gpu (CUDA, D:/YB/.venv-vision-gpu); nothing is installed for them.

Devices (v0.5.1): `cpu` uses the CPU interpreter. `cuda` probes the GPU interpreter (real kernels, torchvision nms
and roi_align) and fails when CUDA cannot execute — at selection, load or any frame. `auto` uses CUDA when the probe
passes and otherwise, or when CUDA fails during the run, does the whole request again on the CPU; the reason and the
device actually used are recorded. The cache key contains the runtime fingerprint (device, torch, torchvision, CUDA
runtime, cuDNN, GPU, precision), so CPU and GPU results never share a cache or an observations record. This module plans the work, verifies inputs, runs the worker, then does everything that
needs no model in pure Python: record validation, tracking, pose association, keypoint status, interpolation,
joint-mapping evidence and the camera summary. Results go into a new, read-only run folder:

    <task>/vision/cache/<key16>/frames/NNNNNN.json   per-frame worker records (resumable cache, key = all inputs)
    <task>/vision/source-<sha16>/timestamps.json      FFprobe frame timestamps of the source
    <task>/vision/jobs/<stamp>/                       worker job, report, log
    <task>/vision/obs-<stamp>/observations.json       yb.video-observations/1  (+ segmentation/NNNNNN.json)
    <task>/vision/previews/<run>-<stamp>/             overlay previews (never next to the source)

Observations are evidence. Track IDs are temporary and are not actor identities; nothing here edits a scene.
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
from pathlib import Path

from . import __version__, jointmap, media, observations as obs, shots as SH, tracking
from .errors import PipelineError, StateError, ToolError, ValidationError
from .fsutil import (make_read_only, move_new, read_json, sha256_file, stamp, unique_child, utc_now,
                     write_json_new)
from .proc import run_tool, tail
from .state import add_history, record_error

WORKER_DIR = Path(__file__).resolve().parent / "vision_worker"
WORKER_FILES = ("worker.py", "providers.py", "camera.py", "rle.py", "draw.py", "gpu.py")
EXIT_DEVICE_FAILED = 4      # worker: the selected device failed; nothing of another device was written
ANALYSIS_KEYS = ("det_min_score", "det_low_score", "pose_min_score", "keypoint_min_score", "mask_threshold",
                 "track_iou_gate", "track_max_gap", "track_min_hits", "interpolate_max_gap", "camera_downscale",
                 "camera_static_px")
PALETTE = ((230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48), (145, 30, 180),
           (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212))
CAMERA_MIN_INLIERS = 12


def canonical_sha(data) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def worker_files() -> dict:
    return {name: sha256_file(WORKER_DIR / name) for name in WORKER_FILES}


def worker_sha256(files: dict | None = None) -> str:
    return canonical_sha(files or worker_files())


def analysis_settings(cfg) -> dict:
    return {k: getattr(cfg.vision, k) for k in ANALYSIS_KEYS}


def _file_sha(path: Path | None, hasher=sha256_file) -> str:
    return hasher(path) if path and path.is_file() else "missing"


def current_inputs(cfg, hasher=sha256_file) -> dict:
    """What a valid observations record must still match (provenance.refresh `vision_inputs`)."""
    models = cfg.vision_models()
    spec = cfg.base_model_spec()
    return {"detector_sha256": _file_sha(models["detector"][0], hasher),
            "pose_sha256": _file_sha(models["pose"][0], hasher),
            "worker_sha256": worker_sha256(),
            "config_sha256": canonical_sha(analysis_settings(cfg)),
            "spec_sha256": hasher(spec) if spec.is_file() else "none"}


def plan_indices(total: int, *, start: int | None = None, end: int | None = None, every: int = 1,
                 frames: list[int] | None = None) -> list[int]:
    """Exact source frame indices (0-based) to analyse."""
    if total < 1:
        raise ValidationError("The source has no frames")
    if frames:
        if start is not None or end is not None:
            raise ValidationError("Use either --frames or --start/--end, not both")
        bad = [f for f in frames if not 0 <= f < total]
        if bad:
            raise ValidationError(f"Frame(s) {bad} outside 0..{total - 1}")
        return sorted(set(frames))
    if every < 1:
        raise ValidationError("--every must be at least 1")
    s = 0 if start is None else start
    e = total - 1 if end is None else end
    if not (0 <= s <= e < total):
        raise ValidationError(f"Frame range {s}..{e} is not inside 0..{total - 1}")
    return list(range(s, e + 1, every))


def classify_camera(m: dict | None, width: int, height: int, static_px: float) -> dict:
    """One frame's camera-motion reading from the worker measurement (image plane, uncalibrated)."""
    if not m:
        return {"state": "unknown", "reason": "no previous frame or measurement failed", "confidence": 0.0}
    sim = m.get("similarity")
    reliable = bool(sim) and m.get("inliers", 0) >= CAMERA_MIN_INLIERS and m.get("matches", 0) > 0 \
        and m["inliers"] / m["matches"] >= 0.5 and m.get("background_fraction", 0) >= 0.2
    cut = m.get("hist_l1", 0) > 0.4 or (not reliable and m.get("mean_abs_diff", 0) > 0.15)
    out = {"cut_candidate": bool(cut), "hist_l1": m.get("hist_l1"), "mean_abs_diff": m.get("mean_abs_diff"),
           "inliers": m.get("inliers"), "matches": m.get("matches"), "background_fraction":
           m.get("background_fraction"), "phase_shift_px": m.get("phase_shift_px")}
    if not reliable:
        out.update(state="unknown", reason="too few consistent background correspondences", confidence=0.0)
        return out
    cx, cy = width / 2, height / 2
    th = math.radians(sim["rotation_deg"])
    s = sim["scale"]
    dx = s * math.cos(th) * cx - s * math.sin(th) * cy + sim["tx_px"] - cx
    dy = s * math.sin(th) * cx + s * math.cos(th) * cy + sim["ty_px"] - cy
    mag = math.hypot(dx, dy)
    zoom = abs(s - 1) * math.hypot(cx, cy)
    moving = mag >= static_px or zoom >= static_px
    conf = min(1.0, m["inliers"] / 40) * (m["inliers"] / m["matches"])
    out.update(state="moving" if moving else "static", background_motion_px=[round(dx, 3), round(dy, 3)],
               background_motion_mag_px=round(mag, 3), rotation_deg=sim["rotation_deg"], scale=s,
               residual_px=m.get("residual_px"), confidence=round(conf, 3))
    return out


def camera_summary(frames: list[dict]) -> dict:
    states = [f["camera"]["state"] for f in frames if f.get("camera")]
    known = [s for s in states if s != "unknown"]
    moving = sum(s == "moving" for s in known)
    if not known:
        kind = "unknown"
    elif moving <= 0.1 * len(known):
        kind = "static"
    elif moving >= 0.5 * len(known):
        kind = "moving"
    else:
        kind = "mixed"
    cum = [0.0, 0.0]
    contiguous = True
    prev = None
    for f in frames:
        c = f.get("camera") or {}
        if prev is not None and f["frame"] != prev + 1:
            contiguous = False
        if c.get("background_motion_px"):
            cum[0] += c["background_motion_px"][0]
            cum[1] += c["background_motion_px"][1]
        prev = f["frame"]
    return {"classification": kind, "frames_measured": len(known), "frames_unknown": len(states) - len(known),
            "moving_frames": moving, "static_frames": len(known) - moving,
            "accumulated_background_motion_px": [round(cum[0], 2), round(cum[1], 2)] if contiguous else None,
            "cut_candidates": [f["frame"] for f in frames if (f.get("camera") or {}).get("cut_candidate")],
            "units": "source pixels in the image plane between consecutive source frames",
            "calibrated": False,
            "notes": ["image-plane background motion only: pan/tilt, dolly and zoom are not separated into metric "
                      "camera parameters", "person areas (enlarged detection boxes) are excluded from the "
                      "measurement", "a cut candidate is a strong appearance change, not a verified cut"]}


def _probe_summary(probe):
    if not probe:
        return None
    return {"ok": probe.get("ok"), "reason": probe.get("reason"), "facts": probe.get("facts"),
            "checks": [{"name": c.get("name"), "ok": c.get("ok"), "detail": c.get("detail")}
                       for c in probe.get("checks") or []]}


class Vision:
    def __init__(self, pipeline, *, provider: str = "torch", mock_options: dict | None = None):
        self.p = pipeline
        self.cfg = pipeline.cfg
        self.store = pipeline.store
        self.runner = pipeline.runner
        if provider not in ("torch", "mock"):
            raise ValueError(provider)
        self.provider = provider          # "mock" = deterministic synthetic provider (tests only)
        self.mock = mock_options or {}

    # ------------------------------------------------------------ helpers

    def _load(self, command: str):
        from .production import Production
        return Production(self.p)._load(command)

    def _models(self) -> dict:
        """Verified model files (path, sha256) or a clear error. The mock provider needs none."""
        if self.provider == "mock":
            return {"detector": (None, None), "pose": (None, None)}
        out = {}
        for role, (path, declared) in self.cfg.vision_models().items():
            if path is None:
                raise ValidationError(f"[vision] {role} weights are not configured")
            if not path.is_file():
                raise ValidationError(f"{role} weights not found: {path}")
            actual = sha256_file(path)
            if declared and actual != declared:
                raise ValidationError(f"{role} weights {path} have SHA-256 {actual}, config declares {declared}",
                                      code="weights_mismatch")
            out[role] = (path, actual)
        return out

    def _timestamps(self, state, task_dir: Path, source: Path) -> list:
        sha = state["source_video"]["sha256"]
        path = task_dir / "vision" / f"source-{sha[:16]}" / "timestamps.json"
        if path.is_file():
            data = read_json(path)
            if data.get("source_sha256") == sha:
                return data["pts_time"]
        ffprobe = self.p._tool("ffprobe")
        run = run_tool([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "frame=best_effort_timestamp_time", "-of", "json", source],
                       timeout=self.cfg.tools.timeout_s, runner=self.runner)
        try:
            frames = json.loads(run.stdout).get("frames") or []
        except ValueError as exc:
            raise ToolError(f"ffprobe frame timestamps are not JSON: {exc}") from None
        pts = []
        for f in frames:
            try:
                pts.append(round(float(f.get("best_effort_timestamp_time")), 6))
            except (TypeError, ValueError):
                pts.append(None)
        if not pts:
            raise ToolError("ffprobe reported no video frames")
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json_new(path, {"source_sha256": sha, "created_at": utc_now(), "count": len(pts),
                              "field": "best_effort_timestamp_time", "pts_time": pts})
        make_read_only(path)
        return pts

    def _python(self) -> Path:
        return self.cfg.vision_python()

    def _run_worker(self, job: dict, folder: Path, python: Path | None = None):
        job_path = folder / "job.json"
        write_json_new(job_path, job)
        argv = [python or self._python(), "-I", "-B", WORKER_DIR / "worker.py", job_path]
        run = run_tool(argv, timeout=self.cfg.vision.timeout_s, check=False, runner=self.runner)
        with open(folder / "worker.log", "x", encoding="utf-8", newline="\n") as fh:
            fh.write(f"argv: {json.dumps([str(a) for a in argv])}\nexit: {run.returncode}\n"
                     f"duration_s: {run.duration_s:.2f}\n--- stdout ---\n{tail(run.stdout, 20000)}\n"
                     f"--- stderr ---\n{tail(run.stderr, 20000)}")
        report = None
        if (folder / "report.json").is_file():
            try:
                report = read_json(folder / "report.json")
            except ValueError:
                report = None
        return run, report

    # ------------------------------------------------------------ doctor

    def doctor(self, *, load_models: bool = False) -> dict:
        checks = []

        def add(name, status, detail):
            checks.append({"name": name, "status": status, "detail": detail})

        try:
            py = self._python()
            add("vision_python", "ok", str(py))
        except PipelineError as exc:
            py = None
            add("vision_python", "fail", str(exc))
        missing = [n for n in WORKER_FILES if not (WORKER_DIR / n).is_file()]
        add("worker", "fail" if missing else "ok",
            f"missing {missing}" if missing else f"{WORKER_DIR} (code SHA-256 {worker_sha256()[:16]}…)")
        for role, (path, declared) in self.cfg.vision_models().items():
            if path is None:
                add(f"{role}_weights", "fail", "not configured")
            elif not path.is_file():
                add(f"{role}_weights", "fail", f"not found: {path}")
            else:
                actual = sha256_file(path)
                if declared and actual != declared:
                    add(f"{role}_weights", "fail", f"{path}: SHA-256 {actual} != configured {declared}")
                else:
                    add(f"{role}_weights", "ok" if declared else "warn",
                        f"{path} SHA-256 {actual}" + ("" if declared else " (no SHA-256 configured to compare)"))
        for name in ("ffmpeg", "ffprobe"):
            try:
                tool = self.p._tool(name)
                add(name, "ok", f"{media.tool_version(tool, runner=self.runner)} ({tool})")
            except PipelineError as exc:
                add(name, "fail", str(exc))
        runtime = None
        if py is not None and not missing:
            folder = self._job_dir_global()
            models = self.cfg.vision_models()
            job = {"mode": "doctor", "load_models": load_models, "report": str(folder / "report.json"),
                   "provider": self.provider, "mock": self.mock,
                   "detector": {"weights": str(models["detector"][0]), "sha256": models["detector"][1],
                                "min_score": self.cfg.vision.det_low_score},
                   "pose": {"weights": str(models["pose"][0]), "sha256": models["pose"][1],
                            "min_score": self.cfg.vision.pose_min_score}}
            try:
                run, report = self._run_worker(job, folder)
                runtime = (report or {}).get("doctor")
                if run.returncode != 0 or not runtime:
                    add("vision_runtime", "fail", f"worker exit {run.returncode}: "
                        f"{(report or {}).get('error') or tail(run.stderr, 400)}")
                else:
                    ok = "torch" in runtime and "torch_error" not in runtime and "pillow" in runtime
                    add("vision_runtime", "ok" if ok else "fail",
                        f"Python {runtime.get('python')}, torch {runtime.get('torch')}, torchvision "
                        f"{runtime.get('torchvision')}, numpy {runtime.get('numpy')}, pillow {runtime.get('pillow')}, "
                        f"CUDA build {runtime.get('torch_cuda_build')}, CUDA available {runtime.get('cuda_available')}"
                        f", threads {runtime.get('torch_threads')}")
                    add("vision_device", "ok", f"[vision] device = {self.cfg.vision.device} (cpu runs in this "
                                               "interpreter; cuda/auto use [vision] python_gpu when configured)")
                    if load_models:
                        bad = {k: v for k, v in (runtime.get("models") or {}).items() if v != "loaded"}
                        add("vision_models", "fail" if bad or not runtime.get("models") else "ok",
                            f"{runtime.get('models')} in {runtime.get('load_s')} s")
            except PipelineError as exc:
                add("vision_runtime", "fail", str(exc))
        gpu_runtime = None
        if not missing:
            gpu_runtime = self._doctor_gpu(add, load_models)
        gpu = self._nvidia_smi()
        add("gpu", "info", gpu or "nvidia-smi not available")
        report = {"ok": all(c["status"] != "fail" for c in checks), "checks": checks, "runtime": runtime,
                  "gpu_runtime": gpu_runtime}
        self.p._event("info", "vision_doctor", command="vision doctor", ok=report["ok"],
                      failed=[c["name"] for c in checks if c["status"] == "fail"])
        return report

    def _doctor_gpu(self, add, load_models: bool):
        """(v0.5.1) The CUDA interpreter: present?, real CUDA kernels + torchvision ops, optionally the models on the
        GPU. A failure is `fail` only when [vision] device = cuda; otherwise `warn` (auto runs on the CPU)."""
        dev = self.cfg.vision.device
        severity = "fail" if dev == "cuda" else "warn"
        try:
            py = self.cfg.vision_python_gpu()
        except PipelineError as exc:
            add("vision_python_gpu", severity, str(exc))
            return None
        if py is None:
            add("vision_python_gpu", "fail" if dev == "cuda" else "info",
                "[vision] python_gpu not configured" + ("; device = cuda will try [vision] python" if dev == "cuda"
                                                         else "; CUDA is not used"))
            if dev != "cuda":
                return None
            py = self._python()
        else:
            add("vision_python_gpu", "ok", str(py))
        folder = self._job_dir_global()
        models = self.cfg.vision_models()
        job = {"mode": "doctor", "load_models": load_models, "probe_cuda": True, "device": "cuda",
               "report": str(folder / "report.json"), "provider": self.provider, "mock": self.mock,
               "detector": {"weights": str(models["detector"][0]), "sha256": models["detector"][1],
                            "min_score": self.cfg.vision.det_low_score},
               "pose": {"weights": str(models["pose"][0]), "sha256": models["pose"][1],
                        "min_score": self.cfg.vision.pose_min_score}}
        try:
            run, report = self._run_worker(job, folder, py)
        except PipelineError as exc:
            add("cuda_runtime", severity, str(exc))
            return None
        info = (report or {}).get("doctor")
        if run.returncode != 0 or not info:
            add("cuda_runtime", severity, f"worker exit {run.returncode}: "
                f"{(report or {}).get('error') or tail(run.stderr, 400)}")
            return info
        pr = info.get("cuda_probe") or {}
        f = pr.get("facts") or {}
        detail = (f"torch {info.get('torch')}, torchvision {info.get('torchvision')}, CUDA runtime "
                  f"{info.get('torch_cuda_build')}, cuDNN {f.get('cudnn')}, {f.get('gpu')} (compute "
                  f"{f.get('compute_capability')}, build archs {' '.join(f.get('arch_list') or [])}), VRAM "
                  f"{f.get('vram_free_mb')} / {f.get('vram_total_mb')} MB free")
        add("cuda_runtime", "ok" if pr.get("ok") else severity,
            detail if pr.get("ok") else f"{detail}: {pr.get('reason')}")
        for c in pr.get("checks") or []:
            add(f"cuda_{c['name']}", "ok" if c.get("ok") else severity, str(c.get("detail")))
        if load_models:
            bad = {k: v for k, v in (info.get("models") or {}).items() if v != "loaded"}
            mem = info.get("cuda_memory_after_load") or {}
            add("cuda_models", severity if bad or not info.get("models") else "ok",
                f"{info.get('models')} on {info.get('models_device')} in {info.get('load_s')} s; "
                f"allocated {mem.get('allocated_mb')} MB")
        return info

    def _job_dir_global(self) -> Path:
        root = self.cfg.paths.staging_dir / "vision-doctor"
        root.mkdir(parents=True, exist_ok=True)
        folder = unique_child(root, f"doctor-{stamp()}")
        folder.mkdir()
        return folder

    def _nvidia_smi(self) -> str | None:
        exe = shutil.which("nvidia-smi")
        if not exe:
            return None
        try:
            run = run_tool([exe, "--query-gpu=name,memory.total,memory.used,driver_version,compute_cap",
                            "--format=csv,noheader"], timeout=30, check=False, runner=self.runner)
        except PipelineError:
            return None
        return run.stdout.strip() or None

    # ------------------------------------------------------------ device selection (v0.5.1)

    def _probe(self, python: Path, device: str, folder: Path) -> dict:
        folder.mkdir(parents=True, exist_ok=False)
        job = {"mode": "probe", "device": device, "provider": self.provider, "mock": self.mock,
               "report": str(folder / "report.json")}
        run, report = self._run_worker(job, folder, python)
        if run.returncode != 0 or not report or report.get("status") != "ok":
            return {"ok": False, "reason": (report or {}).get("error") or
                    f"probe exit {run.returncode}: {tail(run.stderr, 400).strip()}"}
        if report.get("device") != device:
            return {"ok": False, "reason": report.get("reason") or f"{device} is not usable", "probe": report.get("probe")}
        return {"ok": True, "runtime": report["runtime"], "probe": report.get("probe")}

    def select_runtime(self, device: str, jobs_dir: Path) -> dict:
        """{"device", "python", "runtime", "requested", "fallback", "probe"} for a requested cpu | cuda | auto.
        `cuda` raises when CUDA cannot execute; `auto` falls back to the CPU interpreter with the reason."""
        if device not in ("cpu", "cuda", "auto"):
            raise ValidationError("device must be cpu, cuda or auto")
        reason, gprobe = None, None
        if device in ("cuda", "auto"):
            try:
                py = self.cfg.vision_interpreter("cuda")
            except PipelineError as exc:
                py, reason = None, f"no CUDA interpreter: {exc}"
            if py is not None:
                res = self._probe(py, "cuda", unique_child(jobs_dir, f"{stamp()}-probe-cuda"))
                gprobe = res.get("probe")
                if res["ok"]:
                    return {"device": "cuda", "python": py, "runtime": res["runtime"], "requested": device,
                            "fallback": None, "probe": gprobe}
                reason = f"CUDA cannot execute in {py}: {res['reason']}"
            if device == "cuda":
                raise ToolError(f"[vision] device = cuda: {reason}", code="cuda_unavailable")
        py = self.cfg.vision_interpreter("cpu")
        res = self._probe(py, "cpu", unique_child(jobs_dir, f"{stamp()}-probe-cpu"))
        if not res["ok"]:
            raise ToolError(f"The CPU vision interpreter {py} does not work: {res['reason']}", code="vision_runtime")
        return {"device": "cpu", "python": py, "runtime": res["runtime"], "requested": device,
                "fallback": {"from": "cuda", "to": "cpu", "at": "select", "reason": reason} if reason else None,
                "probe": gprobe}

    # ------------------------------------------------------------ analyze

    def analyze(self, *, start: int | None = None, end: int | None = None, every: int | None = None,
                frames: list[int] | None = None, device: str | None = None) -> dict:
        v = self.cfg.vision
        every = v.every_n if every is None else every
        device = device or v.device
        if device not in ("cpu", "cuda", "auto"):
            raise ValidationError("device must be cpu, cuda or auto")
        with self.store.lock():
            task_id, state, task_dir = self._load("vision analyze")
            video = state.get("video") or {}
            if not (video.get("width") and video.get("height") and video.get("fps_fraction")):
                raise StateError("The source has not been analysed; run: yb analyze")
            source = self.p._verify_source(state, task_dir)
            models = self._models()
            pts = self._timestamps(state, task_dir, source)
            total = len(pts)
            indices = plan_indices(total, start=start, end=end, every=every, frames=frames)
            w, h = int(video["width"]), int(video["height"])
            num, den = (int(x) for x in video["fps_fraction"].split("/"))
            settings = analysis_settings(self.cfg)
            wfiles = worker_files()
            spec_path = self.cfg.base_model_spec()
            spec = read_json(spec_path) if spec_path.is_file() else None
            jobs = task_dir / "vision" / "jobs"
            jobs.mkdir(parents=True, exist_ok=True)
            sel = self.select_runtime(device, jobs)
            fallbacks = [sel["fallback"]] if sel["fallback"] else []
            while True:
                key_doc = {"source_sha256": state["source_video"]["sha256"], "provider": self.provider,
                           "mock": self.mock if self.provider == "mock" else None,
                           "detector_sha256": models["detector"][1], "pose_sha256": models["pose"][1],
                           "worker": wfiles, "runtime": sel["runtime"], "det_low_score": v.det_low_score,
                           "pose_model_min_score": min(v.det_low_score, v.pose_min_score),
                           "mask_threshold": v.mask_threshold, "camera_downscale": v.camera_downscale,
                           "width": w, "height": h}
                key = canonical_sha(key_doc)
                cache_dir = task_dir / "vision" / "cache" / key[:16]
                cache_dir.mkdir(parents=True, exist_ok=True)
                if (cache_dir / "key.json").is_file():
                    if read_json(cache_dir / "key.json").get("cache_key") != key:
                        raise StateError(f"{cache_dir} belongs to another cache key (16-hex collision or tampering)")
                else:
                    write_json_new(cache_dir / "key.json", {"cache_key": key, "inputs": key_doc, "created_at": utc_now()})
                folder = unique_child(jobs, stamp())
                folder.mkdir()
                job = {"mode": "analyze", "source": str(source), "width": w, "height": h, "frames": indices,
                       "cache_dir": str(cache_dir), "cache_key": key, "provider": self.provider, "mock": self.mock,
                       "device": sel["device"], "runtime": sel["runtime"], "threads": v.threads,
                       "cuda_oom_retries": v.cuda_oom_retries, "prefetch": v.prefetch,
                       "mask_threshold": v.mask_threshold,
                       "camera_downscale": v.camera_downscale, "ffmpeg": str(self.p._tool("ffmpeg")),
                       "report": str(folder / "report.json"),
                       "detector": {"weights": str(models["detector"][0]), "sha256": models["detector"][1],
                                    "min_score": v.det_low_score},
                       "pose": {"weights": str(models["pose"][0]), "sha256": models["pose"][1],
                                "min_score": min(v.det_low_score, v.pose_min_score)}}
                run, report = self._run_worker(job, folder, sel["python"])
                if report and report.get("status") == "device_failed" and sel["device"] == "cuda":
                    fail = report.get("device_failure") or {}
                    why = f"CUDA failed at {fail.get('at')} ({fail.get('kind')}): {fail.get('reason')}"
                    if device == "cuda":
                        msg = (f"{why}. [vision] device = cuda does not fall back; frames computed on CUDA stay in "
                               f"{cache_dir.relative_to(task_dir).as_posix()}. Log: "
                               f"{(folder / 'worker.log').relative_to(task_dir).as_posix()}")
                        record_error(state, "vision analyze", "cuda_failed", msg)
                        self.store.save(state)
                        raise ToolError(msg, code="cuda_failed")
                    fallbacks.append({"from": "cuda", "to": "cpu", "at": fail.get("at"), "kind": fail.get("kind"),
                                      "reason": fail.get("reason"),
                                      "job": folder.relative_to(task_dir).as_posix()})
                    gprobe = sel["probe"]
                    sel = self.select_runtime("cpu", jobs)
                    sel.update(requested=device, probe=gprobe)
                    continue           # the whole request again on the CPU, in the CPU runtime's own cache
                break
            cached_now = sum((cache_dir / "frames" / f"{i:06d}.json").is_file() for i in indices)
            if run.returncode != 0 or not report or report.get("status") not in ("ok", "partial"):
                why = (report or {}).get("error") or f"worker exit {run.returncode}: {tail(run.stderr, 400).strip()}"
                msg = (f"Vision worker did not finish ({why}). {cached_now} of {len(indices)} requested frames are "
                       f"cached in {cache_dir.relative_to(task_dir).as_posix()}; run the same command again to "
                       f"resume. Log: {(folder / 'worker.log').relative_to(task_dir).as_posix()}")
                record_error(state, "vision analyze", "vision_worker_failed", msg)
                add_history(state, "vision_interrupted", cached=cached_now, requested=len(indices),
                            job=folder.relative_to(task_dir).as_posix())
                self.store.save(state)
                raise ToolError(msg, code="vision_worker_failed")
            report = dict(report)
            report["fallbacks"] = fallbacks + list(report.get("fallbacks") or [])
            selection = {"requested": device, "device": sel["device"], "python": str(sel["python"]),
                         "runtime": sel["runtime"], "fallbacks": fallbacks,
                         "cuda_probe": _probe_summary(sel["probe"])}
            self.p._verify_source(state, task_dir)
            shot_inputs = self._shot_inputs(state, task_dir, source, len(pts), sel["python"])
            doc, seg = self._assemble(state, task_dir, indices=indices, pts=pts, w=w, h=h, num=num, den=den,
                                      shot_inputs=shot_inputs,
                                      cache_dir=cache_dir, key=key, key_doc=key_doc, report=report,
                                      models=models, settings=settings, wfiles=wfiles, spec=spec,
                                      request={"start": start, "end": end, "every_n": every, "frames": frames,
                                               "device": device}, selection=selection,
                                      job_dir=folder.relative_to(task_dir).as_posix())
            problems = obs.validate(doc)
            if problems:
                raise ValidationError("The assembled observations are inconsistent: " + "; ".join(problems[:10]),
                                      detail={"problems": problems})
            root = task_dir / "vision"
            partial = unique_child(root, f".partial-{doc['run_id']}")
            partial.mkdir()
            (partial / "segmentation").mkdir()
            for idx, masks in seg.items():
                f = write_json_new(partial / "segmentation" / f"{idx:06d}.json",
                                   {"schema": "yb.vision-masks/1", "frame": idx, "width": w, "height": h,
                                    "format": obs.RLE_FORMAT, "masks": masks})
                make_read_only(f)
            write_json_new(partial / "observations.json", doc)
            make_read_only(partial / "observations.json")
            final = move_new(partial, unique_child(root, doc["run_id"]))
            rel = (final / "observations.json").relative_to(task_dir).as_posix()
            failed = [f["frame"] for f in doc["frames"] if f["status"] == "failed"]
            inputs = {"detector_sha256": models["detector"][1] or "missing",
                      "pose_sha256": models["pose"][1] or "missing", "worker_sha256": worker_sha256(wfiles),
                      "config_sha256": canonical_sha(settings),
                      "spec_sha256": sha256_file(spec_path) if spec_path.is_file() else "none"}
            if self.provider == "mock":
                inputs.update(detector_sha256=_file_sha(self.cfg.vision_models()["detector"][0]),
                              pose_sha256=_file_sha(self.cfg.vision_models()["pose"][0]))
            state["vision"] = {"status": "valid", "created_at": utc_now(), "run": final.relative_to(task_dir).as_posix(),
                               "observations": rel, "observations_sha256": sha256_file(final / "observations.json"),
                               "source_sha256": state["source_video"]["sha256"], **inputs,
                               "provider": self.provider, "cache_key": key, "frames_requested": len(indices),
                               "frames_analyzed": len(indices) - len(failed), "frames_failed": failed,
                               "complete": not failed, "tracks": len(doc["tracks"]),
                               "device": sel["device"], "device_requested": device, "runtime": sel["runtime"],
                               "device_fallback": fallbacks[-1]["reason"] if fallbacks else None,
                               "segments": [[s["id"], s["first_frame"], s["last_frame"]]
                                            for s in doc["segments"]["segments"]],
                               "shot_boundaries": [[b["frame"], b["status"]] for b in doc["segments"]["boundaries"]],
                               "shot_boundaries_file": (doc["segments"].get("manual") or {}).get("file")}
            add_history(state, "vision_analyzed", run=final.name, frames=len(indices), failed=len(failed),
                        tracks=len(doc["tracks"]))
            self.store.save(state)
        self.p._event("info" if not failed else "warning", "vision_analyzed", command="vision analyze",
                      task_id=task_id, run=final.name, frames=len(indices), failed=failed, tracks=len(doc["tracks"]))
        return {"run": final, "observations": final / "observations.json", "document": doc,
                "record": state["vision"], "worker_report": report}

    # ------------------------------------------------------------ shot segments (v0.7 R3)

    def _boundaries(self, state, task_dir, frame_count):
        """(validated yb.shot-boundaries/1 | None, {"file", "sha256"} | None): a person's boundaries of this task."""
        ref = state.get("shot_boundaries")
        if not ref:
            return None, None
        path = task_dir / ref["file"]
        if not path.is_file() or sha256_file(path) != ref.get("sha256"):
            raise StateError(f"The shot boundaries file {ref['file']} is missing or differs from its fingerprint")
        return SH.validate_boundaries(read_json(path), frame_count=frame_count), dict(ref)

    def _shot_inputs(self, state, task_dir, source, frame_count, python) -> dict:
        """Picture evidence for every step of the source (cached per source, worker and settings) and the person's
        boundaries. A failure of the evidence worker is not fatal: the segments then rest on the observation
        worker's own cue only, and the record says the evidence is incomplete."""
        prm = SH.settings(self.cfg)
        wsha = sha256_file(SH.WORKER)
        key = canonical_sha({"source": state["source_video"]["sha256"], "worker": wsha, "width": prm["width"],
                             "max_shift": prm["max_shift"]})
        root = task_dir / "vision" / "shots"
        cached = root / f"evidence-{key[:16]}.json"
        steps, error, version = None, None, None
        if cached.is_file():
            data = read_json(cached)
            if data.get("key") == key and len(data.get("steps") or []) == frame_count - 1:
                steps, version = data["steps"], data.get("worker_version")
        if steps is None and frame_count > 1:
            folder = unique_child(root, f"job-{stamp()}")
            steps, error, version = SH.measure_evidence(
                python=python or self._python(), ffmpeg=self.p._tool("ffmpeg"), source=source, folder=folder,
                prm=prm, runner=self.runner, timeout=self.cfg.shots.timeout_s)
            if steps is not None and len(steps) != frame_count - 1:
                steps, error = None, f"evidence for {len(steps)} steps, the source has {frame_count - 1}"
            if steps is not None and not cached.exists():
                write_json_new(cached, {"key": key, "source_sha256": state["source_video"]["sha256"],
                                        "worker_sha256": wsha, "worker_version": version, "width": prm["width"],
                                        "max_shift": prm["max_shift"], "created_at": utc_now(), "steps": steps})
                make_read_only(cached)
        elif frame_count <= 1:
            steps = []
        manual, manual_ref = self._boundaries(state, task_dir, frame_count)
        return {"steps": steps, "error": error, "worker_version": version, "worker_sha256": wsha, "prm": prm,
                "manual": manual, "manual_ref": manual_ref}

    def shots(self, *, propose: list[int] | None = None, confirm: list[int] | None = None,
              reject: list[int] | None = None, clear: list[int] | None = None, by: str | None = None,
              note: str | None = None) -> dict:
        """Show the shot segments the detector finds for the source, or record a person's boundary decisions
        (propose / confirm / reject / clear; frame = first source frame of the new segment). Decisions are written
        as a new immutable `yb.shot-boundaries/1` file; the current observations become stale and
        `yb vision analyze` (frame cache reused) applies them."""
        changed = any((propose, confirm, reject, clear))
        with self.store.lock():
            task_id, state, task_dir = self._load("vision shots")
            source = self.p._verify_source(state, task_dir)
            pts = self._timestamps(state, task_dir, source)
            n = len(pts)
            if changed:
                if (confirm or reject) and not (by and by.strip()):
                    raise ValidationError("--confirm and --reject need --by NAME (who decided)")
                old, _ = self._boundaries(state, task_dir, n)
                entries = {e["frame"]: e for e in (old or {}).get("entries", [])}
                for frames_, status in ((propose, "proposed"), (confirm, "confirmed"), (reject, "rejected")):
                    for f in frames_ or []:
                        entries[f] = {"frame": f, "status": status, "by": by, "note": note, "at": utc_now()}
                for f in clear or []:
                    entries.pop(f, None)
                doc = {"schema": SH.BOUNDARIES_SCHEMA, "task_id": task_id, "created_at": utc_now(),
                       "previous": (state.get("shot_boundaries") or {}).get("file"),
                       "entries": [entries[f] for f in sorted(entries)]}
                SH.validate_boundaries(doc, frame_count=n)
                root = task_dir / "vision" / "shots"
                root.mkdir(parents=True, exist_ok=True)
                path = unique_child(root, f"boundaries-{stamp()}.json")
                write_json_new(path, doc)
                make_read_only(path)
                state["shot_boundaries"] = {"file": path.relative_to(task_dir).as_posix(),
                                            "sha256": sha256_file(path)}
                vis = state.get("vision")
                if vis and vis.get("status") == "valid":
                    vis["status"], vis["stale_reason"] = "stale", "the shot boundaries changed; run: yb vision analyze"
                add_history(state, "shot_boundaries_recorded", file=state["shot_boundaries"]["file"],
                            proposed=propose or [], confirmed=confirm or [], rejected=reject or [],
                            cleared=clear or [], by=by)
                self.store.save(state)
            inputs = self._shot_inputs(state, task_dir, source, n, None)
            cues = {}
            rec = state.get("vision") or {}
            if rec.get("observations") and (task_dir / rec["observations"]).is_file():
                for f in read_json(task_dir / rec["observations"])["frames"]:
                    cues[f["frame"]] = f.get("camera") or {}
            block = SH.resolve(frame_count=n, analysed=list(range(n)), worker_cues=cues, steps=inputs["steps"],
                               prm=inputs["prm"], manual=inputs["manual"], evidence_error=inputs["error"],
                               worker_sha256=inputs["worker_sha256"], worker_version=inputs["worker_version"],
                               manual_ref=inputs["manual_ref"])
            self.store.save(state)
        lowest = sorted(inputs["steps"] or [], key=lambda s: s["picture_correlation"])[:5]
        return {"segments": block, "lowest_steps": lowest, "changed": changed,
                "boundaries_file": (state.get("shot_boundaries") or {}).get("file"),
                "observations_status": (state.get("vision") or {}).get("status"),
                "worker_cue_known": bool(cues)}

    def _assemble(self, state, task_dir, *, indices, pts, w, h, num, den, cache_dir, key, key_doc, report, models,
                  settings, wfiles, spec, request, job_dir, selection=None, shot_inputs=None):
        v = self.cfg.vision
        failed_by_worker = {f["frame"]: f["error"] for f in report.get("failed", [])}
        frames, records, errors = [], {}, []
        for f in report.get("failed", []):
            errors.append({"stage": "worker", "frame": f["frame"], "error": f["error"]})
        for fb in report.get("fallbacks", []):
            errors.append({"stage": "device", "severity": "warning", **fb})
        for idx in indices:
            t, basis = obs.frame_time(idx, pts, num, den)
            path = cache_dir / "frames" / f"{idx:06d}.json"
            rec, problems = None, []
            if path.is_file():
                try:
                    rec = read_json(path)
                except ValueError as exc:
                    problems = [f"unreadable: {exc}"]
                if rec is not None:
                    problems = obs.frame_problems(rec, width=w, height=h, cache_key=key)
                    if problems or rec.get("frame") != idx:
                        problems = problems or ["frame index differs"]
                    elif selection and rec.get("device") != selection["device"]:
                        problems = [f"computed on {rec.get('device')}, this run uses {selection['device']}"]
                if problems:
                    aside = unique_child(path.parent, f"{path.name}.invalid-{stamp()}")
                    move_new(path, aside)        # kept for inspection; the frame is re-analysed next run
                    errors.append({"stage": "cache", "frame": idx, "error": "invalid frame record moved aside: "
                                   + "; ".join(problems[:5]), "file": aside.relative_to(task_dir).as_posix()})
                    rec = None
            else:
                problems = [failed_by_worker.get(idx, "no record produced")]
            if rec is None:
                frames.append({"frame": idx, "time_s": t, "time_basis": basis, "status": "failed",
                               "errors": [{"error": problems[0] if problems else "failed"}], "camera": None})
                continue
            records[idx] = rec
            frames.append({"frame": idx, "time_s": t, "time_basis": basis, "status": "analyzed",
                           "device": rec.get("device"), "timings_ms": rec.get("timings_ms"),
                           "errors": rec.get("errors", []),
                           "camera": classify_camera(rec.get("camera"), w, h, v.camera_static_px),
                           "camera_measurement": rec.get("camera")})
            for e in rec.get("errors", []):
                errors.append({"frame": idx, **e})
        # detections + segmentation references
        detections, seg, det_index = [], {}, {}
        for idx, rec in records.items():
            t = next(f["time_s"] for f in frames if f["frame"] == idx)
            for d in rec["detections"]:
                did = f"F{idx:06d}.{d['id']}"
                item = {"id": did, "frame": idx, "time_s": t, "score": d["score"],
                        "confidence_class": "high" if d["score"] >= v.det_min_score else "low",
                        "box_px": d["box"], "box_norm": obs.norm_box(d["box"], w, h), "track_id": None,
                        "segmentation": None}
                if "mask" in d:
                    seg.setdefault(idx, {})[d["id"]] = d["mask"]
                    item["segmentation"] = {"file": f"segmentation/{idx:06d}.json", "key": d["id"],
                                            "format": obs.RLE_FORMAT, "size": d["mask"]["size"],
                                            "area_px": d["mask_area"], "bbox_px": d["mask_bbox"],
                                            "mask_sha256": d["mask_sha256"],
                                            "mean_probability": d.get("mask_mean_prob"),
                                            "threshold": v.mask_threshold}
                detections.append(item)
                det_index[did] = item
        # (v0.7 R3) shot segments: nothing below is carried across a boundary
        si = shot_inputs or {"steps": None, "error": "no shot evidence was measured", "worker_version": None,
                             "worker_sha256": None, "prm": SH.settings(self.cfg), "manual": None,
                             "manual_ref": None}
        seg_block = SH.resolve(frame_count=len(pts), analysed=sorted(records),
                               worker_cues={f["frame"]: f.get("camera") or {} for f in frames},
                               steps=si["steps"], prm=si["prm"], manual=si["manual"], evidence_error=si["error"],
                               worker_sha256=si["worker_sha256"], worker_version=si["worker_version"],
                               manual_ref=si["manual_ref"])
        if si["error"]:
            errors.append({"stage": "shots", "severity": "warning",
                           "error": f"picture evidence for shot boundaries is missing ({si['error']}); only the "
                                    "observation worker's own cut cue was used"})
        for s in seg_block["segments"]:      # the first frame's measurement compares it with the previous shot
            inside = [f for f in frames if f["status"] == "analyzed" and
                      (s["first_frame"] < f["frame"] <= s["last_frame"] or
                       (s["first_frame"] == 0 and f["frame"] == 0))]
            s["camera"] = camera_summary(inside)
        # tracking
        tin = [{"frame": idx, "detections": [{"id": f"F{idx:06d}.{d['id']}", "box": d["box"], "score": d["score"]}
                                             for d in records[idx]["detections"]]} for idx in sorted(records)]
        tr = tracking.track(tin, width=w, height=h, det_min_score=v.det_min_score, det_low_score=v.det_low_score,
                            iou_gate=v.track_iou_gate, max_gap=v.track_max_gap, min_hits=v.track_min_hits,
                            segments=seg_block["segments"])
        for s in seg_block["segments"]:
            s["tracks"] = [t["track_id"] for t in tr["tracks"] if t.get("segment", "A") == s["id"]]
        for n, amap in tr["assignments"].items():
            for did, tid in amap.items():
                det_index[did]["track_id"] = tid
        model = jointmap.model_from_spec(spec)
        times = {f["frame"]: f["time_s"] for f in frames}
        cam = {f["frame"]: f["camera"] for f in frames if f["status"] == "analyzed"}
        # pose association: poses -> tracked detections of the same frame
        unassigned = {}
        pose_for = {}
        for idx, rec in records.items():
            poses = [p for p in rec["poses"] if p["score"] >= v.pose_min_score]
            tracked = [(tid, det_index[did]["box_px"]) for did, tid in tr["assignments"].get(idx, {}).items()]
            pairs = tracking.match_iou([p["box"] for p in poses], [b for _, b in tracked], 0.5)
            used = set()
            for i, j, ov in pairs:
                pose_for[(tracked[j][0], idx)] = (poses[i], ov)
                used.add(i)
            unassigned[idx] = [{"pose_id": p["id"], "score": p["score"], "box_px": p["box"]}
                               for k, p in enumerate(poses) if k not in used]
        for f in frames:
            if f["status"] == "analyzed":
                f["unassigned_poses"] = unassigned.get(f["frame"], [])
                f["low_score_poses_ignored"] = sum(p["score"] < v.pose_min_score for p in records[f["frame"]]["poses"])
        kp_counts = {s: 0 for s in obs.KEYPOINT_STATUSES}
        for t in tr["tracks"]:
            prev = None
            for r in t["observations"]:
                r["time_s"] = times[r["frame"]]
                r["box_norm"] = obs.norm_box(r["box"], w, h)
                r["box_px"] = r.pop("box")
                if r["predicted"]:
                    r["pose"], r["keypoints"], r["motion_evidence"] = None, None, None
                else:
                    hit = pose_for.get((t["track_id"], r["frame"]))
                    if hit:
                        p, ov = hit
                        r["pose"] = {"pose_id": p["id"], "score": p["score"], "association_iou": round(ov, 4)}
                        r["keypoints"] = obs.keypoint_set(p, w, h, v.keypoint_min_score)
                        r["motion_evidence"] = jointmap.evidence(r["keypoints"], model)
                    else:
                        r["pose"] = None
                        r["keypoints"] = obs.missing_keypoints()
                        r["motion_evidence"] = None
                    for k in r["keypoints"].values():
                        kp_counts[k["status"]] += 1
                    # image motion of the box centre, and the same with the background motion removed
                    # (a track lies inside one shot segment, so no step here crosses a cut)
                    if prev is not None:
                        dt = r["frame"] - prev["frame"]
                        c1 = ((r["box_px"][0] + r["box_px"][2]) / 2, (r["box_px"][1] + r["box_px"][3]) / 2)
                        c0 = ((prev["box_px"][0] + prev["box_px"][2]) / 2, (prev["box_px"][1] + prev["box_px"][3]) / 2)
                        vel = [(c1[0] - c0[0]) / dt, (c1[1] - c0[1]) / dt]
                        r["image_velocity_px_per_frame"] = [round(vel[0], 3), round(vel[1], 3)]
                        bg = [cam.get(n) for n in range(prev["frame"] + 1, r["frame"] + 1)]
                        if all(b and b.get("background_motion_px") for b in bg):
                            mx = sum(b["background_motion_px"][0] for b in bg) / dt
                            my = sum(b["background_motion_px"][1] for b in bg) / dt
                            r["camera_compensated_velocity_px_per_frame"] = [round(vel[0] - mx, 3),
                                                                             round(vel[1] - my, 3)]
                        else:
                            r["camera_compensated_velocity_px_per_frame"] = None
                    prev = r
            t["interpolated_keypoints"] = obs.interpolate_keypoints(t["observations"], v.interpolate_max_gap, w, h)
        analysed = [f for f in frames if f["status"] == "analyzed"]
        total_kp = sum(kp_counts.values()) or 1
        uncertainty = {
            "keypoint_status_counts": kp_counts,
            "keypoint_detected_fraction": round(kp_counts["detected"] / total_kp, 4),
            "frames_failed": [f["frame"] for f in frames if f["status"] == "failed"],
            "switch_risk_frames": sorted({e["frame"] for e in tr["events"] if e["event"] == "switch_risk"}),
            "discarded_tentative_tracks": len(tr["discarded"]),
            "untracked_detections": sum(1 for d in detections if d["track_id"] is None),
            "statements": [
                "Track IDs are temporary labels from IoU tracking; they are not identities and not a mapping to "
                "Blender actors.",
                "Detection, mask and pose scores are model scores, not calibrated probabilities; Keypoint R-CNN "
                "keypoint scores are raw heatmap logits.",
                "Visibility and occlusion are inferred from box geometry and missing detections.",
                "Joint-mapping evidence is 2D: it does not determine unique 3D rotations.",
                "Camera motion is measured in the image plane in source pixels; nothing is calibrated.",
                "No accuracy figure is claimed: there is no ground truth for this clip."]}
        timing = [f["timings_ms"] for f in analysed if f.get("timings_ms")]
        timing_sum = {}
        for tm in timing:
            for k2, val in tm.items():
                timing_sum[k2] = timing_sum.get(k2, 0.0) + val
        worker_desc = report.get("providers") or {}
        models_doc = {}
        for role in ("detector", "pose"):
            d = dict(worker_desc.get(role) or {})
            d["weights_sha256"] = models[role][1]
            if self.provider == "mock":
                d.update(provider=f"mock_{role}", model="synthetic (tests only)")
            models_doc[role] = d
        models_doc["worker"] = {"files": wfiles, "sha256": worker_sha256(wfiles),
                                "python": selection["python"] if selection else str(self._python())}
        if selection:
            models_doc["runtime"] = selection["runtime"]
        run_id = f"obs-{stamp()}"
        doc = {
            "schema": obs.SCHEMA, "task_id": state["task_id"], "run_id": run_id, "created_at": utc_now(),
            "pipeline_version": __version__,
            "source": {"path": state["source_video"]["path"], "sha256": state["source_video"]["sha256"],
                       "width": w, "height": h, "sample_aspect_ratio": (state.get("video") or {}).get(
                           "sample_aspect_ratio"), "fps": {"num": num, "den": den, "value": round(num / den, 6)},
                       "frame_count": len(pts), "frame_count_in_state": (state.get("video") or {}).get("frame_count"),
                       "first_pts_s": pts[0], "timestamps": "FFprobe best_effort_timestamp_time per decoded frame",
                       "frame_index_base": 0},
            "request": request,
            "config": {**settings, "sha256": canonical_sha(settings)},
            "models": models_doc,
            "cache": {"key": key, "dir": cache_dir.relative_to(task_dir).as_posix(), "inputs": key_doc,
                      "frames_reused": report.get("cached", 0), "frames_computed": report.get("processed", 0)},
            "coordinates": {"pixel": "source frame pixels; origin top-left, x right, y down; pixel i spans [i, i+1)",
                            "normalized": "pixel / (width, height)", "box": "[x1, y1, x2, y2]",
                            "time_s": "source timestamp (seconds)"},
            "frames": frames, "detections": detections, "segments": seg_block,
            "tracks": tr["tracks"], "events": tr["events"], "discarded_tentative_tracks": tr["discarded"],
            "joint_mapping": jointmap.spec_document(model),
            "camera": camera_summary(analysed),
            "uncertainty": uncertainty, "errors": errors,
            "provenance": {"worker_report": {k: report.get(k) for k in ("status", "device", "fallbacks", "notes",
                                                                        "load_s", "wall_s", "peak_rss_mb",
                                                                        "processed", "cached", "runtime",
                                                                        "cuda_memory", "cuda_memory_after_load",
                                                                        "oom_retries")},
                           "device_selection": selection,
                           "job": job_dir, "config_file": str(self.cfg.source) if self.cfg.source else None,
                           "timing_ms_total": {k2: round(val, 1) for k2, val in timing_sum.items()},
                           "timing_ms_per_frame_mean": {k2: round(val / len(timing), 1)
                                                        for k2, val in timing_sum.items()} if timing else {}},
        }
        return doc, seg

    # ------------------------------------------------------------ inspect / preview

    def _observations(self, run: str | None):
        task_id, state, task_dir = self._load("vision inspect")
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
        return task_id, state, task_dir, path, read_json(path)

    def inspect(self, *, run: str | None = None) -> dict:
        task_id, state, task_dir, path, doc = self._observations(run)
        problems = obs.validate(doc)
        seg_problems = []
        for d in doc.get("detections", []):
            ref = d.get("segmentation")
            if not ref:
                continue
            f = path.parent / ref["file"]
            try:
                rle = read_json(f)["masks"][ref["key"]]
            except (OSError, ValueError, KeyError):
                seg_problems.append(f"{d['id']}: mask missing")
                continue
            if obs.rle_fingerprint(rle) != ref["mask_sha256"]:
                seg_problems.append(f"{d['id']}: mask fingerprint differs")
            elif obs.rle_area_bbox(rle) != (ref["area_px"], ref["bbox_px"]):
                seg_problems.append(f"{d['id']}: mask area/bbox differ")
        rec = state.get("vision") or {}
        is_current = rec.get("observations") == path.relative_to(task_dir).as_posix() if path.is_relative_to(task_dir) else False
        tracks = [{"track_id": t["track_id"], "frames": f"{t['first_frame']}..{t['last_frame']}",
                   "observed": t["observed_frames"], "missing": t["missing_frames"],
                   "mean_detection_confidence": t["mean_detection_confidence"],
                   "with_pose": sum(1 for r in t["observations"] if r.get("pose")),
                   "interpolated_keypoints": len(t.get("interpolated_keypoints") or [])} for t in doc.get("tracks", [])]
        out = {"path": str(path), "valid": not problems and not seg_problems, "problems": problems + seg_problems,
               "status": rec.get("status") if is_current else "not the current record",
               "stale_reason": rec.get("stale_reason") if is_current else None,
               "run_id": doc.get("run_id"), "frames": len(doc.get("frames", [])),
               "frames_failed": doc.get("uncertainty", {}).get("frames_failed"),
               "detections": len(doc.get("detections", [])), "tracks": tracks,
               "events": doc.get("events", []), "camera": doc.get("camera"),
               "segments": [{k: s.get(k) for k in ("id", "first_frame", "last_frame", "frames", "analysed_frames",
                                                    "starts_at", "tracks", "implicit")}
                            for s in SH.segments_of(doc)],
               "shot_boundaries": [{"frame": b["frame"], "status": b["status"], "by": b.get("by"),
                                    "detectors": b["detectors"]}
                                   for b in (doc.get("segments") or {}).get("boundaries", [])],
               "uncertainty": {k: x for k, x in doc.get("uncertainty", {}).items() if k != "statements"},
               "models": {k: {"model": m.get("model"), "weights_sha256": m.get("weights_sha256")}
                          for k, m in doc.get("models", {}).items() if k != "worker"},
               "timing_ms_per_frame_mean": doc.get("provenance", {}).get("timing_ms_per_frame_mean"),
               "worker": doc.get("provenance", {}).get("worker_report")}
        return out

    def compare(self, run_a: str, run_b: str) -> dict:
        """(v0.5.1) Compare two observation runs of the current task (e.g. CPU vs CUDA): frame-level detections,
        masks, poses from both runs' cached worker records, and the track level from the two documents. Writes
        vision/compare-<stamp>/report.json (new folder) and returns the report."""
        from . import visioncompare as vc
        with self.store.lock():
            task_id, state, task_dir = self._load("vision compare")
            sides = []
            for run in (run_a, run_b):
                path = Path(run)
                if not path.is_absolute():
                    path = task_dir / "vision" / run
                if path.is_dir():
                    path = path / "observations.json"
                if not path.is_file():
                    raise StateError(f"Observations not found: {path}")
                doc = read_json(path)
                problems = obs.validate(doc)
                if problems:
                    raise ValidationError(f"{path} is not valid: " + "; ".join(problems[:5]))
                cache = task_dir / doc["cache"]["dir"] / "frames"
                recs = {}
                for f in doc["frames"]:
                    if f["status"] != "analyzed":
                        continue
                    rp = cache / f"{f['frame']:06d}.json"
                    if not rp.is_file():
                        raise StateError(f"Cached frame record missing: {rp}")
                    rec = read_json(rp)
                    if rec.get("cache_key") != doc["cache"]["key"]:
                        raise StateError(f"{rp} belongs to another cache key")
                    recs[f["frame"]] = rec
                runtime = (doc.get("models") or {}).get("runtime") or \
                    (doc.get("provenance") or {}).get("worker_report", {}).get("runtime")
                sides.append({"path": path, "doc": doc, "recs": recs, "runtime": runtime})
            a, b = sides
            if a["doc"]["source"]["sha256"] != b["doc"]["source"]["sha256"]:
                raise ValidationError("The two runs analysed different source videos")
            v = self.cfg.vision
            report = {"schema": "yb.vision-compare/1", "created_at": utc_now(), "task_id": task_id,
                      "a": {"run": a["doc"]["run_id"], "runtime": a["runtime"]},
                      "b": {"run": b["doc"]["run_id"], "runtime": b["runtime"]},
                      "frames": vc.compare_frames(a["recs"], b["recs"], high_score=v.det_min_score,
                                                  pose_min_score=v.pose_min_score,
                                                  keypoint_min_score=v.keypoint_min_score),
                      "tracks": vc.compare_tracks(a["doc"], b["doc"]),
                      "notes": ["Matching by box IoU >= 0.5; thresholds are the pipeline's configured ones.",
                                "Differences between devices are floating-point differences of the backends; "
                                "nothing is tuned to hide them."]}
            root = task_dir / "vision"
            out = unique_child(root, f"compare-{stamp()}")
            out.mkdir()
            write_json_new(out / "report.json", report)
            make_read_only(out / "report.json")
            add_history(state, "vision_compared", a=a["doc"]["run_id"], b=b["doc"]["run_id"],
                        report=(out / "report.json").relative_to(task_dir).as_posix())
            self.store.save(state)
        report["path"] = str(out / "report.json")
        return report

    def arm_evidence(self, *, run: str | None = None, tracks: list[str] | None = None) -> dict:
        """(v0.8 R3A) What the pictures show of every upper arm and forearm (armevidence). Writes
        vision/armevidence/arm-<stamp>/ (read-only); the observations are not changed."""
        from . import armevidence as AE
        with self.store.lock():
            task_id, state, task_dir, path, doc = self._observations(run)
            if doc["source"]["sha256"] != state["source_video"]["sha256"]:
                raise StateError("These observations were made from another source video")
            bad = [t for t in tracks or [] if t not in {t["track_id"] for t in doc.get("tracks", [])}]
            if bad:
                raise ValidationError(f"Unknown track(s) {bad}")
            source = self.p._verify_source(state, task_dir)
            out_root = task_dir / "vision" / "armevidence"
            out_root.mkdir(parents=True, exist_ok=True)
            res = AE.make_record(path, source, python=self._python(), ffmpeg=str(self.p._tool("ffmpeg")), out_root=out_root,
                                 tracks=tracks, runner=self.runner)
            add_history(state, "vision_arm_evidence", run=doc["run_id"], folder=res["folder"].relative_to(task_dir).as_posix())
            self.store.save(state)
        return res

    def reliability(self, *, run: str | None = None, tracks: list[str] | None = None) -> dict:
        """(v0.7 R13-C) Per-landmark reliability of the observations' keypoints (landmarkrel): patch tracking through
        the source video in the vision runtime, then classes per keypoint and frame. Writes
        vision/reliability/rel-<stamp>/ (read-only); the observations are not changed."""
        from . import landmarkrel as LR
        with self.store.lock():
            task_id, state, task_dir, path, doc = self._observations(run)
            problems = obs.validate(doc)
            if problems:
                raise ValidationError("Observations are not valid: " + "; ".join(problems[:5]))
            if doc["source"]["sha256"] != state["source_video"]["sha256"]:
                raise StateError("These observations were made from another source video")
            known = {t["track_id"] for t in doc.get("tracks", [])}
            bad = [t for t in tracks or [] if t not in known]
            if bad:
                raise ValidationError(f"Unknown track(s) {bad}; known: {sorted(known)}")
            source = self.p._verify_source(state, task_dir)
            out_root = task_dir / "vision" / "reliability"
            out_root.mkdir(parents=True, exist_ok=True)
            res = LR.make_record(path, source, python=self._python(), ffmpeg=str(self.p._tool("ffmpeg")),
                                 out_root=out_root, tracks=tracks, task_id=task_id, runner=self.runner,
                                 timeout_s=self.cfg.vision.timeout_s)
            add_history(state, "vision_reliability", run=doc["run_id"], tracks=sorted(res["document"]["tracks"]),
                        folder=res["folder"].relative_to(task_dir).as_posix())
            self.store.save(state)
        return res

    def preview(self, *, run: str | None = None, frames: list[int] | None = None, count: int = 8,
                sheet: bool = True) -> dict:
        with self.store.lock():
            task_id, state, task_dir, path, doc = self._observations(run)
            problems = obs.validate(doc)
            if problems:
                raise ValidationError("Observations are not valid: " + "; ".join(problems[:5]))
            if doc["source"]["sha256"] != state["source_video"]["sha256"]:
                raise StateError("These observations were made from another source video")
            source = self.p._verify_source(state, task_dir)
            analysed = [f["frame"] for f in doc["frames"] if f["status"] == "analyzed"]
            if not analysed:
                raise ValidationError("No analysed frames to preview")
            if frames:
                bad = [f for f in frames if f not in analysed]
                if bad:
                    raise ValidationError(f"Frame(s) {bad} were not analysed in {doc['run_id']}")
                chosen = sorted(set(frames))
            else:
                k = max(1, min(count, len(analysed)))
                chosen = sorted({analysed[round(i * (len(analysed) - 1) / max(k - 1, 1))] for i in range(k)})
            specs = {str(n): self._overlay(doc, path.parent, n) for n in chosen}
            root = task_dir / "vision" / "previews"
            root.mkdir(parents=True, exist_ok=True)
            out_dir = unique_child(root, f"{doc['run_id']}-{stamp()}")
            out_dir.mkdir()
            job = {"mode": "preview", "source": str(source), "width": doc["source"]["width"],
                   "height": doc["source"]["height"], "ffmpeg": str(self.p._tool("ffmpeg")), "overlays": specs,
                   "out_dir": str(out_dir / "images"), "sheet": sheet, "report": str(out_dir / "report.json")}
            run_, report = self._run_worker(job, out_dir)
            if run_.returncode != 0 or not report or report.get("status") != "ok":
                raise ToolError(f"Preview failed: {(report or {}).get('error') or tail(run_.stderr, 400)} "
                                f"(log {out_dir / 'worker.log'})")
            add_history(state, "vision_preview", run=doc["run_id"], frames=chosen,
                        folder=out_dir.relative_to(task_dir).as_posix())
            self.store.save(state)
        return {"folder": out_dir, "files": report.get("written", []), "frames": chosen}

    def _overlay(self, doc: dict, run_dir: Path, n: int) -> dict:
        frame = next(f for f in doc["frames"] if f["frame"] == n)
        cam = frame.get("camera") or {}
        title = (f"frame {n}  t={frame['time_s']:.3f}s  camera {cam.get('state', '?')}"
                 + (f" {cam['background_motion_px']}" if cam.get("background_motion_px") else ""))
        masks_file = run_dir / "segmentation" / f"{n:06d}.json"
        masks = read_json(masks_file)["masks"] if masks_file.is_file() else {}
        items, tracked = [], set()
        tids = [t["track_id"] for t in doc["tracks"]]
        for t in doc["tracks"]:
            row = next((r for r in t["observations"] if r["frame"] == n), None)
            if not row:
                continue
            col = list(PALETTE[tids.index(t["track_id"]) % len(PALETTE)])
            item = {"color": col, "box": row["box_px"], "dashed": row["predicted"], "mask": None,
                    "label": f"{t['track_id']} " + ("predicted (not observed)" if row["predicted"] else
                                                     f"{row['detection_confidence']:.2f} {row['visibility']}")}
            if row["detection"]:
                tracked.add(row["detection"])
                key = row["detection"].split(".", 1)[1]
                item["mask"] = masks.get(key)
            kps = row.get("keypoints") or {}
            pts = []
            for name in obs.COCO_KEYPOINTS:
                k = kps.get(name)
                pts.append([k["px"][0], k["px"][1], k["status"]] if k and k["px"] is not None else None)
            for ip in t.get("interpolated_keypoints") or []:
                if ip["frame"] == n:
                    pts[obs.COCO_KEYPOINTS.index(ip["keypoint"])] = [ip["px"][0], ip["px"][1], "interpolated"]
            item["keypoints"] = pts
            item["skeleton"] = [list(s) for s in obs.SKELETON]
            items.append(item)
        for d in doc["detections"]:
            if d["frame"] == n and d["id"] not in tracked:
                items.append({"color": [160, 160, 160], "box": d["box_px"], "dashed": True, "mask": None,
                              "label": f"untracked {d['score']:.2f}", "keypoints": [], "skeleton": []})
        return {"title": title, "items": items}
