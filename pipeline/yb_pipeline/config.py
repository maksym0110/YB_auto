"""Configuration: one TOML file; relative paths resolve against the file's folder; tools resolve on demand."""
from __future__ import annotations

import dataclasses
import os
import re
import shutil
import sys
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

from .errors import ConfigError, ToolNotFoundError

ENV_CONFIG = "YB_PIPELINE_CONFIG"
DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "pipeline.toml"
EXTRACT_MODES = ("every_n", "count", "list")
FRAME_FORMATS = ("png", "jpg")
TOOL_NAMES = ("ffmpeg", "ffprobe", "blender")
PATH_KEYS = ("workspace", "tasks_dir", "archive_dir", "packing_kit", "log_dir", "staging_dir", "output_dir",
             "character_model", "kit_archive")
REQUIRED_PATH_KEYS = ("tasks_dir", "archive_dir", "packing_kit")
VISION_DEVICES = ("cpu", "cuda", "auto")
VISION_PRECISIONS = ("fp32",)


@dataclass(frozen=True)
class PathsConfig:
    tasks_dir: Path
    archive_dir: Path
    packing_kit: Path
    log_dir: Path
    workspace: Path | None = None    # default: the folder above the config file's folder
    staging_dir: Path | None = None  # default: <tasks_dir>/staging  (kit pack/QC work folders)
    output_dir: Path | None = None   # default: <tasks_dir>/output   (finished packages awaiting upload)
    character_model: Path | None = None  # standard character model; hashed into render provenance when set
    kit_archive: Path | None = None      # official kit ZIP; pack/qc verify every kit file against it (R7.1)


@dataclass(frozen=True)
class ToolsConfig:
    ffmpeg: str = ""
    ffprobe: str = ""
    blender: str = ""
    kit_python: str = ""
    qc_python: str = ""   # interpreter for the official QC (vision venv); empty = kit_python
    timeout_s: int = 600


@dataclass(frozen=True)
class BlenderConfig:
    expected_version: str = "5.2.3"
    factory_startup: bool = True
    disable_autoexec: bool = True
    timeout_s: int = 1800


@dataclass(frozen=True)
class ZipConfig:
    max_entries: int = 10000
    max_total_bytes: int = 20 * 1024 ** 3
    max_ratio: float = 200.0


@dataclass(frozen=True)
class TaskConfig:
    id_pattern: str = r"^[a-z0-9]+(?:_[a-z0-9]+)*-\d+$"
    video_extensions: tuple = (".mp4", ".mov", ".mkv", ".avi", ".m4v")
    source_dir: str = "target"
    source_names: tuple = ("original.mp4", "source.mp4", "原片.mp4", "原视频.mp4")
    excluded_dirs: tuple = ("white_model", "comparison")


@dataclass(frozen=True)
class AnalyzeConfig:
    count_frames: bool = True
    detect_black_bars: bool = True


@dataclass(frozen=True)
class ExtractConfig:
    mode: str = "every_n"
    every_n: int = 10
    count: int = 12
    format: str = "png"
    width: int = 0
    jpeg_quality: int = 2


@dataclass(frozen=True)
class KitConfig:
    """Entry points inside [paths] packing_kit (relative, forward slashes) and the kit's runtime expectations."""
    make_package_entry: str = "make_package.py"
    pack_entry: str = "white-model-reference-pack/scripts/run.py"
    qc_entry: str = "white-model-script-qc/scripts/run_qc.py"
    requirements: str = "requirements.txt"
    python_series: str = "3.12"      # kit_python must be this X.Y; empty = any >= 3.11
    pycache_prefix: str = ""         # PYTHONPYCACHEPREFIX for kit runs; empty = <tasks_dir>/.kit-pycache


@dataclass(frozen=True)
class RenderConfig:
    """White-model render (v0.2). Encoding is fixed to the kit's own settings (run.py) and is not configurable."""
    scene: str = ""           # scene to render when the .blend has several; empty = the only scene
    threads: int = 0          # Blender render threads; 0 = automatic. The kit's internal render uses 1.
    timeout_s: int = 7200


@dataclass(frozen=True)
class PackConfig:
    timeout_s: int = 7200     # whole kit pack run (also passed to run.py --timeout)


@dataclass(frozen=True)
class QcConfig:
    timeout_s: int = 7200            # whole official QC run
    clip_timeout_s: int = 3600       # run_qc.py --clip-timeout
    native_timeout_s: int = 1200     # run_qc.py --native-timeout
    require_alignment: bool = True   # readiness fails closed when the alignment layer did not execute
    vision_weights: str = ""         # Mask R-CNN weights for the kit's alignment (VMP_QC_PERSON_WEIGHTS)
    vision_weights_sha256: str = ""  # full SHA-256 of those weights (VMP_QC_PERSON_WEIGHTS_SHA256)
    vision_threads: int = 4          # VMP_QC_VISION_THREADS
    save_error_retries: int = 2      # repeat the whole official run when its rebuild failed with Blender's
                                     # save-rename error; 0 = never. Every run is kept and recorded
    output_root: str = ""            # (v0.7 R14) where the official run writes (absolute; e.g. C:/YB_QC_WORK, approved
                                     # by the user 2026-12-22 because Blender's save fails on D:); each run gets a new
                                     # unique folder and is copied back into the task's staging folder with every
                                     # file's SHA-256 verified. Empty = the staging folder itself


@dataclass(frozen=True)
class BuildConfig:
    """Scene construction from a scene plan (v0.3)."""
    base_model_spec: str = ""        # base-model spec JSON (yb scene model-spec); empty = <tasks_dir>/specs/base-model-spec.json
    timeout_s: int = 1800            # one Blender build / inspection run
    verify_frames: int = 6           # frames sampled when the built scene is checked (joints, proportions); >= 2
    character_height_m: float = 1.70  # reference figure height a schema /2 spec is measured at (yb scene model-spec)
    appearance_profile: str = ""     # (v0.7 R7) yb.appearance-profile/1 for `yb appearance`; empty = <pipeline>/specs/appearance-profile-v1.json


@dataclass(frozen=True)
class VisionConfig:
    """Video observations (v0.4): person detection, segmentation, 2D pose, tracking, camera motion."""
    python: str = ""                 # interpreter of the isolated vision venv; empty = [tools] qc_python
    detector_weights: str = ""       # Mask R-CNN v2 COCO weights; empty = [qc] vision_weights
    detector_weights_sha256: str = ""  # empty = [qc] vision_weights_sha256 (when detector_weights is empty)
    pose_weights: str = ""           # Keypoint R-CNN COCO weights (required for analyze)
    pose_weights_sha256: str = ""
    python_gpu: str = ""             # (v0.5.1) CUDA interpreter (D:\YB\.venv-vision-gpu); empty = none configured
    device: str = "cpu"              # cpu | cuda (fails if CUDA cannot execute) | auto (GPU if verified, else cpu)
    cuda_oom_retries: int = 1        # retries of a frame after CUDA out-of-memory (cache released in between)
    prefetch: int = 0                # frames decoded ahead in a thread (0 = off); does not change any result
    precision: str = "fp32"          # only fp32 (no FP16 / quantisation before output equivalence is measured)
    threads: int = 8                 # torch CPU threads; 0 = torch default
    every_n: int = 1                 # default sampling (1 = every frame)
    det_min_score: float = 0.5       # high-confidence detections (start/confirm tracks)
    det_low_score: float = 0.3       # low-confidence detections (only extend existing tracks); model threshold
    pose_min_score: float = 0.5      # pose instances below this are ignored
    keypoint_min_score: float = 2.0  # raw Keypoint R-CNN heatmap logit; below = low_confidence
    mask_threshold: float = 0.5
    track_iou_gate: float = 0.2
    track_max_gap: int = 12          # frames a lost track may be re-acquired
    track_min_hits: int = 2          # detections before a track counts as confirmed
    interpolate_max_gap: int = 3     # max missing-keypoint gap (frames) filled in the derived interpolated layer
    camera_downscale: int = 4
    camera_static_px: float = 1.0    # background motion at the image centre (px/frame) below which a frame counts as static
    timeout_s: int = 14400


@dataclass(frozen=True)
class BenchmarkConfig:
    """Reference benchmark (v0.7 R1, yb reconstruct benchmark): diagnostics on the scale of the reference samples."""
    half_height: int = 540           # a stacked video's halves are measured at their own size, or scaled to this height
    percent: int = 50                # render size of a candidate, percent of the scene resolution
    sheet_frames: int = 6            # frames on the contact sheet (0 = no sheet)
    min_figure_fraction: float = 0.0008  # figures and persons smaller than this share of the picture are ignored
    reference_context: str = ""      # yb.reference-benchmark-context/1 file shown beside results; empty = none
    timeout_s: int = 7200            # one worker or render run


@dataclass(frozen=True)
class ShotsConfig:
    """Shot segments (v0.7 R3, yb_pipeline/shots.py). The detection values were fixed on synthetic clips
    (tests/test_v07_r3_shots.py) before they were tried on a real task; they are not tuned to any clip."""
    cut_correlation: float = 0.6     # picture correlation of a step below this may be a cut ...
    cut_drop: float = 0.3            # ... when it is also this far below the median of the neighbouring steps
    window: int = 5                  # neighbouring steps on each side used for that median
    min_contrast: float = 4.0        # grey-level std below which a picture is flat (no correlation evidence)
    width: int = 160                 # width of the small grey picture the correlation is measured on
    max_shift: int = 24              # pan / shake tolerated by the correlation, in small-picture pixels
    timeout_s: int = 3600


@dataclass(frozen=True)
class IsolationConfig:
    """(v0.8 R3A) What this configuration is for, see yb_pipeline/isolation.py."""
    role: str = "production"         # production | benchmark (never writes into the production workspace) |
                                     # validation (v1.0: as isolated as benchmark, but it may render, pack, run the
                                     # official QC and release into its own folders; experimental profiles stay refused)


@dataclass(frozen=True)
class WorkflowConfig:
    """(v1.0 MVP) `yb run`, see yb_pipeline/workflow.py. Folders are relative to the configuration file."""
    input_dir: str = "../input"             # where a person puts task ZIPs (only read)
    workspaces_dir: str = "../workspaces"   # one folder per task: state, logs, review pages, candidate output
    delivery_dir: str = "../delivery"       # released packages, one folder per task; nothing is ever uploaded
    solver_profile: str = "v0.8r2"          # the documented MVP solver (docs/PIPELINE_v1.0_MVP_REPORT.md section 3)
    stabilize: str = "auto-v2"              # smoothing after the solver; empty = none
    inspect_workers: int = 6                # processes of one inspection
    correction_rounds: int = 2              # automatic corrections: rounds over all findings ...
    correction_attempts: int = 3            # ... attempts per finding ...
    correction_budget_s: int = 900          # ... and seconds in all (checked before each attempt)
    correction_trials: int = 4              # TRIAL candidates prepared for a person's decision (0 = none)
    trial_types: tuple = ()                 # defect types whose TRIAL results a person has authorized beforehand
    detect_objects: bool = True             # propose furniture from the detector that is already installed
    review_port: int = 0                    # port of the local review page on 127.0.0.1; 0 = any free one


SECTIONS = {"tools": ToolsConfig, "blender": BlenderConfig, "zip": ZipConfig, "task": TaskConfig,
            "analyze": AnalyzeConfig, "extract": ExtractConfig, "kit": KitConfig, "render": RenderConfig,
            "pack": PackConfig, "qc": QcConfig, "build": BuildConfig, "vision": VisionConfig,
            "benchmark": BenchmarkConfig, "shots": ShotsConfig, "isolation": IsolationConfig,
            "workflow": WorkflowConfig}
KIT_ENTRY_KEYS = ("make_package_entry", "pack_entry", "qc_entry", "requirements")


def resolve_path(base_dir: Path, text: str) -> Path:
    expanded = os.path.expanduser(os.path.expandvars(text))
    if re.search(r"%[A-Za-z_][^%]*%|\$\{?[A-Za-z_]", expanded):
        raise ConfigError(f"Unresolved environment variable in path {text!r}")
    path = Path(expanded)
    if not path.is_absolute():
        path = Path(base_dir) / path
    return path.resolve(strict=False)


def _check_value(section: str, name: str, value, default):
    where = f"[{section}] {name}"
    if isinstance(default, bool):
        if type(value) is not bool:
            raise ConfigError(f"{where} must be true or false")
        return value
    if isinstance(default, int):
        if type(value) is not int:
            raise ConfigError(f"{where} must be an integer")
        return value
    if isinstance(default, float):
        if type(value) not in (int, float):
            raise ConfigError(f"{where} must be a number")
        return float(value)
    if isinstance(default, str):
        if not isinstance(value, str):
            raise ConfigError(f"{where} must be a string")
        return value
    if isinstance(default, tuple):
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            raise ConfigError(f"{where} must be a list of strings")
        return tuple(value)
    raise ConfigError(f"{where}: unsupported setting type")


def _build_section(section: str, cls, data):
    if not isinstance(data, dict):
        raise ConfigError(f"[{section}] must be a table")
    known = {f.name for f in fields(cls)}
    unknown = sorted(set(data) - known)
    if unknown:
        raise ConfigError(f"[{section}] unknown setting(s): {', '.join(unknown)}")
    defaults = cls()
    values = {k: _check_value(section, k, v, getattr(defaults, k)) for k, v in data.items()}
    return dataclasses.replace(defaults, **values)


@dataclass(frozen=True)
class Config:
    base_dir: Path
    source: Path | None
    paths: PathsConfig
    tools: ToolsConfig
    blender: BlenderConfig
    zip: ZipConfig
    task: TaskConfig
    analyze: AnalyzeConfig
    extract: ExtractConfig
    kit: KitConfig = KitConfig()
    render: RenderConfig = RenderConfig()
    pack: PackConfig = PackConfig()
    qc: QcConfig = QcConfig()
    build: BuildConfig = BuildConfig()
    vision: VisionConfig = VisionConfig()
    benchmark: BenchmarkConfig = BenchmarkConfig()
    shots: ShotsConfig = ShotsConfig()
    isolation: IsolationConfig = IsolationConfig()
    workflow: WorkflowConfig = WorkflowConfig()

    @classmethod
    def from_dict(cls, data: dict, base_dir: Path, source: Path | None = None) -> "Config":
        if not isinstance(data, dict):
            raise ConfigError("Configuration must be a TOML table")
        unknown = sorted(set(data) - {"paths", *SECTIONS})
        if unknown:
            raise ConfigError(f"Unknown section(s): {', '.join(unknown)}")
        raw = data.get("paths")
        if not isinstance(raw, dict):
            raise ConfigError("[paths] section is required")
        bad = sorted(set(raw) - set(PATH_KEYS))
        if bad:
            raise ConfigError(f"[paths] unknown setting(s): {', '.join(bad)}")
        missing = [k for k in REQUIRED_PATH_KEYS if not raw.get(k)]
        if missing:
            raise ConfigError(f"[paths] missing: {', '.join(missing)}")
        for key, value in raw.items():
            if not isinstance(value, str) or not value.strip():
                raise ConfigError(f"[paths] {key} must be a non-empty string")
        base_dir = Path(base_dir).resolve()
        tasks_dir = resolve_path(base_dir, raw["tasks_dir"])

        def opt(key, default):
            return resolve_path(base_dir, raw[key]) if raw.get(key) else default

        paths = PathsConfig(
            tasks_dir=tasks_dir,
            archive_dir=resolve_path(base_dir, raw["archive_dir"]),
            packing_kit=resolve_path(base_dir, raw["packing_kit"]),
            log_dir=opt("log_dir", tasks_dir / "logs"),
            workspace=opt("workspace", base_dir.parent),
            staging_dir=opt("staging_dir", tasks_dir / "staging"),
            output_dir=opt("output_dir", tasks_dir / "output"),
            character_model=opt("character_model", None),
            kit_archive=opt("kit_archive", None),
        )
        sections = {name: _build_section(name, klass, data.get(name, {})) for name, klass in SECTIONS.items()}
        config = cls(base_dir=base_dir, source=source, paths=paths, **sections)
        config.validate()
        return config

    def validate(self) -> None:
        if self.isolation.role not in ("production", "benchmark", "validation"):
            raise ConfigError("[isolation] role must be production, benchmark or validation")
        wf = self.workflow
        if not (wf.input_dir and wf.workspaces_dir and wf.delivery_dir):
            raise ConfigError("[workflow] input_dir, workspaces_dir and delivery_dir must not be empty")
        if wf.stabilize not in ("", "auto-v1", "auto-v2"):
            raise ConfigError("[workflow] stabilize must be empty, auto-v1 or auto-v2")
        if not (1 <= wf.inspect_workers <= 32 and 0 <= wf.correction_rounds <= 5 and 1 <= wf.correction_attempts <= 5
                and wf.correction_budget_s >= 0 and 0 <= wf.correction_trials <= 20 and 0 <= wf.review_port <= 65535):
            raise ConfigError("[workflow] inspect_workers 1-32, correction_rounds 0-5, correction_attempts 1-5, "
                              "correction_budget_s at least 0, correction_trials 0-20, review_port 0-65535")
        e = self.extract
        if e.mode not in EXTRACT_MODES:
            raise ConfigError(f"[extract] mode must be one of {', '.join(EXTRACT_MODES)}")
        if e.every_n < 1 or e.count < 1:
            raise ConfigError("[extract] every_n and count must be at least 1")
        if e.format not in FRAME_FORMATS:
            raise ConfigError(f"[extract] format must be one of {', '.join(FRAME_FORMATS)}")
        if e.width < 0:
            raise ConfigError("[extract] width must be 0 (source width) or positive")
        if not 1 <= e.jpeg_quality <= 31:
            raise ConfigError("[extract] jpeg_quality must be 1..31")
        try:
            re.compile(self.task.id_pattern)
        except re.error as exc:
            raise ConfigError(f"[task] id_pattern is not a valid regular expression: {exc}") from None
        if not self.task.video_extensions or not self.task.source_names:
            raise ConfigError("[task] video_extensions and source_names must not be empty")
        z = self.zip
        if z.max_entries < 1 or z.max_total_bytes < 1 or z.max_ratio <= 1:
            raise ConfigError("[zip] limits must be positive (max_ratio > 1)")
        if self.tools.timeout_s < 1 or self.blender.timeout_s < 1:
            raise ConfigError("timeouts must be at least 1 second")
        p = self.paths
        t, a = p.tasks_dir, p.archive_dir
        if t == a or t.is_relative_to(a) or a.is_relative_to(t):
            raise ConfigError("[paths] tasks_dir and archive_dir must be separate folders, neither inside the other")
        for key in ("staging_dir", "output_dir"):
            d = getattr(p, key)
            if d is None:
                continue
            if d.is_relative_to(a) or d.is_relative_to(p.packing_kit) or d.is_relative_to(t / "active"):
                raise ConfigError(f"[paths] {key} must not be inside archive_dir, packing_kit or the active task area")
        if p.staging_dir is not None and p.staging_dir == p.output_dir:
            raise ConfigError("[paths] staging_dir and output_dir must differ")
        for key in KIT_ENTRY_KEYS:
            rel = getattr(self.kit, key)
            parts = rel.split("/")
            if not rel or "\\" in rel or ":" in rel or rel.startswith("/") or ".." in parts or "" in parts:
                raise ConfigError(f"[kit] {key} must be a relative path inside the kit, with forward slashes")
        if self.kit.python_series and not re.fullmatch(r"3\.\d+", self.kit.python_series):
            raise ConfigError("[kit] python_series must look like 3.12 (or be empty)")
        if self.render.threads < 0 or self.render.timeout_s < 1 or self.pack.timeout_s < 1:
            raise ConfigError("[render] threads must be >= 0; [render]/[pack] timeout_s at least 1")
        q = self.qc
        if min(q.timeout_s, q.clip_timeout_s, q.native_timeout_s, q.vision_threads) < 1:
            raise ConfigError("[qc] timeouts and vision_threads must be at least 1")
        if q.output_root and not Path(q.output_root).is_absolute():
            raise ConfigError("[qc] output_root must be an absolute path (or empty)")
        if not 0 <= q.save_error_retries <= 5:
            raise ConfigError("[qc] save_error_retries must be between 0 and 5")
        if q.vision_weights_sha256 and not re.fullmatch(r"[0-9a-f]{64}", q.vision_weights_sha256):
            raise ConfigError("[qc] vision_weights_sha256 must be 64 lowercase hex digits")
        sh = self.shots
        if not (0.0 < sh.cut_correlation < 1.0 and 0.0 <= sh.cut_drop < 1.0 and 1 <= sh.window <= 50
                and sh.min_contrast >= 0 and 32 <= sh.width <= 1920 and 0 <= sh.max_shift <= 200
                and sh.timeout_s >= 1):
            raise ConfigError("[shots] cut_correlation must be between 0 and 1, cut_drop 0 to 1, window 1-50, "
                              "min_contrast at least 0, width 32-1920, max_shift 0-200, timeout_s at least 1")
        bm = self.benchmark
        if not (90 <= bm.half_height <= 2160 and 10 <= bm.percent <= 100 and 0 <= bm.sheet_frames <= 6
                and 0 < bm.min_figure_fraction < 0.5 and bm.timeout_s >= 1):
            raise ConfigError("[benchmark] half_height must be 90-2160, percent 10-100, sheet_frames 0-6, "
                              "min_figure_fraction between 0 and 0.5, timeout_s at least 1")
        if self.build.timeout_s < 1 or self.build.verify_frames < 2:
            raise ConfigError("[build] timeout_s must be at least 1 and verify_frames at least 2")
        v = self.vision
        if v.device not in VISION_DEVICES:
            raise ConfigError(f"[vision] device must be one of {', '.join(VISION_DEVICES)}")
        if v.precision not in VISION_PRECISIONS:
            raise ConfigError(f"[vision] precision must be one of {', '.join(VISION_PRECISIONS)}")
        if v.cuda_oom_retries < 0 or not 0 <= v.prefetch <= 8:
            raise ConfigError("[vision] cuda_oom_retries >= 0 and prefetch in 0..8")
        if v.threads < 0 or v.every_n < 1 or v.timeout_s < 1 or v.camera_downscale < 1:
            raise ConfigError("[vision] threads >= 0; every_n, timeout_s and camera_downscale at least 1")
        if not (0 < v.det_low_score <= v.det_min_score <= 1) or not 0 < v.mask_threshold < 1 \
                or not 0 <= v.pose_min_score <= 1 or not 0 < v.track_iou_gate < 1:
            raise ConfigError("[vision] scores must satisfy 0 < det_low_score <= det_min_score <= 1; "
                              "mask_threshold and track_iou_gate in (0, 1)")
        if min(v.track_max_gap, v.track_min_hits) < 1 or v.interpolate_max_gap < 0 or v.camera_static_px <= 0:
            raise ConfigError("[vision] track_max_gap and track_min_hits >= 1, interpolate_max_gap >= 0, "
                              "camera_static_px > 0")
        for key in ("detector_weights_sha256", "pose_weights_sha256"):
            if getattr(v, key) and not re.fullmatch(r"[0-9a-f]{64}", getattr(v, key)):
                raise ConfigError(f"[vision] {key} must be 64 lowercase hex digits")

    def resolve_tool(self, name: str) -> Path:
        if name not in TOOL_NAMES:
            raise ValueError(name)
        configured = getattr(self.tools, name)
        where = f"[tools] {name} in {self.source or 'the configuration'}"
        if configured:
            path = resolve_path(self.base_dir, configured)
            if not path.is_file():
                raise ToolNotFoundError(f"{name} not found at {path} (check {where})")
            return path
        found = shutil.which(name)
        if not found:
            raise ToolNotFoundError(f"{name} is not on PATH; set {where}")
        return Path(found)

    def kit_file(self, key: str) -> Path:
        """Absolute path of a [kit] entry (make_package_entry, pack_entry, qc_entry, requirements)."""
        if key not in KIT_ENTRY_KEYS:
            raise ValueError(key)
        return self.paths.packing_kit.joinpath(*getattr(self.kit, key).split("/"))

    def kit_pycache_prefix(self) -> Path:
        if self.kit.pycache_prefix:
            return resolve_path(self.base_dir, self.kit.pycache_prefix)
        return self.paths.tasks_dir / ".kit-pycache"

    def kit_python(self) -> Path:
        if not self.tools.kit_python:
            return Path(sys.executable)
        path = resolve_path(self.base_dir, self.tools.kit_python)
        if not path.is_file():
            raise ToolNotFoundError(f"kit_python not found at {path}")
        return path

    def qc_python(self) -> Path:
        """Interpreter for run_qc.py: the vision venv when configured, else the kit's."""
        if not self.tools.qc_python:
            return self.kit_python()
        path = resolve_path(self.base_dir, self.tools.qc_python)
        if not path.is_file():
            raise ToolNotFoundError(f"qc_python not found at {path}")
        return path

    def base_model_spec(self) -> Path:
        if self.build.base_model_spec:
            return resolve_path(self.base_dir, self.build.base_model_spec)
        return self.paths.tasks_dir / "specs" / "base-model-spec.json"

    def appearance_profile(self) -> Path:
        """(v0.7 R7) The appearance profile used by `yb appearance apply`."""
        if self.build.appearance_profile:
            return resolve_path(self.base_dir, self.build.appearance_profile)
        return Path(__file__).resolve().parent.parent / "specs" / "appearance-profile-v1.json"

    def vision_weights(self) -> Path | None:
        return resolve_path(self.base_dir, self.qc.vision_weights) if self.qc.vision_weights else None

    def benchmark_context(self) -> Path | None:
        """(v0.7 R1) The reference-context file shown beside benchmark results, or None."""
        return resolve_path(self.base_dir, self.benchmark.reference_context) if self.benchmark.reference_context else None

    def vision_python(self) -> Path:
        """Interpreter for the observation worker: [vision] python, else the QC vision venv."""
        if not self.vision.python:
            return self.qc_python()
        path = resolve_path(self.base_dir, self.vision.python)
        if not path.is_file():
            raise ToolNotFoundError(f"[vision] python not found at {path}")
        return path

    def vision_python_gpu(self) -> Path | None:
        """(v0.5.1) The CUDA interpreter ([vision] python_gpu), or None when not configured."""
        if not self.vision.python_gpu:
            return None
        path = resolve_path(self.base_dir, self.vision.python_gpu)
        if not path.is_file():
            raise ToolNotFoundError(f"[vision] python_gpu not found at {path}")
        return path

    def vision_interpreter(self, device: str) -> Path:
        """Interpreter for results on `device`: cpu -> [vision] python; cuda -> python_gpu, else python (which
        must then be a CUDA build; the probe decides)."""
        if device == "cuda":
            return self.vision_python_gpu() or self.vision_python()
        return self.vision_python()

    def vision_models(self) -> dict:
        """{"detector": (path|None, sha256), "pose": (path|None, sha256)}; the detector falls back to [qc]."""
        v = self.vision
        if v.detector_weights:
            det, det_sha = v.detector_weights, v.detector_weights_sha256
        else:
            det, det_sha = self.qc.vision_weights, v.detector_weights_sha256 or self.qc.vision_weights_sha256
        return {"detector": (resolve_path(self.base_dir, det) if det else None, det_sha),
                "pose": (resolve_path(self.base_dir, v.pose_weights) if v.pose_weights else None,
                         v.pose_weights_sha256)}


def config_path(explicit: str | os.PathLike | None = None) -> Path:
    if explicit:
        return Path(explicit).expanduser().resolve()
    if os.environ.get(ENV_CONFIG):
        return Path(os.environ[ENV_CONFIG]).expanduser().resolve()
    return DEFAULT_CONFIG


def load_config(path: str | os.PathLike | None = None) -> Config:
    path = config_path(path)
    if not path.is_file():
        raise ConfigError(f"Configuration file not found: {path}")
    data = _read_toml(path)
    # `extends = "other.toml"` (v0.7): start from another configuration in the same folder and replace single
    # settings. Paths stay relative to the folder, which is why the base file must sit beside this one.
    seen = [path]
    while "extends" in data:
        ext = data.pop("extends")
        if not isinstance(ext, str) or not ext.strip() or Path(ext).name != ext:
            raise ConfigError(f"{seen[-1]}: extends must name a configuration file in the same folder")
        base = (path.parent / ext).resolve()
        if base in seen:
            raise ConfigError(f"{path}: extends forms a loop at {base}")
        if not base.is_file():
            raise ConfigError(f"{seen[-1]}: extended configuration not found: {base}")
        seen.append(base)
        parent = _read_toml(base)
        for section, values in data.items():
            if isinstance(values, dict) and isinstance(parent.get(section), dict):
                parent[section] = {**parent[section], **values}
            else:
                parent[section] = values
        data = parent
    return Config.from_dict(data, base_dir=path.parent, source=path)


def _read_toml(path: Path) -> dict:
    try:
        return tomllib.loads(path.read_text(encoding="utf-8-sig"))
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path}: {exc}") from None
