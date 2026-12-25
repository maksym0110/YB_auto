"""Single-task workspace: init, analyze, extract, archive, restore, doctor.

Task folder (tasks_dir/active/<task_id>/):
    task_state.json      persistent state
    input/<zip>          read-only copy of the task ZIP (the original is never touched)
    source/              ZIP contents
    analysis/            zip_validation.json, ffprobe-<stamp>.json
    frames/<run>/        extracted reference frames + manifest.json
    work/  output/       reserved for later stages
    logs/task.jsonl      this task's events
    history/             manifests of earlier archive/restore cycles
"""
from __future__ import annotations

import os
import re
import sys
from fractions import Fraction
from pathlib import Path

from . import __version__, isolation, media
from .blender import BlenderAdapter, series
from .config import Config
from .discovery import find_source_video
from .errors import (ActiveTaskExistsError, ConfirmationRequired, PipelineError, StateError, ToolError,
                     ValidationError)
from .fsutil import (compare_manifest, copy_new, is_inside, make_read_only, move_new, read_json, sha256_file,
                     stamp, tree_manifest, unique_child, utc_now, write_json_new)
from .logs import EventLog
from .packkit import PackingKit
from .proc import run_tool
from .state import (STATE_FILE, TaskStore, add_history, advance_stage, incomplete_reasons, new_state,
                    record_error, stage_index, validate_state)
from .taskid import detect_task_id
from .ziputil import inspect_zip, safe_extract

ARCHIVE_MANIFEST = "ARCHIVE_MANIFEST.json"
TASK_SUBDIRS = ("input", "analysis", "frames", "work", "output", "logs", "history")
RUN_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}")


class Pipeline:
    def __init__(self, config: Config, *, runner=None):
        isolation.enforce(config)          # (v0.8 R3A) before anything can be written or logged
        self.cfg = config
        self.store = TaskStore(config.paths.tasks_dir)
        self.log = EventLog(config.paths.log_dir / "pipeline.jsonl")
        self.runner = runner

    # ------------------------------------------------------------ helpers

    def _event(self, level: str, event: str, message: str = "", *, command: str | None = None,
               task_id: str | None = None, **data) -> None:
        extra = ()
        if task_id and self.store.task_dir(task_id).is_dir():
            extra = (self.store.task_dir(task_id) / "logs" / "task.jsonl",)
        self.log.emit(level, event, message, task_id=task_id, command=command, extra_paths=extra, **data)

    def _tool(self, name: str) -> Path:
        return self.cfg.resolve_tool(name)

    def _active(self) -> tuple[str, dict, Path]:
        task_id = self.store.require_active()
        return task_id, self.store.load(task_id), self.store.task_dir(task_id)

    def _source_path(self, state: dict, task_dir: Path) -> Path:
        return task_dir / state["source_video"]["path"]

    def _verify_source(self, state: dict, task_dir: Path) -> Path:
        path = self._source_path(state, task_dir)
        if not path.is_file():
            raise StateError(f"Source video missing: {path}")
        if sha256_file(path) != state["source_video"]["sha256"]:
            raise StateError(f"Source video changed since init: {path}", code="source_modified")
        return path

    def archive_entries(self, task_id: str) -> list[Path]:
        folder = self.cfg.paths.archive_dir / task_id
        if not folder.is_dir():
            return []
        return sorted(p for p in folder.iterdir() if p.is_dir() and (p / ARCHIVE_MANIFEST).is_file())

    def archived_tasks(self) -> dict[str, list[str]]:
        root = self.cfg.paths.archive_dir
        if not root.is_dir():
            return {}
        result = {}
        for folder in sorted(p for p in root.iterdir() if p.is_dir()):
            entries = [e.name for e in self.archive_entries(folder.name)]
            if entries:
                result[folder.name] = entries
        return result

    def record_failure(self, command: str, exc: PipelineError) -> None:
        """Store a failed command in the active task's state (best effort; never hides the original error)."""
        self._event("error", "command_failed", str(exc), command=command, code=exc.code, detail=exc.detail)
        try:
            with self.store.lock():
                task_id = self.store.active_task_id()
                if not task_id:
                    return
                state = self.store.load(task_id)
                record_error(state, command, exc.code, str(exc), exc.detail or None)
                self.store.save(state)
                self._event("error", "command_failed", str(exc), command=command, task_id=task_id, code=exc.code)
        except PipelineError as inner:
            self._event("warning", "error_not_recorded", str(inner), command=command)

    # ------------------------------------------------------------ init

    def init_task(self, zip_path, *, task_id: str | None = None) -> dict:
        zip_path = Path(zip_path).expanduser().resolve()
        if not zip_path.is_file():
            raise ValidationError(f"Task ZIP not found: {zip_path}")
        if is_inside(self.cfg.paths.tasks_dir, zip_path) or is_inside(self.cfg.paths.archive_dir, zip_path):
            raise ValidationError("Initialise from the original task ZIP, not from a copy inside the pipeline folders")
        with self.store.lock():
            self.store.ensure_layout()
            current = self.store.active_task_id()
            if current:
                raise ActiveTaskExistsError(f"Task {current} is active. Only one task can be active; "
                                            f"archive it first (yb archive --confirm {current}).")
            leftovers = self.store.task_folders()
            if leftovers:
                raise StateError(f"Task folders without an active pointer: {[p.name for p in leftovers]}. "
                                 f"Move them out of {self.store.active_dir} first.")
            before = sha256_file(zip_path)
            report = inspect_zip(zip_path, max_entries=self.cfg.zip.max_entries,
                                 max_total_bytes=self.cfg.zip.max_total_bytes, max_ratio=self.cfg.zip.max_ratio)
            identity = detect_task_id(zip_path, report, pattern=self.cfg.task.id_pattern, explicit=task_id)
            tid = identity.task_id
            if self.archive_entries(tid):
                raise StateError(f"Task {tid} has archived versions; use `yb restore {tid}` to rework it")
            final = self.store.task_dir(tid)
            if final.exists():
                raise StateError(f"{final} already exists")
            staging = unique_child(self.store.active_dir / ".staging", f"{tid}-{stamp()}")
            staging.mkdir(parents=True)
            try:
                for sub in TASK_SUBDIRS:
                    (staging / sub).mkdir()
                zip_copy = staging / "input" / zip_path.name
                if copy_new(zip_path, zip_copy) != report.sha256:
                    raise ValidationError("The task ZIP changed while it was being copied")
                make_read_only(zip_copy)
                safe_extract(zip_copy, report, staging / "source")
                video = find_source_video(staging / "source", self.cfg.task)
                write_json_new(staging / "analysis" / "zip_validation.json", report.to_dict())
                state = new_state(
                    task_id=tid, is_repair=identity.is_repair, pipeline_version=__version__,
                    task_id_evidence={"used": identity.evidence, "ignored": identity.ignored},
                    source_zip={"original_path": str(zip_path), "sha256": report.sha256, "size": report.size,
                                "file_count": len(report.files), "copy": f"input/{zip_path.name}"},
                    source_video={"path": f"source/{video.relative}", "zip_member": video.relative,
                                  "rule": video.rule, "candidates": video.candidates,
                                  "sha256": sha256_file(video.path), "size": video.path.stat().st_size})
                add_history(state, "initialized", zip=str(zip_path))
                state["updated_at"] = utc_now()
                validate_state(state)
                write_json_new(staging / STATE_FILE, state)
                if sha256_file(zip_path) != before:
                    raise ValidationError("The task ZIP changed during init")
                move_new(staging, final)
                self.store.set_active(tid)
            except BaseException:
                if staging.exists():
                    try:
                        move_new(staging, unique_child(self.store.active_dir / ".failed", staging.name))
                    except PipelineError:
                        pass
                raise
        self._event("info", "task_initialized", f"Task {tid} initialised from {zip_path}", command="init",
                    task_id=tid, sha256=report.sha256, source_video=state["source_video"]["path"])
        return state

    # ------------------------------------------------------------ status

    def status(self) -> dict:
        with self.store.lock():
            task_id = self.store.active_task_id()
            state = self.store.load(task_id) if task_id else None
        return {"active": state, "task_dir": str(self.store.task_dir(task_id)) if task_id else None,
                "archived": self.archived_tasks()}

    # ------------------------------------------------------------ analyze

    def analyze(self, *, count_frames: bool | None = None, black_bars: bool | None = None) -> dict:
        count_frames = self.cfg.analyze.count_frames if count_frames is None else count_frames
        black_bars = self.cfg.analyze.detect_black_bars if black_bars is None else black_bars
        timeout = self.cfg.tools.timeout_s
        with self.store.lock():
            task_id, state, task_dir = self._active()
            source = self._verify_source(state, task_dir)
            ffprobe = self._tool("ffprobe")
            raw = media.probe(ffprobe, source, count_frames=count_frames, timeout=timeout, runner=self.runner)
            summary = media.summarize(raw)
            bars = None
            if black_bars:
                v = summary["video"]
                bars = media.detect_black_bars(self._tool("ffmpeg"), source, width=v["width"], height=v["height"],
                                               timeout=timeout, runner=self.runner)
            warnings = media.preflight_warnings(summary, bars)
            probe_file = unique_child(task_dir / "analysis", f"ffprobe-{stamp()}.json")
            write_json_new(probe_file, raw)
            self._verify_source(state, task_dir)
            state.update(video=summary["video"], audio=summary["audio"], container=summary["container"])
            state["analysis"] = {"analyzed_at": utc_now(), "probe_file": probe_file.relative_to(task_dir).as_posix(),
                                 "ffprobe": media.tool_version(ffprobe, runner=self.runner),
                                 "count_frames": count_frames, "black_bars": bars, "warnings": warnings}
            advance_stage(state, "analyzed")
            add_history(state, "analyzed", frames=summary["video"]["frame_count"], warnings=len(warnings))
            self.store.save(state)
        self._event("info", "analyzed", command="analyze", task_id=task_id, video=summary["video"],
                    warnings=warnings)
        return state

    # ------------------------------------------------------------ extract

    def extract(self, *, mode: str | None = None, every_n: int | None = None, count: int | None = None,
                frames: list[int] | None = None, fmt: str | None = None, width: int | None = None,
                name: str | None = None) -> dict:
        e = self.cfg.extract
        mode = mode or e.mode
        every_n = e.every_n if every_n is None else every_n
        count = e.count if count is None else count
        fmt = fmt or e.format
        width = e.width if width is None else width
        if fmt not in ("png", "jpg"):
            raise ValidationError("format must be png or jpg")
        if width < 0:
            raise ValidationError("width must be 0 or positive")
        with self.store.lock():
            task_id, state, task_dir = self._active()
            if stage_index(state["stage"]) < stage_index("analyzed") or not (state.get("video") or {}).get("frame_count"):
                raise StateError("The source has not been analysed; run: yb analyze")
            total = state["video"]["frame_count"]
            indices = media.plan_frames(mode, total, every_n=every_n, count=count, frames=frames)
            run_name = name or f"{mode}-{stamp()}"
            if not RUN_NAME_RE.fullmatch(run_name):
                raise ValidationError("Run name may contain letters, digits, '.', '_' and '-' (max 80)")
            final = task_dir / "frames" / run_name
            if final.exists():
                raise ValidationError(f"Frame run {run_name!r} already exists")
            source = self._verify_source(state, task_dir)
            ffmpeg = self._tool("ffmpeg")
            partial = unique_child(task_dir / "frames", f".partial-{run_name}")
            partial.mkdir()
            argv = media.extract_command(ffmpeg, source, partial / f"seq_%06d.{fmt}", indices, mode=mode,
                                         every_n=every_n, fmt=fmt, width=width, jpeg_quality=e.jpeg_quality)
            run_tool(argv, timeout=self.cfg.tools.timeout_s, runner=self.runner)
            produced = sorted(partial.glob(f"seq_*.{fmt}"))
            if len(produced) != len(indices):
                raise ToolError(f"Expected {len(indices)} frames, ffmpeg wrote {len(produced)} (left in {partial})")
            fps = Fraction(state["video"]["fps_fraction"])
            entries = []
            for seq, index in zip(produced, indices):
                target = partial / f"frame_{index:06d}.{fmt}"
                os.rename(seq, target)
                entries.append({"index": index, "time_s": round(float(index / fps), 6), "file": target.name})
            manifest = {"run": run_name, "created_at": utc_now(), "source_video": state["source_video"]["path"],
                        "source_sha256": state["source_video"]["sha256"], "frame_index_base": 0,
                        "source_frame_count": total, "fps": state["video"]["fps_fraction"],
                        "mode": mode, "parameters": {"every_n": every_n, "count": count, "frames": frames,
                                                     "format": fmt, "width": width},
                        "frames": entries, "ffmpeg": media.tool_version(ffmpeg, runner=self.runner),
                        "ffmpeg_argv": argv}
            write_json_new(partial / "manifest.json", manifest)
            move_new(partial, final)
            self._verify_source(state, task_dir)
            state["frame_runs"].append({"name": run_name, "mode": mode, "count": len(entries), "format": fmt,
                                        "path": final.relative_to(task_dir).as_posix(), "created_at": utc_now()})
            advance_stage(state, "frames_extracted")
            add_history(state, "frames_extracted", run=run_name, count=len(entries))
            self.store.save(state)
        self._event("info", "frames_extracted", command="extract", task_id=task_id, run=run_name,
                    count=len(entries))
        return state

    # ------------------------------------------------------------ archive / restore

    def archive(self, *, confirm: str | None, allow_incomplete: bool = False) -> Path:
        with self.store.lock():
            task_id, state, task_dir = self._active()
            if confirm != task_id:
                raise ConfirmationRequired(f"Archiving moves task {task_id} out of the active workspace. "
                                           f"Confirm with: yb archive --confirm {task_id}")
            reasons = incomplete_reasons(state, task_dir)
            if reasons and not allow_incomplete:
                raise ConfirmationRequired("The task is not complete:\n  - " + "\n  - ".join(reasons) +
                                           "\nTo archive it anyway add --allow-incomplete.",
                                           detail={"incomplete_reasons": reasons})
            dest = unique_child(self.cfg.paths.archive_dir / task_id, stamp())
            state["lifecycle"] = "archived"
            state["archived"] = {"at": utc_now(), "path": str(dest), "complete": not reasons,
                                 "incomplete_reasons": reasons}
            add_history(state, "archived", path=str(dest), complete=not reasons)
            self.store.save(state)
            manifest = {"task_id": task_id, "archived_at": state["archived"]["at"], "pipeline_version": __version__,
                        "complete": not reasons, "incomplete_reasons": reasons, "files": tree_manifest(task_dir)}
            try:
                move_new(task_dir, dest)
            except PipelineError:
                state["lifecycle"], state["archived"] = "active", None
                add_history(state, "archive_failed", path=str(dest))
                self.store.save(state)
                raise
            write_json_new(dest / ARCHIVE_MANIFEST, manifest)
            self.store.clear_active()
        self._event("info", "archived", f"Task {task_id} archived to {dest}", command="archive", task_id=task_id,
                    complete=not reasons)
        return dest

    def restore(self, task_id: str, *, entry: str | None = None) -> dict:
        if not re.fullmatch(self.cfg.task.id_pattern, task_id or ""):
            raise ValidationError(f"Not a valid task ID: {task_id!r}")
        with self.store.lock():
            self.store.ensure_layout()
            current = self.store.active_task_id()
            if current:
                raise ActiveTaskExistsError(f"Task {current} is active. Archive it before restoring {task_id}.")
            entries = self.archive_entries(task_id)
            if not entries:
                raise StateError(f"No archived versions of {task_id} in {self.cfg.paths.archive_dir}")
            if entry:
                matches = [e for e in entries if e.name == entry]
                if not matches:
                    raise StateError(f"No archive entry {entry!r}; available: {[e.name for e in entries]}")
                chosen = matches[0]
            else:
                chosen = entries[-1]
            manifest = read_json(chosen / ARCHIVE_MANIFEST)
            problems = compare_manifest(chosen, manifest.get("files") or {}, exclude=(ARCHIVE_MANIFEST,))
            if problems:
                raise ValidationError(f"Archive {chosen} does not match its manifest: {problems[:10]}",
                                      code="archive_integrity")
            final = self.store.task_dir(task_id)
            if final.exists() or self.store.task_folders():
                raise StateError(f"{self.store.active_dir} is not empty; cannot restore")
            move_new(chosen, final)
            (final / "history").mkdir(exist_ok=True)
            move_new(final / ARCHIVE_MANIFEST, unique_child(final / "history", f"archive-{chosen.name}-manifest.json"))
            state = self.store.load(task_id)
            previous = {"qc": state["qc"]["status"], "review": state["review"]["status"], "stage": state["stage"]}
            if state["qc"]["status"] != "not_run":
                state["qc"]["status"] = "stale"
            if state["review"]["status"] != "not_reviewed":
                state["review"]["status"] = "stale"
            for key in ("official_qc", "readiness"):      # v0.2: a restored task is re-checked before release
                if state.get(key):
                    state[key]["status"] = "stale"
                    state[key]["stale_reason"] = "restored from the archive"
            if state.get("readiness"):
                state["readiness"]["ready"] = False
            state["lifecycle"], state["archived"] = "active", None
            add_history(state, "restored_for_rework", archive=str(chosen), previous=previous)
            self.store.save(state)
            self.store.set_active(task_id)
        self._event("info", "restored", f"Task {task_id} restored from {chosen}", command="restore", task_id=task_id)
        return state

    # ------------------------------------------------------------ doctor

    def doctor(self, *, run_kit_doctor: bool = True, check_lock: bool = True) -> dict:
        """check_lock=False when called by a command that already holds the pipeline lock (v0.2 stages)."""
        checks: list[dict] = []

        def add(name, status, detail):
            checks.append({"name": name, "status": status, "detail": detail})

        timeout = self.cfg.tools.timeout_s
        add("config", "ok", str(self.cfg.source))
        py_ok = sys.version_info >= (3, 11)
        add("python", "ok" if py_ok else "fail", f"{sys.version.split()[0]} at {sys.executable}")
        tools = {}
        for name in ("ffmpeg", "ffprobe"):
            try:
                tools[name] = self._tool(name)
                line = media.tool_version(tools[name], runner=self.runner)
                ver = media.version_tuple(line)
                ok = ver is None or ver >= (5, 1)
                add(name, "ok" if ok else "fail", f"{line} ({tools[name]})" + ("" if ok else "; 5.1+ needed"))
            except PipelineError as exc:
                add(name, "fail", str(exc))
        try:
            tools["blender"] = self._tool("blender")
            info = BlenderAdapter(tools["blender"], expected_version=self.cfg.blender.expected_version,
                                  runner=self.runner).check_version()
            status = "ok" if info["exact_match"] else ("warn" if info["series_match"] else "fail")
            add("blender", status, f"{info['actual']} (expected {info['expected']}, series "
                                   f"{series(info['expected'] or info['actual'])}) at {tools['blender']}")
        except PipelineError as exc:
            add("blender", "fail", str(exc))
        try:
            kit = PackingKit.from_config(self.cfg)
        except PipelineError as exc:
            add("kit_python", "fail", str(exc))
            kit = PackingKit(self.cfg.paths.packing_kit, Path(sys.executable))
        install = kit.check_installation()
        add("packing_kit", "ok" if install["ok"] else "fail",
            f"QC {install['qc_version']}, {install['vendor_checked']} vendored files checked, "
            f"mismatched {install['vendor_mismatched'] or 'none'}, missing {install['missing'] or 'none'} "
            f"({install['root']})")
        deps = None
        try:
            deps = kit.check_python_dependencies(runner=self.runner)
            pk = deps["packages"]
            add("kit_python_packages", "ok" if deps["ok"] else "fail",
                f"Python {deps['python']} at {deps['executable']}: numpy {pk.get('numpy') or 'MISSING'}, "
                f"zstandard {pk.get('zstandard') or 'MISSING'} (pins {deps['pins'] or 'unread'})"
                + ("" if deps["ok"] else " — " + "; ".join(deps["problems"])))
        except (PipelineError, ValueError, KeyError) as exc:
            add("kit_python_packages", "fail", str(exc))
        if "ffmpeg" in tools:
            try:
                vs = kit.check_ffmpeg_vsync(tools["ffmpeg"], runner=self.runner)
                add("kit_qc_ffmpeg_compat", "ok" if vs["supported"] else "fail",
                    "ffmpeg accepts -vsync" if vs["supported"] else
                    "ffmpeg rejects -vsync: the kit QC's pixel and effective-resolution checks would be skipped "
                    "(decode_failed); configure an FFmpeg that accepts it (docs/ENVIRONMENT.md)")
            except PipelineError as exc:
                add("kit_qc_ffmpeg_compat", "fail", str(exc))
        if deps is not None and "ffmpeg" in tools and "ffprobe" in tools:
            res = kit.check_tool_resolution(tools["ffmpeg"], tools["ffprobe"], deps)
            add("kit_tool_resolution", "ok" if res["ok"] else "fail",
                f"bare ffmpeg/ffprobe in the kit environment resolve to {res['resolved']}"
                + ("" if res["ok"] else f"; expected {res['expected']}"))
        try:                                     # v0.2: QC interpreter, vision runtime, kit archive (R2.7a, R7.1)
            from .production import Production
            prod = Production(self)
            vision = prod.vision_check()
            d = vision.get("data") or {}
            pk = d.get("packages") or {}
            add("qc_python", "ok" if vision["ok"] else "fail",
                f"Python {d.get('python')} at {d.get('executable')}: "
                + ", ".join(f"{k} {v or 'MISSING'}" for k, v in pk.items())
                + ("" if vision["ok"] else " — " + "; ".join(vision["problems"])))
            add("qc_alignment", "ok" if vision.get("alignment_possible") else "warn",   # readiness R2.7a enforces it
                f"weights {(d.get('weights') or {}).get('path') or 'not configured'}"
                + ("" if not vision["warnings"] else " — " + "; ".join(vision["warnings"])))
            if self.cfg.paths.kit_archive:
                arch = PackingKit.from_config(self.cfg).check_against_archive(self.cfg.paths.kit_archive)
                add("kit_archive", "ok" if arch["ok"] else "fail",
                    f"{arch['checked']} files compared with {arch['archive']}; mismatched {arch['mismatched'][:5]}, "
                    f"missing {arch['missing'][:5]}, extra {arch['extra'][:5]} {arch.get('error') or ''}".strip())
            else:
                add("kit_archive", "warn", "[paths] kit_archive not configured; R7.1 cannot be verified")
        except (PipelineError, OSError, ValueError) as exc:
            add("qc_python", "fail", str(exc))
        for key in ("staging_dir", "output_dir"):
            add(key, "ok", str(getattr(self.cfg.paths, key)))
        if run_kit_doctor and all(k in tools for k in ("ffmpeg", "ffprobe", "blender")):
            try:
                result = kit.run_doctor(blender=tools["blender"], ffmpeg=tools["ffmpeg"], ffprobe=tools["ffprobe"],
                                        timeout=timeout, runner=self.runner)
                add("kit_doctor", "ok" if result["ok"] else "warn",
                    f"exit {result['exit_code']}: {result['report']}")
            except PipelineError as exc:
                add("kit_doctor", "fail", str(exc))
        try:
            if check_lock:
                with self.store.lock():
                    active = self.store.active_task_id()
            else:
                active = self.store.active_task_id()
            add("tasks_dir", "ok", f"{self.cfg.paths.tasks_dir} (active task: {active or 'none'})")
        except PipelineError as exc:
            add("tasks_dir", "fail", str(exc))
        archive_ok = self.cfg.paths.archive_dir.anchor.lower() == self.cfg.paths.tasks_dir.anchor.lower()
        add("archive_dir", "ok" if archive_ok else "fail",
            f"{self.cfg.paths.archive_dir}" + ("" if archive_ok else " is on another drive than tasks_dir"))
        report = {"ok": all(c["status"] != "fail" for c in checks), "checks": checks}
        self._event("info", "doctor", command="doctor", ok=report["ok"],
                    failed=[c["name"] for c in checks if c["status"] == "fail"])
        return report
