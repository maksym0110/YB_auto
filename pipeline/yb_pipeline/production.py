"""Pipeline v0.2 production stages: scene import, render, actor mapping, pack, qc, release.

Every stage:
- takes the pipeline lock and loads the active task;
- re-hashes the artefact chain first (provenance.refresh) and saves any invalidation before it does anything else;
- works in a NEW folder under staging_dir (never reused, never deleted; failed runs are renamed *-FAILED);
- runs external programs only through proc.run_tool / BlenderAdapter with explicit executables;
- writes results into the task folder with no-overwrite copies, and records every run in state history and logs.
Nothing here uploads anything, edits the kit or changes a scene.
"""
from __future__ import annotations

import json
import os
import shutil
import time
import zipfile
from fractions import Fraction
from pathlib import Path

from . import __version__, media
from .actors import (CHARACTERS_SCHEMA, DISCOVER_CODE, KIT_EXPORT_WRAPPER, kit_actor_links, mapping_sha256,
                     new_mapping, parse_assignments, validate_links)
from .blender import BlenderAdapter
from .errors import ConfirmationRequired, PipelineError, StateError, ToolError, ValidationError
from .fsutil import (copy_new, copy_tree_verified, is_inside, make_read_only, move_new, read_json, sha256_file, stamp, unique_child,
                     utc_now, write_json_new)
from .packagecheck import check_package
from .packkit import PackingKit, parse_requirements, satisfies
from .proc import run_tool, tail
from .provenance import RENDER_SCHEMA, refresh, validate_render_manifest
from .readiness import (alignment_review_items, alignment_review_status, evaluate, load_qc_output, official_record,
                        rebuild_save_error, scan_scene_json)
from .state import add_history, advance_stage, record_error, stage_index

REWRITE_ATTEMPTS = 4           # kit rewrite() retried only on WinError 32 (file briefly held by a scanner)
REWRITE_RETRY_DELAY_S = 5
QC_SAVE_RETRY_DELAY_S = 5
SCRIPTS = Path(__file__).resolve().parent / "blender_scripts"
ENV_REQUIRED = ("packing_kit", "kit_python_packages", "kit_qc_ffmpeg_compat", "kit_tool_resolution", "blender",
                "ffmpeg", "ffprobe")
QC_PROBE = (
    "import json, sys\n"
    "from importlib import metadata\n"
    "def v(n):\n"
    "    try:\n"
    "        return metadata.version(n)\n"
    "    except metadata.PackageNotFoundError:\n"
    "        return None\n"
    "print(json.dumps({'python': sys.version.split()[0], 'executable': sys.executable,\n"
    "                  'packages': {n: v(n) for n in ('numpy', 'zstandard', 'torch', 'torchvision', 'pillow')}}))\n")
VISION_PINS = {"torch": [(">=", "2.3"), ("<", "3")], "torchvision": [(">=", "0.18"), ("<", "1")],
               "pillow": [(">=", "10"), ("<", "14")]}


def write_log(path: Path, run, *, extra: str = "") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8", newline="\n") as fh:
        fh.write("argv: " + json.dumps([str(a) for a in run.argv], ensure_ascii=False) +
                 f"\nexit: {run.returncode}\nduration_s: {run.duration_s:.2f}\n{extra}"
                 f"\n--- stdout ---\n{run.stdout}\n--- stderr ---\n{run.stderr}")
    return path


def last_json_line(text: str):
    for line in reversed((text or "").splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except ValueError:
                continue
    return None


class Production:
    def __init__(self, pipeline):
        self.p = pipeline
        self.cfg = pipeline.cfg
        self.store = pipeline.store
        self.runner = pipeline.runner
        self.sleep = time.sleep          # injectable for tests (rewrite retry back-off)

    # ------------------------------------------------------------ shared helpers

    def _load(self, command: str):
        """Active task with freshness re-checked; invalidations are saved immediately."""
        task_id, state, task_dir = self.p._active()
        changes = refresh(state, task_dir, **self.freshness_inputs(state))
        if changes:
            add_history(state, "invalidated", command=command, changes=changes)
            self.store.save(state)
            self.p._event("warning", "invalidated", "; ".join(changes), command=command, task_id=task_id)
        return task_id, state, task_dir

    def freshness_inputs(self, state: dict) -> dict:
        """Current base model / spec hashes (only while a valid build exists) and current video-analysis inputs
        (only while valid observations exist); nothing is hashed for records that cannot go stale."""
        out = {}
        build = state.get("build")
        if build and build.get("status") == "valid":
            cm, spec = self.cfg.paths.character_model, self.cfg.base_model_spec()
            out.update(model_sha256=sha256_file(cm) if cm and cm.is_file() else "missing",
                       spec_sha256=sha256_file(spec) if spec.is_file() else "missing")
        vision = state.get("vision")
        if vision and vision.get("status") == "valid":
            from .vision import current_inputs
            out["vision_inputs"] = current_inputs(self.cfg)
        recon = state.get("reconstruction")
        if recon and recon.get("status") == "valid":
            from .reconstruct import current_inputs as recon_current
            out["recon_inputs"] = recon_current(self.cfg)
        return out

    def _staging(self, task_id: str, kind: str) -> Path:
        root = self.cfg.paths.staging_dir
        root.mkdir(parents=True, exist_ok=True)
        folder = unique_child(root, f"{task_id}-{kind}-{stamp()}")
        folder.mkdir()
        (folder / "logs").mkdir()
        return folder

    def _fail_staging(self, folder: Path) -> Path | None:
        try:
            return move_new(folder, unique_child(folder.parent, folder.name + "-FAILED"))
        except PipelineError:
            return None

    def _blender(self) -> BlenderAdapter:
        b = self.cfg.blender
        return BlenderAdapter(self.cfg.resolve_tool("blender"), timeout_s=b.timeout_s, factory_startup=True,
                              disable_autoexec=True, expected_version=b.expected_version, runner=self.runner)

    def _require_blend(self, state: dict, task_dir: Path) -> tuple[dict, Path]:
        wb = state.get("working_blend")
        if not wb:
            raise StateError("No working .blend registered; run: yb scene import <file.blend>")
        if wb.get("modified"):
            raise StateError("The registered working .blend was modified in place; import the scene again")
        if wb.get("stale"):
            raise StateError(f"The working .blend is stale ({wb.get('stale_reason')}); build or import it again",
                             code="working_blend_stale")
        path = task_dir / wb["path"]
        if sha256_file(path) != wb["sha256"]:
            raise StateError("The working .blend changed since it was registered", code="working_blend_modified")
        return wb, path

    def _copy_blend(self, src: Path, dst_dir: Path, task_id: str, want_sha: str) -> Path:
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / f"{task_id}.blend"
        if copy_new(src, dst) != want_sha:
            raise ValidationError("The working .blend changed while it was being staged")
        return dst

    def kit(self, *, qc: bool = False) -> PackingKit:
        return PackingKit.from_config(self.cfg, python=self.cfg.qc_python() if qc else None)

    def environment_check(self, *, for_qc: bool = False) -> dict:
        """R1.1 (refuse when any required doctor check is not OK) plus the QC/vision interpreter for `qc`."""
        report = self.p.doctor(run_kit_doctor=False, check_lock=False)
        problems = [f"{c['name']}: {c['detail']}" for c in report["checks"]
                    if c["name"] in ENV_REQUIRED and c["status"] != "ok"]
        names = {c["name"] for c in report["checks"]}
        problems += [f"{n}: check did not run" for n in ENV_REQUIRED if n not in names]
        vision = None
        if for_qc:
            vision = self.vision_check()
            problems += [f"qc_python: {x}" for x in vision["problems"]]
        return {"ok": not problems, "problems": problems, "vision": vision}

    def vision_check(self) -> dict:
        """QC interpreter: kit pins (numpy, zstandard) and, when alignment is required, the vision pins and the
        configured weights file. Problems here do not stop QC from running; they make readiness fail (R2.7a)."""
        problems, warnings, data = [], [], {}
        try:
            py = self.cfg.qc_python()
            run = run_tool([py, "-I", "-c", QC_PROBE], timeout=120, runner=self.runner)
            data = json.loads(run.stdout.strip().splitlines()[-1])
        except (PipelineError, ValueError, IndexError) as exc:
            return {"ok": False, "problems": [f"cannot probe the QC interpreter: {exc}"], "warnings": [], "data": {}}
        kit_pins = parse_requirements((self.cfg.paths.packing_kit / self.cfg.kit.requirements).read_text(encoding="utf-8-sig"))
        pk = data.get("packages") or {}
        for name in ("numpy", "zstandard"):
            if not satisfies(pk.get(name), kit_pins.get(name, [])):
                problems.append(f"{name} {pk.get(name)} outside the kit pin")
        series = ".".join(str(data.get("python", "")).split(".")[:2])
        if self.cfg.kit.python_series and series != self.cfg.kit.python_series:
            problems.append(f"Python {data.get('python')} is not {self.cfg.kit.python_series}")
        weights = self.cfg.vision_weights()
        data["weights"] = None
        vision_missing = [n for n, spec in VISION_PINS.items() if not satisfies(pk.get(n), spec)]
        if vision_missing:
            warnings.append(f"vision packages missing or outside requirements-vision.txt: {vision_missing}")
        if not weights or not weights.is_file():
            warnings.append(f"vision weights not configured or missing ({weights})")
        else:
            digest = sha256_file(weights)
            data["weights"] = {"path": str(weights), "sha256": digest}
            if self.cfg.qc.vision_weights_sha256 and digest != self.cfg.qc.vision_weights_sha256:
                problems.append("vision weights SHA-256 differs from [qc] vision_weights_sha256")
        return {"ok": not problems, "problems": problems, "warnings": warnings, "data": data,
                "alignment_possible": not vision_missing and data["weights"] is not None and not problems}

    def fingerprint(self, *, vision: dict | None = None) -> dict:
        """R1.3 environment fingerprint."""
        tools = {n: self.cfg.resolve_tool(n) for n in ("ffmpeg", "ffprobe", "blender")}
        kit = self.kit()
        deps = kit.check_python_dependencies(runner=self.runner)
        install = kit.check_installation()
        fp = {"kit_python": {"executable": deps.get("executable"), "python": deps.get("python"),
                             "packages": deps.get("packages")},
              "tools": {n: {"path": str(p), "sha256": sha256_file(p)} for n, p in tools.items()},
              "ffmpeg_version": media.tool_version(tools["ffmpeg"], runner=self.runner),
              "blender_version": self._blender().version(),
              "kit": {"qc_version": install.get("qc_version"), "adapter_ok": install.get("adapter_ok"),
                      "provenance_ok": install.get("ok")}}
        if vision is not None:
            fp["qc_python"] = {k: (vision.get("data") or {}).get(k) for k in ("executable", "python", "packages", "weights")}
        return fp

    def kit_integrity(self) -> dict:
        kit = self.kit()
        install = kit.check_installation()
        problems = [] if install["ok"] else [f"provenance check failed: missing {install['missing']}, "
                                             f"mismatched {install['vendor_mismatched']}"]
        archive = None
        if self.cfg.paths.kit_archive:
            archive = kit.check_against_archive(self.cfg.paths.kit_archive)
            if not archive["ok"]:
                problems.append(f"kit differs from {archive['archive']}: mismatched {archive['mismatched'][:5]}, "
                                f"missing {archive['missing'][:5]}, extra {archive['extra'][:5]}"
                                + (f", {archive.get('error')}" if archive.get("error") else ""))
        else:
            problems.append("[paths] kit_archive is not configured, so R7.1 cannot be verified")
        return {"ok": not problems, "problems": problems, "provenance": install, "archive": archive}

    # ------------------------------------------------------------ scene import

    def import_scene(self, blend: Path, *, note: str | None = None) -> dict:
        blend = Path(blend).expanduser().resolve()
        if not blend.is_file() or blend.suffix.lower() != ".blend":
            raise ValidationError(f"Not a .blend file: {blend}")
        with self.store.lock():
            task_id, state, task_dir = self._load("scene_import")
            if stage_index(state["stage"]) < stage_index("analyzed") or not state.get("video"):
                raise StateError("Analyse the source first (yb analyze): the scene is checked against it")
            if is_inside(task_dir, blend):
                raise ValidationError("Import from your project file, not from a file inside the task folder")
            before = sha256_file(blend)
            previous = state.get("working_blend")
            compat, changes = self.register_scene(state, task_dir, task_id, blend, before, note=note,
                                                  origin={"kind": "import"})
            if state.get("build") and state["build"].get("status") == "valid":
                changes += refresh(state, task_dir)   # an imported scene supersedes the build
            add_history(state, "scene_imported", source=str(blend), sha256=before, compatible=compat["ok"],
                        replaced=(previous or {}).get("sha256"), invalidated=changes)
            self.store.save(state)
        self.p._event("info", "scene_imported", command="scene_import", task_id=task_id, sha256=before,
                      compatible=compat["ok"], problems=compat["problems"])
        return state

    def register_scene(self, state: dict, task_dir: Path, task_id: str, blend: Path, before: str, *,
                       note: str | None, origin: dict) -> tuple[dict, list[str]]:
        """The one way a .blend becomes the working scene (scene import and build): copied read-only into
        work/scene-<stamp>/, inspected by inspect_scene.py on that copy, checked against the analysed source.
        Caller holds the lock and saves the state."""
        folder = unique_child(task_dir / "work", f"scene-{stamp()}")
        copy = self._copy_blend(blend, folder, task_id, before)
        make_read_only(copy)
        info_path = folder / "inspection.json"
        result = self._blender().run_script(SCRIPTS / "inspect_scene.py", blend=copy,
                                            script_args=["--out", info_path] + (["--scene", self.cfg.render.scene]
                                                                               if self.cfg.render.scene else []),
                                            log_path=folder / "inspect.log")
        if sha256_file(blend) != before:
            raise ValidationError("The project file changed during import; import again", code="input_changed")
        info = read_json(info_path)
        compat = self.scene_compatibility(info, state["video"])
        previous = state.get("working_blend")
        state["working_blend"] = {
            "path": copy.relative_to(task_dir).as_posix(), "sha256": before, "size": copy.stat().st_size,
            "imported_from": str(blend), "imported_at": utc_now(), "note": note,
            "version": (previous or {}).get("version", 0) + 1, "modified": False, "origin": origin["kind"],
            **({"build_id": origin["build_id"]} if origin.get("build_id") else {}),
            "inspection": info_path.relative_to(task_dir).as_posix(),
            "scene": (info.get("scene") or {}).get("name"), "blender_version": info.get("blender_version"),
            "compatibility": compat, "inspect_seconds": round(result.duration_s, 2)}
        changes = refresh(state, task_dir)
        advance_stage(state, "built")
        return compat, changes

    @staticmethod
    def scene_compatibility(info: dict, video: dict) -> dict:
        """What the kit and QC need the scene to match exactly (run.py:623-633) plus render prerequisites."""
        problems = []
        scene = info.get("scene")
        if not scene:
            problems.append(f"no scene selected: {len(info.get('scenes') or [])} scenes; set [render] scene")
            return {"ok": False, "problems": problems}
        fps = Fraction(scene["fps"]) / Fraction(str(scene["fps_base"]))
        want = Fraction(video["fps_fraction"])
        checks = [("fps", fps.limit_denominator(100000) == want, f"{fps} vs source {want}"),
                  ("frames", scene["frames"] == video["frame_count"], f"{scene['frames']} vs source {video['frame_count']}"),
                  ("resolution", scene["output_size"] == [video["width"], video["height"]],
                   f"{scene['output_size']} vs source {[video['width'], video['height']]}"),
                  ("frame_step", scene.get("frame_step", 1) == 1, f"frame_step {scene.get('frame_step')}"),
                  ("camera", bool(scene.get("camera")) and scene.get("camera_type") == "CAMERA", "no scene camera"),
                  ("pixel_aspect", scene["pixel_aspect"][0] == scene["pixel_aspect"][1] or not video.get("sar_is_square"),
                   f"pixel aspect {scene['pixel_aspect']} vs square source pixels"),
                  ("external_files", not info.get("missing_refs"), f"missing files {info.get('missing_refs')}")]
        problems += [f"{name}: {detail}" for name, ok, detail in checks if not ok]
        return {"ok": not problems, "problems": problems}

    # ------------------------------------------------------------ render

    def render(self) -> dict:
        with self.store.lock():
            task_id, state, task_dir = self._load("render")
            wb, blend = self._require_blend(state, task_dir)
            if not wb["compatibility"]["ok"]:
                raise ValidationError("The scene does not match the source: " + "; ".join(wb["compatibility"]["problems"]))
            source = self.p._verify_source(state, task_dir)
            blender, ffmpeg, ffprobe = (self.cfg.resolve_tool(n) for n in ("blender", "ffmpeg", "ffprobe"))
            adapter = self._blender()
            version = adapter.check_version()
            if not version["exact_match"]:
                raise ToolError(f"Blender {version['actual']} is not the required {version['expected']}")
            staging = self._staging(task_id, "render")
            try:
                manifest = self._render_in(staging, task_id, state, task_dir, wb, blend, source, adapter,
                                           blender, ffmpeg, ffprobe, version["actual"])
            except BaseException as exc:
                failed = self._fail_staging(staging)
                code = exc.code if isinstance(exc, PipelineError) else type(exc).__name__
                record_error(state, "render", code, str(exc) or code, {"staging": str(failed or staging)})
                add_history(state, "render_failed", staging=str(failed or staging), error=str(exc)[:300])
                self.store.save(state)
                raise
            out_dir = unique_child(task_dir / "render", stamp())
            out_dir.mkdir(parents=True)
            video = move_new(staging / "white_model.mp4", out_dir / "white_model.mp4")
            make_read_only(video)
            manifest["output"]["path"] = video.relative_to(task_dir).as_posix()
            if sha256_file(video) != manifest["output"]["sha256"]:
                raise ValidationError("The rendered video changed while it was moved")
            mpath = write_json_new(out_dir / "render_manifest.json", manifest)
            write_json_new(staging / "render_manifest.json", manifest)
            make_read_only(mpath)
            state["render"] = {"status": "valid", "output": manifest["output"]["path"],
                               "output_sha256": manifest["output"]["sha256"],
                               "video_packet_sha256": manifest["output"]["video_packet_sha256"],
                               "manifest": mpath.relative_to(task_dir).as_posix(), "manifest_sha256": sha256_file(mpath),
                               "blend_sha256": wb["sha256"], "rendered_at": manifest["created_at"],
                               "staging": str(staging), "matches_source": manifest["checks"]["ok"]}
            refresh(state, task_dir)
            advance_stage(state, "rendered")
            add_history(state, "rendered", output=state["render"]["output"], sha256=state["render"]["output_sha256"],
                        seconds=manifest["render"]["duration_s"])
            self.store.save(state)
        self.p._event("info", "rendered", command="render", task_id=task_id, output=state["render"]["output"])
        return state

    def _render_in(self, staging, task_id, state, task_dir, wb, blend, source, adapter, blender, ffmpeg, ffprobe,
                   blender_version) -> dict:
        copy = self._copy_blend(blend, staging / "input", task_id, wb["sha256"])
        frames, info_path = staging / "frames", staging / "render-info.json"
        args = ["--out", frames, "--info", info_path]
        if self.cfg.render.scene:
            args += ["--scene", self.cfg.render.scene]
        if self.cfg.render.threads:
            args += ["--threads", self.cfg.render.threads]
        result = adapter.run_script(SCRIPTS / "render_frames.py", blend=copy, script_args=args,
                                    log_path=staging / "logs" / "render-blender.log", timeout=self.cfg.render.timeout_s)
        info = read_json(info_path)
        if sha256_file(copy) != wb["sha256"] or sha256_file(blend) != wb["sha256"]:
            raise ValidationError("A .blend changed during the render", code="working_blend_modified")
        start, end = info["frame_start"], info["frame_end"]
        expected = [frames / f"frame-{n:04d}.png" for n in range(start, end + 1)]
        missing = [p.name for p in expected if not p.is_file()]
        produced = sorted(frames.glob("frame-*.png"))
        if missing or len(produced) != len(expected):
            raise ToolError(f"Render incomplete: {len(produced)} frames written, {len(expected)} expected; "
                            f"missing {missing[:5]}", code="render_incomplete")
        video = state["video"]
        fps = (Fraction(info["fps"]) / Fraction(str(info["fps_base"]))).limit_denominator(100000)
        sar = media._ratio(video.get("sample_aspect_ratio")) or Fraction(1)

        out = staging / "white_model.mp4"
        argv = media.encode_white_command(ffmpeg, frames, out, fps=fps, frame_start=start, frames=len(expected), sar=sar)
        enc = run_tool(argv, timeout=self.cfg.render.timeout_s, check=False, runner=self.runner)
        write_log(staging / "logs" / "encode-ffmpeg.log", enc)
        if enc.returncode != 0:
            raise ToolError(f"ffmpeg encode failed (exit {enc.returncode}): {tail(enc.stderr, 400)}")
        summary = media.summarize(media.probe(ffprobe, out, count_frames=True, timeout=self.cfg.tools.timeout_s,
                                              runner=self.runner))
        match = media.source_match(video, summary["video"])
        if not match["ok"]:
            raise ValidationError("The rendered video does not match the source: " +
                                  json.dumps({k: v for k, v in match["checks"].items() if not v["ok"]}),
                                  code="render_mismatch")
        cm = self.cfg.paths.character_model
        manifest = {
            "schema": RENDER_SCHEMA, "task_id": task_id, "created_at": utc_now(), "pipeline_version": __version__,
            "working_blend": {"path": wb["path"], "sha256": wb["sha256"], "size": wb["size"],
                              "imported_from": wb.get("imported_from"), "staging_copy": str(copy)},
            "source_video": {"path": state["source_video"]["path"], "sha256": state["source_video"]["sha256"]},
            "character_model": ({"path": str(cm), "sha256": sha256_file(cm)} if cm and cm.is_file() else
                                {"path": str(cm) if cm else None, "sha256": None,
                                 "note": "not configured" if not cm else "file missing"}),
            "blender": {"path": str(blender), "version": blender_version, "version_in_render": info.get("blender_version"),
                        "sha256": sha256_file(blender)},
            "ffmpeg": {"path": str(ffmpeg), "version": media.tool_version(ffmpeg, runner=self.runner),
                       "sha256": sha256_file(ffmpeg)},
            "scene": {k: info.get(k) for k in ("scene", "engine", "resolution", "output_size", "pixel_aspect", "fps",
                                                "fps_base", "frame_start", "frame_end", "frame_step", "camera",
                                                "color_mode", "color_depth", "view_transform", "film_transparent",
                                                "use_stamp", "threads_mode", "threads")},
            "render": {"argv": result.argv, "exit_code": result.returncode, "duration_s": round(result.duration_s, 2),
                       "log": "logs/render-blender.log", "flags": ["--background", "--factory-startup",
                                                                 "--disable-autoexec"],
                       "settings_changed": ["render.filepath", "image_settings.file_format=PNG"] +
                                           (["threads"] if self.cfg.render.threads else [])},
            "encode": {"argv": [str(a) for a in argv], "exit_code": enc.returncode,
                       "duration_s": round(enc.duration_s, 2), "log": "logs/encode-ffmpeg.log",
                       "settings": "kit run.py step 06: libx264 crf 18 yuv420p, constant rate, setsar"},
            "frames": {"count": len(expected), "first": start, "last": end, "pattern": "frame-%04d.png",
                       "staging_dir": str(frames)},
            "output": {"sha256": sha256_file(out), "size": out.stat().st_size,
                       "video_packet_sha256": media.video_packet_sha256(ffmpeg, out, timeout=self.cfg.tools.timeout_s,
                                                                        runner=self.runner),
                       "video": summary["video"]},
            "checks": match,
            "staging": str(staging),
        }
        problems = validate_render_manifest({**manifest, "output": {**manifest["output"], "path": "pending"}})
        if problems:
            raise ValidationError(f"Render manifest incomplete: {problems}")
        return manifest

    def verify_render(self, state: dict, task_dir: Path) -> dict:
        """Re-check the current render against its manifest and the working .blend (used by pack and qc)."""
        r = state.get("render")
        if not r or r.get("status") != "valid":
            return {"ok": False, "problems": [f"render status {(r or {}).get('status')}"]}
        problems = []
        mpath = task_dir / r["manifest"]
        if not mpath.is_file() or sha256_file(mpath) != r["manifest_sha256"]:
            problems.append("render manifest missing or modified")
            return {"ok": False, "problems": problems}
        manifest = read_json(mpath)
        problems += validate_render_manifest(manifest)
        if manifest["working_blend"]["sha256"] != (state.get("working_blend") or {}).get("sha256"):
            problems.append("rendered from another .blend (R5.2)")
        if manifest["source_video"]["sha256"] != state["source_video"]["sha256"]:
            problems.append("rendered for another source video")
        if sha256_file(task_dir / r["output"]) != manifest["output"]["sha256"]:
            problems.append("rendered video modified")
        return {"ok": not problems, "problems": problems, "manifest": manifest}

    # ------------------------------------------------------------ actors

    def discover_characters(self) -> dict:
        with self.store.lock():
            task_id, state, task_dir = self._load("actors_discover")
            wb, blend = self._require_blend(state, task_dir)
            staging = self._staging(task_id, "actors")
            try:
                record = self._discover_in(staging, task_id, blend, wb["sha256"])
            except BaseException:
                self._fail_staging(staging)
                raise
            out = unique_child(task_dir / "actors", f"characters-{stamp()}.json")
            out.parent.mkdir(parents=True, exist_ok=True)
            write_json_new(out, record)
            mapping = state.get("actor_mapping")
            chars = sorted(record["characters"])
            if mapping is None:
                mapping = {"status": "proposed", "links": {}, "sha256": mapping_sha256({}), "confirmed_by": None}
            elif mapping.get("status") == "confirmed" and sorted(mapping["links"]) != chars:
                mapping["status"] = "stale"
                mapping["stale_reason"] = "the scene's characters changed"
            mapping["discovered"] = {"path": out.relative_to(task_dir).as_posix(), "characters": chars,
                                     "blend_sha256": wb["sha256"], "detail": record["characters"]}
            state["actor_mapping"] = mapping
            refresh(state, task_dir)
            add_history(state, "characters_discovered", characters=chars)
            self.store.save(state)
        return state

    def _discover_in(self, staging: Path, task_id: str, blend: Path, blend_sha: str) -> dict:
        copy = self._copy_blend(blend, staging / "input", task_id, blend_sha)
        scene_json = staging / "scene.json"
        kit = self.kit()
        argv = self.export_command(copy, scene_json)
        run = run_tool(argv, timeout=self.cfg.blender.timeout_s, check=False, env=kit.environment(), runner=self.runner)
        write_log(staging / "logs" / "kit-export.log", run)
        if run.returncode != 0 or not scene_json.is_file():
            raise ToolError(f"The kit's scene export failed (exit {run.returncode}); see {staging / 'logs'}")
        if sha256_file(copy) != blend_sha:
            raise ValidationError("The staged .blend changed during export")
        found = self.characters_of(scene_json, staging / "logs" / "kit-characters.log")
        return {"schema": CHARACTERS_SCHEMA, "task_id": task_id, "created_at": utc_now(),
                "method": "kit blender_ops.py export + vendored qc.scenedoc.characters()", "blend_sha256": blend_sha,
                "scene_json_sha256": sha256_file(scene_json), "scene": found["scene"],
                "characters": found["characters"], "staging": str(staging)}

    def export_command(self, blend: Path, out: Path) -> list:
        return self.kit_ops_command(blend, "export", out)

    def kit_ops_command(self, blend: Path, command: str, out: Path) -> list:
        """The kit's blender_ops.py `export` (scene.json) or `inspect` (incl. the codec audit) on a staged copy."""
        if command not in ("export", "inspect"):
            raise ValueError(command)
        kit = self.kit()
        ops = kit.path("white-model-reference-pack/scripts/blender_ops.py")
        argv = [self.cfg.resolve_tool("blender"), "--background", "--factory-startup", "--disable-autoexec",
                "--python-exit-code", "1", blend, "--python-expr", KIT_EXPORT_WRAPPER, "--", ops,
                self.cfg.kit_pycache_prefix(), command, "--out", out]
        if self.cfg.render.scene:
            argv += ["--scene", self.cfg.render.scene]
        return argv

    def characters_of(self, scene_json: Path, log: Path) -> dict:
        kit = self.kit()
        vendor = kit.path("white-model-script-qc/scripts/vendor")
        run = run_tool([kit.python, "-c", DISCOVER_CODE, vendor, scene_json], timeout=300, check=False,
                       env=kit.environment(), runner=self.runner)
        write_log(log, run)
        data = last_json_line(run.stdout)
        if run.returncode != 0 or not isinstance(data, dict):
            raise ToolError(f"Character discovery failed (exit {run.returncode}): {tail(run.stderr, 300)}")
        return data

    def set_actors(self, assignments: list[str], *, entered_by: str | None = None) -> dict:
        links = parse_assignments(assignments)
        with self.store.lock():
            task_id, state, task_dir = self._load("actors_set")
            wb, _ = self._require_blend(state, task_dir)
            mapping = state.get("actor_mapping") or {}
            disc = mapping.get("discovered")
            if not disc or disc.get("blend_sha256") != wb["sha256"]:
                raise StateError("Discover the current scene's characters first: yb actors discover")
            record = new_mapping(task_id, links, {"blend_sha256": disc["blend_sha256"], "characters": disc["characters"],
                                                  "method": "yb actors discover"}, entered_by=entered_by)
            record["problems"] = validate_links(record["links"], {c: True for c in disc["characters"]})
            (task_dir / "actors").mkdir(exist_ok=True)
            path = unique_child(task_dir / "actors", f"mapping-{stamp()}.json")
            write_json_new(path, record)
            state["actor_mapping"] = {"status": "proposed", "links": record["links"], "sha256": record["sha256"],
                                      "file": path.relative_to(task_dir).as_posix(), "entered_by": entered_by,
                                      "entered_at": record["created_at"], "problems": record["problems"],
                                      "confirmed_by": None, "confirmed_at": None, "discovered": disc}
            refresh(state, task_dir)
            add_history(state, "actor_mapping_proposed", characters=sorted(links), problems=record["problems"])
            self.store.save(state)
        return state

    def confirm_actors(self, *, confirm: str | None, by: str | None) -> dict:
        with self.store.lock():
            task_id, state, task_dir = self._load("actors_confirm")
            wb, _ = self._require_blend(state, task_dir)
            mapping = state.get("actor_mapping") or {}
            if mapping.get("status") != "proposed":
                raise StateError(f"No proposed mapping to confirm (status {mapping.get('status')}); use yb actors set")
            disc = mapping.get("discovered") or {}
            if disc.get("blend_sha256") != wb["sha256"]:
                raise StateError("The mapping was made for another version of the scene; discover and set it again")
            problems = validate_links(mapping["links"], {c: True for c in disc.get("characters", [])})
            if problems:
                raise ValidationError("The mapping cannot be confirmed: " + "; ".join(problems))
            if not by or not by.strip():
                raise ConfirmationRequired("Name who confirms the mapping: --by NAME")
            if confirm != task_id:
                raise ConfirmationRequired("Confirming the actor mapping:\n" + "\n".join(
                    f"  {k} -> {v}" for k, v in mapping["links"].items()) + f"\nConfirm with: --confirm {task_id}")
            mapping.update(status="confirmed", confirmed_by=by.strip(), confirmed_at=utc_now(), problems=[])
            (task_dir / "actors").mkdir(exist_ok=True)
            path = unique_child(task_dir / "actors", f"mapping-confirmed-{stamp()}.json")
            write_json_new(path, {"schema": "yb.actor-mapping/1", "task_id": task_id, "status": "confirmed",
                                  "links": mapping["links"], "sha256": mapping["sha256"],
                                  "confirmed_by": mapping["confirmed_by"], "confirmed_at": mapping["confirmed_at"],
                                  "characters_source": disc, "kit_serialization": {"actor_links": mapping["links"]}})
            mapping["confirmed_file"] = path.relative_to(task_dir).as_posix()
            refresh(state, task_dir)
            add_history(state, "actor_mapping_confirmed", by=mapping["confirmed_by"], characters=sorted(mapping["links"]))
            self.store.save(state)
        return state

    # ------------------------------------------------------------ pack

    def pack(self) -> dict:
        with self.store.lock():
            task_id, state, task_dir = self._load("pack")
            wb, blend = self._require_blend(state, task_dir)
            source = self.p._verify_source(state, task_dir)
            rv = self.verify_render(state, task_dir)
            if not rv["ok"]:
                raise StateError("No valid render for the current scene: " + "; ".join(rv["problems"]) + " (yb render)")
            mapping = state.get("actor_mapping") or {}
            links = kit_actor_links(mapping)
            env = self.environment_check()
            if not env["ok"]:
                raise ToolError("Environment checks failed (R1.1): " + "; ".join(env["problems"]), code="environment")
            integrity = self.kit_integrity()
            if not integrity["ok"]:
                raise ToolError("Kit integrity failed (R7.1): " + "; ".join(integrity["problems"]), code="kit_integrity")
            staging = self._staging(task_id, "pack")
            try:
                record = self._pack_in(staging, task_id, state, task_dir, wb, blend, source, links, mapping)
            except BaseException as exc:
                failed = self._fail_staging(staging)
                code = exc.code if isinstance(exc, PipelineError) else type(exc).__name__
                record_error(state, "pack", code, str(exc) or code, {"staging": str(failed or staging)})
                add_history(state, "pack_failed", staging=str(failed or staging), error=str(exc)[:300])
                self.store.save(state)
                raise
            state["output_package"] = record
            for key in ("official_qc", "readiness"):
                if state.get(key):
                    state[key]["status"] = "stale"
                    state[key]["stale_reason"] = "a new package was made"
            if state.get("readiness"):
                state["readiness"]["ready"] = False
            if state["qc"]["status"] != "not_run":
                state["qc"]["status"] = "stale"
            refresh(state, task_dir)
            if record["status"] == "valid":
                advance_stage(state, "packed")
            add_history(state, "packed", path=record["path"], sha256=record["sha256"], ok=record["status"] == "valid",
                        problems=record["check"]["problems"])
            self.store.save(state)
        self.p._event("info", "packed", command="pack", task_id=task_id, ok=record["status"] == "valid")
        if record["status"] != "valid":
            raise ValidationError("The package failed validation and was not accepted: " +
                                  "; ".join(record["check"]["problems"]), code="invalid_package")
        return state

    def _pack_in(self, staging, task_id, state, task_dir, wb, blend, source, links, mapping) -> dict:
        kit = self.kit()
        tools = {n: self.cfg.resolve_tool(n) for n in ("blender", "ffmpeg", "ffprobe")}
        copy = self._copy_blend(blend, staging / "input", task_id, wb["sha256"])
        white = task_dir / state["render"]["output"]
        for p in (source, white):
            if not is_inside(task_dir, p):
                raise ValidationError(f"Pack input outside the task folder (R4.1): {p}")
        kit_out = staging / "kit-out"
        argv = kit.pack_command(blend=copy, source=source, task_id=task_id, out_dir=kit_out, blender=tools["blender"],
                                ffmpeg=tools["ffmpeg"], ffprobe=tools["ffprobe"], white_model=white,
                                scene=self.cfg.render.scene or None, timeout_s=self.cfg.pack.timeout_s)
        run = run_tool(argv, timeout=self.cfg.pack.timeout_s + 300, check=False, env=kit.environment(), runner=self.runner)
        write_log(staging / "logs" / "kit-pack.log", run)
        runs = sorted(kit_out.glob("run-*/result.json"))
        if len(runs) != 1:
            raise ToolError(f"Kit pack wrote {len(runs)} result files (exit {run.returncode}); see {staging}")
        result = read_json(runs[0])
        if run.returncode != 0 or not result.get("packaged") or result.get("status") != "packaged":
            raise ToolError(f"Kit pack failed: {result.get('status')}: {result.get('reasons')}", code="kit_pack_failed")
        if (result.get("inputs") or {}).get("white_model", {}).get("sha256") != state["render"]["output_sha256"]:
            raise ValidationError("The kit did not use the verified render as the white model", code="render_not_used")
        if any("渲染" in str(x) for x in result.get("repairs") or []):
            raise ValidationError(f"The kit re-rendered the white model (R5.4): {result.get('repairs')}",
                                  code="kit_rerendered")
        ver = run_tool([kit.python, kit.path(kit.pack_entry), "verify", runs[0].parent], timeout=600, check=False,
                       env=kit.environment(), runner=self.runner)
        write_log(staging / "logs" / "kit-verify.log", ver)
        if ver.returncode != 0:
            raise ToolError(f"Kit verify failed (exit {ver.returncode}): {tail(ver.stdout + ver.stderr, 300)}")
        kit_zip = Path(result["package"]["path"])
        if sha256_file(kit_zip) != result["package"]["sha256"]:
            raise ValidationError("The kit's package changed after packing")
        check_dir = staging / "check"
        check_dir.mkdir()
        with zipfile.ZipFile(kit_zip) as zf:
            scene_member = f"{task_id}/model_3d/reconstruction/scene.json"
            (check_dir / "scene.json").write_bytes(zf.read(scene_member))
        scene_doc = read_json(check_dir / "scene.json")
        found = self.characters_of(check_dir / "scene.json", staging / "logs" / "kit-characters.log")
        char_problems = validate_links(links, found["characters"])
        if char_problems:
            raise ValidationError("The confirmed actor mapping does not fit the packed scene: " + "; ".join(char_problems),
                                  code="actor_mapping_mismatch")
        links_file = staging / "actor_links.json"
        links_file.write_text(json.dumps(links, ensure_ascii=False), encoding="utf-8")
        final = self.kit_rewrite(kit, staging, kit_zip, links_file, task_id)
        expected_rs = kit.expected_reconstruct_sha256(runner=self.runner)
        check = check_package(final, task_id=task_id, source_sha256=state["source_video"]["sha256"],
                              blend_sha256=wb["sha256"], reconstruct_sha256=expected_rs, actor_links=links)
        with zipfile.ZipFile(final) as zf:
            (check_dir / "blendervid.mp4").write_bytes(zf.read("white_model/blendervid.mp4"))
        packets = media.video_packet_sha256(self.cfg.resolve_tool("ffmpeg"), check_dir / "blendervid.mp4",
                                            timeout=self.cfg.tools.timeout_s, runner=self.runner)
        white_match = packets == state["render"]["video_packet_sha256"]
        if not white_match:
            check["problems"].append("the packaged white model's video packets differ from the verified render")
        if scene_doc.get("source_blend_sha256") != wb["sha256"]:
            check["problems"].append("scene.json source_blend_sha256 differs from the working .blend (R5.3)")
        holds = scan_scene_json(scene_doc)
        check["ok"] = not check["problems"]
        out_dir = unique_child(task_dir / "output", stamp())
        out_dir.mkdir(parents=True)
        dest = out_dir / f"{task_id}.zip"
        digest = copy_new(final, dest)
        make_read_only(dest)
        report = {"schema": "yb.package-record/1", "task_id": task_id, "created_at": utc_now(),
                  "package": {"path": dest.relative_to(task_dir).as_posix(), "sha256": digest, "size": dest.stat().st_size},
                  "kit_result": str(runs[0]), "kit_package": {"path": str(kit_zip), "sha256": result["package"]["sha256"]},
                  "check": {"ok": check["ok"], "problems": check["problems"]}, "members": check["members"],
                  "white_model_packet_sha256": packets, "scene_holds": holds,
                  "logs": sorted(p.name for p in (staging / "logs").iterdir())}
        record_path = write_json_new(out_dir / "package_record.json", report)
        make_read_only(record_path)
        return {"status": "valid" if check["ok"] else "failed", "path": dest.relative_to(task_dir).as_posix(),
                "sha256": digest, "size": dest.stat().st_size, "created_at": report["created_at"],
                "blend_sha256": wb["sha256"], "render_output_sha256": state["render"]["output_sha256"],
                "mapping_sha256": mapping["sha256"], "reconstruct_sha256": expected_rs,
                "scene_json_source_blend_sha256": scene_doc.get("source_blend_sha256"), "scene_holds": holds,
                "white_packets_match": white_match, "check": {"ok": check["ok"], "problems": check["problems"]},
                "record": record_path.relative_to(task_dir).as_posix(), "record_sha256": sha256_file(record_path),
                "staging": str(staging)}

    def kit_rewrite(self, kit, staging: Path, kit_zip: Path, links_file: Path, task_id: str) -> Path:
        """The kit's rewrite() (actor links into meta.json). It ends with os.replace(.part -> .zip); on Windows a
        scanner (Defender, indexer) can hold the freshly closed .part for a moment: WinError 32. Only that error is
        retried, each attempt in a new folder (nothing overwritten, every attempt's log kept). Security software is
        left as it is: no exclusions."""
        for attempt in range(1, REWRITE_ATTEMPTS + 1):
            final_dir = staging / ("package" if attempt == 1 else f"package-{attempt}")
            final_dir.mkdir()
            final = final_dir / f"{task_id}.zip"
            rw = run_tool([kit.python, "-c", kit.rewrite_code(), kit.path(kit.make_package_entry), kit_zip, final,
                           links_file], timeout=1800, check=False, env=kit.environment(), runner=self.runner)
            write_log(staging / "logs" / f"kit-rewrite{'' if attempt == 1 else f'-{attempt}'}.log", rw)
            if rw.returncode == 0 and final.is_file():
                return final
            if "WinError 32" not in rw.stderr or attempt == REWRITE_ATTEMPTS:
                raise ToolError(f"The kit's rewrite() failed (exit {rw.returncode}, attempt {attempt}): "
                                f"{tail(rw.stderr, 300)}", code="kit_rewrite_failed")
            self.sleep(REWRITE_RETRY_DELAY_S * attempt)
        raise AssertionError("unreachable")

    # ------------------------------------------------------------ qc

    def qc(self) -> dict:
        with self.store.lock():
            task_id, state, task_dir = self._load("qc")
            pkg = state.get("output_package")
            if not pkg or pkg.get("status") != "valid":
                raise StateError(f"No valid package (status {(pkg or {}).get('status')}); run: yb pack")
            package = task_dir / pkg["path"]
            if sha256_file(package) != pkg["sha256"]:
                raise StateError("The package changed since it was made")
            if pkg.get("scene_holds"):
                raise ValidationError("scene.json carries code or files and is held for human review (R6.3): "
                                      + "; ".join(pkg["scene_holds"]), code="held_for_review")
            env = self.environment_check(for_qc=True)
            if not env["ok"]:
                raise ToolError("Environment checks failed (R1.1): " + "; ".join(env["problems"]), code="environment")
            integrity = self.kit_integrity()
            if not integrity["ok"]:
                raise ToolError("Kit integrity failed (R7.1): " + "; ".join(integrity["problems"]), code="kit_integrity")
            kit = self.kit(qc=True)
            approved = self.kit().expected_reconstruct_sha256(runner=self.runner)
            if approved != pkg.get("reconstruct_sha256"):
                raise ValidationError("The package's reconstruct.py is not the kit's own bundle (R6.1/R6.2)")
            fp_before = self.fingerprint(vision=env["vision"])
            tools = {n: self.cfg.resolve_tool(n) for n in ("blender", "ffmpeg", "ffprobe")}
            staging = self._staging(task_id, "qc")
            q = self.cfg.qc
            extra = {"VMP_QC_VISION_THREADS": str(q.vision_threads)}
            weights = (env["vision"]["data"] or {}).get("weights")
            if weights:
                extra.update(VMP_QC_PERSON_WEIGHTS=weights["path"], VMP_QC_PERSON_WEIGHTS_SHA256=weights["sha256"])

            remote = None
            if q.output_root:          # (R14) the official run writes on another drive; verified copy back
                remote = unique_child(Path(q.output_root), f"{task_id}-qc-{stamp()}")
                remote.mkdir(parents=True)

            def run_once(n: int):
                name = "qc-out" if n == 1 else f"qc-out-attempt{n}"
                out = staging / name
                run_dir = remote / name if remote is not None else out
                cmd = kit.qc_command(package_zip=package, out_dir=run_dir, blender=tools["blender"],
                                     ffmpeg=tools["ffmpeg"], ffprobe=tools["ffprobe"], approved_sha256=(approved,),
                                     clip_timeout_s=q.clip_timeout_s, native_timeout_s=q.native_timeout_s)
                done = run_tool(cmd, timeout=q.timeout_s, check=False, env=kit.environment(extra=extra),
                                runner=self.runner)
                write_log(staging / "logs" / ("kit-qc.log" if n == 1 else f"kit-qc-attempt{n}.log"), done)
                if remote is not None:
                    copied = copy_tree_verified(run_dir, out)
                    write_json_new(staging / f"{name}.copy.json", {"from": str(run_dir), "to": str(out),
                                                                   "files": copied, "verified": True})
                return out, cmd, done, load_qc_output(out)

            try:
                qc_out, argv, run, loaded, attempts = self.qc_attempts(run_once, q.save_error_retries)
            except BaseException as exc:
                failed = self._fail_staging(staging)
                record_error(state, "qc", getattr(exc, "code", type(exc).__name__), str(exc),
                             {"staging": str(failed or staging)})
                add_history(state, "qc_failed", staging=str(failed or staging), error=str(exc)[:300])
                self.store.save(state)
                raise
            official = official_record(loaded)
            fp_after = self.fingerprint(vision=self.vision_check())
            ctx = self._readiness_context(state, task_dir, pkg, tools, approved, argv, env, integrity, fp_before,
                                          fp_after)
            result = evaluate(loaded, ctx)
            folder = unique_child(task_dir / "qc", stamp())
            folder.mkdir(parents=True)
            self._preserve_official(loaded, folder / "official")
            readiness_report = {**result, "task_id": task_id, "evaluated_at": utc_now(),
                                "package": {"path": pkg["path"], "sha256": pkg["sha256"]},
                                "official_qc": official, "qc_exit_code": run.returncode, "qc_attempts": attempts,
                                "qc_argv": [str(a) for a in argv], "environment": fp_before,
                                "environment_after": fp_after, "vision": env["vision"],
                                "official_output": str(qc_out),
                                "official_output_original": str(remote / Path(qc_out).name) if remote is not None else None}
            write_json_new(folder / "readiness.json", readiness_report)
            state["official_qc"] = {"status": "valid", "kit": official, "package_sha256": pkg["sha256"],
                                    "approved_sha256": approved, "exit_code": run.returncode,
                                    "output": str(qc_out), "copy": (folder / "official").relative_to(task_dir).as_posix(),
                                    "attempts": attempts, "ran_at": utc_now()}
            state["readiness"] = {"status": "ready" if result["ready"] else "not_ready", "ready": result["ready"],
                                  "blockers": result["blockers"], "report": (folder / "readiness.json").relative_to(task_dir).as_posix(),
                                  "package_sha256": pkg["sha256"], "evaluated_at": readiness_report["evaluated_at"],
                                  "environment": fp_before}
            kit_status = official.get("status")
            state["qc"] = {"status": "passed" if kit_status == "passed" and result["ready"] else
                           ("failed" if kit_status == "failed" else "incomplete"),
                           "checked_at": utc_now(), "score": official.get("score"),
                           "report": (folder / "readiness.json").relative_to(task_dir).as_posix(),
                           "official_status": kit_status, "qc_version": official.get("qc_version")}
            advance_stage(state, "qc_checked")
            add_history(state, "qc_checked", official=kit_status, score=official.get("score"), ready=result["ready"],
                        blockers=[b["id"] for b in result["blockers"]], attempts=len(attempts))
            self.store.save(state)
        self.p._event("info", "qc_checked", command="qc", task_id=task_id, official=kit_status, ready=result["ready"])
        return state

    def qc_attempts(self, run_once, retries: int):
        """Run the official QC, and run it again (at most `retries` more times) only when its rebuild failed with
        Blender's save-rename error (readiness.rebuild_save_error). Each run is a complete official run into its own
        output folder; none is edited or removed, and all are listed in the result. The last run is the one that
        counts, whatever it says. `run_once(n)` returns (output folder, argv, ToolRun, loaded output)."""
        attempts = []
        for n in range(1, retries + 2):
            qc_out, argv, run, loaded = run_once(n)
            item = loaded.get("summary_item") or {}
            save_error = rebuild_save_error(loaded)
            attempts.append({"attempt": n, "output": str(qc_out), "exit_code": run.returncode,
                             "official_status": item.get("status"), "score": item.get("score"),
                             "rebuild_save_error": save_error})
            if not save_error or n > retries:
                break
            self.p._event("warning", "qc_repeated", "the kit's rebuild failed with Blender's save-rename error; "
                          f"running the official QC again (attempt {n + 1})", command="qc")
            self.sleep(QC_SAVE_RETRY_DELAY_S * n)
        return qc_out, argv, run, loaded, attempts

    def _readiness_context(self, state, task_dir, pkg, tools, approved, argv, env, integrity, fp_before, fp_after):
        rv = self.verify_render(state, task_dir)
        mapping = state.get("actor_mapping") or {}
        disc = (mapping.get("discovered") or {}).get("characters") or []
        problems = validate_links(mapping.get("links") or {}, {c: True for c in disc}) if mapping else ["no mapping"]
        package = task_dir / pkg["path"]
        check = check_package(package, task_id=state["task_id"], source_sha256=state["source_video"]["sha256"],
                              blend_sha256=state["working_blend"]["sha256"], reconstruct_sha256=approved,
                              actor_links=mapping.get("links") if mapping.get("status") == "confirmed" else None)
        if not pkg.get("white_packets_match"):
            check["problems"].append("white model packets not verified")
            check["ok"] = False
        return {"tools": {k: str(v) for k, v in tools.items()}, "approved_sha256": approved,
                "expected_reconstruct_sha256": pkg.get("reconstruct_sha256"), "qc_argv": [str(a) for a in argv],
                "require_alignment": self.cfg.qc.require_alignment,
                "environment_ok": env["ok"], "environment_problems": env["problems"],
                "environment_at_qc": _stable(fp_before), "environment_now": _stable(fp_after),
                "kit_integrity_ok": integrity["ok"], "kit_problems": integrity["problems"],
                "package": {"status": pkg.get("status"), "sha256": sha256_file(package), "check": check},
                "package_scene_holds": pkg.get("scene_holds"),
                "package_scene_blend_sha256": pkg.get("scene_json_source_blend_sha256"),
                "package_white_packets_match": pkg.get("white_packets_match"),
                "render": {"status": (state.get("render") or {}).get("status"), "manifest_ok": rv["ok"],
                           "matches_source": (state.get("render") or {}).get("matches_source"),
                           "blend_sha256": (state.get("render") or {}).get("blend_sha256")},
                "working_blend_sha256": state["working_blend"]["sha256"],
                "mapping": {"status": mapping.get("status"), "complete": bool(mapping) and not problems,
                            "problems": problems},
                "alignment_review": state.get("alignment_review")}

    @staticmethod
    def _preserve_official(loaded: dict, dest: Path) -> None:
        """Copy (never move or edit) the official report files: top-level files of the QC output folder and of the
        package's report folder. The full original output stays in staging."""
        dest.mkdir(parents=True)
        qc_out = Path(loaded["qc_out"])
        for src in sorted(p for p in qc_out.iterdir() if p.is_file()) if qc_out.is_dir() else []:
            copy_new(src, dest / src.name)
        rep = Path(loaded["report_dir"]) if loaded.get("report_dir") else None
        if rep and rep.is_dir():
            (dest / "report").mkdir()
            for src in sorted(p for p in rep.iterdir() if p.is_file()):
                copy_new(src, dest / "report" / src.name)

    # ------------------------------------------------------------ release

    # ------------------------------------------------------------ (v0.7 R14) single-frame alignment review

    def _stored_qc(self, state: dict, task_dir: Path) -> tuple[dict, dict]:
        oq, rd = state.get("official_qc") or {}, state.get("readiness") or {}
        pkg = state.get("output_package") or {}
        if oq.get("status") != "valid" or not rd.get("report"):
            raise StateError("No official QC result to review; run: yb qc")
        if not pkg.get("sha256") or oq.get("package_sha256") != pkg.get("sha256"):
            raise StateError("The package changed since its official QC; run: yb qc")
        stored = read_json(task_dir / rd["report"])
        loaded = load_qc_output(Path(stored["official_output"]))
        if not isinstance(loaded.get("raw"), dict):
            raise StateError(f"The official QC output is not readable: {stored['official_output']}")
        return stored, loaded

    def align_review(self, *, by: str | None, decision: str, reason: str | None, accept_low=(),
                     confirm: str | None = None) -> dict:
        """Record a named person's visual review of characters whose alignment the official QC could not conclude
        because they exist in a single-frame shot. Bound to the package SHA-256; the official result is unchanged.
        Then the readiness gate is evaluated again (no new official QC run)."""
        with self.store.lock():
            task_id, state, task_dir = self._load("align-review")
            if confirm != task_id:
                raise ValidationError(f"Pass --confirm {task_id} to record the review for this task")
            if not (by or "").strip() or not (reason or "").strip():
                raise ValidationError("--by NAME and --reason TEXT are required")
            if decision not in ("approve", "reject"):
                raise ValidationError("--decision must be approve or reject")
            stored, loaded = self._stored_qc(state, task_dir)
            items = alignment_review_items(loaded["raw"])
            if not items:
                raise ValidationError("The official QC has no inconclusive alignment to review")
            multi = sorted(r for r, it in items.items() if not it["single_frame"])
            if multi:
                raise ValidationError(f"Only genuinely single-frame shots can be reviewed; multi-frame: {multi}")
            low = {r for r, it in items.items() if it["mean_iou"] is None or it["mean_iou"] < 0.5}
            extra = set(accept_low) - set(items)
            if extra:
                raise ValidationError(f"--accept-low names characters that are not under review: {sorted(extra)}")
            review = {"reviewer": by.strip(), "decision": decision, "reason": reason.strip(), "reviewed_at": utc_now(),
                      "package_sha256": state["output_package"]["sha256"],
                      "official_output": stored["official_output"],
                      "characters": {r: {"mean_iou": it["mean_iou"], "scored_frames": it["scored_frames"],
                                         "frame": it["frame"], "accept_low_iou": r in set(accept_low)}
                                     for r, it in items.items()},
                      "not_accepted_low_iou": sorted(low - set(accept_low))}
            state["alignment_review"] = review
            add_history(state, "alignment_reviewed", reviewer=review["reviewer"], decision=decision,
                        characters=sorted(items), package_sha256=review["package_sha256"])
            self.store.save(state)
        return self.reevaluate()

    def reevaluate(self) -> dict:
        """Evaluate the readiness gate again on the stored official QC output (no new official run): fresh
        environment, kit and fingerprint checks; the environment at QC time is the stored one."""
        with self.store.lock():
            task_id, state, task_dir = self._load("qc")
            stored, loaded = self._stored_qc(state, task_dir)
            pkg = state["output_package"]
            env = self.environment_check(for_qc=True)
            integrity = self.kit_integrity()
            tools = {n: self.cfg.resolve_tool(n) for n in ("blender", "ffmpeg", "ffprobe")}
            fp_now = self.fingerprint(vision=env["vision"])
            ctx = self._readiness_context(state, task_dir, pkg, tools, state["official_qc"]["approved_sha256"],
                                          stored["qc_argv"], env, integrity, stored["environment"], fp_now)
            result = evaluate(loaded, ctx)
            folder = unique_child(task_dir / "qc", stamp() + "-reevaluated")
            folder.mkdir(parents=True)
            report = {**result, "task_id": task_id, "evaluated_at": utc_now(), "reevaluation_of": state["readiness"]["report"],
                      "package": {"path": pkg["path"], "sha256": pkg["sha256"]}, "official_qc": stored["official_qc"],
                      "qc_attempts": stored.get("qc_attempts"), "qc_argv": stored["qc_argv"],
                      "environment": stored["environment"], "environment_after": fp_now,
                      "official_output": stored["official_output"], "alignment_review": state.get("alignment_review")}
            write_json_new(folder / "readiness.json", report)
            state["readiness"] = {"status": "ready" if result["ready"] else "not_ready", "ready": result["ready"],
                                  "blockers": result["blockers"], "report": (folder / "readiness.json").relative_to(task_dir).as_posix(),
                                  "package_sha256": pkg["sha256"], "evaluated_at": report["evaluated_at"],
                                  "environment": stored["environment"]}
            kit_status = (stored["official_qc"] or {}).get("status")
            state["qc"] = dict(state.get("qc") or {}, status="passed" if kit_status == "passed" and result["ready"] else
                               ("failed" if kit_status == "failed" else "incomplete"),
                               report=state["readiness"]["report"])
            add_history(state, "readiness_reevaluated", ready=result["ready"], blockers=[b["id"] for b in result["blockers"]])
            self.store.save(state)
        return state

    def release(self, *, confirm: str | None) -> dict:
        with self.store.lock():
            task_id, state, task_dir = self._load("release")
            readiness, pkg = state.get("readiness") or {}, state.get("output_package") or {}
            if readiness.get("status") != "ready" or readiness.get("ready") is not True or readiness.get("blockers"):
                raise StateError("The package is not ready; nothing is released "
                                 f"(readiness {readiness.get('status')}, blockers "
                                 f"{[b['id'] for b in readiness.get('blockers') or []]})", code="not_ready")
            if state["qc"]["status"] != "passed":
                raise StateError(f"QC status is {state['qc']['status']}, not passed")
            if confirm != task_id:
                raise ConfirmationRequired(f"Releasing copies the ready package to {self.cfg.paths.output_dir}. "
                                           f"It does not upload anything. Confirm with: --confirm {task_id}")
            package = task_dir / pkg["path"]
            if sha256_file(package) != pkg["sha256"] or readiness.get("package_sha256") != pkg["sha256"]:
                raise StateError("The package is not the one that was checked")
            env = self.environment_check(for_qc=True)
            if _stable(self.fingerprint(vision=env["vision"])) != _stable(readiness.get("environment")):
                raise StateError("The environment changed since QC (R1.3); run yb qc again", code="environment_changed")
            out = self.cfg.paths.output_dir
            out.mkdir(parents=True, exist_ok=True)
            name = f"{task_id}{'-repair' if state.get('is_repair') else ''}.zip"
            dest = out / name
            if dest.exists():
                raise ValidationError(f"{dest} already exists; it is never overwritten", code="destination_exists")
            sidecar_path = out / f"{name}.release.json"
            if sidecar_path.exists():
                raise ValidationError(f"{sidecar_path} already exists", code="destination_exists")
            if copy_new(package, dest) != pkg["sha256"]:
                raise ValidationError("The copy in the output folder differs from the checked package")
            sidecar = {"schema": "yb.release/1", "task_id": task_id, "released_at": utc_now(), "zip": str(dest),
                       "sha256": pkg["sha256"], "readiness": readiness, "official_qc": state.get("official_qc"),
                       "environment": readiness.get("environment"), "uploaded": False,
                       "note": "Not uploaded. Uploading needs the user's explicit confirmation each time."}
            write_json_new(sidecar_path, sidecar)
            pkg["released"] = {"path": str(dest), "sidecar": str(sidecar_path), "at": sidecar["released_at"]}
            add_history(state, "released", path=str(dest), sha256=pkg["sha256"])
            self.store.save(state)
        return state


def _stable(fp):
    """Fingerprint without volatile parts, for equality (R1.3)."""
    return json.loads(json.dumps(fp, sort_keys=True, default=str)) if fp else fp
