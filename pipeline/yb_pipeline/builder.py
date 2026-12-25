"""Pipeline v0.3: deterministic scene construction from a structured scene plan.

    yb scene model-spec          measure the standard character model -> base-model spec (yb.base-model-spec/1)
    yb scene inspect BLEND       read-only deep inspection of any .blend (on a staged copy)
    yb scene validate-plan PLAN  validate a scene plan (yb.scene-plan/1) against the spec and the active task
    yb build PLAN                build the working scene from the plan, verify it, register it (v0.2 import path)
    yb scene export-plan --out   write the plan the current build was made from (hash-verified)

A build:
 1. loads and validates the plan (closed schema, finite bounded numbers, frames inside the clip; data only, nothing in
    a plan is ever executed) and checks it against the active task's analysed source;
 2. checks the base-model spec against the current character model (SHA-256) and its own digest;
 3. works in a NEW staging folder (never reused or deleted; failures renamed *-FAILED);
 4. copies the character model into staging, verifies the copy, and runs the configured Blender in the background
    with --factory-startup --disable-autoexec on that copy (build_scene.py writes a NEW .blend next to it);
 5. verifies that neither the copy nor the original model changed (the original is never opened by Blender);
 6. re-inspects the saved scene in a separate Blender process and checks it against plan and spec (buildcheck);
 7. checks exporter compatibility with the kit's own code: blender_ops.py `inspect` (codec audit must be empty),
    `export` (scene.json) and the official QC's character discovery (must equal the plan's roots, 10 parts each);
 8. registers the scene through the same path as `yb scene import` (read-only copy, inspect_scene.py, source
    compatibility), which invalidates the render, actor mapping, package and QC made from any earlier scene;
 9. stores plan, spec reference, reports, kit outputs and logs under build/<stamp>/ with a build manifest
    (yb.build-provenance/1) and records state.build; refresh() later invalidates the build when the source video,
    the base model, the spec, the stored plan or the manifest changes.
Nothing here edits the kit, the character model, a protected scene or the source video, and nothing is uploaded.
Schema documentation: docs/PIPELINE_v0.3_SCHEMAS.md.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from . import __version__
from .basemodel import SPEC_SCHEMA, build_hull_sidecar, build_spec, build_spec_skinned, validate_spec
from .buildcheck import check_built_scene, plan_verify_frames, verify_frames
from .errors import PipelineError, StateError, ToolError, ValidationError
from .fsutil import (copy_new, make_read_only, read_json, sha256_file, stamp, unique_child, utc_now,
                     write_json_new)
from .production import SCRIPTS, Production, write_log
from .proc import run_tool
from .provenance import refresh
from .sceneplan import canonical, load_plan, plan_sha256, validate_plan
from .state import add_history, advance_stage, record_error, stage_index

BUILD_SCHEMA = "yb.build-provenance/1"
BUILDER_SCRIPT_VERSION = "yb.build_scene/1"
BUILD_REQUIRED = ("schema", "task_id", "build_id", "created_at", "pipeline_version", "command", "plan", "source_video",
                  "base_model", "spec", "blender", "builder", "settings", "runs", "output", "validation", "exporter",
                  "characters", "scene_fingerprint", "logs")
FINGERPRINT_DROP = ("file",)     # inspection fields that depend on where the file is, not what it contains
PACKAGE_DIR = Path(__file__).resolve().parent


def builder_fingerprints() -> dict:
    """SHA-256 of every file that decides what a build produces or how it is checked."""
    files = [SCRIPTS / "build_scene.py", SCRIPTS / "inspect_model.py", SCRIPTS / "inspect_scene.py",
             SCRIPTS / "model_spec_skinned.py", PACKAGE_DIR / "kinematics.py",
             PACKAGE_DIR / "sceneplan.py", PACKAGE_DIR / "basemodel.py", PACKAGE_DIR / "buildcheck.py",
             PACKAGE_DIR / "builder.py"]
    return {f.name: sha256_file(f) for f in files}


def scene_fingerprint(inspection: dict) -> str:
    """Content digest of a built scene from its inspection (object set, hierarchy, transforms, sampled poses,
    materials, render settings). Two builds of the same plan, model and builder must give the same value."""
    body = {k: v for k, v in inspection.items() if k not in FINGERPRINT_DROP}
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
                          .encode("utf-8")).hexdigest()


def validate_build_manifest(manifest) -> list[str]:
    if not isinstance(manifest, dict):
        return ["manifest is not a JSON object"]
    problems = [f"missing {k}" for k in BUILD_REQUIRED if k not in manifest]
    if manifest.get("schema") != BUILD_SCHEMA:
        problems.append(f"schema is {manifest.get('schema')!r}, expected {BUILD_SCHEMA}")
    for key in ("source_video", "base_model", "output"):
        sha = (manifest.get(key) or {}).get("sha256")
        if not (isinstance(sha, str) and len(sha) == 64):
            problems.append(f"{key}.sha256 missing")
    if (manifest.get("validation") or {}).get("ok") is not True:
        problems.append("built-scene validation did not pass")
    if (manifest.get("exporter") or {}).get("ok") is not True:
        problems.append("exporter compatibility did not pass")
    return problems


class Builder:
    def __init__(self, pipeline, production: Production | None = None):
        self.p = pipeline
        self.cfg = pipeline.cfg
        self.store = pipeline.store
        self.runner = pipeline.runner
        self.prod = production or Production(pipeline)

    # ------------------------------------------------------------ helpers

    def _blender_checked(self):
        adapter = self.prod._blender()
        version = adapter.check_version()
        if not version["exact_match"]:
            raise ToolError(f"Blender {version['actual']} is not the required {version['expected']}")
        return adapter, version["actual"]

    def _model(self) -> Path:
        cm = self.cfg.paths.character_model
        if not cm or not cm.is_file():
            raise StateError(f"[paths] character_model is not configured or missing ({cm})")
        return cm

    def _work_folder(self, kind: str) -> Path:
        """Task-independent staging folder (spec, inspection)."""
        root = self.cfg.paths.staging_dir
        root.mkdir(parents=True, exist_ok=True)
        folder = unique_child(root, f"{kind}-{stamp()}")
        folder.mkdir()
        (folder / "logs").mkdir()
        return folder

    def load_spec(self, *, model_sha256: str | None = None) -> tuple[dict, Path, str]:
        """The configured base-model spec, refused when it does not belong to the current model."""
        path = self.cfg.base_model_spec()
        if not path.is_file():
            raise StateError(f"No base-model spec at {path}; create it with: yb scene model-spec")
        file_sha = sha256_file(path)
        try:
            spec = read_json(path)
        except ValueError as exc:
            raise ValidationError(f"{path} is not valid JSON: {exc}") from None
        model_sha = model_sha256 or sha256_file(self._model())
        problems = validate_spec(spec, model_sha256=model_sha)
        if problems:
            raise ValidationError("The base-model spec cannot be used: " + "; ".join(problems), code="invalid_spec",
                                  detail={"spec": str(path), "problems": problems})
        return spec, path, file_sha

    # ------------------------------------------------------------ model spec

    def model_spec(self, *, out: Path | None = None, hull_out: Path | None = None) -> dict:
        """Measure the character model on a staged copy and write the spec (never overwrites). (v0.7 R4) With
        `hull_out` the outline points of an armature-skinned model are written there as a sidecar
        (`yb.base-model-hull/1`, tied to the spec by its spec_sha256); the spec itself holds none."""
        model = self._model()
        out = Path(out).resolve() if out else self.cfg.base_model_spec()
        if out.exists():
            raise ValidationError(f"{out} already exists; archive it first or choose --out (nothing is overwritten)",
                                  code="exists")
        hull_out = Path(hull_out).resolve() if hull_out else None
        if hull_out is not None and (hull_out.exists() or hull_out == out):
            raise ValidationError(f"{hull_out} already exists or is the spec path (nothing is overwritten)", code="exists")
        hull = None
        adapter, _ = self._blender_checked()
        before = sha256_file(model)
        folder = self._work_folder("model-spec")
        try:
            copy = folder / "input" / "character-model.blend"
            copy.parent.mkdir()
            if copy_new(model, copy) != before:
                raise ValidationError("The character model changed while it was copied")
            make_read_only(copy)
            raw_path, insp_path = folder / "spec-raw.json", folder / "inspection.json"
            adapter.run_script(SCRIPTS / "model_spec.py", blend=copy, script_args=["--out", raw_path],
                               log_path=folder / "logs" / "model-spec.log", timeout=self.cfg.build.timeout_s)
            adapter.run_script(SCRIPTS / "inspect_model.py", blend=copy, script_args=["--out", insp_path],
                               log_path=folder / "logs" / "inspect.log", timeout=self.cfg.build.timeout_s)
            raw = read_json(raw_path)
            skinned_path = folder / "spec-raw-skinned.json"
            if not raw.get("actors"):     # not the rigid template (no puppet_body parts): an armature-skinned figure?
                adapter.run_script(SCRIPTS / "model_spec_skinned.py", blend=copy, script_args=["--out", skinned_path],
                                   log_path=folder / "logs" / "model-spec-skinned.log",
                                   timeout=self.cfg.build.timeout_s)
            if sha256_file(model) != before or sha256_file(copy) != before:
                raise ValidationError("The character model changed during measurement", code="input_changed")
            if raw.get("actors"):
                spec = build_spec(raw, read_json(insp_path), model_path=str(model), model_sha256=before)
            else:
                spec = build_spec_skinned(read_json(skinned_path), read_json(insp_path), model_path=str(model),
                                          model_sha256=before,
                                          reference_height_m=self.cfg.build.character_height_m)
                if hull_out is not None:
                    hull = build_hull_sidecar(read_json(skinned_path), spec)
            if hull_out is not None and hull is None:
                raise ValidationError("--hull-out needs an armature-skinned character model", code="model_unsupported")
            problems = validate_spec(spec, model_sha256=before)
            write_json_new(folder / "base-model-spec.json", spec)
        except BaseException:
            self.prod._fail_staging(folder)
            raise
        out.parent.mkdir(parents=True, exist_ok=True)
        write_json_new(out, spec)
        if hull is not None:                      # one line: about 700 numbers
            hull_out.parent.mkdir(parents=True, exist_ok=True)
            with open(hull_out, "x", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(hull, ensure_ascii=False) + "\n")
        self.p._event("info", "model_spec", command="scene_model_spec", path=str(out), model_sha256=before,
                      problems=problems, hull=str(hull_out) if hull is not None else None)
        return {"path": str(out), "spec": spec, "problems": problems, "staging": str(folder),
                "hull_path": str(hull_out) if hull is not None else None, "hull": hull}

    # ------------------------------------------------------------ inspect

    def inspect_blend(self, blend: Path, *, out: Path | None = None, frames: list[int] | None = None) -> dict:
        blend = Path(blend).expanduser().resolve()
        if not blend.is_file() or blend.suffix.lower() != ".blend":
            raise ValidationError(f"Not a .blend file: {blend}")
        if out is not None and Path(out).exists():
            raise ValidationError(f"{out} already exists (nothing is overwritten)", code="exists")
        adapter, _ = self._blender_checked()
        before = sha256_file(blend)
        folder = self._work_folder("inspect")
        copy = folder / "input" / blend.name
        copy.parent.mkdir()
        if copy_new(blend, copy) != before:
            raise ValidationError("The .blend changed while it was copied")
        make_read_only(copy)
        result = folder / "inspection.json"
        args = ["--out", result] + (["--frames", ",".join(map(str, frames))] if frames else [])
        adapter.run_script(SCRIPTS / "inspect_model.py", blend=copy, script_args=args,
                           log_path=folder / "logs" / "inspect.log", timeout=self.cfg.build.timeout_s)
        if sha256_file(blend) != before:
            raise ValidationError("The .blend changed during inspection", code="input_changed")
        data = read_json(result)
        data["inspected_file"] = {"path": str(blend), "sha256": before}
        if out is not None:
            write_json_new(Path(out), data)
        return {"inspection": data, "staging": str(folder), "out": str(out) if out else None}

    # ------------------------------------------------------------ plan

    def validate_plan_file(self, path: Path, *, use_task: bool = True) -> dict:
        """Validate against the spec (when one is configured and valid) and the active task (when there is one)."""
        raw = load_plan(path)
        notes = []
        spec = None
        try:
            spec, _, _ = self.load_spec()
        except PipelineError as exc:
            notes.append(f"not checked against a base-model spec: {exc}")
        task = None
        if use_task:
            task_id = self.store.active_task_id()
            if task_id:
                task = self.store.load(task_id)
            else:
                notes.append("no active task: not checked against a source video")
        plan = validate_plan(raw, spec=spec, task=task)
        return {"plan": plan, "plan_sha256": plan_sha256(plan), "notes": notes,
                "checked_against": {"spec": spec is not None, "task": task["task_id"] if task else None}}

    # ------------------------------------------------------------ build

    def build(self, plan_path: Path, *, note: str | None = None, argv: list | None = None) -> dict:
        plan_path = Path(plan_path).expanduser().resolve()
        if not plan_path.is_file():
            raise ValidationError(f"Scene plan not found: {plan_path}")
        plan_file_sha = sha256_file(plan_path)
        raw = load_plan(plan_path)
        with self.store.lock():
            task_id, state, task_dir = self.prod._load("build")
            if stage_index(state["stage"]) < stage_index("analyzed") or not state.get("video"):
                raise StateError("Analyse the source first (yb analyze): the plan is checked against it")
            source = self.p._verify_source(state, task_dir)
            model = self._model()
            model_sha = sha256_file(model)
            spec, spec_path, spec_file_sha = self.load_spec(model_sha256=model_sha)
            plan = validate_plan(raw, spec=spec, task=state)
            adapter, blender_version = self._blender_checked()
            staging = self.prod._staging(task_id, "build")
            try:
                result = self._build_in(staging, task_id, state, plan, raw, plan_path, plan_file_sha, model, model_sha,
                                        spec, spec_path, spec_file_sha, adapter, blender_version, source)
                if sha256_file(model) != model_sha:
                    raise ValidationError("The character model changed during the build",
                                          code="protected_file_modified")
                record, manifest = self._register(staging, task_id, state, task_dir, plan, result, note, argv)
            except BaseException as exc:
                failed = self.prod._fail_staging(staging)
                code = exc.code if isinstance(exc, PipelineError) else type(exc).__name__
                clean = self.store.load(task_id)      # the in-memory state may be half-registered: never save it
                record_error(clean, "build", code, str(exc) or code, {"staging": str(failed or staging)})
                add_history(clean, "build_failed", staging=str(failed or staging), error=str(exc)[:300],
                            plan_sha256=plan_sha256(plan))
                self.store.save(clean)
                raise
        self.p._event("info", "built", command="build", task_id=task_id, build_id=record["id"],
                      blend_sha256=record["output_sha256"], characters=record["characters"])
        return state

    def _build_in(self, staging, task_id, state, plan, raw, plan_path, plan_file_sha, model, model_sha, spec,
                  spec_path, spec_file_sha, adapter, blender_version, source) -> dict:
        runs = []
        # 1. inputs, all inside staging
        tpl = staging / "input" / "character-model.blend"
        tpl.parent.mkdir()
        if copy_new(model, tpl) != model_sha:
            raise ValidationError("The character model changed while it was copied")
        make_read_only(tpl)
        plan_json = staging / "plan.json"
        plan_json.write_text(canonical(plan), encoding="utf-8", newline="\n")
        spec_copy = staging / "base-model-spec.json"
        if copy_new(spec_path, spec_copy) != spec_file_sha:
            raise ValidationError("The base-model spec changed while it was copied")
        out = staging / "out" / f"{task_id}.blend"
        out.parent.mkdir()
        report_path = staging / "build-report.json"
        # 2. build (the template copy is guarded: Blender must not write it; it saves a new file)
        res = adapter.run_script(SCRIPTS / "build_scene.py", blend=tpl,
                                 script_args=["--plan", plan_json, "--spec", spec_copy, "--out", out,
                                              "--report", report_path],
                                 log_path=staging / "logs" / "build-blender.log", timeout=self.cfg.build.timeout_s)
        runs.append({"name": "build_scene", "argv": res.argv, "exit_code": res.returncode,
                     "duration_s": round(res.duration_s, 2), "log": "logs/build-blender.log"})
        if not out.is_file() or not report_path.is_file():
            raise ToolError("The builder did not write the scene or its report", code="build_incomplete")
        if sha256_file(tpl) != model_sha:
            raise ValidationError("The template copy was modified by the build", code="protected_file_modified")
        out_sha = sha256_file(out)
        make_read_only(out)
        report = read_json(report_path)
        # 3. independent inspection of the saved scene + plan/spec checks
        frames = plan_verify_frames(plan, self.cfg.build.verify_frames)
        insp_path = staging / "inspection.json"
        res = adapter.run_script(SCRIPTS / "inspect_model.py", blend=out,
                                 script_args=["--out", insp_path, "--frames", ",".join(map(str, frames))],
                                 log_path=staging / "logs" / "inspect-blender.log", timeout=self.cfg.build.timeout_s)
        runs.append({"name": "inspect_model", "argv": res.argv, "exit_code": res.returncode,
                     "duration_s": round(res.duration_s, 2), "log": "logs/inspect-blender.log"})
        inspection = read_json(insp_path)
        validation = check_built_scene(inspection, plan, spec)
        write_json_new(staging / "validation.json", validation)
        if not validation["ok"]:
            raise ValidationError("The built scene does not match its plan: " + "; ".join(validation["problems"][:10]),
                                  code="build_check_failed", detail={"problems": validation["problems"]})
        # 4. exporter compatibility, with the kit's own code on another copy
        exporter = self._exporter_check(staging, out, out_sha, plan, runs)
        if not exporter["ok"]:
            raise ValidationError("The built scene is not compatible with the kit's exporter: " +
                                  "; ".join(exporter["problems"][:10]), code="exporter_incompatible",
                                  detail={"problems": exporter["problems"]})
        if sha256_file(out) != out_sha:
            raise ValidationError("The built scene changed during its checks")
        blender = self.cfg.resolve_tool("blender")
        return {"out": out, "out_sha": out_sha, "report": report, "inspection": inspection, "validation": validation,
                "exporter": exporter, "frames": frames, "runs": runs, "plan_json": plan_json, "raw": raw,
                "plan_path": plan_path, "plan_file_sha": plan_file_sha, "model": model, "model_sha": model_sha,
                "spec": spec, "spec_path": spec_path, "spec_file_sha": spec_file_sha, "source": source,
                "blender": {"path": str(blender), "sha256": sha256_file(blender), "version": blender_version,
                            "version_in_build": report.get("blender_version")}}

    def _exporter_check(self, staging, out, out_sha, plan, runs) -> dict:
        kit = self.prod.kit()
        kdir = staging / "kit"
        kdir.mkdir()
        copy = kdir / out.name
        if copy_new(out, copy) != out_sha:
            raise ValidationError("The built scene changed while it was copied")
        make_read_only(copy)
        problems = []
        results = {}
        for command, name in (("inspect", "kit-inspect.json"), ("export", "scene.json")):
            target = kdir / name
            run = run_tool(self.prod.kit_ops_command(copy, command, target), timeout=self.cfg.build.timeout_s,
                           check=False, env=kit.environment(), runner=self.runner)
            log = staging / "logs" / f"kit-{command}.log"
            write_log(log, run)
            runs.append({"name": f"kit_{command}", "argv": [str(a) for a in run.argv], "exit_code": run.returncode,
                         "duration_s": round(run.duration_s, 2), "log": f"logs/kit-{command}.log"})
            if run.returncode != 0 or not target.is_file():
                problems.append(f"kit blender_ops.py {command} failed (exit {run.returncode})")
            results[command] = target if target.is_file() else None
        if sha256_file(copy) != out_sha:
            problems.append("the kit's export modified its copy of the scene")
        audit = None
        if results.get("inspect"):
            kinsp = read_json(results["inspect"])
            audit = kinsp.get("reconstruction_adapters_needed")
            if audit:
                problems.append(f"kit codec audit: {audit}")
        found, scene_json_sha, doc_info = {}, None, None
        if results.get("export"):
            # The bare export carries no source_blend_sha256 (the kit's pack run adds it; pack checks it, R5.3).
            scene_json_sha = sha256_file(results["export"])
            doc = read_json(results["export"])
            doc_info = {"format": doc.get("format"), "version": doc.get("version"), "blender": doc.get("blender"),
                        "objects": len(doc.get("objects") or []), "meshes": len(doc.get("meshes") or []),
                        "embedded_files": len(doc.get("embedded_files") or [])}
            if not doc_info["objects"] or not doc_info["meshes"]:
                problems.append("the kit's scene.json carries no objects or meshes")
            found = self.prod.characters_of(results["export"], staging / "logs" / "kit-characters.log")["characters"]
            want = sorted(c["root"] for c in plan["characters"])
            if sorted(found) != want:
                problems.append(f"official QC character discovery found {sorted(found)}, plan has {want}")
            for root, info in found.items():
                if info.get("kind") != "parts" or len(info.get("parts") or []) != 10:
                    problems.append(f"{root}: QC sees {info.get('kind')} with {len(info.get('parts') or [])} parts")
        shots = None
        if results.get("export") and plan.get("shots"):
            # (v0.7 R3) the kit's own reading of the cuts (camera-bound markers) and the visibility spans
            from . import shotcheck
            names = [v["object"] for v in plan.get("visibility") or [] if v["kind"] == "environment"]
            shots = shotcheck.compare(plan, shotcheck.kit_shot_facts(self.prod, results["export"], names,
                                                                     staging / "logs" / "kit-shots.log"))
            problems += [f"shots: {x}" for x in shots["problems"]]
        return {"ok": not problems, "problems": problems, "audit": audit, "characters": found, "shots": shots,
                "scene_json_sha256": scene_json_sha, "scene_json": doc_info,
                "method": "kit blender_ops.py inspect (scene_codec.audit) + export + vendored qc.scenedoc.characters()"}

    def _register(self, staging, task_id, state, task_dir, plan, r, note, argv):
        bdir = unique_child(task_dir / "build", stamp())
        bdir.parent.mkdir(parents=True, exist_ok=True)
        bdir.mkdir()
        build_id = bdir.name               # unique even for two builds within one second
        (bdir / "logs").mkdir()
        stored = {}
        for name, src in (("plan.json", r["plan_json"]), ("build-report.json", staging / "build-report.json"),
                          ("inspection.json", staging / "inspection.json"),
                          ("validation.json", staging / "validation.json"),
                          ("kit-inspect.json", staging / "kit" / "kit-inspect.json"),
                          ("scene.json", staging / "kit" / "scene.json")):
            dst = bdir / name
            stored[name] = copy_new(src, dst)
            make_read_only(dst)
        src_copy = bdir / "plan-source.json"
        if copy_new(r["plan_path"], src_copy) != r["plan_file_sha"]:
            raise ValidationError("The scene plan file changed during the build", code="input_changed")
        make_read_only(src_copy)
        logs = []
        for log in sorted((staging / "logs").iterdir()):
            copy_new(log, bdir / "logs" / log.name)
            logs.append(f"logs/{log.name}")
        b = self.cfg.build
        manifest = {
            "schema": BUILD_SCHEMA, "task_id": task_id, "build_id": build_id, "created_at": utc_now(),
            "pipeline_version": __version__, "note": note,
            "command": [str(a) for a in (argv if argv is not None else sys.argv)],
            "plan": {"path": (bdir / "plan.json").relative_to(task_dir).as_posix(), "sha256": plan_sha256(plan),
                     "file_sha256": stored["plan.json"], "schema": plan["schema"],
                     "source_path": str(r["plan_path"]), "source_file_sha256": r["plan_file_sha"],
                     "source_copy": src_copy.relative_to(task_dir).as_posix()},
            "source_video": {"path": state["source_video"]["path"], "sha256": state["source_video"]["sha256"]},
            "base_model": {"path": str(r["model"]), "sha256": r["model_sha"]},
            "spec": {"path": str(r["spec_path"]), "file_sha256": r["spec_file_sha"],
                     "spec_sha256": r["spec"]["spec_sha256"], "schema": r["spec"].get("schema", SPEC_SCHEMA)},
            "blender": r["blender"],
            "builder": {"version": BUILDER_SCRIPT_VERSION, "scripts": builder_fingerprints()},
            "settings": {"flags": ["--background", "--factory-startup", "--disable-autoexec", "--python-exit-code 1"],
                         "timeout_s": b.timeout_s, "verify_frames": r["frames"],
                         "template_actor_default": plan["template"]["actor"]},
            "runs": r["runs"],
            "output": {"sha256": r["out_sha"], "size": r["out"].stat().st_size, "staging_path": str(r["out"]),
                       "path": None},
            "validation": {"ok": r["validation"]["ok"], "problems": r["validation"]["problems"],
                           "max_joint_deviation_m": r["validation"]["checks"]["max_joint_deviation_m"],
                           "max_root_deviation_m": r["validation"]["checks"]["max_root_deviation_m"],
                           "frames_sampled": r["validation"]["checks"]["frames_sampled"],
                           "file": "validation.json"},
            "exporter": {k: r["exporter"][k] for k in ("ok", "problems", "audit", "characters", "scene_json_sha256",
                                                      "scene_json", "method")},
            "characters": sorted(c["root"] for c in plan["characters"]),
            "removed_from_template": r["report"].get("removed"),
            "builder_warnings": r["report"].get("warnings") or [],
            "scene_fingerprint": scene_fingerprint(r["inspection"]),
            "stored_files": stored, "logs": logs, "staging": str(staging),
            "annotations": plan.get("annotations") or [],
        }
        # register through the v0.2 scene path (read-only copy + inspect_scene.py + source compatibility)
        record = {"status": "valid", "id": build_id, "built_at": manifest["created_at"],
                  "manifest": (bdir / "build_manifest.json").relative_to(task_dir).as_posix(), "manifest_sha256": None,
                  "plan": manifest["plan"]["path"], "plan_file_sha256": stored["plan.json"],
                  "plan_sha256": manifest["plan"]["sha256"], "model_sha256": r["model_sha"],
                  "spec_file_sha256": r["spec_file_sha"], "spec_sha256": r["spec"]["spec_sha256"],
                  "source_sha256": state["source_video"]["sha256"], "output_sha256": r["out_sha"],
                  "characters": manifest["characters"], "scene_fingerprint": manifest["scene_fingerprint"],
                  "staging": str(staging)}
        previous_build = state.get("build")
        state["build"] = record
        compat, changes = self.prod.register_scene(state, task_dir, task_id, r["out"], r["out_sha"], note=note,
                                                   origin={"kind": "build", "build_id": build_id})
        manifest["output"]["path"] = state["working_blend"]["path"]
        manifest["registered"] = {"compatibility": compat, "inspection": state["working_blend"]["inspection"]}
        problems = validate_build_manifest(manifest)
        if problems:
            raise ValidationError(f"Build manifest incomplete: {problems}")
        mpath = write_json_new(bdir / "build_manifest.json", manifest)
        make_read_only(mpath)
        write_json_new(staging / "build_manifest.json", manifest)
        record["manifest_sha256"] = sha256_file(mpath)
        record["compatible"] = compat["ok"]
        changes += refresh(state, task_dir)
        add_history(state, "built", build_id=build_id, plan_sha256=record["plan_sha256"], blend_sha256=r["out_sha"],
                    characters=record["characters"], replaced_build=(previous_build or {}).get("id"),
                    compatible=compat["ok"], invalidated=changes)
        advance_stage(state, "built")
        self.store.save(state)
        return record, manifest

    # ------------------------------------------------------------ export-plan / show

    def verify_build(self, state: dict, task_dir: Path) -> dict:
        b = state.get("build")
        if not b:
            return {"ok": False, "problems": ["no build recorded (yb build PLAN)"]}
        problems = [] if b.get("status") == "valid" else [f"build status {b.get('status')}: {b.get('stale_reason')}"]
        mpath = task_dir / b["manifest"]
        if not mpath.is_file() or sha256_file(mpath) != b.get("manifest_sha256"):
            problems.append("build manifest missing or modified")
            return {"ok": False, "problems": problems}
        manifest = read_json(mpath)
        problems += validate_build_manifest(manifest)
        ppath = task_dir / b["plan"]
        if not ppath.is_file() or sha256_file(ppath) != b["plan_file_sha256"]:
            problems.append("stored plan missing or modified")
        elif plan_sha256(read_json(ppath)) != manifest["plan"]["sha256"]:
            problems.append("stored plan does not match the manifest")
        spath = task_dir / manifest["plan"]["source_copy"]
        if not spath.is_file() or sha256_file(spath) != manifest["plan"]["source_file_sha256"]:
            problems.append("stored copy of the plan file missing or modified")
        else:
            try:
                if plan_sha256(validate_plan(load_plan(spath))) != manifest["plan"]["sha256"]:
                    problems.append("the stored plan file no longer normalises to the built plan")
            except ValidationError as exc:
                problems.append(f"the stored plan file no longer validates: {exc}")
        return {"ok": not problems, "problems": problems, "manifest": manifest}

    def export_plan(self, out: Path) -> dict:
        """Write the plan file the current build was made from (byte-identical to what `yb build` was given; it
        validates again and normalises to the manifest's plan SHA-256)."""
        out = Path(out).expanduser().resolve()
        if out.exists():
            raise ValidationError(f"{out} already exists (nothing is overwritten)", code="exists")
        with self.store.lock():
            task_id, state, task_dir = self.prod._load("scene_export_plan")
            v = self.verify_build(state, task_dir)
            if not v["ok"]:
                raise StateError("Cannot export the plan: " + "; ".join(v["problems"]))
            src = task_dir / v["manifest"]["plan"]["source_copy"]
            out.parent.mkdir(parents=True, exist_ok=True)
            digest = copy_new(src, out)
        if digest != v["manifest"]["plan"]["source_file_sha256"]:
            raise ValidationError("The stored plan changed while it was exported")
        return {"path": str(out), "plan_sha256": v["manifest"]["plan"]["sha256"], "file_sha256": digest,
                "build_id": state["build"]["id"]}
