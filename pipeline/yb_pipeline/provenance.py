"""Render provenance (schema `yb.render-provenance/1`) and freshness of the artefact chain.

Chain (v0.3; v0.4 adds video observations; v0.5 adds reconstruction; v0.6 corrections and candidate selection):
    source video -> observations (v0.4) + constraints + spec + solver -> reconstruction (v0.5) -> generated plan
    source video + base model + base-model spec + scene plan  ->  build (yb.build-provenance/1)
    ->  working .blend  ->  actor mapping (discovered on that .blend)
    ->  render (white-model video)  ->  package ZIP  ->  official QC + readiness
Each record stores the SHA-256 of what it was made from. `refresh()` re-hashes the live files and marks every record
downstream of a change as `stale`; a stale record is never used again (render/pack/qc/release refuse it). Stale is
sticky: restoring a file does not revive a record, the step has to be run again.
Schema documentation: docs/PIPELINE_v0.2_SCHEMAS.md, docs/PIPELINE_v0.3_SCHEMAS.md.
"""
from __future__ import annotations

from pathlib import Path

from .fsutil import sha256_file, utc_now

RENDER_SCHEMA = "yb.render-provenance/1"
RENDER_REQUIRED = ("schema", "task_id", "created_at", "pipeline_version", "working_blend", "source_video",
                   "character_model", "blender", "ffmpeg", "scene", "render", "encode", "frames", "output", "checks")


def validate_render_manifest(manifest: dict) -> list[str]:
    """Structural problems of a render manifest; empty = well formed."""
    if not isinstance(manifest, dict):
        return ["manifest is not a JSON object"]
    problems = [f"missing {k}" for k in RENDER_REQUIRED if k not in manifest]
    if manifest.get("schema") != RENDER_SCHEMA:
        problems.append(f"schema is {manifest.get('schema')!r}, expected {RENDER_SCHEMA}")
    for key in ("working_blend", "source_video", "output"):
        sha = (manifest.get(key) or {}).get("sha256")
        if not (isinstance(sha, str) and len(sha) == 64):
            problems.append(f"{key}.sha256 missing")
    checks = manifest.get("checks") or {}
    if checks.get("ok") is not True:
        problems.append("render checks did not pass")
    return problems


def _hash(task_dir: Path, rel: str | None, hasher) -> str | None:
    if not rel:
        return None
    path = Path(task_dir) / rel
    return hasher(path) if path.is_file() else None


def _stale(record: dict | None, reason: str, changes: list[str], name: str) -> None:
    if record and record.get("status") not in ("stale", "failed"):
        record["status"] = "stale"
        record["stale_reason"] = reason
        record["stale_at"] = utc_now()
        changes.append(f"{name}: {reason}")


def _stale_scene(wb: dict | None, reason: str, changes: list[str]) -> None:
    """The registered working .blend is unchanged on disk but no longer trustworthy (its build went stale)."""
    if wb and not wb.get("stale"):
        wb["stale"] = True
        wb["stale_reason"] = reason
        wb["stale_at"] = utc_now()
        changes.append(f"working_blend: {reason}")


VISION_INPUTS = (("detector_sha256", "the person detector weights changed"),
                 ("pose_sha256", "the pose model weights changed"),
                 ("worker_sha256", "the vision worker code changed"),
                 ("config_sha256", "the [vision] analysis settings changed"),
                 ("spec_sha256", "the base-model spec used for joint mapping changed"))


RECON_INPUTS = (("spec_sha256", "the base-model spec changed since the reconstruction"),
                ("solver_sha256", "the reconstruction solver code changed"))


def refresh(state: dict, task_dir: Path, *, hasher=sha256_file, model_sha256: str | None = None,
            spec_sha256: str | None = None, vision_inputs: dict | None = None,
            recon_inputs: dict | None = None) -> list[str]:
    """Re-hash the live artefacts and mark stale everything that no longer matches. Returns what changed.
    `model_sha256` / `spec_sha256`: current base model and base-model spec (checked against a build when given).
    `vision_inputs`: current analysis inputs ({detector,pose,worker,config,spec}_sha256), checked against the video
    observations record when given. `recon_inputs`: current {spec,solver}_sha256 for the reconstruction record.
    Pure apart from reading files (hasher is injectable for tests)."""
    changes: list[str] = []
    wb = state.get("working_blend")
    build = state.get("build")
    render, package = state.get("render"), state.get("output_package")
    official, readiness = state.get("official_qc"), state.get("readiness")
    mapping = state.get("actor_mapping")

    # source video: everything is made for exactly this clip
    src = state.get("source_video") or {}
    if src.get("path") and _hash(task_dir, src["path"], hasher) != src.get("sha256"):
        reason = "the source video was modified or removed after init"
        if not src.get("modified"):
            src["modified"] = True
            changes.append(f"source_video: {reason}")
        _stale(build, reason, changes, "build")
        _stale(render, reason, changes, "render")
        _stale(state.get("vision"), reason, changes, "vision")

    # video observations (v0.4): made from the source with specific weights, worker code and settings
    vision = state.get("vision")
    if vision and vision.get("status") == "valid":
        reason = None
        if _hash(task_dir, vision.get("observations"), hasher) != vision.get("observations_sha256"):
            reason = "the observations file was modified or removed"
        elif vision.get("source_sha256") != src.get("sha256"):
            reason = "made from another source video"
        elif vision_inputs is not None:
            for key, why in VISION_INPUTS:
                if key in vision_inputs and vision_inputs[key] != vision.get(key):
                    reason = why
                    break
        if reason:
            _stale(vision, reason, changes, "vision")

    # reconstruction (v0.5): observations + constraints + spec + solver -> poses -> generated scene plan
    recon = state.get("reconstruction")
    if recon and recon.get("status") == "valid":
        reason = None
        vis = state.get("vision") or {}
        if vis.get("status") != "valid":
            reason = "its video observations are no longer valid"
        elif vis.get("observations") != recon.get("observations"):
            reason = "the current video observations are from another analysis run"
        elif _hash(task_dir, recon.get("observations"), hasher) != recon.get("observations_sha256"):
            reason = "the observations file was modified or removed"
        elif _hash(task_dir, recon.get("record"), hasher) != recon.get("record_sha256"):
            reason = "the reconstruction record was modified or removed"
        elif _hash(task_dir, recon.get("plan"), hasher) != recon.get("plan_file_sha256"):
            reason = "the generated scene plan was modified or removed"
        elif _hash(task_dir, recon.get("constraints"), hasher) != recon.get("constraints_sha256"):
            reason = "the stored constraints were modified or removed"
        elif recon.get("constraints_source") and Path(recon["constraints_source"]).is_file() and \
                hasher(Path(recon["constraints_source"])) != recon.get("constraints_source_sha256"):
            reason = "the constraints file was changed after the fit"
        elif any(Path(cf["source"]).is_file() and hasher(Path(cf["source"])) != cf["sha256"]
                 for cf in recon.get("corrections") or []):
            reason = "a corrections file was changed after the fit (v0.6)"
        elif recon_inputs is not None:
            for key, why in RECON_INPUTS:
                if key in recon_inputs and recon_inputs[key] != recon.get(key):
                    reason = why
                    break
        if reason:
            _stale(recon, reason, changes, "reconstruction")
    if build and build.get("status") == "valid" and recon and recon.get("status") == "valid" \
            and build.get("plan_sha256") in (recon.get("superseded_plan_sha256") or []) \
            and build.get("plan_sha256") != recon.get("plan_sha256"):
        # (v0.6) `yb reconstruct select` made another candidate current: a build of the replaced plan is stale
        reason = "another reconstruction candidate was selected after this build"
        _stale(build, reason, changes, "build")
        if wb and wb.get("sha256") == build.get("output_sha256"):
            _stale_scene(wb, f"its build is stale ({reason})", changes)
    if build and build.get("status") == "valid" and recon and recon.get("status") == "stale" \
            and build.get("plan_sha256") == recon.get("plan_sha256"):
        reason = "it was built from a reconstruction that is now stale"
        _stale(build, reason, changes, "build")
        if wb and wb.get("sha256") == build.get("output_sha256"):
            _stale_scene(wb, f"its build is stale ({reason})", changes)

    # build: plan + base model + spec -> generated working .blend
    if build and build.get("status") == "valid":
        reason = None
        if _hash(task_dir, build.get("manifest"), hasher) != build.get("manifest_sha256"):
            reason = "the build manifest was modified or removed"
        elif _hash(task_dir, build.get("plan"), hasher) != build.get("plan_file_sha256"):
            reason = "the stored scene plan was modified or removed"
        elif model_sha256 is not None and model_sha256 != build.get("model_sha256"):
            reason = "the base character model changed since the build"
        elif spec_sha256 is not None and spec_sha256 != build.get("spec_file_sha256"):
            reason = "the base-model spec changed since the build"
        if reason:
            _stale(build, reason, changes, "build")
            if wb and wb.get("sha256") == build.get("output_sha256"):
                _stale_scene(wb, f"its build is stale ({reason})", changes)
        elif not wb or wb.get("sha256") != build.get("output_sha256"):
            _stale(build, "the working .blend is no longer the scene this build produced", changes, "build")

    blend_now = _hash(task_dir, wb.get("path"), hasher) if wb else None
    if wb and blend_now != wb.get("sha256"):
        reason = "the working .blend was modified or removed after it was registered"
        if not wb.get("modified"):
            wb["modified"] = True
            changes.append(f"working_blend: {reason}")
        _stale(render, reason, changes, "render")
    if wb and wb.get("stale"):
        _stale(render, "the working .blend is stale", changes, "render")

    # actor mapping: only valid for the exact scene its characters were discovered in
    if mapping and mapping.get("status") in ("proposed", "confirmed"):
        disc = mapping.get("discovered")
        reason = None
        if wb and (wb.get("modified") or wb.get("stale")):
            reason = "the working .blend changed or is stale"
        elif disc is not None and (not wb or disc.get("blend_sha256") != wb.get("sha256")):
            reason = "its characters were discovered in another version of the scene"
        if reason:
            mapping["status"] = "stale"
            mapping["stale_reason"] = reason
            mapping["stale_at"] = utc_now()
            changes.append(f"actor_mapping: {reason}")

    if render and render.get("status") == "valid":
        if not wb or render.get("blend_sha256") != wb.get("sha256"):
            _stale(render, "rendered from another working .blend", changes, "render")
        elif _hash(task_dir, render.get("output"), hasher) != render.get("output_sha256"):
            _stale(render, "the rendered video was modified or removed", changes, "render")
        elif render.get("manifest") and _hash(task_dir, render["manifest"], hasher) != render.get("manifest_sha256"):
            _stale(render, "the render manifest was modified or removed", changes, "render")
    if package and package.get("status") == "valid":
        mapping = mapping or {}
        if not render or render.get("status") != "valid" or package.get("render_output_sha256") != render.get("output_sha256"):
            _stale(package, "its render is no longer valid", changes, "output_package")
        elif package.get("blend_sha256") != (wb or {}).get("sha256"):
            _stale(package, "packed from another working .blend", changes, "output_package")
        elif package.get("mapping_sha256") != mapping.get("sha256") or mapping.get("status") != "confirmed":
            _stale(package, "the actor mapping changed or is no longer confirmed", changes, "output_package")
        elif _hash(task_dir, package.get("path"), hasher) != package.get("sha256"):
            _stale(package, "the package ZIP was modified or removed", changes, "output_package")
        elif package.get("record_sha256") and _hash(task_dir, package.get("record"), hasher) != package["record_sha256"]:
            _stale(package, "the package record was modified or removed", changes, "output_package")
    package_ok = bool(package and package.get("status") == "valid")
    for name, record in (("official_qc", official), ("readiness", readiness)):
        if record and record.get("status") != "stale":
            if not package_ok or record.get("package_sha256") != package.get("sha256"):
                _stale(record, "the checked package is no longer the valid current package", changes, name)
    if readiness and readiness.get("status") == "stale":
        readiness["ready"] = False
    if any(c.startswith(("official_qc", "readiness")) for c in changes) and state["qc"]["status"] != "not_run":
        state["qc"]["status"] = "stale"
    return changes


def chain_summary(state: dict) -> dict:
    """Short freshness view for `yb status`."""
    def st(key):
        rec = state.get(key)
        return None if rec is None else rec.get("status")
    wb = state.get("working_blend")
    return {"vision": st("vision"), "reconstruction": st("reconstruction"), "build": st("build"),
            "working_blend": None if not wb else
            ("modified" if wb.get("modified") else "stale" if wb.get("stale") else
             "built" if wb.get("origin") == "build" else "registered"),
            "render": st("render"), "actor_mapping": st("actor_mapping"), "output_package": st("output_package"),
            "official_qc": st("official_qc"), "readiness": st("readiness")}
