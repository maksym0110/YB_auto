"""(v0.7 R1) `yb reconstruct benchmark`: the reference benchmark (schema `yb.reference-benchmark/1`).

Measures how well a reconstructed figure covers the person it stands for, with the method of
docs/REFERENCE_BENCHMARKS.md, so that a candidate and the reference samples are judged on one scale:

  video      any stacked comparison video (original on top, reconstruction below). Needs no task. The person mask
             is Mask R-CNN on the original half (the detector and weights of `yb vision`, cached per frame); the
             figure mask is colour segmentation of the reconstruction half.
  candidate  a reconstruction record of the active task. Its scene plan is built in a NEW staging folder with the
             configured character model (the same builder as `yb build`) and rendered from the scene camera; the
             figure mask is the character's region in the Blender ID render, the person mask is the observed mask
             of the character's own track. The task's working scene and every submitted file are never opened.

Read-only: no record, selection, package or QC result is changed. Every number is OUR DIAGNOSTIC, not official QC,
and no number is a threshold: nothing in assess, select, qc or release reads a benchmark.

The pixel work runs in the vision venv (diag_worker/benchmark.py); this module needs nothing but the standard
library: it prepares the job, summarises the per-frame records and writes the report.
"""
from __future__ import annotations

import hashlib
import json
import math
import statistics
from pathlib import Path

from . import __version__, media
from .errors import StateError, ToolError, ValidationError
from .fsutil import (copy_new, make_read_only, read_json, sha256_file, stamp, unique_child, utc_now,
                     write_json_atomic, write_json_new)
from .proc import run_tool
from .state import add_history

SCHEMA = "yb.reference-benchmark/1"
CONTEXT_SCHEMA = "yb.reference-benchmark-context/1"
SCRIPTS = Path(__file__).parent / "blender_scripts"
WORKER = Path(__file__).parent / "diag_worker" / "benchmark.py"
KIND = "benchmark measurements of this workspace; not official QC, not thresholds"
# The reference method's person-mask settings (REFERENCE_BENCHMARKS.md §1). Fixed, not configuration: changing them
# would make new numbers incomparable with the samples'.
PERSON_MIN_SCORE, PERSON_MASK_THRESHOLD = 0.5, 0.5
MARKER_MIN_PX = 4
IOU_MARKS = (0.5, 0.3)


# ---------------------------------------------------------------- summary (standard library only)

def quantile(values, p):
    a = sorted(values)
    return a[min(len(a) - 1, max(0, int(round(p * (len(a) - 1)))))] if a else None


def stats(values, nd=3):
    a = [x for x in values if x is not None]
    if not a:
        return None
    return {"n": len(a), "min": round(min(a), nd), "p10": round(quantile(a, 0.1), nd),
            "median": round(statistics.median(a), nd), "mean": round(sum(a) / len(a), nd),
            "p90": round(quantile(a, 0.9), nd), "max": round(max(a), nd)}


def _inside(m, *edges):
    return not any(m["person_at_frame_edge"][e] or m["figure_at_frame_edge"][e] for e in edges)


def summarise_figure(frames: list[dict], key: str) -> dict:
    """Per-clip statistics of one figure from the worker's per-frame records.

    Offsets are over the person's height in the image; positive x is right, positive y is down. The height ratio
    counts only frames where neither the person nor the figure is cut by the top or bottom frame edge, the
    bottom-edge offset only frames where neither is cut by the bottom edge."""
    figs = [f["figures"].get(key) for f in frames]
    matches = [f["match"].get(key) for f in frames]
    both = [m for m in matches if m]
    ious = [m["iou"] if m else None for m in matches]
    out = {"frames_figure_visible": sum(1 for x in figs if x), "frames_matched_to_person": len(both),
           "silhouette_iou": stats([m["iou"] for m in both])}
    for mark in IOU_MARKS:
        out[f"frames_iou_below_{mark}"] = sum(1 for m in both if m["iou"] < mark)
    out["centre_distance_over_person_height"] = stats(
        [math.hypot(*m["centre_offset_over_person_height"]) for m in both])
    out["centre_dx_over_person_height"] = stats([m["centre_offset_over_person_height"][0] for m in both])
    out["centre_dy_over_person_height"] = stats([m["centre_offset_over_person_height"][1] for m in both])
    out["top_edge_offset_over_person_height"] = stats([m["top_offset_over_person_height"] for m in both])
    bottoms = [m["bottom_offset_over_person_height"] for m in both if _inside(m, "bottom")]
    out["bottom_edge_offset_over_person_height"] = stats(bottoms)
    out["frames_bottom_edges_in_view"] = len(bottoms)
    heights = [m["height_ratio"] for m in both if _inside(m, "top", "bottom")]
    out["height_ratio"] = stats(heights)
    out["frames_full_height_in_view"] = len(heights)
    out["width_ratio"] = stats([m["width_ratio"] for m in both])
    out["area_ratio"] = stats([m["figure_area"] / max(1, m["person_area"]) for m in both])
    jumps = [abs(a - b) for a, b in zip(ious, ious[1:]) if a is not None and b is not None]
    out["iou_frame_to_frame_change"] = stats(jumps)
    out["iou_series"] = [[f["frame"], m["iou"] if m else None] for f, m in zip(frames, matches)]
    measured = [x for x in figs if x and x["markers"]["eye_px"] is not None]
    if measured:
        mk = {"source": measured[0]["markers"]["source"], "frames_measured": len(measured)}
        for band in ("eye", "chest"):
            share = [x["markers"][f"{band}_px"] / max(1, x["area_px"]) for x in measured
                     if x["markers"][f"{band}_px"] >= MARKER_MIN_PX]
            mk[f"{band}_band_frames_visible"] = len(share)
            mk[f"{band}_band_share_of_figure_when_visible"] = stats(share, 4)
        out["markers"] = mk
    else:
        out["markers"] = None
    return out


def summarise(frames: list[dict]) -> dict:
    keys = sorted({k for f in frames for k in list(f["figures"]) + list(f["match"])})
    out = {"frames": len(frames), "figures": {k: summarise_figure(frames, k) for k in keys}}
    unmatched = [f["persons_confident_unmatched"] for f in frames if f.get("persons_confident_unmatched") is not None]
    if unmatched:
        out["frames_with_confident_person_without_figure"] = sum(1 for n in unmatched if n > 0)
    return out


def headline(fig: dict) -> dict:
    """The few numbers shown in tables and on sheets."""
    def med(name):
        return (fig.get(name) or {}).get("median")
    i = fig.get("silhouette_iou") or {}
    mk = fig.get("markers") or {}
    return {"iou_median": i.get("median"), "iou_p10": i.get("p10"), "iou_min": i.get("min"),
            "centre_distance": med("centre_distance_over_person_height"),
            "top_edge_offset": med("top_edge_offset_over_person_height"),
            "bottom_edge_offset": med("bottom_edge_offset_over_person_height"),
            "height_ratio": med("height_ratio"), "width_ratio": med("width_ratio"), "area_ratio": med("area_ratio"),
            "eye_band_frames": mk.get("eye_band_frames_visible"), "chest_band_frames": mk.get("chest_band_frames_visible"),
            "frames": fig.get("frames_figure_visible"), "frames_matched": fig.get("frames_matched_to_person")}


def figure_line(key: str, fig: dict) -> str:
    h = headline(fig)

    def f(v, spec="{:.2f}"):
        return "n/a" if v is None else spec.format(v)
    line = (f"{key}: silhouette IoU median {f(h['iou_median'])} (p10 {f(h['iou_p10'])}, min {f(h['iou_min'])}); "
            f"centre {f(h['centre_distance'], '{:.3f}')} of person height; height ratio {f(h['height_ratio'])}")
    if h["eye_band_frames"] is not None:
        line += f"; eye band {h['eye_band_frames']}/{h['frames']} frames, chest band {h['chest_band_frames']}/{h['frames']}"
    return line


def half_size(width: int, height: int, max_half_height: int) -> tuple[int, int]:
    """Size of one half of a stacked video as it is measured: native, or scaled down to `max_half_height`."""
    if height % 2 or width < 2 or height < 4:
        raise ValidationError(f"A stacked comparison video needs an even height; this one is {width}x{height}")
    hh = height // 2
    if hh <= max_half_height:
        return width, hh
    w = max(2, round(width * max_half_height / hh / 2) * 2)
    return w, max_half_height


def keep_frames(frames: list[int], count: int) -> list[int]:
    """`count` frames spread evenly over the list, first and last included."""
    if count <= 0 or not frames:
        return []
    if len(frames) <= count:
        return list(frames)
    return sorted({frames[round(i * (len(frames) - 1) / (count - 1))] for i in range(count)}) if count > 1 \
        else [frames[0]]


def load_context(path: Path | None) -> dict | None:
    """The reference samples' own benchmark numbers, shown beside a result for orientation. Not thresholds."""
    if not path or not Path(path).is_file():
        return None
    doc = read_json(path)
    if doc.get("schema") != CONTEXT_SCHEMA or not isinstance(doc.get("samples"), dict):
        raise ValidationError(f"{path} is not a {CONTEXT_SCHEMA} document")
    return doc


def make_context(reports: dict[str, dict], *, note: str) -> dict:
    """Context document from benchmark reports of reference samples: {sample id: report}."""
    samples = {}
    for sid, rep in reports.items():
        if rep.get("schema") != SCHEMA:
            raise ValidationError(f"{sid}: not a {SCHEMA} report")
        samples[sid] = {"video_sha256": rep["inputs"].get("video_sha256"), "frames": rep["summary"]["frames"],
                        "half_size": rep["method"]["half_size"],
                        "figures": {k: headline(v) for k, v in rep["summary"]["figures"].items()}}
    return {"schema": CONTEXT_SCHEMA, "created_at": utc_now(), "kind": KIND, "note": note, "samples": samples}


# ---------------------------------------------------------------- orchestration

class Benchmark:
    def __init__(self, recon, *, person_provider: dict | None = None):
        self.r = recon
        self.p = recon.p
        self.cfg = recon.cfg
        self.person_provider = person_provider      # tests only: {"provider": "colour", "colour": "green"}

    # ------------------------------------------------------------ shared

    def _worker_sha(self) -> str:
        return sha256_file(WORKER)

    def _run_worker(self, python: Path, job: dict, folder: Path, name: str):
        job_path = folder / f"{name}-job.json"
        write_json_new(job_path, job)
        run = run_tool([python, "-I", "-B", WORKER, job_path], timeout=self.cfg.benchmark.timeout_s, check=False,
                       runner=self.p.runner)
        (folder / f"{name}.log").write_text(f"exit {run.returncode}\n--- stdout ---\n{run.stdout[-20000:]}\n"
                                            f"--- stderr ---\n{run.stderr[-20000:]}", encoding="utf-8")
        return run

    def _measure(self, python: Path, job: dict, folder: Path) -> dict:
        run = self._run_worker(python, job, folder, "measure")
        rep_path = Path(job["report"])
        rep = read_json(rep_path) if rep_path.is_file() else None
        if run.returncode != 0 or not rep or rep.get("status") != "ok":
            raise ToolError(f"Benchmark worker failed: {(rep or {}).get('error') or 'no report'} "
                            f"(log {folder / 'measure.log'})", code="benchmark_worker_failed")
        return rep

    def _sheet(self, python: Path, folder: Path, rep: dict, summary: dict, *, title: str, subtitle: str,
               person_legend: str, frames: set | None = None, name: str = "contact-sheet") -> str | None:
        """`frames`: only these kept frames (v0.7 R3: one sheet per shot); `name`: file stem of the sheet."""
        kept = sorted((int(k), v) for k, v in rep["kept"].items() if frames is None or int(k) in frames)
        if not kept:
            return None
        by_frame = {f["frame"]: f for f in rep["frames"]}
        cells = []
        for n, paths in kept[:6]:
            label = f"frame {n}"
            for key, m in by_frame[n]["match"].items():
                if m:
                    label += f"   {key} IoU {m['iou']:.2f}"
            cells.append({"label": label, **paths})
        job = {"mode": "sheet", "out": str(folder / f"{name}.png"), "title": title, "subtitle": subtitle,
               "lines": [figure_line(k, v) for k, v in summary["figures"].items()][:4],
               "person_legend": person_legend,
               "note": "Diagnostics by this workspace, not official QC. Sample numbers are context, not thresholds.",
               "cells": cells}
        log_name = "sheet" if name == "contact-sheet" else f"sheet-{name}"
        run = self._run_worker(python, job, folder, log_name)
        if run.returncode != 0 or not (folder / f"{name}.png").is_file():
            raise ToolError(f"The contact sheet could not be drawn (log {folder / (log_name + '.log')})",
                            code="benchmark_worker_failed")
        return f"{name}.png"

    def _document(self, *, mode, label, inputs, method, rep, summary, sheet, folder, extra=None) -> dict:
        ctx_path = self.cfg.benchmark_context()
        doc = {"schema": SCHEMA, "created_at": utc_now(), "pipeline_version": __version__, "mode": mode,
               "label": label, "kind": KIND, "inputs": inputs,
               "method": {**method, "worker": WORKER.name, "worker_sha256": self._worker_sha(),
                          "worker_version": rep.get("worker_version"), "half_size": rep["runtime"]["half_size"],
                          "reference": "docs/REFERENCE_BENCHMARKS.md"},
               "runtime": rep["runtime"], "summary": summary,
               "reference_context": load_context(ctx_path),
               "files": {"sheet": sheet, "kept_frames": {k: {n: Path(p).relative_to(folder).as_posix()
                                                             for n, p in v.items()} for k, v in rep["kept"].items()}},
               "frames": rep["frames"]}
        doc.update(extra or {})
        write_json_new(folder / "benchmark.json", doc)
        make_read_only(folder / "benchmark.json")
        return doc

    def _detector(self) -> tuple[Path, str]:
        """The person detector's weights, verified against the configured SHA-256 (the pose model is not needed)."""
        path, declared = self.cfg.vision_models()["detector"]
        if path is None:
            raise ValidationError("The person detector's weights are not configured ([qc] vision_weights or "
                                  "[vision] detector_weights)")
        if not path.is_file():
            raise ValidationError(f"Detector weights not found: {path}")
        actual = sha256_file(path)
        if not declared:
            raise ValidationError(f"No SHA-256 is declared for the detector weights {path}", code="weights_mismatch")
        if actual != declared:
            raise ValidationError(f"Detector weights {path} have SHA-256 {actual}, config declares {declared}",
                                  code="weights_mismatch")
        return path, actual

    # ------------------------------------------------------------ video

    def video(self, path: Path, *, label: str | None = None, out: Path | None = None, device: str | None = None,
              max_frames: int | None = None, progress=None) -> dict:
        from .vision import Vision
        log = progress or (lambda m: None)
        b = self.cfg.benchmark
        path = Path(path).resolve()
        if not path.is_file():
            raise ValidationError(f"Comparison video not found: {path}")
        if max_frames is not None and max_frames < 1:
            raise ValidationError("--max-frames must be at least 1")
        label = label or path.stem
        if not label or any(c in label for c in '\\/:*?"<>|') or label.startswith("."):
            raise ValidationError(f"Label {label!r} cannot be used as a folder name")
        video_sha = sha256_file(path)
        probe = media.summarize(media.probe(self.p._tool("ffprobe"), path, count_frames=True,
                                            timeout=self.cfg.tools.timeout_s, runner=self.p.runner))["video"]
        if not probe["width"] or not probe["height"] or not probe["frame_count"]:
            raise ValidationError(f"ffprobe gave no size or frame count for {path}")
        w, h = half_size(probe["width"], probe["height"], b.half_height)
        total = probe["frame_count"] if max_frames is None else min(probe["frame_count"], max_frames)
        if out is not None:
            folder = Path(out).resolve()
            if folder.exists():
                raise ValidationError(f"{folder} exists; the benchmark never overwrites")
        else:
            root = self.cfg.paths.tasks_dir / "benchmarks"
            root.mkdir(parents=True, exist_ok=True)
            folder = unique_child(root, f"{label}-{stamp()}")
        folder.mkdir(parents=True)
        cache_info = None
        if self.person_provider:
            person, python, selected = dict(self.person_provider), self.cfg.vision_python(), None
        else:
            vis = Vision(self.p)
            weights, weights_sha = self._detector()
            key_doc = {"video_sha256": video_sha, "half_size": [w, h], "detector_sha256": weights_sha,
                       "min_score": PERSON_MIN_SCORE, "mask_threshold": PERSON_MASK_THRESHOLD,
                       "scale": "ffmpeg scale flags=area", "cache_format": 1}
            key = hashlib.sha256(json.dumps(key_doc, sort_keys=True).encode()).hexdigest()
            cache_dir = self.cfg.paths.tasks_dir / "cache" / "benchmark" / key[:16]
            cache_dir.mkdir(parents=True, exist_ok=True)
            key_file = cache_dir / "key.json"
            if key_file.is_file():
                known = read_json(key_file)
                if known.get("cache_key") != key:
                    raise StateError(f"{cache_dir} belongs to another cache key (16-hex collision or tampering)")
            else:
                known = {"cache_key": key, "inputs": key_doc, "created_at": utc_now(), "frames_complete": 0}
                write_json_atomic(key_file, known)
            have = sum((cache_dir / f"{i:06d}.npz").is_file() for i in range(total))
            if have >= total:
                python, selected, dev = self.cfg.vision_python(), None, "cpu"     # no model is loaded
                log(f"person masks: all {total} frames are cached ({cache_dir.name})")
            else:
                selected = vis.select_runtime(device or self.cfg.vision.device, folder / "jobs")
                python, dev = selected["python"], selected["device"]
                log(f"person masks: Mask R-CNN on {dev} for {total - have} of {total} frames"
                    + (f" (fallback: {selected['fallback']['reason']})" if selected.get("fallback") else ""))
            person = {"provider": "torch", "weights": str(weights), "weights_sha256": weights_sha,
                      "min_score": PERSON_MIN_SCORE, "mask_threshold": PERSON_MASK_THRESHOLD, "device": dev}
            cache_info = {"key": key, "dir": str(cache_dir), "frames_cached_before": have}
        keep = keep_frames(list(range(total)), b.sheet_frames)
        job = {"mode": "video", "out_dir": str(folder / "work"), "report": str(folder / "measure-report.json"),
               "ffmpeg": str(self.p._tool("ffmpeg")), "keep": keep, "min_fraction": b.min_figure_fraction,
               "video": str(path), "half_w": w, "half_h": h, "max_frames": max_frames, "person": person,
               "cache_dir": cache_info["dir"] if cache_info else None}
        log(f"measuring {total} frames at {w}x{h} per half")
        rep = self._measure(python, job, folder)
        if cache_info and max_frames is None:
            known = read_json(Path(cache_info["dir"]) / "key.json")
            known["frames_complete"] = rep["runtime"]["frames_read"]
            write_json_atomic(Path(cache_info["dir"]) / "key.json", known)
        summary = summarise(rep["frames"])
        legend = "person mask (Mask R-CNN)" if person["provider"] == "torch" else "person mask (test colour)"
        sheet = self._sheet(python, folder, rep, summary, title=f"{label}  (benchmark of a comparison video)",
                            subtitle=f"{path.name}: {probe['width']}x{probe['height']}, {probe['frame_count']} frames; "
                                     f"measured at {w}x{h} per half", person_legend=legend)
        doc = self._document(
            mode="video", label=label, folder=folder, rep=rep, summary=summary, sheet=sheet,
            inputs={"video": str(path), "video_sha256": video_sha, "width": probe["width"], "height": probe["height"],
                    "frame_count": probe["frame_count"], "max_frames": max_frames},
            method={"person_mask": person, "figure_mask": "colour segmentation of the reconstruction half",
                    "matching": "each figure is paired with the person mask it overlaps most",
                    "markers": "pale compact bands enclosed by the figure (colour)",
                    "min_figure_fraction": b.min_figure_fraction},
            extra={"cache": cache_info, "device": {k: selected[k] for k in ("device", "requested", "fallback")}
                   if selected else None})
        self.p._event("info", "benchmark_video", command="reconstruct benchmark", label=label,
                      folder=str(folder), frames=summary["frames"])
        return {"folder": folder, "document": doc}

    # ------------------------------------------------------------ candidate

    def candidate(self, *, record: str | None = None, every: int = 1, percent: int | None = None,
                  progress=None) -> dict:
        from .production import Production
        from .reconschema import validate_constraints
        from .reconstruct import MaskStore
        from .sceneplan import canonical, validate_plan
        log = progress or (lambda m: None)
        b = self.cfg.benchmark
        if every < 1:
            raise ValidationError("--every must be at least 1")
        percent = b.percent if percent is None else percent
        if not 10 <= percent <= 100:
            raise ValidationError("--percent must be between 10 and 100")
        task_id, state, task_dir = self.r._load("reconstruct benchmark")
        path, doc = self.r._record(state, task_dir, record)
        if doc.get("status") != "valid":
            raise StateError(f"Record {doc.get('id')} is not valid ({doc.get('status')})")
        obs_path = task_dir / doc["inputs"]["observations"]
        if sha256_file(obs_path) != doc["inputs"]["observations_sha256"]:
            raise StateError(f"The observations used by record {doc['id']} changed")
        odoc = read_json(obs_path)
        spec_path, spec = self.r._spec()
        # (v0.7 R3) a record is one or several single-shot records; every measurement stays inside one of them
        from . import shots as SH
        from .reconstruct import segment_records
        subs = segment_records(doc)
        for sub in subs:
            validate_constraints(read_json(path.parent / (sub.get("constraints_file") or "constraints.json")),
                                 observations=SH.view(odoc, sub["segment"]) if sub.get("segment") else odoc,
                                 spec=spec, allow_empty=bool(sub.get("segment")))
        # (v0.7 R4) a shot without a character has nothing to measure: none of its frames is rendered here
        seg_frames = [[cf["frame"] for cf in sub["solver_result"]["camera"]["per_frame"]][::every]
                      if sub["solver_result"]["characters"] else [] for sub in subs]
        all_frames = [cf["frame"] for sub in subs for cf in sub["solver_result"]["camera"]["per_frame"]]
        chosen = [f for fr in seg_frames for f in fr]
        chars_all = [ch for sub in subs for ch in sub["solver_result"]["characters"]]
        frame_chars = {f: sub["solver_result"]["characters"] for sub, fr in zip(subs, seg_frames) for f in fr}
        plan_path = path.parent / doc["scene_plan"]["file"]
        if sha256_file(plan_path) != doc["scene_plan"]["file_sha256"]:
            raise StateError("The stored scene plan differs from its recorded fingerprint")
        prod = Production(self.p)
        adapter = prod._blender()
        version = adapter.check_version()
        if not version["exact_match"]:
            raise ToolError(f"Blender {version['actual']} is not the required {version['expected']}")
        model = self.cfg.paths.character_model
        if not model or not model.is_file():
            raise StateError(f"[paths] character_model is not configured or missing ({model})")
        source = self.p._verify_source(state, task_dir)
        staging = prod._staging(task_id, "bench")
        tpl = staging / "input" / "character-model.blend"
        tpl.parent.mkdir()
        model_sha = sha256_file(model)
        if copy_new(model, tpl) != model_sha:
            raise StateError("The character model changed while it was copied")
        make_read_only(tpl)
        plan = validate_plan(read_json(plan_path), spec=spec, task=state)      # normalised, as `yb build` does
        plan_copy = staging / "plan.json"
        with open(plan_copy, "x", encoding="utf-8", newline="\n") as fh:
            fh.write(canonical(plan))
        spec_copy = staging / "base-model-spec.json"
        copy_new(spec_path, spec_copy)
        out_blend = staging / "out" / "bench.blend"
        out_blend.parent.mkdir()
        log("building the candidate's plan in staging (Blender)")
        bl = adapter.run_script(SCRIPTS / "build_scene.py", blend=tpl,
                                script_args=["--plan", plan_copy, "--spec", spec_copy, "--out", out_blend,
                                             "--report", staging / "build-report.json"],
                                log_path=staging / "logs" / "build-blender.log", timeout=self.cfg.build.timeout_s)
        if bl.returncode != 0 or not out_blend.is_file():
            failed = prod._fail_staging(staging)
            raise ToolError(f"Benchmark build failed (exit {bl.returncode}); see {failed or staging}")
        if sha256_file(tpl) != model_sha:
            raise StateError("The template copy was modified by the build")
        built = read_json(staging / "build-report.json")
        fs = doc["scene_plan"]["frame_start"]
        roots = [ch["character"] for ch in chars_all]
        marker_objects, with_markers = {}, set()
        for root in roots:
            ch = (built.get("characters") or {}).get(root) or {}
            if ch.get("marker_material") and (ch.get("marker_faces") or {}).get("head") \
                    and (ch.get("marker_faces") or {}).get("torso"):
                marker_objects[ch["parts"]["head"]] = "eye"
                marker_objects[ch["parts"]["torso"]] = "chest"
                with_markers.add(root)
        keep = sorted({f for fr in seg_frames for f in keep_frames(fr, b.sheet_frames)})   # per shot
        args = ["--out", staging / "render", "--frames", ",".join(str(fs + f) for f in chosen),
                "--roots", ",".join(roots), "--percent", str(int(percent)), "--info", staging / "render-info.json",
                "--shaded-frames", ",".join(str(fs + f) for f in keep), "--shaded-materials"]
        if marker_objects:
            write_json_new(staging / "markers.json", marker_objects)
            args += ["--markers", staging / "markers.json"]
        log(f"rendering {len(chosen)} frames at {percent}% (Workbench ID"
            + (", markers" if marker_objects else "") + f"; shaded for {len(keep)})")
        rd = adapter.run_script(SCRIPTS / "render_diag.py", blend=out_blend, writable_root=staging, script_args=args,
                                log_path=staging / "logs" / "render-blender.log", timeout=self.cfg.benchmark.timeout_s)
        if rd.returncode != 0 or not (staging / "render-info.json").is_file():
            failed = prod._fail_staging(staging)
            raise ToolError(f"Benchmark render failed (exit {rd.returncode}); see {failed or staging}")
        info = read_json(staging / "render-info.json")
        shot_render = None
        if plan.get("shots"):
            # the camera Blender rendered each frame with (camera-bound markers) must be the frame's shot camera,
            # and every character of another shot must be hidden on it
            from .projection import plan_camera_doc
            wrong = []
            for f in chosen:
                want = plan_camera_doc(plan, fs + f)["name"]
                got = (info.get("cameras") or {}).get(str(fs + f))
                mine = {ch["character"] for ch in frame_chars[f]}
                hidden = set((info.get("hidden_roots") or {}).get(str(fs + f)) or [])
                if got != want or hidden != set(roots) - mine:
                    wrong.append(f"source frame {f} (Blender {fs + f}): camera {got}, expected {want}; hidden "
                                 f"{sorted(hidden)}, expected {sorted(set(roots) - mine)}")
            if wrong:
                failed = prod._fail_staging(staging)
                raise ToolError("The rendered scene does not switch shots as planned: " + "; ".join(wrong[:5])
                                + f" (see {failed or staging})", code="shot_switch_mismatch")
            shot_render = {"frames_checked": len(chosen), "cameras": info.get("cameras"),
                           "verdict": "every rendered frame used its shot's camera and showed only its shot's "
                                      "characters"}
        masks = MaskStore(obs_path.parent)
        tracks = {t["track_id"]: t for t in odoc["tracks"]}
        rows = {ch["character"]: {r["frame"]: r for r in tracks[ch["track_id"]]["observations"]}
                for ch in chars_all}
        jf = []
        for f in chosen:
            chars = []
            for ch in frame_chars[f]:
                root = ch["character"]
                row = rows[root].get(f)
                chars.append({"root": root, "colour": info["colours"][root], "markers": root in with_markers,
                              "observed_mask": masks(f, row["detection"]) if row and not row.get("predicted")
                              and row.get("detection") else None})
            jf.append({"frame": f, "ids": str(staging / "render" / f"ids-{fs + f:04d}.png"),
                       "shaded": str(staging / "render" / f"shaded-{fs + f:04d}.png") if f in keep else None,
                       "markers": str(staging / "render" / f"markers-{fs + f:04d}.png") if marker_objects else None,
                       "characters": chars})
        folder = unique_child(task_dir / "reconstruction", f"benchmark-{doc['id']}-{stamp()}")
        folder.mkdir()
        python = self.cfg.vision_python()
        job = {"mode": "render", "out_dir": str(folder / "work"), "report": str(folder / "measure-report.json"),
               "ffmpeg": str(self.p._tool("ffmpeg")), "keep": keep, "min_fraction": b.min_figure_fraction,
               "source": str(source), "frames": jf,
               "marker_colours": (info.get("markers") or {}).get("colours")}
        log("measuring the rendered silhouettes against the observed masks (vision venv)")
        rep = self._measure(python, job, folder)
        summary = summarise(rep["frames"])
        segments_doc = None
        if doc.get("multi_shot"):
            # per shot: its own statistics (frame-to-frame changes inside the shot only) and its own sheet
            by_frame = {fr_["frame"]: fr_ for fr_ in rep["frames"]}
            segments_doc = []
            for sub, fr in zip(subs, seg_frames):
                sid = sub["segment"]
                if not sub["solver_result"]["characters"]:       # (v0.7 R4) camera only: reported, not measured
                    segments_doc.append({"segment": sid, "source_frames": sub["segment_frames"],
                                         "frames_measured": 0, "frames": [], "characters": [],
                                         "no_character": True, "summary": {"frames": 0, "figures": {}},
                                         "sheet": None})
                    continue
                ssum = summarise([by_frame[f] for f in fr if f in by_frame])
                ssheet = self._sheet(
                    python, folder, rep, ssum, frames=set(fr), name=f"contact-sheet-{sid}",
                    title=f"{doc['id']}  shot {sid}  (EXPERIMENTAL candidate; benchmark, not official QC)",
                    subtitle=f"task {task_id}; shot {sid}: source frames {sub['segment_frames'][0]}.."
                             f"{sub['segment_frames'][1]}, {len(fr)} measured; rendered at "
                             f"{info['size'][0]}x{info['size'][1]} ({percent}%)",
                    person_legend="person mask (observed, yb vision)")
                segments_doc.append({"segment": sid, "source_frames": sub["segment_frames"],
                                     "frames_measured": len(fr), "frames": fr,
                                     "characters": [c["character"] for c in sub["solver_result"]["characters"]],
                                     "summary": ssum, "sheet": ssheet})
            summary = {"frames": len(rep["frames"]),
                       "figures": {k: v for sd in segments_doc for k, v in sd["summary"]["figures"].items()},
                       "note": "figures are measured inside their own shot; no statistic spans a cut"}
            sheet = next((sd["sheet"] for sd in segments_doc if sd["sheet"]), None)
        else:
            sheet = self._sheet(python, folder, rep, summary,
                                title=f"{doc['id']}  (EXPERIMENTAL candidate; benchmark, not official QC)",
                                subtitle=f"task {task_id}; {len(chosen)} of {len(all_frames)} record frames; "
                                         f"rendered at {info['size'][0]}x{info['size'][1]} ({percent}%)",
                                person_legend="person mask (observed, yb vision)")
        out = self._document(
            mode="candidate", label=doc["id"], folder=folder, rep=rep, summary=summary, sheet=sheet,
            inputs={"task_id": task_id, "record": doc["id"],
                    "record_file": path.relative_to(task_dir).as_posix(), "record_sha256": sha256_file(path),
                    "scene_plan_sha256": doc["scene_plan"]["file_sha256"],
                    "observations": doc["inputs"]["observations"],
                    "observations_sha256": doc["inputs"]["observations_sha256"],
                    "source_sha256": state["source_video"]["sha256"], "character_model_sha256": model_sha,
                    "base_model_spec_sha256": sha256_file(spec_path), "frames": chosen, "every": every},
            method={"person_mask": {"provider": "observations",
                                    "note": "the observed mask of the character's own track, resized to the render"},
                    "figure_mask": "the character's region in the Blender Workbench ID render (visible part)",
                    "matching": "by the record's track-to-character mapping",
                    "markers": "regions of the band faces in a flat marker render" if marker_objects
                    else "not measured: no character has marker bands",
                    "min_figure_fraction": b.min_figure_fraction, "percent": int(percent),
                    "render_size": info["size"], "blender_version": version["actual"],
                    "render_script_sha256": sha256_file(SCRIPTS / "render_diag.py"),
                    "build_script_sha256": sha256_file(SCRIPTS / "build_scene.py")},
            extra={"staging": str(staging), "characters": {
                root: {"track_id": ch["track_id"], "height_m": (built["characters"][root] or {}).get("height_m"),
                       "markers": root in with_markers}
                for root, ch in ((c["character"], c) for c in chars_all)},
                **({"segments": segments_doc, "coverage": doc.get("coverage"), "shot_render": shot_render,
                    "sheets": {sd["segment"]: sd["sheet"] for sd in segments_doc}} if segments_doc else {})})
        with self.r.store.lock():
            st = self.r._load("reconstruct benchmark")[1]
            add_history(st, "reconstruction_benchmarked", id=doc["id"], frames=len(chosen),
                        folder=folder.relative_to(task_dir).as_posix())
            self.r.store.save(st)
        return {"folder": folder, "document": out}


def current(doc: dict, *, task_dir: Path | None = None) -> list[str]:
    """Reasons why a benchmark report no longer describes its inputs (empty list = still current). Compares the
    recorded fingerprints with the files as they are now; a missing file is a reason."""
    reasons = []

    def check(name, path, want):
        if not Path(path).is_file():
            reasons.append(f"{name} is missing ({path})")
        elif sha256_file(Path(path)) != want:
            reasons.append(f"{name} changed since the benchmark")
    if sha256_file(WORKER) != doc["method"]["worker_sha256"]:
        reasons.append("the benchmark worker changed since the benchmark")
    i = doc["inputs"]
    if doc["mode"] == "video":
        check("the video", i["video"], i["video_sha256"])
    else:
        if task_dir is None:
            raise ValidationError("A candidate benchmark is checked inside its task")
        check("the record", task_dir / i["record_file"], i["record_sha256"])
        check("the observations", task_dir / i["observations"], i["observations_sha256"])
    return reasons
