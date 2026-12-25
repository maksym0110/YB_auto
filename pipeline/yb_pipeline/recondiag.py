"""(v0.6) `yb reconstruct diagnose`: rendered diagnostics of one reconstruction record (candidate).

1. a NEW staging folder: copies of the character model (read-only), the record's scene plan and the spec;
2. Blender builds the plan there (build_scene.py, the same builder as `yb build`) - the task's working scene, the
   original project and every submitted file are never opened;
3. Blender renders the chosen frames from the scene camera (render_diag.py): a shaded image and a per-character ID
   image whose colour regions are the VISIBLE rendered silhouettes (occlusion resolved by the renderer);
4. the panel worker (vision venv, numpy + PIL) extracts the same source frames with FFmpeg, measures the rendered
   visible-region IoU against the observed masks and draws the 3 x 3 panels.
Output: <task>/reconstruction/diagnostics-<record>-<stamp>/ (report.json, panels, render info). Rendered figures are
labelled `rendered`; they are not the solver's proxy and not official QC.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import kinematics as K
from . import observations as obs
from . import posefit as PF
from . import poseprior as PP
from . import reconreliab as RL
from .errors import StateError, ToolError
from .fsutil import copy_new, make_read_only, read_json, sha256_file, stamp, unique_child, utc_now, write_json_new
from .proc import run_tool
from .projection import Camera, Raster
from .state import add_history

SCRIPTS = Path(__file__).parent / "blender_scripts"
PANEL_WORKER = Path(__file__).parent / "diag_worker" / "panels.py"


def choose_frames(metrics: dict, all_frames: list[int], count: int) -> list[int]:
    """Worst plausibility and keypoint-error frames first, then evenly spaced frames, `count` in all."""
    out = []
    for m in metrics["characters"].values():
        for w in m["plausibility"]["worst_frames"][:2] + m["worst_frames_keypoint_error"][:2]:
            if w["frame"] not in out:
                out.append(w["frame"])
    out = out[:max(1, count // 2 + 1)]
    k = max(count - len(out), 0)
    for i in range(k):
        f = all_frames[round(i * (len(all_frames) - 1) / max(k - 1, 1))]
        if f not in out:
            out.append(f)
    return sorted(out)[:count]


def frame_texts(ch_doc, cc, model, lo, hi, floor, seat_h, posture, rel_frame, per_frame) -> dict:
    x = PF.from_pose(tuple(per_frame["x"]["root_xy"]), per_frame["x"]["root_yaw_deg"], per_frame["x"]["parts"],
                     per_frame["x"]["torso_z"])
    pl = PP.assess(x, model, lo, hi, posture=posture, floor_z=floor, seat_height=seat_h)
    post = [f"{pl['label']} (score {pl['score']})"] + [f"{i['kind']}: {i.get('detail', '')}"[:80] for i in pl["issues"]]
    contact = [f"{i['kind']}: {i.get('detail', '')}"[:80] for i in pl["issues"] if i["kind"] == "contact"]
    if per_frame.get("penetration_m"):
        contact.append(f"floor penetration {per_frame['penetration_m']} m")
    contact.append(f"seat: {'known ' + str(round(seat_h, 3)) + ' m' if seat_h is not None else 'none (not modelled)'}")
    relt = []
    if rel_frame:
        relt.append(f"torso: {rel_frame['torso_estimate']}")
        relt += [f"{r}: {s}" for r, s in rel_frame["regions"].items()]
        relt += [f"flag {f}" for f in rel_frame["flags"]][:4]
    src = per_frame.get("pose_source") or {}
    if src:
        relt.append("pose: " + ", ".join(f"{k}={v.split(' (')[0]}" for k, v in list(src.items())[:4]))
    return {"posture": post, "contact": contact, "reliability": relt, "plausibility": pl}


class Diagnostics:
    def __init__(self, recon):
        self.r = recon
        self.p = recon.p
        self.cfg = recon.cfg

    def run(self, *, record: str | None = None, frames: list[int] | None = None, count: int = 6,
            percent: int = 50, progress=None) -> dict:
        from .production import Production
        from .vision import Vision
        log = progress or (lambda m: None)
        task_id, state, task_dir = self.r._load("reconstruct diagnose")
        # (v0.7 R3) one or several shots: every part is a single-shot record with its own observations view
        path, doc, odoc, parts = self.r._measure_all(state, task_dir, record)
        multi = bool(doc.get("multi_shot"))
        part_frames = [[cf["frame"] for cf in p["record"]["solver_result"]["camera"]["per_frame"]] for p in parts]
        all_frames = [f for fr in part_frames for f in fr]
        if frames:
            bad = [f for f in frames if f not in all_frames]
            if bad:
                raise StateError(f"Frames {bad} are not in record {doc['id']}")
            chosen = sorted(set(frames))
        else:
            # every shot gets frames: at least one each, the rest in proportion to its length
            share = [max(1, round(count * len(fr) / max(len(all_frames), 1))) for fr in part_frames]
            chosen = sorted({f for p, fr, n in zip(parts, part_frames, share)
                             for f in choose_frames(p["metrics"], fr, min(n, len(fr)))})
        part_of = {f: i for i, fr in enumerate(part_frames) for f in fr}
        metrics = parts[0]["metrics"] if not multi else {
            "record": doc["id"], "multi_shot": True,
            "segments": {p["segment"]: p["metrics"] for p in parts},
            "characters": {k: v for p in parts for k, v in p["metrics"]["characters"].items()}}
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
        spec_path, spec = self.r._spec()
        staging = prod._staging(task_id, "diag")
        tpl = staging / "input" / "character-model.blend"
        tpl.parent.mkdir()
        model_sha = sha256_file(model)
        if copy_new(model, tpl) != model_sha:
            raise StateError("The character model changed while it was copied")
        make_read_only(tpl)
        plan_copy = staging / "plan.json"
        from .sceneplan import canonical, validate_plan
        plan = validate_plan(read_json(plan_path), spec=spec, task=state)      # normalised, as `yb build` does
        with open(plan_copy, "x", encoding="utf-8", newline="\n") as fh:
            fh.write(canonical(plan))
        spec_copy = staging / "base-model-spec.json"
        copy_new(spec_path, spec_copy)
        out_blend = staging / "out" / "diag.blend"
        out_blend.parent.mkdir()
        log("building the candidate's plan in staging (Blender)")
        b = adapter.run_script(SCRIPTS / "build_scene.py", blend=tpl,
                               script_args=["--plan", plan_copy, "--spec", spec_copy, "--out", out_blend,
                                            "--report", staging / "build-report.json"],
                               log_path=staging / "logs" / "build-blender.log", timeout=self.cfg.build.timeout_s)
        if b.returncode != 0 or not out_blend.is_file():
            prod._fail_staging(staging)
            raise ToolError(f"Diagnostic build failed (exit {b.returncode}); see {staging}-FAILED/logs")
        if sha256_file(tpl) != model_sha:
            raise StateError("The template copy was modified by the build")
        fs = doc["scene_plan"]["frame_start"]
        roots = [ch["character"] for p in parts for ch in p["record"]["solver_result"]["characters"]]
        log(f"rendering frames {chosen} at {percent}% (Workbench shaded + ID)")
        rd = adapter.run_script(SCRIPTS / "render_diag.py", blend=out_blend, writable_root=staging,
                                script_args=["--out", staging / "render", "--frames",
                                             ",".join(str(fs + f) for f in chosen), "--roots", ",".join(roots),
                                             "--percent", str(int(percent)), "--info", staging / "render-info.json"],
                                log_path=staging / "logs" / "render-blender.log", timeout=self.cfg.build.timeout_s)
        if rd.returncode != 0 or not (staging / "render-info.json").is_file():
            prod._fail_staging(staging)
            raise ToolError(f"Diagnostic render failed (exit {rd.returncode}); see {staging}-FAILED/logs")
        info = read_json(staging / "render-info.json")
        # panel job
        from .reconstruct import MaskStore
        obs_path = task_dir / doc["inputs"]["observations"]
        masks = MaskStore(obs_path.parent)
        w, h = odoc["source"]["width"], odoc["source"]["height"]
        raster = Raster(w, h)
        tracks = {t["track_id"]: t for t in odoc["tracks"]}
        cams, ctx, floors, configs = {}, {}, {}, {}
        from .reconmetrics import _seat
        for p in parts:
            sub, c, view = p["record"], p["constraints"], p["observations"]
            res = sub["solver_result"]
            sw = sub["camera_assumptions"]["sensor_width"]["value"]
            for cf in res["camera"]["per_frame"]:
                cams[cf["frame"]] = Camera(tuple(cf["location"]), tuple(cf["rotation_deg"]), cf["lens"], sw)
            for ch in res["characters"]:
                cc = c["characters"][ch["character"]]
                mdl = K.model_for(spec, ch)
                seat = _seat(cc, res["floor_z"])
                lo, hi = PF.bounds(cc["limits"], cc["posture"]["value"], mdl, seat)
                rel = RL.assess_track(tracks[ch["track_id"]], view, character=cc, posture=cc["posture"]["value"],
                                      masks=masks)
                ctx[ch["character"]] = (mdl, lo, hi, seat, {fr["frame"]: fr for fr in rel["frames"]},
                                        {r["frame"]: r for r in tracks[ch["track_id"]]["observations"]},
                                        {d["frame"]: d for d in ch["per_frame"]}, cc)
                floors[ch["character"]], configs[ch["character"]] = res["floor_z"], sub["config"]
        jf, plaus = [], {}
        for f in chosen:
            chars = []
            for ch in parts[part_of[f]]["record"]["solver_result"]["characters"]:     # this frame's shot only
                mdl, lo, hi, seat, relf, rows, per, cc = ctx[ch["character"]]
                floor = floors[ch["character"]]
                pf = per[f]
                x = PF.from_pose(tuple(pf["x"]["root_xy"]), pf["x"]["root_yaw_deg"], pf["x"]["parts"],
                                 pf["x"]["torso_z"])
                prob = PF.FrameProblem(mdl, cams[f], raster, keypoints={}, scale_px=100,
                                       solver=configs[ch["character"]], posture="unknown", floor_z=floor)
                lm2d, _ = prob.landmarks_2d(x)
                row = rows.get(f)
                kps = (row or {}).get("keypoints") or {}
                txt = frame_texts(ch, cc, mdl, lo, hi, floor, seat["height"] if seat else None,
                                  cc["posture"]["value"], relf.get(f), pf)
                plaus.setdefault(ch["character"], {})[f] = txt.pop("plausibility")
                chars.append({"root": ch["character"], "colour": info["colours"][ch["character"]],
                              "observed_mask": masks(f, row["detection"]) if row and not row.get("predicted") else None,
                              "observed_kps": [[kps[n]["px"][0], kps[n]["px"][1], kps[n]["status"]]
                                               if kps.get(n) and kps[n].get("px") else None
                                               for n in obs.COCO_KEYPOINTS],
                              "model_kps": [[lm2d[n][0], lm2d[n][1]] if n in lm2d and lm2d[n][2] > 0 else None
                                            for n in obs.COCO_KEYPOINTS],
                              "text": txt})
            jf.append({"frame": f, "shaded": str(staging / "render" / f"shaded-{fs + f:04d}.png"),
                       "ids": str(staging / "render" / f"ids-{fs + f:04d}.png"), "characters": chars})
        out_dir = unique_child(task_dir / "reconstruction", f"diagnostics-{doc['id']}-{stamp()}")
        out_dir.mkdir()
        source = self.p._verify_source(state, task_dir)
        job = {"source": str(source), "ffmpeg": str(self.p._tool("ffmpeg")), "width": w, "height": h,
               "out_dir": str(out_dir / "panels"), "report": str(out_dir / "panels-report.json"),
               "title": f"{doc['id']}  (EXPERIMENTAL candidate; rendered diagnostics, not official QC)", "frames": jf}
        write_json_new(out_dir / "panel-job.json", job)
        python = Vision(self.p)._python()
        log("drawing panels and measuring rendered silhouettes (vision venv)")
        run = run_tool([python, "-I", "-B", PANEL_WORKER, out_dir / "panel-job.json"], timeout=1800, check=False,
                       runner=self.p.runner)
        (out_dir / "panels.log").write_text(f"exit {run.returncode}\n--- stdout ---\n{run.stdout[-20000:]}\n"
                                            f"--- stderr ---\n{run.stderr[-20000:]}", encoding="utf-8")
        rep = read_json(out_dir / "panels-report.json") if (out_dir / "panels-report.json").is_file() else None
        if run.returncode != 0 or not rep or rep.get("status") != "ok":
            raise ToolError(f"Panel worker failed: {(rep or {}).get('error')} (log {out_dir / 'panels.log'})")
        per_char = {}
        for fr in rep["frames"]:
            for root, mm in fr["characters"].items():
                if mm["rendered_iou_visible"] is not None:
                    per_char.setdefault(root, []).append(mm["rendered_iou_visible"])
        summary = {root: {"kind": "rendered", "frames": len(v), "rendered_iou_visible_mean": round(sum(v) / len(v), 4),
                          "rendered_iou_visible_min": round(min(v), 4)} for root, v in per_char.items()}
        seg_report = None
        if multi:
            # per shot: the frames rendered in it and its own rendered summary; the camera each frame was rendered
            # with (camera-bound markers) is in render.cameras
            seg_report = []
            for p, fr in zip(parts, part_frames):
                mine = [f for f in chosen if f in fr]
                roots_p = [ch["character"] for ch in p["record"]["solver_result"]["characters"]]
                seg_report.append({"segment": p["segment"], "source_frames": p["source_frames"], "frames": mine,
                                   # (v0.7 R4) a shot with its camera and nobody in it: "no character"
                                   **({"no_character": True, "note": "no character in this shot: the frames are "
                                       "rendered with its camera, nothing is measured"} if not roots_p else {}),
                                   "cameras": sorted({(info.get("cameras") or {}).get(str(fs + f)) for f in mine},
                                                     key=str),
                                   "rendered_summary": {r: summary[r] for r in roots_p if r in summary},
                                   "panels": [x for x in rep["written"]
                                              if any(f"{f:06d}" in Path(x).name or f"-{f:04d}" in Path(x).name
                                                     for f in mine)]})
        report = {"schema": "yb.reconstruction-diagnostics/1", "record": doc["id"], "created_at": utc_now(),
                  **({"multi_shot": True, "segments": seg_report, "coverage": doc.get("coverage")} if multi else {}),
                  "frames": chosen, "percent": int(percent), "render": info, "staging": str(staging),
                  "blender_version": version["actual"], "rendered": rep["frames"], "rendered_summary": summary,
                  "plausibility": {r: {str(f): {"label": p["label"], "score": p["score"],
                                                "issues": [i["kind"] for i in p["issues"]]} for f, p in d.items()}
                                   for r, d in plaus.items()},
                  "measured": metrics, "kinds": {"rendered": "Workbench ID render vs observed masks",
                                                 "measured": "reconmetrics (keypoints, plausibility, temporal)",
                                                 "proxy": "solver silhouette proxy (in the record)",
                                                 "official_qc": "not run"}}
        write_json_new(out_dir / "report.json", report)
        with self.r.store.lock():
            st = self.r._load("reconstruct diagnose")[1]
            add_history(st, "reconstruction_diagnosed", id=doc["id"], frames=chosen,
                        folder=out_dir.relative_to(task_dir).as_posix())
            self.r.store.save(st)
        return {"folder": out_dir, "report": report, "panels": rep["written"]}
