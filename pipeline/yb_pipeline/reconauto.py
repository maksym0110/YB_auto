"""(v0.7 R13-G) `yb reconstruct auto`: the two-stage reconstruction as one resumable command.

Stages (each one a write-once file <run>/stages/NN-<name>.json; a run folder <task>/reconstruction/auto-<stamp>/):

    01 validate      observations (fingerprint, shot segments and their boundary status), the constraints (task,
                     observations fingerprint, one block per shot), the track mappings and every declared input;
                     a dependency list: what is automatic, what is declared (by a person or an earlier step), what
                     is an assumption
    02 calibration   the camera: as the constraints declare it (a calibration's camera is checked against its file),
                     or the newest camera calibration of these observations applied to the constraints (yb camera
                     apply), or the constraints' assumed camera (no calibration: an assumption, review required)
    03 stage1_fit    every shot solved from the observations with the constraints WITHOUT declared contacts (and
                     without contact_weight); declared corrections applied; inherit=False (no earlier record read)
    04 stage1_eval   assessment, problems and motion / grounding diagnostics of the stage 1 record
    05 contacts      the declared contacts (constraints' characters.<root>.contacts): only declared ones, never
                     invented; each checked to lie inside its shot; none -> stage 2 is skipped
    06 stage2_fit    for every (shot, character) with declared contacts: that character's whole shot refitted from
                     the previous record with that record's stored constraints plus the shot's declared contacts
                     (stage2_constraints; chained; other shots keep their stored constraints and are carried over)
    07 stabilize     optional (--stabilize auto-v2 | auto-v1): yb reconstruct stabilize on the last record
    08 evaluate      the final record: assessment, problems, motion / grounding diagnostics, and the result class

Result (<run>/result.json, write-once): the records of every stage (all candidates; nothing is selected or made
current), the dependency list, `automation`: "fully_automatic" only when no declared or assumed input was used, else
"automatic_with_declared_inputs"; `review_required` with its reasons (unconfirmed mappings or shot boundaries,
assumed camera, failed stages, implausible frames, ...). A failed stage is written as NN-<name>.failed-<stamp>.json;
the stages that do not need it still run and the result says review required.

Resume: `--run auto-<stamp>` continues a run: stages with a stage file are skipped when their records still exist
with the same bytes; the inputs (constraints, corrections, calibration, observations, solver and stabilizer code) must
be the ones the run started with (else the run is stale: start a new one). A new run never reads an earlier run or
record. No t001 logic: shots, characters and frames come from the observations and the constraints."""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

from .errors import StateError, ValidationError
from .fsutil import read_json, sha256_file, stamp, unique_child, utc_now, write_json_new
from .state import add_history

RUN_SCHEMA = "yb.reconstruction-auto/1"
STAGES = ("validate", "calibration", "stage1_fit", "stage1_eval", "contacts", "stage2_fit", "stabilize", "evaluate")
STAGE2_ONLY_SOLVER_KEYS = ("contact_weight",)
CONFIRMED = ("confirmed", "measured")


def _stage_file(run: Path, i: int, name: str) -> Path:
    return run / "stages" / f"{i + 1:02d}-{name}.json"


def strip_contacts(constraints: dict) -> dict:
    """The constraints without declared contacts and without the contact-only solver settings (stage 1)."""
    out = copy.deepcopy(constraints)
    blocks = out["shots"] if "shots" in out else [out]
    for b in blocks:
        for ch in (b.get("characters") or {}).values():
            ch.pop("contacts", None)
        for k in STAGE2_ONLY_SOLVER_KEYS:
            (b.get("solver") or {}).pop(k, None)
    for k in STAGE2_ONLY_SOLVER_KEYS:
        (out.get("solver") or {}).pop(k, None)
    out["description"] = ((out.get("description") or "") + " | yb reconstruct auto stage 1: declared contacts "
                          "and contact-only solver settings removed")[:4000]
    return out


def stage2_constraints(stored: dict, full: dict, segment: str) -> dict:
    """Stage 2's constraints: the previous record's STORED constraints (which hold what stage 1 applied, e.g. the
    corrections), with the declared contacts and the contact-only solver settings of `segment` added from the full
    constraints. Every other shot keeps exactly its stored constraints, so the fit carries it over unchanged (R13: built
    from the full constraints instead, the other shots differed by the applied corrections and were solved again
    without them)."""
    out = copy.deepcopy(stored)
    fb = full["shots"] if "shots" in full else [dict(full, segment="A")]
    src = next((b for b in fb if b.get("segment", "A") == segment), None)
    blocks = out["shots"] if "shots" in out else [out]
    dst = next((b for b in blocks if b.get("segment", "A") == segment), None)
    if src is None or dst is None:
        raise ValidationError(f"shot {segment} is missing from the constraints", code="invalid_constraints")
    for root, ch in (src.get("characters") or {}).items():
        if ch.get("contacts"):
            dst.setdefault("characters", {}).setdefault(root, {})["contacts"] = copy.deepcopy(ch["contacts"])
    for k in STAGE2_ONLY_SOLVER_KEYS:
        v = (src.get("solver") or {}).get(k, (full.get("solver") or {}).get(k))
        if v is not None:
            dst.setdefault("solver", {})[k] = v
    out["description"] = ((out.get("description") or "") + f" | yb reconstruct auto stage 2: declared contacts of "
                          f"shot {segment} added to the stored constraints")[:4000]
    return out


def declared_contacts(constraints: dict, segments: list) -> list:
    """[(segment id, root, [contact, ...])] of the declared contacts, each checked to lie inside its shot."""
    out = []
    blocks = constraints["shots"] if "shots" in constraints else [dict(constraints, segment="A")]
    segs = {s["id"]: s for s in segments}
    for b in blocks:
        sid = b.get("segment", "A")
        sg = segs.get(sid)
        for root, ch in (b.get("characters") or {}).items():
            cs = ch.get("contacts") or []
            if not cs:
                continue
            for c in cs:
                a, z = (c.get("frames") or [None, None])[:2]
                if sg is None or a is None or not (sg["first_frame"] <= a <= z <= sg["last_frame"]):
                    raise ValidationError(f"declared contact of {root} frames {c.get('frames')} is not inside shot "
                                          f"{sid}", code="contact_outside_shot")
            out.append((sid, root, cs))
    return out


def dependencies(constraints: dict, observations: dict, corrections: list, calibration: dict) -> list:
    """What the run relies on, each {item, kind: automatic | declared | human_confirmed | assumed, detail}."""
    from . import shots as SH
    deps = [{"item": "observations", "kind": "automatic", "detail": f"yb vision analyze run "
             f"{observations.get('run_id')}"}]
    segs = SH.segments_of(observations)
    for b in ((observations.get("segments") or {}).get("boundaries") or []):
        deps.append({"item": f"shot boundary at source frame {b.get('frame')}",
                     "kind": "human_confirmed" if b.get("status") == "confirmed" else "automatic",
                     "detail": f"status {b.get('status')} ({', '.join(b.get('detectors') or [])})"})
    blocks = constraints["shots"] if "shots" in constraints else [dict(constraints, segment="A")]
    for b in blocks:
        sid = b.get("segment", "A")
        for t in b["tracks"]["selected"]:
            deps.append({"item": f"shot {sid} track {t['track_id']} -> {t['character']}",
                         "kind": "human_confirmed" if t.get("mapping_status") == "confirmed" else "automatic",
                         "detail": f"mapping {t.get('mapping_status')}"
                                   + (f", height {t['height_m']} m declared" if t.get("height_m") else "")})
            if t.get("height_m"):
                deps.append({"item": f"shot {sid} {t['character']} height {t['height_m']} m", "kind": "declared",
                             "detail": "declared in the constraints (default: [build] character_height_m)"})
        cam = b.get("camera") or {}
        if cam.get("calibration"):
            deps.append({"item": f"shot {sid} camera", "kind": "automatic",
                         "detail": f"calibration {Path(cam['calibration'].get('file', '')).parent.name} "
                                   f"({cam['calibration'].get('hypothesis')}); location / lens as declared: "
                                   f"{(cam.get('location') or {}).get('status')} / {(cam.get('lens') or {}).get('status')}"})
        else:
            deps.append({"item": f"shot {sid} camera", "kind": "assumed",
                         "detail": "no calibration applied; orientation, lens and location as in the constraints"})
        fl = ((b.get("floor") or {}).get("z") or {})
        deps.append({"item": f"shot {sid} floor", "kind": "human_confirmed" if fl.get("status") in CONFIRMED else
                     ("declared" if fl.get("status") == "estimated" else "assumed"),
                     "detail": f"floor z {fl.get('value')} ({fl.get('status')})"})
        for root, ch in (b.get("characters") or {}).items():
            po = ch.get("posture") or {}
            if po.get("value") not in (None, "unknown"):
                deps.append({"item": f"shot {sid} {root} posture {po.get('value')}",
                             "kind": "human_confirmed" if po.get("status") in CONFIRMED else "declared",
                             "detail": f"status {po.get('status')}"})
            for c in ch.get("contacts") or []:
                deps.append({"item": f"shot {sid} {root} contact frames {c.get('frames')}",
                             "kind": "human_confirmed" if c.get("status") in CONFIRMED else "declared",
                             "detail": f"{c.get('type')} contact, status {c.get('status')}"
                                       + (f", {(c.get('surface_contact') or {}).get('contact_id')}"
                                          if c.get("surface_contact") else "")})
            if ch.get("unreliable_keypoints") or ch.get("visibility"):
                deps.append({"item": f"shot {sid} {root} occlusion / unreliable keypoints", "kind": "declared",
                             "detail": "declared in the constraints (a correction merged into them)"})
        sv = b.get("solver") or {}
        if sv:
            deps.append({"item": f"shot {sid} solver settings", "kind": "declared" if set(sv) - {"profile"} else
                         "automatic", "detail": json.dumps(sv, sort_keys=True)})
    for c in corrections:
        deps.append({"item": f"corrections {c['path']}", "kind": "declared", "detail": f"sha {c['sha256'][:12]}"})
    if calibration.get("applied_by_run"):
        deps.append({"item": "camera calibration applied by this run", "kind": "automatic",
                     "detail": calibration.get("file")})
    return deps


class AutoReconstruction:
    def __init__(self, pipeline):
        from .reconstruct import Reconstruction
        self.p = pipeline
        self.rec = Reconstruction(pipeline)
        self.store = pipeline.store

    # ---------------------------------------------------------------- inputs and their fingerprints

    def _fingerprints(self, task_dir: Path, constraints_path: Path | None, corrections: list,
                      calibration: str | None, stabilize: str | None, obs_path: Path) -> dict:
        from . import reconstruct as R
        fp = {"observations": {"path": obs_path.relative_to(task_dir).as_posix(), "sha256": sha256_file(obs_path)},
              "constraints": ({"path": str(constraints_path), "sha256": sha256_file(constraints_path)}
                              if constraints_path else None),
              "corrections": [{"path": str(c), "sha256": sha256_file(c)} for c in corrections],
              "calibration_option": calibration, "stabilize": stabilize,
              "solver_sha256": R.solver_sha256()}
        if stabilize:
            from .reconstabilize import stabilizer_module
            fp["stabilizer_sha256"] = stabilizer_module(stabilize).stabilizer_sha256()
        return fp

    def _record_ok(self, task_dir: Path, rid: str, sha: str | None) -> bool:
        p = task_dir / "reconstruction" / rid / "reconstruction.json"
        return p.is_file() and (sha is None or sha256_file(p) == sha)

    # ---------------------------------------------------------------- the command

    def run(self, *, constraints: Path | None = None, corrections=(), calibration: str | None = None,
            stabilize: str | None = None, run: str | None = None, note: str | None = None, progress=None) -> dict:
        from . import shots as SH
        log = progress or (lambda m: None)
        t0 = time.time()
        task_id, state, task_dir = self.rec._load("reconstruct auto")
        obs_path, obs_sha, odoc = self.rec._observations(state, task_dir)
        corrections = [Path(c).resolve() for c in corrections or ()]
        if constraints is not None:
            constraints = Path(constraints).resolve()
            if not constraints.is_file():
                raise ValidationError(f"Constraints not found: {constraints}")
            from .isolation import enforce_profile              # (v0.8 R3A) before anything is written
            cdoc = read_json(constraints)
            for part in [cdoc, *(cdoc.get("shots") or [])]:
                enforce_profile(self.rec.cfg, ((part.get("constraints") or part).get("solver") or {}).get("profile"))
        if stabilize not in (None, "auto-v1", "auto-v2"):
            raise ValidationError(f"unknown stabilization profile {stabilize!r} (auto-v1, auto-v2)")
        fp = self._fingerprints(task_dir, constraints, corrections, calibration, stabilize, obs_path)
        root = task_dir / "reconstruction"
        if run:
            folder = Path(run) if Path(run).is_absolute() else root / run
            if not (folder / "inputs.json").is_file():
                raise StateError(f"No yb reconstruct auto run at {folder}")
            old = read_json(folder / "inputs.json")
            if (folder / "result.json").is_file():
                raise StateError(f"Run {folder.name} is complete (result.json); start a new run", code="run_complete")
            if old["fingerprints"] != fp:
                diff = sorted(k for k in fp if fp.get(k) != old["fingerprints"].get(k))
                raise StateError(f"Run {folder.name} was started with other inputs or code ({', '.join(diff)}); "
                                 f"start a new run", code="stale_run")
            log(f"resuming {folder.name}")
        else:
            folder = unique_child(root, f"auto-{stamp()}")
            (folder / "stages").mkdir(parents=True)
            write_json_new(folder / "inputs.json", {"schema": RUN_SCHEMA, "task_id": task_id, "created_at": utc_now(),
                                                    "fingerprints": fp, "note": note})
            log(f"run {folder.name}")
        (folder / "stages").mkdir(exist_ok=True)
        segs = SH.segments_of(odoc)
        S = {}                                       # stage name -> its document
        for i, name in enumerate(STAGES):
            f = _stage_file(folder, i, name)
            if f.is_file():
                d = read_json(f)
                if all(self._record_ok(task_dir, r["id"], r.get("record_sha256")) for r in d.get("records", [])):
                    S[name] = d
                    log(f"stage {name}: done earlier ({', '.join(r['id'] for r in d.get('records', [])) or 'no record'})")
                    continue
                raise StateError(f"Stage {name} of run {folder.name} names a record that changed or is missing; "
                                 f"start a new run", code="stale_run")
            log(f"stage {name}")
            ts = time.time()
            try:
                d = getattr(self, f"_s_{name}")(task_id, task_dir, folder, odoc, obs_path, obs_sha, segs, S,
                                                constraints, corrections, calibration, stabilize, log)
            except (StateError, ValidationError, ValueError, KeyError) as e:
                fail = {"stage": name, "status": "failed", "error": str(e.args[0]) if e.args else str(e),
                        "code": getattr(e, "code", None), "at": utc_now(), "seconds": round(time.time() - ts, 2)}
                write_json_new(folder / "stages" / f"{i + 1:02d}-{name}.failed-{stamp()}.json", fail)
                S[name] = fail
                log(f"stage {name} FAILED: {fail['error']}")
                if name in ("validate", "calibration", "stage1_fit"):
                    break                                  # nothing safe can follow without a stage 1 record
                continue
            d.update(stage=name, status=d.get("status", "done"), at=utc_now(), seconds=round(time.time() - ts, 2))
            write_json_new(f, d)
            S[name] = d
        result = self._result(task_id, task_dir, folder, S, segs, time.time() - t0)
        write_json_new(folder / "result.json", result)
        with self.store.lock():
            st = self.rec._load("reconstruct auto")[1]
            add_history(st, "reconstruction_auto", run=folder.name, final=result.get("final_record"),
                        automation=result["automation"], review_required=result["review_required"])
            self.store.save(st)
        return {"folder": folder, "result": folder / "result.json", "document": result}

    # ---------------------------------------------------------------- stages

    def _s_validate(self, task_id, task_dir, folder, odoc, obs_path, obs_sha, segs, S, constraints, corrections,
                    calibration, stabilize, log):
        from .reconschema import is_shot_constraints
        from . import shots as SH
        drafted = None
        if constraints is None:
            r = self.rec.initialize(out=folder / "constraints-draft.json")
            constraints, drafted = r["constraints"], r["confirmation_required"]
            log(f"  no constraints given: drafted {constraints.name} (mappings proposed, not confirmed)")
        raw = read_json(constraints)
        if raw.get("task_id") != task_id:
            raise ValidationError(f"The constraints are for {raw.get('task_id')}, the active task is {task_id}")
        if (raw.get("observations") or {}).get("sha256") != obs_sha:
            raise ValidationError("The constraints refer to other observations", code="constraints_mismatch")
        if SH.is_multi(odoc) and not is_shot_constraints(raw):
            raise ValidationError("The observations have several shots; shot constraints are required",
                                  code="shot_constraints_required")
        if is_shot_constraints(raw):
            have = sorted(b["segment"] for b in raw["shots"])
            want = sorted(s["id"] for s in segs)
            if have != want:
                raise ValidationError(f"The constraints describe shots {have}, the observations {want}")
        corr = [{"path": str(c), "sha256": sha256_file(c)} for c in corrections]
        for c in corrections:
            d = read_json(c)
            if d.get("task_id") not in (None, task_id):
                raise ValidationError(f"Corrections {c} are for task {d.get('task_id')}")
        cal = {}
        deps = dependencies(raw, odoc, corr, cal)
        bounds = ((odoc.get("segments") or {}).get("boundaries") or [])
        return {"constraints": str(constraints), "constraints_sha256": sha256_file(constraints),
                "drafted": drafted is not None, "confirmation_required": drafted or [],
                "segments": [{"id": s["id"], "frames": [s["first_frame"], s["last_frame"]],
                              "single_frame": s.get("single_frame", False)} for s in segs],
                "boundaries": [{"frame": b.get("frame"), "status": b.get("status")} for b in bounds],
                "corrections": corr, "dependencies": deps, "records": []}

    def _s_calibration(self, task_id, task_dir, folder, odoc, obs_path, obs_sha, segs, S, constraints, corrections,
                       calibration, stabilize, log):
        from .camcalib import CameraCalibration
        v = S["validate"]
        cpath = Path(v["constraints"])
        raw = read_json(cpath)
        blocks = raw["shots"] if "shots" in raw else [raw]
        declared = {b.get("segment", "A"): (b.get("camera") or {}).get("calibration") for b in blocks}
        out = {"records": [], "shots": {}}
        if calibration and calibration.lower() == "none":
            out["constraints"] = str(cpath)
            for sid, c in declared.items():
                out["shots"][sid] = "as declared (calibration not applied by the run)" if c else "assumed"
            return out
        if any(declared.values()) and not calibration:
            for sid, c in declared.items():
                if c:
                    p = Path(c["file"])
                    ok = p.is_file() and sha256_file(p) == c.get("sha256")
                    out["shots"][sid] = (f"declared calibration {p.parent.name} ({c.get('hypothesis')})"
                                         + ("" if ok else " -- FILE CHANGED OR MISSING"))
                    if not ok:
                        out.setdefault("warnings", []).append(f"shot {sid}: the declared calibration file changed "
                                                              f"or is missing ({p})")
                else:
                    out["shots"][sid] = "assumed"
            out["constraints"] = str(cpath)
            return out
        tool = CameraCalibration(self.p)
        try:
            cp = tool.find(calibration)
        except StateError:
            out["constraints"] = str(cpath)
            for sid in declared:
                out["shots"][sid] = "assumed (no camera calibration of these observations; yb camera calibrate)"
            return out
        cal = read_json(cp)
        if (cal.get("observations") or {}).get("sha256") not in (None, obs_sha):
            out["constraints"] = str(cpath)
            out.setdefault("warnings", []).append(f"calibration {cp.parent.name} was made from other observations; "
                                                  "not applied")
            for sid in declared:
                out["shots"][sid] = "assumed"
            return out
        dst = unique_child(folder, "constraints-calibrated.json")     # a crashed attempt may have left one
        r = tool.apply(calibration=str(cp), constraints=cpath, out=dst)
        for sid in declared:
            out["shots"][sid] = (f"calibration {cp.parent.name} applied by the run" if sid in r["applied"] else
                                 "assumed (" + "; ".join(s["reason"] for s in r["skipped"] if s["shot"] == sid) + ")")
        out.update(constraints=str(dst), calibration=str(cp), calibration_sha256=sha256_file(cp), applied_by_run=True)
        return out

    def _s_stage1_fit(self, task_id, task_dir, folder, odoc, obs_path, obs_sha, segs, S, constraints, corrections,
                      calibration, stabilize, log):
        raw = read_json(Path(S["calibration"]["constraints"]))
        c1 = strip_contacts(raw)
        p1 = folder / "constraints-stage1.json"
        if not p1.is_file():
            write_json_new(p1, c1)
        r = self.rec.fit(p1, note="yb reconstruct auto stage 1 (" + folder.name + "): every shot from the observations,"
                         " no declared contact; candidate", progress=lambda m: log(f"    {m}"),
                         corrections=[str(c) for c in corrections], make_current=False, inherit=False)
        return {"constraints": str(p1), "records": [{"id": r["id"], "record_sha256": sha256_file(r["record"])}]}

    def _evaluate(self, task_dir, rid: str) -> dict:
        from . import motionquality as MQ
        from .reconstabilize import _record_inputs, motion_agreement
        from .sceneplan import validate_plan
        I = _record_inputs(self.rec, rid)
        doc = I["doc"]
        plan = validate_plan(copy.deepcopy(I["plan"]), spec=I["spec"])
        q = MQ.analyse_record(doc, I["spec"], observations=I["observations"], plan=plan, constraints=I["constraints"])
        ag = motion_agreement(doc, I["spec"], I["observations"], plan)
        pr = self.rec.problems(record=rid)
        asm = self.rec.assess(record=rid)
        met = {}
        for sg in asm.get("segments") or [{"segment": "A", "metrics": asm.get("metrics")}]:
            for root, m in ((sg.get("metrics") or {}).get("characters") or {}).items():
                met[(sg["segment"], root)] = m
        chars = {}
        for seg in doc.get("segments") or [doc]:
            for ch in (seg.get("solver_result") or {}).get("characters") or []:
                m = met.get((seg["id"], ch["character"])) or {}
                pl = m.get("plausibility") or {}
                impl = (pl.get("labels") or {}).get("implausible", 0)
                sm = MQ.summary(q["segments"][seg["id"]]["characters"][ch["character"]]) \
                    if ch["character"] in q["segments"].get(seg["id"], {}).get("characters", {}) else {}
                a = (ag["segments"].get(seg["id"]) or {}).get(ch["character"]) or {}
                chars[f"{seg['id']}/{ch['character']}"] = {
                    "plausibility": {k: pl.get(k) for k in ("labels", "implausible_fraction", "questionable_fraction",
                                                             "issue_frames")},
                    "keypoint_error_px": (m.get("keypoint_error_px") or {}).get("detected_all"),
                    "max_angle_step_deg": ((m.get("temporal") or {}).get("max_angle_step_deg") or {}).get("max"),
                    "implausible_frames": impl,
                    "worst_frames": pl.get("worst_frames"),
                    "motion": {k: sm.get(k) for k in ("torso_world_hf_deg", "head_relative_hf_deg", "root_hf_mm",
                                                      "instability_permille_h") if k in sm},
                    "keypoints_px": (a.get("_all_keypoints") or {}).get("raw"),
                    "grounding": a.get("grounding")}
        return {"record": rid, "assessment": doc.get("assessment"), "characters": chars,
                "physical": asm.get("physical") or self.rec.physical(rid),
                "required_inputs": pr.get("required_inputs"),
                "note": "diagnostics, not QC; reprojection and silhouette figures are fit residuals, not accuracy"}

    def _s_stage1_eval(self, task_id, task_dir, folder, odoc, obs_path, obs_sha, segs, S, constraints, corrections,
                       calibration, stabilize, log):
        return {"evaluation": self._evaluate(task_dir, S["stage1_fit"]["records"][0]["id"]), "records": []}

    def _s_contacts(self, task_id, task_dir, folder, odoc, obs_path, obs_sha, segs, S, constraints, corrections,
                    calibration, stabilize, log):
        raw = read_json(Path(S["calibration"]["constraints"]))
        dc = declared_contacts(raw, segs)
        return {"declared": [{"segment": s, "character": r, "contacts": [{k: c.get(k) for k in
                                                                         ("type", "frames", "status", "note")}
                                                                        for c in cs]} for s, r, cs in dc],
                "used": bool(dc), "records": [],
                "note": "only contacts declared in the constraints are used; none is invented"}

    def _s_stage2_fit(self, task_id, task_dir, folder, odoc, obs_path, obs_sha, segs, S, constraints, corrections,
                      calibration, stabilize, log):
        if S.get("stage1_fit", {}).get("status") == "failed":
            raise StateError("stage 1 failed")
        if not S["contacts"]["used"]:
            return {"status": "skipped", "reason": "no declared contact", "records": []}
        full = read_json(Path(S["calibration"]["constraints"]))
        prev = S["stage1_fit"]["records"][0]["id"]
        segf = {s["id"]: s for s in segs}
        recs = []
        for item in S["contacts"]["declared"]:
            sg = segf[item["segment"]]
            stored = read_json(task_dir / "reconstruction" / prev / "constraints.json")
            cpath = unique_child(folder, f"constraints-stage2-{item['segment']}-{item['character']}.json")
            write_json_new(cpath, stage2_constraints(stored, full, item["segment"]))
            r = self.rec.fit(cpath, note=f"yb reconstruct auto stage 2 ({folder.name}): {item['character']} shot "
                                        f"{item['segment']} refitted with its declared contacts; candidate",
                             progress=lambda m: log(f"    {m}"), refit_from=prev, character=item["character"],
                             frames=[sg["first_frame"], sg["last_frame"]], make_current=False)
            prev = r["id"]
            recs.append({"id": r["id"], "record_sha256": sha256_file(r["record"]), "character": item["character"],
                         "segment": item["segment"], "constraints": str(cpath),
                         "constraints_sha256": sha256_file(cpath)})
        return {"records": recs}

    def _last_record(self, S) -> str | None:
        for name in ("stabilize", "stage2_fit", "stage1_fit"):
            d = S.get(name) or {}
            if d.get("status") not in ("failed", "skipped") and d.get("records"):
                return d["records"][-1]["id"]
        return None

    def _s_stabilize(self, task_id, task_dir, folder, odoc, obs_path, obs_sha, segs, S, constraints, corrections,
                     calibration, stabilize, log):
        if not stabilize:
            return {"status": "skipped", "reason": "not requested (stabilization is optional)", "records": []}
        from .reconstabilize import Stabilization
        src = self._last_record(S)
        if src is None:
            raise StateError("no record to stabilize")
        r = Stabilization(self.p).stabilize(record=src, profile=stabilize,
                                            note=f"yb reconstruct auto ({folder.name}): {stabilize} on {src}",
                                            progress=lambda m: log(f"    {m}"))
        return {"input": src, "records": [{"id": r["id"], "record_sha256": sha256_file(r["record"])}],
                "reliability": r["document"]["stabilization"].get("reliability")}

    def _s_evaluate(self, task_id, task_dir, folder, odoc, obs_path, obs_sha, segs, S, constraints, corrections,
                    calibration, stabilize, log):
        rid = self._last_record(S)
        if rid is None:
            raise StateError("no record to evaluate")
        return {"evaluation": self._evaluate(task_dir, rid), "records": []}

    # ---------------------------------------------------------------- result

    def _result(self, task_id, task_dir, folder, S, segs, seconds) -> dict:
        v = S.get("validate") or {}
        deps = list(v.get("dependencies") or [])
        cal = S.get("calibration") or {}
        if cal.get("applied_by_run"):
            deps.append({"item": "camera calibration applied by this run", "kind": "automatic",
                         "detail": Path(cal["calibration"]).parent.name})
        reasons = []
        for name, d in S.items():
            if d.get("status") == "failed":
                reasons.append(f"stage {name} failed: {d.get('error')}")
        for name in STAGES:
            if name not in S:
                reasons.append(f"stage {name} did not run")
        if v.get("drafted"):
            reasons.append("constraints drafted from the observations: every track mapping is proposed, not confirmed")
        for d in deps:
            if d["item"].startswith("shot boundary") and d["kind"] != "human_confirmed":
                reasons.append(f"{d['item']}: {d['detail']} (not confirmed by a person)")
            if " -> " in d["item"] and d["kind"] != "human_confirmed":
                reasons.append(f"{d['item']}: {d['detail']}")
            if d["kind"] == "assumed" and d["item"].endswith("camera"):
                reasons.append(f"{d['item']}: assumed")
        for w in cal.get("warnings") or []:
            reasons.append(w)
        ev = ((S.get("evaluate") or {}).get("evaluation") or {})
        for key, c in (ev.get("characters") or {}).items():
            if c.get("implausible_frames"):
                reasons.append(f"{key}: {c['implausible_frames']} implausible frame(s)")
            for side, g in (c.get("grounding") or {}).items():
                if g.get("frames_below_3mm"):
                    reasons.append(f"{key}: {side} sole more than 3 mm below the floor on {g['frames_below_3mm']} "
                                   f"frame(s)")
        phys = ev.get("physical")
        if phys is None:
            reasons.append("physical findings NOT CHECKED (no evaluation)")
        else:
            from . import visualfindings as VF
            if phys["checks"]["self_penetration"]["status"] != "checked":
                reasons.append(f"self-penetration NOT CHECKED: {phys['checks']['self_penetration'].get('reason')}")
            reasons += [VF.line(r) for r in phys["findings"] if r["severity"] in ("blocking", "review")]
        non_auto = [d for d in deps if d["kind"] in ("declared", "assumed")]
        human = [d for d in deps if d["kind"] == "human_confirmed"]
        automation = "fully_automatic" if not non_auto and not human else "automatic_with_declared_inputs"
        recs = {name: [r["id"] for r in (S.get(name) or {}).get("records", [])]
                for name in ("stage1_fit", "stage2_fit", "stabilize")}
        return {"schema": RUN_SCHEMA, "task_id": task_id, "run": folder.name, "created_at": utc_now(),
                "seconds": round(seconds, 1), "stages": {n: (S.get(n) or {}).get("status", "not_run") for n in STAGES},
                "records": recs, "final_record": self._last_record(S),
                "automation": automation,
                "declared_or_assumed_inputs": non_auto, "human_confirmed_inputs": human,
                "automatic_inputs": [d for d in deps if d["kind"] == "automatic"],
                "review_required": bool(reasons), "review_reasons": reasons,
                "pose_gate": phys["gate"] if phys else {"status": "not_checked"},
                "visual_review": "required before any use (no ground truth for a real clip; every record is a "
                                 "candidate)",
                "selected": None,
                "note": "every record is a candidate; nothing is selected or made current; not QC"}
