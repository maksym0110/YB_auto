"""(v0.7 R12.1) `yb reconstruct stability | stabilize | compare-stability`: motion diagnostics and the optional
post-solve stabilization stage, on stored reconstruction records.

    stability          motion diagnostics of a record (motionquality): per character and part, per frame and per
                       interval; a report folder <task>/reconstruction/stability-<stamp>/ (report.json, charts)
    stabilize          a NEW candidate record whose per-frame poses are the input record's after `stabilize`
                       (profile auto-v1 unless given); scene plan regenerated from the new poses; the input
                       record, its plan and every other record are left as they are; nothing is selected
    compare-stability  the same measures for several records on the same frames, cameras and detections; a report
                       folder <task>/reconstruction/stability-compare-<stamp>/ (comparison.json, charts)

Provenance of a stabilized record (`stabilization` block): the input record's id and file hashes (record, plan,
constraints), the observations' hash, the stabilizer's version and code hash (stabilize.py + motionquality.py),
the profile, overrides and resolved configuration, the automatic per-channel parameters, the changes and the
before / after measures, the runtime. `freshness()` reports it STALE when the input record, its observations or the
stabilizer code no longer match; the solver's own freshness (solver_sha256, spec) is inherited from the input.
The solver files (reconstruct.SOLVER_FILES) are not touched: a stabilized record is a candidate on top of a solve.
Docs: docs/MOTION_STABILIZATION_SPEC.md."""
from __future__ import annotations

import copy
import math
import time
from pathlib import Path

from . import selfguard as SG
from . import motionquality as MQ
from . import stabilize as ST
from .basemodel import PARTS
from .errors import StateError
from .fsutil import make_read_only, move_new, read_json, sha256_file, stamp, unique_child, utc_now, write_json_new
from .sceneplan import plan_sha256, validate_plan
from .state import add_history

STABILIZATION_SCHEMA = "yb.stabilization/1"
REPORT_SCHEMA = "yb.stability-report/1"
COMPARE_SCHEMA = "yb.stability-comparison/1"
FRAME_START = 1
SERIES_COLOURS = ("#257de0", "#f47230", "#00b894")       # reconstruct.SERIES (validated slots 1-3)


# ---------------------------------------------------------------- inputs

def _record_inputs(rec, ref: str | None) -> dict:
    """The record (default: the current one), its plan, constraints, observations (hash checked) and the spec."""
    task_id, state, task_dir = rec._load("reconstruct stability")
    path, doc = rec._record(state, task_dir, ref)
    if doc.get("status") != "valid":
        raise StateError(f"Record {doc.get('id')} is not valid ({doc.get('status')})")
    folder = path.parent
    plan = read_json(folder / "scene_plan.json")
    cons = read_json(folder / "constraints.json")
    op = task_dir / doc["inputs"]["observations"]
    if not op.is_file():
        raise StateError(f"The record's observations are missing: {op}")
    osha = sha256_file(op)
    if osha != doc["inputs"]["observations_sha256"]:
        raise StateError(f"The observations of record {doc['id']} changed since it was made ({op})",
                         code="stale_observations")
    observations = read_json(op)
    spec_path, spec = rec._spec()
    return {"task_id": task_id, "state": state, "task_dir": task_dir, "path": path, "folder": folder, "doc": doc,
            "plan": plan, "constraints": cons, "observations": observations, "observations_path": op,
            "observations_sha256": osha, "spec": spec, "spec_path": spec_path}


def _fps(observations: dict) -> float:
    s = observations["source"]
    return float(s["fps"]["value"]) if isinstance(s.get("fps"), dict) else float(s.get("fps") or 24.0)


PROFILE_MODULES = {"auto-v1": "stabilize", "auto-v2": "stabilize2"}


def stabilizer_module(profile: str):
    """The stabilizer module of a profile (auto-v1: stabilize.py, unchanged since R12.1; auto-v2: stabilize2.py, R13)."""
    import importlib
    if profile not in PROFILE_MODULES:
        raise ValueError(f"unknown stabilization profile {profile!r}; known: {sorted(PROFILE_MODULES)}")
    return importlib.import_module(f".{PROFILE_MODULES[profile]}", __package__)


def code_sha256(files) -> str:
    """stabilize.stabilizer_sha256's construction over the given file names (a record's own stabilizer_files)."""
    from . import stabilize2 as ST2
    return ST2.stabilizer_sha256(tuple(files))


def find_reliability(task_dir: Path, observations_path: Path, observations_sha256: str) -> Path | None:
    """The newest FRESH reliability record (yb vision reliability) of these observations, or None."""
    from . import landmarkrel as LR
    root = task_dir / "vision" / "reliability"
    if not root.is_dir():
        return None
    for d in sorted((p for p in root.iterdir() if p.is_dir() and p.name.startswith("rel-")), reverse=True):
        f = d / "reliability.json"
        if not f.is_file():
            continue
        try:
            doc = read_json(f)
        except (OSError, ValueError):
            continue
        if doc.get("schema") != LR.SCHEMA or doc["inputs"]["observations"].get("sha256") != observations_sha256:
            continue
        if LR.freshness(doc, observations_path)["status"] == "fresh":
            return f
    return None


def freshness(doc: dict, task_dir: Path) -> dict:
    """{"status": fresh | stale | not_stabilized, "reasons": [...]} of a record's stabilization provenance."""
    st = doc.get("stabilization")
    if not st:
        return {"status": "not_stabilized", "reasons": []}
    reasons = []
    inp = st.get("input") or {}
    p = task_dir / (inp.get("dir") or "") / "reconstruction.json"
    if not p.is_file():
        reasons.append(f"the input record {inp.get('id')} is missing")
    elif sha256_file(p) != inp.get("record_sha256"):
        reasons.append(f"the input record {inp.get('id')} changed")
    else:
        for key, name in (("plan_file_sha256", "scene_plan.json"), ("constraints_sha256", "constraints.json")):
            q = p.parent / name
            if not q.is_file() or sha256_file(q) != inp.get(key):
                reasons.append(f"the input record's {name} changed")
    op = task_dir / (doc.get("inputs") or {}).get("observations", "")
    if not op.is_file() or sha256_file(op) != (doc.get("inputs") or {}).get("observations_sha256"):
        reasons.append("the observations changed")
    files = tuple(st.get("stabilizer_files") or ST.STABILIZER_FILES)
    if code_sha256(files) != st.get("stabilizer_sha256"):
        reasons.append(f"the stabilizer code changed ({' / '.join(files)})")
    if st.get("self_guard") and st["self_guard"].get("module_sha256") != SG.module_sha256():
        reasons.append("the own-body guard's code changed (selfguard.py / selfcollision.py)")
    rel = st.get("reliability")
    if rel:
        rp = task_dir / rel.get("file", "")
        if not rp.is_file() or sha256_file(rp) != rel.get("sha256"):
            reasons.append("the reliability record changed or is missing")
    return {"status": "stale" if reasons else "fresh", "reasons": reasons}


# ---------------------------------------------------------------- per-frame series (charts, comparisons)

def track_series(model, xs: dict, floor: float, fps: float) -> dict:
    """Per-frame series of one character in one shot: {name: {frame: value}}. Rotations of the torso in the world,
    of the head relative to the torso, of every limb part relative to its parent: speed (deg/s), acceleration
    (deg/s^2) and the high-frequency residual (deg); the shoulder line's roll in the picture-independent world
    (deg); the root's horizontal speed (mm/s) and residual (mm); hinge angles (deg)."""
    rot = {f: MQ.rotations(model, x, floor) for f, x in xs.items()}
    out = {}
    for part, space in [("torso", 0), ("head", 1)] + [(p, 1) for p in PARTS if p not in ("torso", "head")]:
        m = MQ.rotation_series_metrics({f: r[space][part] for f, r in rot.items()}, fps)
        out[f"{part}_speed_deg_s"] = m["speed"]
        out[f"{part}_acc_deg_s2"] = m["acc"]
        out[f"{part}_hf_deg"] = m["hf"]
    root = {f: [x[0], x[1]] for f, x in xs.items()}
    pm = MQ.point_series_metrics(root, fps, scale=1000.0)
    out["root_speed_mm_s"] = pm["speed"]
    out["root_hf_mm"] = pm["hf"]
    for f, x in xs.items():
        lm = model.landmarks_world(rot[f][2])
        if "left_shoulder" in lm and "right_shoulder" in lm:
            d = MQ.vsub(lm["left_shoulder"], lm["right_shoulder"])
            out.setdefault("shoulder_line_roll_deg", {})[f] = math.degrees(math.atan2(d[2], math.hypot(d[0], d[1])))
    from . import posefit as PF
    for p in PF.HINGES:
        out[f"{p}_angle_deg"] = {f: x[PF.INDEX[f"{p}.x"]] for f, x in xs.items()}
    return out


# ---------------------------------------------------------------- charts

def _charts(folder: Path, title: str, labelled: list, names: list, fps: float) -> list:
    """One SVG line chart per series name; labelled = [(label, {name: {frame: value}})] (at most 3)."""
    from .reconstruct import _line_chart
    files = []
    for name in names:
        series = []
        for (label, ser), col in zip(labelled, SERIES_COLOURS):
            s = ser.get(name) or {}
            if s:
                fs = sorted(s)
                pts, prev = [], None
                for f in fs:
                    if prev is not None and f != prev + 1:
                        pts.append((f - 0.5, None))
                    pts.append((f, s[f]))
                    prev = f
                series.append((label, col, pts))
        if not series:
            continue
        ylabel = next((v for k, v in UNITS if name.endswith(k)), "")
        p = folder / f"{name}.svg"
        r = _line_chart(series, f"{title}: {name}", ylabel, p)
        if r:
            files.append(r)
    return files


UNITS = (("_deg_s2", "deg/s²"), ("_deg_s", "deg/s"), ("_deg", "deg"), ("_mm_s", "mm/s"), ("_mm", "mm"),
         ("_permille_h", "‰ of the figure's height"))
CHART_SERIES = ("root_speed_mm_s", "root_hf_mm", "torso_speed_deg_s", "torso_acc_deg_s2", "torso_hf_deg",
                "head_speed_deg_s", "head_hf_deg", "shoulder_line_roll_deg",
                "left_upper_arm_speed_deg_s", "right_upper_arm_speed_deg_s", "left_upper_arm_hf_deg",
                "right_upper_arm_hf_deg", "left_forearm_angle_deg", "right_forearm_angle_deg",
                "left_forearm_speed_deg_s", "right_forearm_speed_deg_s", "instability_permille_h")


# ---------------------------------------------------------------- commands

class Stabilization:
    def __init__(self, pipeline):
        from .reconstruct import Reconstruction
        self.p = pipeline
        self.rec = Reconstruction(pipeline)
        self.store = pipeline.store

    # -------------------------------------------------------- stability (diagnostics)

    def stability(self, *, record: str | None = None, characters=None, charts: bool = True) -> dict:
        t0 = time.time()
        I = _record_inputs(self.rec, record)
        plan = validate_plan(copy.deepcopy(I["plan"]), spec=I["spec"])
        q = MQ.analyse_record(I["doc"], I["spec"], observations=I["observations"], plan=plan,
                              constraints=I["constraints"], characters=characters)
        folder = unique_child(I["task_dir"] / "reconstruction", f"stability-{stamp()}")
        folder.mkdir()
        fps = _fps(I["observations"])
        summaries, files = {}, []
        for seg in I["doc"]["segments"]:
            for ch in seg["solver_result"]["characters"]:
                root = ch["character"]
                tr = q["segments"][seg["id"]]["characters"].get(root)
                if tr is None:
                    continue
                summaries.setdefault(seg["id"], {})[root] = MQ.summary(tr)
                if charts and not seg.get("single_frame"):
                    xs = {d["frame"]: MQ.vector(d["x"]) for d in ch["per_frame"]}
                    ser = track_series(MQ.model_of(I["spec"], ch), xs, seg["solver_result"].get("floor_z") or 0.0, fps)
                    ser["instability_permille_h"] = {f: v["instability_permille_h"] for f, v in tr["per_frame"].items()
                                                     if v.get("instability_permille_h") is not None}
                    sub = folder / f"{seg['id']}_{root}"
                    sub.mkdir()
                    files += _charts(sub, f"{I['doc']['id']} shot {seg['id']} {root}", [(I["doc"]["id"], ser)],
                                     list(CHART_SERIES), fps)
        doc = {"schema": REPORT_SCHEMA, "task_id": I["task_id"], "created_at": utc_now(), "record": I["doc"]["id"],
               "record_sha256": sha256_file(I["path"]), "observations_sha256": I["observations_sha256"],
               "motion_quality_version": MQ.VERSION, "stabilizer_sha256": ST.stabilizer_sha256(),
               "stabilization_freshness": freshness(I["doc"], I["task_dir"]),
               "summary": summaries, "diagnostics": q, "charts": [Path(f).relative_to(folder).as_posix() for f in files],
               "seconds": round(time.time() - t0, 2),
               "note": "diagnostics, not QC thresholds: a lower jitter number alone is not proof of a better motion"}
        write_json_new(folder / "report.json", doc)
        with self.store.lock():
            st = self.rec._load("reconstruct stability")[1]
            add_history(st, "reconstruction_stability", record=I["doc"]["id"], report=folder.name)
            self.store.save(st)
        return {"folder": folder, "report": folder / "report.json", "document": doc}

    # -------------------------------------------------------- stabilize (new candidate record)

    def stabilize(self, *, record: str | None = None, profile: str = "auto-v1", overrides: dict | None = None,
                  characters=None, note: str | None = None, progress=None, reliability: str | None = None,
                  allow_stabilized_input: bool = False) -> dict:
        """reliability (auto-v2 only): None = the newest fresh `yb vision reliability` record of the record's
        observations if there is one; "none" = do not use one; else a reliability folder or reliability.json path.
        An input record that is itself stabilized is refused unless allow_stabilized_input (R13: develop on the
        unstabilized solve; smoothing a smoothed record twice compounds the lag)."""
        from . import landmarkrel as LR
        log = progress or (lambda m: None)
        t0 = time.time()
        I = _record_inputs(self.rec, record)
        SM = stabilizer_module(profile)
        cfg = SM.resolve_config(profile, overrides)
        src = I["doc"]
        if src.get("stabilization") and not allow_stabilized_input:
            raise StateError(f"Record {src['id']} is already stabilized (from "
                             f"{src['stabilization']['input']['id']}); stabilize the unstabilized input instead "
                             f"(or pass allow_stabilized_input)", code="already_stabilized")
        rel_doc, rel_prov = None, None
        if profile != "auto-v1":
            if reliability and str(reliability).lower() == "none":
                rel_path = None
            elif reliability:
                rp = Path(reliability)
                if not rp.is_absolute():
                    rp = I["task_dir"] / rp
                rel_path = rp / "reliability.json" if rp.is_dir() else rp
                if not rel_path.is_file():
                    rel_path = I["task_dir"] / "vision" / "reliability" / str(reliability) / "reliability.json"
                if not rel_path.is_file():
                    raise StateError(f"No reliability record {reliability!r}", code="missing_reliability")
            else:
                rel_path = find_reliability(I["task_dir"], I["observations_path"], I["observations_sha256"])
            if rel_path is not None:
                rel_doc = read_json(rel_path)
                if rel_doc["inputs"]["observations"].get("sha256") != I["observations_sha256"]:
                    raise StateError(f"The reliability record {rel_path.parent.name} was made from other "
                                     f"observations", code="reliability_mismatch")
                fr = LR.freshness(rel_doc, I["observations_path"])
                if fr["status"] != "fresh":
                    raise StateError(f"The reliability record {rel_path.parent.name} is stale: "
                                     f"{'; '.join(fr['reasons'])}", code="stale_reliability")
                try:
                    rel_file = rel_path.relative_to(I["task_dir"]).as_posix()
                except ValueError:
                    rel_file = str(rel_path)
                rel_prov = {"id": rel_path.parent.name, "file": rel_file, "sha256": sha256_file(rel_path),
                            "schema": rel_doc.get("schema"), "version": rel_doc.get("version"),
                            "module_sha256": rel_doc["inputs"].get("module_sha256"),
                            "worker_sha256": rel_doc["inputs"].get("worker_sha256")}
        elif reliability and str(reliability).lower() != "none":
            raise StateError("Profile auto-v1 does not use a reliability record (use --profile auto-v2)",
                             code="invalid_args")
        log(f"stabilizing {src['id']} (profile {profile}{', overrides ' + str(overrides) if overrides else ''}"
            f"{', reliability ' + rel_prov['id'] if rel_prov else ''})")
        kw = {"reliability": rel_doc} if profile != "auto-v1" else {}
        res = SM.stabilize_record(src, I["plan"], I["constraints"], I["observations"], I["spec"], config=cfg,
                                  characters=characters, frame_start=src.get("frame_start", FRAME_START), **kw)
        guard = None
        if SG.wanted(I["constraints"]):                  # (v0.8 R2-D) the smoothed arms against the own body
            guard = SG.guard_record(res["record"], res["plan"], I["constraints"], I["spec"], characters=characters,
                                    frame_start=src.get("frame_start", FRAME_START))
        normalised = validate_plan(copy.deepcopy(res["plan"]), spec=I["spec"])
        psha = plan_sha256(normalised)
        log("measuring before / after")
        before = MQ.analyse_record(src, I["spec"], observations=I["observations"],
                                   plan=validate_plan(copy.deepcopy(I["plan"]), spec=I["spec"]),
                                   constraints=I["constraints"], characters=characters)
        after = MQ.analyse_record(res["record"], I["spec"], observations=I["observations"], plan=normalised,
                                  constraints=I["constraints"], characters=characters)
        quality = {sid: {root: {"before": MQ.summary(tr), "after": MQ.summary(after["segments"][sid]["characters"][root])}
                         for root, tr in s["characters"].items()} for sid, s in before["segments"].items()}
        changed, affected = {}, {}
        for sid, s in res["report"]["segments"].items():
            for root, r in s["characters"].items():
                if r.get("channels"):
                    changed.setdefault(sid, {})[root] = {c: v["change"] for c, v in r["channels"].items()
                                                         if v["change"]["frames_over_0_5"]}
                    fs = set()
                    seg = next(g for g in res["record"]["segments"] if g["id"] == sid)
                    ch = next(c for c in seg["solver_result"]["characters"] if c["character"] == root)
                    for d in ch["per_frame"]:
                        if d.get("stabilized") and d["x"] != d["stabilized"]["from_x"]:
                            fs.add(d["frame"])
                    affected.setdefault(sid, {})[root] = [min(fs), max(fs), len(fs)] if fs else None
        task_dir, root_dir = I["task_dir"], I["task_dir"] / "reconstruction"
        rec_id = f"rec-{stamp()}"
        partial = unique_child(root_dir, f".partial-{rec_id}")
        partial.mkdir()
        new = res["record"]
        new.update(id=rec_id, created_at=utc_now(), candidate=True, experimental=True, status="valid",
                   note=note or f"stabilized from {src['id']} (yb reconstruct stabilize, profile {profile})")
        new["stabilization"] = {
            "schema": STABILIZATION_SCHEMA, "version": SM.VERSION, "stabilizer_sha256": SM.stabilizer_sha256(),
            "stabilizer_files": list(SM.STABILIZER_FILES), "motion_quality_version": MQ.VERSION,
            "profile": profile, "overrides": overrides or {}, "config": cfg,
            **({"reliability": rel_prov} if profile != "auto-v1" else {}),
            **({"self_guard": {"version": SG.VERSION, "module_sha256": SG.module_sha256(), "segments": guard}} if guard
               is not None else {}),
            "characters": list(characters) if characters else None,
            "input": {"id": src["id"], "dir": I["folder"].relative_to(task_dir).as_posix(),
                      "record_sha256": sha256_file(I["path"]),
                      "plan_file_sha256": sha256_file(I["folder"] / "scene_plan.json"),
                      "plan_sha256": (src.get("scene_plan") or {}).get("plan_sha256"),
                      "constraints_sha256": sha256_file(I["folder"] / "constraints.json"),
                      "solver_sha256": src["inputs"].get("solver_sha256"),
                      "solver_version": src["inputs"].get("solver_version")},
            "observations_sha256": I["observations_sha256"],
            "automatic_parameters": res["report"], "changed_channels": changed, "affected_frames": affected,
            "quality": quality, "runtime_s": None,
            "per_frame_note": "per_frame[].x is the stabilized pose; per_frame[].stabilized.from_x is the input's. "
                              "The solver's per-frame diagnostics (reprojection_px, status, ...) describe the INPUT "
                              "pose; measure the new poses with yb reconstruct compare / compare-stability",
            "rule": "never across a shot boundary; a single-frame or very short shot is unchanged; the camera, the "
                    "environment, the frame count, the timing and the shot cut are those of the input record"}
        # copy the constraints exactly (same bytes)
        (partial / "constraints.json").write_bytes((I["folder"] / "constraints.json").read_bytes())
        segdir = I["folder"] / "segments"
        if segdir.is_dir():
            for f in sorted(segdir.rglob("*")):
                if f.is_file():
                    out = partial / "segments" / f.relative_to(segdir)
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_bytes(f.read_bytes())
        plan_file = write_json_new(partial / "scene_plan.json", res["plan"])
        new["scene_plan"] = dict(src.get("scene_plan") or {}, file="scene_plan.json",
                                 file_sha256=sha256_file(plan_file), plan_sha256=psha, validated=True)
        new["stabilization"]["runtime_s"] = round(time.time() - t0, 2)
        write_json_new(partial / "reconstruction.json", new)
        for f in sorted(partial.rglob("*"), key=lambda q: -len(q.parts)):
            if f.is_file():
                make_read_only(f)
        final = move_new(partial, unique_child(root_dir, rec_id))
        rel = final.relative_to(task_dir).as_posix()
        with self.store.lock():
            st = self.rec._load("reconstruct stabilize")[1]
            st.setdefault("reconstruction_candidates", []).append(
                {"id": rec_id, "dir": rel, "record": f"{rel}/reconstruction.json",
                 "record_sha256": sha256_file(final / "reconstruction.json"), "plan_sha256": psha,
                 "created_at": new["created_at"], "session": None, "stabilized_from": src["id"],
                 "stabilizer_sha256": new["stabilization"]["stabilizer_sha256"], "profile": profile})
            add_history(st, "reconstruction_stabilized", id=rec_id, input=src["id"], profile=profile,
                        overrides=overrides or {}, plan_sha256=psha, experimental=True,
                        **({"reliability": rel_prov["id"] if rel_prov else None} if profile != "auto-v1" else {}))
            self.store.save(st)
        log(f"record {rec_id} ({new['stabilization']['runtime_s']} s)")
        return {"id": rec_id, "dir": final, "record": final / "reconstruction.json",
                "plan": final / "scene_plan.json", "document": new}

    # -------------------------------------------------------- compare-stability

    def compare(self, records: list, *, intervals: list | None = None, characters=None, charts: bool = True,
                labels: list | None = None, reliability: str | None = None) -> dict:
        """The same measures for every record on the same frames, cameras (each record's own plan) and detections
        (the first record's observations; every record must use the same observations file). (R13) Each record also
        gets the experimental agreement diagnostics (motion_agreement) with a reliability record: None = the newest
        fresh one of the observations, if any; "none" = raw keypoints only; else a folder or file."""
        t0 = time.time()
        if len(records) < 2:
            raise StateError("compare-stability needs at least two records")
        ins = [_record_inputs(self.rec, r) for r in records]
        osha = {i["observations_sha256"] for i in ins}
        if len(osha) != 1:
            raise StateError("The records use different observations; compare them on one observations file",
                             code="different_observations")
        labels = labels or [i["doc"]["id"] for i in ins]
        fps = _fps(ins[0]["observations"])
        rel_doc, rel_id = None, None
        if not (reliability and str(reliability).lower() == "none"):
            if reliability:
                rp = Path(reliability)
                rp = rp if rp.is_absolute() else ins[0]["task_dir"] / rp
                rp = rp / "reliability.json" if rp.is_dir() else rp
                if not rp.is_file():
                    rp = ins[0]["task_dir"] / "vision" / "reliability" / str(reliability) / "reliability.json"
                if not rp.is_file():
                    raise StateError(f"No reliability record {reliability!r}", code="missing_reliability")
            else:
                rp = find_reliability(ins[0]["task_dir"], ins[0]["observations_path"], ins[0]["observations_sha256"])
            if rp is not None:
                rel_doc = read_json(rp)
                if rel_doc["inputs"]["observations"].get("sha256") != ins[0]["observations_sha256"]:
                    raise StateError("The reliability record was made from other observations",
                                     code="reliability_mismatch")
                rel_id = rp.parent.name
        per_rec, series = [], []
        for lab, I in zip(labels, ins):
            plan = validate_plan(copy.deepcopy(I["plan"]), spec=I["spec"])
            q = MQ.analyse_record(I["doc"], I["spec"], observations=I["observations"], plan=plan,
                                  constraints=I["constraints"], characters=characters)
            kp = keypoint_errors(I["doc"], I["spec"], I["observations"], plan, intervals=intervals,
                                 characters=characters)
            ser = {}
            for seg in I["doc"]["segments"]:
                if seg.get("single_frame"):
                    continue
                for ch in seg["solver_result"]["characters"]:
                    if characters and ch["character"] not in characters:
                        continue
                    xs = {d["frame"]: MQ.vector(d["x"]) for d in ch["per_frame"]}
                    s = track_series(MQ.model_of(I["spec"], ch), xs, seg["solver_result"].get("floor_z") or 0.0, fps)
                    tr = q["segments"][seg["id"]]["characters"][ch["character"]]
                    s["instability_permille_h"] = {f: v["instability_permille_h"] for f, v in tr["per_frame"].items()
                                                   if v.get("instability_permille_h") is not None}
                    ser[(seg["id"], ch["character"])] = s
            series.append((lab, ser))
            per_rec.append({"label": lab, "record": I["doc"]["id"], "record_sha256": sha256_file(I["path"]),
                            "stabilization_freshness": freshness(I["doc"], I["task_dir"]),
                            "summary": {sid: {root: MQ.summary(tr) for root, tr in s["characters"].items()}
                                        for sid, s in q["segments"].items()},
                            "keypoint_errors_px": kp,
                            "agreement": motion_agreement(I["doc"], I["spec"], I["observations"], plan,
                                                          reliability=rel_doc, intervals=intervals,
                                                          characters=characters)})
        folder = unique_child(ins[0]["task_dir"] / "reconstruction", f"stability-compare-{stamp()}")
        folder.mkdir()
        files = []
        if charts:
            keys = sorted({k for _, s in series for k in s})
            for key in keys:
                sub = folder / f"{key[0]}_{key[1]}"
                sub.mkdir()
                files += _charts(sub, f"shot {key[0]} {key[1]}", [(lab, s.get(key, {})) for lab, s in series[:3]],
                                 list(CHART_SERIES), fps)
        doc = {"schema": COMPARE_SCHEMA, "task_id": ins[0]["task_id"], "created_at": utc_now(),
               "observations_sha256": next(iter(osha)), "records": per_rec, "intervals": intervals,
               "reliability": rel_id,
               "population": "keypoint errors: detected keypoints only (motionquality.detections_of: status "
                             "detected, not within 6 px of the picture's edge), the same frames for every record; "
                             "each record projected through its own scene plan's cameras",
               "charts": [Path(f).relative_to(folder).as_posix() for f in files],
               "seconds": round(time.time() - t0, 2),
               "note": "diagnostics, not QC thresholds; error against the detections includes the detector's own "
                       "noise (a motion that does not follow that noise has a larger error against it)"}
        write_json_new(folder / "comparison.json", doc)
        return {"folder": folder, "report": folder / "comparison.json", "document": doc}


def keypoint_errors(record: dict, spec: dict, observations: dict, plan: dict, *, intervals: list | None = None,
                    characters=None) -> dict:
    """{segment: {character: {keypoint: {"all": stats, "intervals": {"a-b": median}}}}} of the projected model
    landmarks against the detections (detected, not edge-clamped)."""
    from . import posefit as PF
    from . import projection as P
    s = observations["source"]
    raster = P.Raster(s["width"], s["height"], tuple(s.get("pixel_aspect") or (1.0, 1.0)))
    out = {}
    for seg in record.get("segments") or []:
        cams = MQ.segment_cameras(seg, plan, record.get("frame_start", FRAME_START))
        sr = seg["solver_result"]
        for ch in sr.get("characters") or []:
            if characters and ch["character"] not in characters:
                continue
            det = MQ.detections_of(observations, ch["track_id"]) if ch.get("track_id") else {}
            model = MQ.model_of(spec, ch)
            errs = {}
            for d in ch["per_frame"]:
                f = d["frame"]
                dd = det.get(f) or {}
                names = [n for n in dd if n in model.landmarks]
                if not names or f not in cams:
                    continue
                lm = model.landmarks_world(model.world_transforms(*PF.to_pose(MQ.vector(d["x"]),
                                                                              sr.get("floor_z") or 0.0)))
                for n, uv in zip(names, P.project(cams[f], raster, [lm[n] for n in names])):
                    if uv is not None:
                        errs.setdefault(n, {})[f] = ((uv[0] - dd[n][0]) ** 2 + (uv[1] - dd[n][1]) ** 2) ** 0.5
            o = {}
            for n, e in errs.items():
                o[n] = {"all": MQ.stats(e.values())}
                if intervals:
                    o[n]["intervals"] = {f"{a}-{b}": (round(MQ.quantile([e[f] for f in e if a <= f <= b], 0.5), 2)
                                                      if any(a <= f <= b for f in e) else None) for a, b in intervals}
            body = [v for n, e in errs.items() for v in e.values()]
            o["_all_keypoints"] = {"all": MQ.stats(body)}
            out.setdefault(seg["id"], {})[ch["character"]] = o
    return out


# ---------------------------------------------------------------- (R13) experimental agreement diagnostics

AGREEMENT_SCHEMA = "yb.motion-agreement/1"
GROUND_BELOW_M = 0.003
GROUND_STANCE_M = 0.01


def motion_agreement(record: dict, spec: dict, observations: dict, plan: dict, *, reliability: dict | None = None,
                     intervals: list | None = None, characters=None) -> dict:
    """(v0.7 R13, diagnostics only; `yb reconstruct compare` is unchanged) per shot and character:

    keypoints  per keypoint and over all: the projected model landmark's distance to the detection (raw: every
               detected, not edge-clamped keypoint, the population of keypoint_errors), and the same on the
               detections a reliability record classes reliable or rapid_motion ("reliable"; noise, ambiguous,
               occluded and out-of-frame detections left out), with the number left out;
    motion     image-motion agreement: the projected landmark's frame-to-frame motion against the detection's after
               a light low-pass (median / p90 px per frame), and the amplitude ratio, lag and correlation of the two
               paths (motionquality.amplitude_lag): motion kept, timing;
    grounding  per leg: frames whose sole (the L2 shin block's lowest point) is more than 3 mm below the floor, the
               lowest sole, and the horizontal slide (mm per frame) of the footprint on frames where it is within
               1 cm of the floor on both frames.
    Not QC thresholds."""
    from . import footcontact as FC
    from . import landmarkrel as LR
    from . import posefit as PF
    from . import projection as P
    s = observations["source"]
    fps = _fps(observations)
    raster = P.Raster(s["width"], s["height"], tuple(s.get("pixel_aspect") or (1.0, 1.0)))
    out = {}
    for seg in record.get("segments") or []:
        cams = MQ.segment_cameras(seg, plan, record.get("frame_start", FRAME_START))
        sr = seg["solver_result"]
        floor = sr.get("floor_z") or 0.0
        for ch in sr.get("characters") or []:
            if characters and ch["character"] not in characters:
                continue
            tid = ch.get("track_id")
            det = MQ.detections_of(observations, tid) if tid else {}
            rel = LR.weights_for(reliability, tid) if (reliability and tid) else None
            model = MQ.model_of(spec, ch)
            xs = {d["frame"]: MQ.vector(d["x"]) for d in ch["per_frame"]}
            worlds = {f: model.world_transforms(*PF.to_pose(x, floor)) for f, x in xs.items()}
            proj, raw, clean, excluded = {}, {}, {}, {}
            for f, w in worlds.items():
                dd = det.get(f) or {}
                names = [n for n in dd if n in model.landmarks]
                if not names or f not in cams:
                    continue
                lm = model.landmarks_world(w)
                for n, uv in zip(names, P.project(cams[f], raster, [lm[n] for n in names])):
                    if uv is None:
                        continue
                    proj.setdefault(n, {})[f] = [uv[0], uv[1]]
                    e = ((uv[0] - dd[n][0]) ** 2 + (uv[1] - dd[n][1]) ** 2) ** 0.5
                    raw.setdefault(n, {})[f] = e
                    cls = ((rel or {}).get(f) or {}).get(n)
                    if rel is None or cls is None or cls[1] in ("reliable", "rapid_motion"):
                        clean.setdefault(n, {})[f] = e
                    else:
                        excluded[n] = excluded.get(n, 0) + 1
            kp = {}
            for n in sorted(raw):
                o = {"raw": MQ.stats(raw[n].values()),
                     "reliable": MQ.stats((clean.get(n) or {}).values()) if rel is not None else None,
                     "excluded_by_reliability": excluded.get(n, 0) if rel is not None else None}
                if intervals:
                    o["intervals"] = {}
                    for a, b in intervals:
                        r_ = [v for f, v in raw[n].items() if a <= f <= b]
                        c_ = [v for f, v in (clean.get(n) or {}).items() if a <= f <= b]
                        o["intervals"][f"{a}-{b}"] = {
                            "raw_median": round(MQ.quantile(r_, 0.5), 2) if r_ else None,
                            "reliable_median": (round(MQ.quantile(c_, 0.5), 2) if c_ else None) if rel is not None
                            else None}
                # image motion: projected vs detected (lightly low-passed) frame-to-frame motion
                dser = {f: list(det[f][n][:2]) for f in raw[n]}
                if len(dser) >= 8:
                    sm = MQ.smooth_points(dser, fps)
                    fs = sorted(dser)
                    dv = []
                    for a, b in zip(fs, fs[1:]):
                        if b != a + 1:
                            continue
                        vm = MQ.vsub(proj[n][b], proj[n][a])
                        vd = MQ.vsub(sm[b], sm[a])
                        dv.append(MQ.vnorm(MQ.vsub(vm, vd)))
                    o["motion"] = {"velocity_error_px": MQ.stats(dv),
                                   **MQ.amplitude_lag({f: proj[n][f] for f in fs}, dser, fps)}
                kp[n] = o
            allr = [v for e in raw.values() for v in e.values()]
            allc = [v for e in clean.values() for v in e.values()]
            vel = [kp[n]["motion"]["velocity_error_px"]["median"] for n in kp if kp[n].get("motion")
                   and kp[n]["motion"]["velocity_error_px"]["median"] is not None]
            grounding = {}
            if not seg.get("single_frame") and len(xs) > 1:
                for side, (thigh, shin, knee, ankle, hip) in FC.LEGS.items():
                    fp = FC.footprint_local(model, shin)
                    zs, cs = {}, {}
                    for f, w in worlds.items():
                        z, c = FC.sole_state(model, w, shin, fp)
                        zs[f], cs[f] = z - floor, c
                    fs = sorted(zs)
                    slide = [1000 * math.hypot(cs[b][0] - cs[a][0], cs[b][1] - cs[a][1]) for a, b in zip(fs, fs[1:])
                             if b == a + 1 and zs[a] <= GROUND_STANCE_M and zs[b] <= GROUND_STANCE_M]
                    grounding[side] = {"frames_below_3mm": sum(1 for v in zs.values() if v < -GROUND_BELOW_M),
                                       "lowest_sole_mm": round(1000 * min(zs.values()), 2),
                                       "frames_within_1cm": sum(1 for v in zs.values() if v <= GROUND_STANCE_M),
                                       "stance_slide_mm_per_frame": MQ.stats(slide)}
            out.setdefault(seg["id"], {})[ch["character"]] = {
                "keypoints": kp,
                "_all_keypoints": {"raw": MQ.stats(allr), "reliable": MQ.stats(allc) if rel is not None else None,
                                   "excluded_by_reliability": sum(excluded.values()) if rel is not None else None,
                                   "velocity_error_px_median_of_keypoints": round(MQ.quantile(vel, 0.5), 3)
                                   if vel else None},
                "grounding": grounding}
    return {"schema": AGREEMENT_SCHEMA, "segments": out,
            "reliability_used": bool(reliability),
            "note": "diagnostics, not QC thresholds; the raw population includes the detector's own noise and "
                    "switches, the reliable population leaves out what the reliability record classes noise, "
                    "ambiguous, occluded or out of frame (derived evidence, not ground truth)"}
