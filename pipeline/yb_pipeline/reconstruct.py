"""`yb reconstruct` (v0.5): constrained 3D reconstruction from verified v0.4 observations.

    initialize    write a DRAFT constraints file from the current observations (every mapping `proposed`)
    fit           validate observations + constraints, solve (recon_solver), generate and validate the scene plan,
                  store an immutable record  <task>/reconstruction/rec-<stamp>/
    inspect       the current (or a given) record: status, freshness, assumptions, diagnostics summary
    preview       overlays (observed keypoints vs the projected model and its silhouette) + diagnostic charts
    export-plan   copy the generated scene plan to a new file (for `yb build`)

Never runs vision inference (it reads the observations and masks written by `yb vision analyze`), never modifies
observation files, the source video, the base model or any scene. Records are write-once and read-only.
Docs: docs/RECONSTRUCTION_SPEC.md.
"""
from __future__ import annotations

import copy
import hashlib
import json
import time
from pathlib import Path

from . import __version__
from . import armevidence as AE
from . import isolation
from . import observations as obs
from . import shots as SH
from .errors import PipelineError, StateError, ToolError, ValidationError
from .fsutil import (copy_new, make_read_only, move_new, read_json, sha256_file, stamp, unique_child, utc_now,
                     write_json_new)
from .recon_plan import PLAN_LIGHT, build_plan, check_plan, merge_shot_plans
from .recon_solver import SOLVER_VERSION, SolverError, solve
from .reconschema import (CONSTRAINTS_SCHEMA, RECORD_SCHEMA, SHOT_CONSTRAINTS_SCHEMA, apply_corrections, assumptions,
                          canonical_sha, is_shot_constraints, split_shot_constraints, validate_constraints,
                          validate_corrections)
from .sceneplan import plan_sha256, validate_plan
from .state import add_history, record_error

SOLVER_FILES = ("kinematics.py", "projection.py", "posefit.py", "recon_solver.py", "reconcamera.py", "silhouette.py",
                "recon_plan.py", "reconschema.py", "reconreliab.py", "poseprior.py", "reconplace.py", "outline.py",
                "contacts.py", "collisions.py", "headtrack.py",
                "selfcollision.py", "landmarkmap.py",      # v0.8 R2 (the solver calls them)
                "heading.py", "headpose.py", "bodycontact.py", "contactscope.py", "elbowstart.py", "walkground.py",                # v0.8 R3B (the solver calls them)
                "armevidence.py", "armvis.py")             # v0.8 R3A (the solver calls them); headtrack.py: v0.7 R12 (the solver calls it)
FRAME_START = 1
SERIES = ("#257de0", "#f47230", "#00b894")           # validated categorical slots 1-3 (light surface)


def solver_sha256() -> str:
    h = hashlib.sha256()
    here = Path(__file__).parent
    for name in SOLVER_FILES:
        h.update(name.encode())
        h.update(hashlib.sha256((here / name).read_bytes()).hexdigest().encode())
    # (v0.7 R4-B) outline points kept beside the spec (kinematics reads them): part of what the solver computes with
    for side in sorted((here.parent / "specs").glob("base-model-hull*.json")):
        h.update(side.name.encode())
        h.update(hashlib.sha256(side.read_bytes()).hexdigest().encode())
    return h.hexdigest()


def current_inputs(cfg) -> dict:
    spec = cfg.base_model_spec()
    return {"spec_sha256": sha256_file(spec) if spec.is_file() else "missing", "solver_sha256": solver_sha256()}


class MaskStore:
    """Reads `yb.vision-masks/1` files of one observations run on demand (read-only)."""

    def __init__(self, run_dir: Path):
        self.dir = Path(run_dir) / "segmentation"
        self.cache: dict = {}

    def __call__(self, frame: int, detection_id: str):
        if frame not in self.cache:
            f = self.dir / f"{frame:06d}.json"
            self.cache[frame] = read_json(f)["masks"] if f.is_file() else {}
            if len(self.cache) > 64:
                self.cache.pop(next(iter(self.cache)))
        return self.cache[frame].get(detection_id.split(".", 1)[1])


def draft_constraints(doc: dict, observations_sha: str, *, min_fraction: float = 0.2) -> tuple[dict, list[str]]:
    """Proposal only: long tracks selected, short ones excluded, everything `proposed`/`assumed`."""
    n = len([f for f in doc["frames"] if f["status"] == "analyzed"])
    sel, exc, notes = [], [], []
    for t in doc["tracks"]:
        if t["observed_frames"] >= max(min(10, max(1, n // 2)), min_fraction * n):
            root = f"P{len(sel) + 1:02d}_root"
            sel.append({"track_id": t["track_id"], "character": root, "mapping_status": "proposed",
                        "note": f"temporary track {t['track_id']}: {t['observed_frames']} observed frames "
                                f"{t['first_frame']}..{t['last_frame']}; confirm before production use"})
        else:
            exc.append({"track_id": t["track_id"], "status": "proposed",
                        "reason": f"short track ({t['observed_frames']} observed frames "
                                  f"{t['first_frame']}..{t['last_frame']}): possible false detection"})
            notes.append(f"{t['track_id']} proposed for exclusion (short track)")
    moving = (doc.get("camera") or {}).get("classification") in ("moving", "mixed")
    cam = {"mode": "pan" if moving else "static",
           "lens": {"value": 35.0, "status": "assumed", "note": "no lens metadata; edit if known"},
           "sensor_width": {"value": 36.0, "status": "assumed"},
           "location": {"value": [0.0, -4.0, 1.4], "status": "assumed", "note": "scene origin is arbitrary"},
           "rotation_deg": {"value": [82.0, 0.0, 0.0], "status": "assumed", "note": "level camera tilted 8 deg down"}}
    if moving:
        cam["pan"] = {"source": "background_motion", "status": "assumed",
                      "note": "v0.4 classified the camera as moving; pure rotation assumed"}
        notes.append("camera mode 'pan' proposed from the v0.4 camera classification (assumption)")
    chars = {s["character"]: {"posture": {"value": "unknown", "status": "assumed"}} for s in sel}
    out = {"schema": CONSTRAINTS_SCHEMA, "task_id": doc["task_id"],
           "description": "DRAFT written by `yb reconstruct initialize`. Every mapping is proposed and every value "
                          "assumed until a person confirms it.",
           "observations": {"sha256": observations_sha, "run_id": doc["run_id"]},
           "tracks": {"selected": sel, "excluded": exc}, "camera": cam,
           "floor": {"z": {"value": 0.0, "status": "assumed", "note": "scene floor defines z = 0"}, "build": False},
           "characters": chars}
    return out, notes


def draft_shot_constraints(doc: dict, observations_sha: str) -> tuple[dict, list[str]]:
    """(v0.7 R3) Proposal for observations with several shot segments: one block per segment, drafted from that
    segment's own tracks only (`draft_constraints` on its view). Roots are numbered over the whole clip, so the
    same person in two shots is two characters. Everything stays `proposed` / `assumed`."""
    shots, notes, n = [], [], 0
    for seg in SH.segments_of(doc):
        d, nt = draft_constraints(SH.view(doc, seg["id"]), observations_sha)
        rename = {}
        for s in d["tracks"]["selected"]:
            n += 1
            rename[s["character"]] = f"P{n:02d}_root"
            s["character"] = rename[s["character"]]
            s["note"] = f"shot {seg['id']}: " + s["note"]
        shots.append({"segment": seg["id"],
                      "description": f"source frames {seg['first_frame']}..{seg['last_frame']} "
                                     f"({seg['frames']} frame(s); {seg.get('starts_at')})",
                      "tracks": d["tracks"], "camera": d["camera"], "floor": d["floor"],
                      "characters": {rename[k]: v for k, v in d["characters"].items()}})
        notes += [f"shot {seg['id']}: {x}" for x in nt]
        if not d["tracks"]["selected"]:
            notes.append(f"shot {seg['id']}: no track is long enough to be proposed: the shot is drafted without a "
                         "character (camera only). Select a track by hand if a person in it is to be built")
    if not any(sh["tracks"]["selected"] for sh in shots):
        notes.append("no shot has a proposed track: `fit` needs a character in at least one shot")
    out = {"schema": SHOT_CONSTRAINTS_SCHEMA, "task_id": doc["task_id"],
           "description": "DRAFT written by `yb reconstruct initialize` for a clip with several shots. Every shot "
                          "has its own tracks, camera, floor and characters; nothing is shared across a cut. Every "
                          "mapping is proposed and every value assumed until a person confirms it.",
           "observations": {"sha256": observations_sha, "run_id": doc["run_id"]}, "shots": shots}
    return out, notes


def segment_records(doc: dict) -> list[dict]:
    """A record as single-shot records: the record itself, or (v0.7 R3, `multi_shot`) one per segment, each with the
    record's id and inputs and the segment's own tracks, camera assumptions, settings, solver result and assessment.
    Every reader of a solver result goes through this, so nothing is ever read across a cut."""
    if not doc.get("multi_shot"):
        return [doc]
    out = []
    for sg in doc.get("segments") or []:
        sub = {k: doc[k] for k in ("schema", "id", "task_id", "created_at", "inputs", "frame_start", "scene_plan",
                                   "status", "pipeline_version", "note") if k in doc}
        sub.update({k: sg.get(k) for k in ("tracks", "camera_assumptions", "assumptions", "config", "solver_result",
                                           "assessment")})
        sub.update(segment=sg["id"], segment_frames=sg["source_frames"], constraints_file=sg["constraints"])
        if sg.get("origin"):                      # (v0.7 R4) where this shot's result was computed
            sub["origin"] = sg["origin"]
        if sg.get("no_character"):                # (v0.7 R4) a shot with its camera and nobody in it
            sub["no_character"] = True
        out.append(sub)
    return out


def _shot_roots(parts: list) -> dict:
    """{character root: segment id} of split shot constraints [(segment id, single-shot constraints)]. A root is
    used in one shot only (split_shot_constraints refuses anything else)."""
    out = {}
    for sid, part in parts:
        tr = part.get("tracks")
        for s in (tr.get("selected") or []) if isinstance(tr, dict) else []:
            if isinstance(s, dict) and isinstance(s.get("character"), str):
                out.setdefault(s["character"], sid)
    return out


def correction_segment(entry: dict, doc_segment, roots: dict, segs: list, where: str = "corrections") -> str:
    """(v0.7 R4) The ONE shot segment a correction entry is for.

    It is named (`"segment"` on the entry, or on the corrections document for all its entries), and/or follows from
    the entry's character (a character belongs to exactly one shot) and its source frames (`frame` / `frames`).
    These must agree: a character of another shot, or frames outside the shot, would carry a correction across a
    cut and are refused (`crosses_shot_boundary`). An entry that names none of them (floor, camera, an environment
    object) must name its segment (`segment_required`), except in a clip of one segment."""
    ids = [s["id"] for s in segs]
    by_id = {s["id"]: s for s in segs}
    explicit = entry.get("segment") or doc_segment
    if explicit is not None and explicit not in by_id:
        raise ValidationError(f"{where}: there is no shot segment {explicit!r} (segments {ids})",
                              code="unknown_segment")
    char = entry.get("character")
    own = None
    if char is not None:
        own = roots.get(char)
        if own is None:
            raise ValidationError(f"{where}: {char!r} is not a character of any shot of these constraints",
                                  code="invalid_corrections")
        if explicit is not None and explicit != own:
            raise ValidationError(f"{where}: character {char} belongs to shot {own}, the correction names shot "
                                  f"{explicit}: a correction is for exactly one shot", code="crosses_shot_boundary")
    sid = own or explicit
    fr = None
    if type(entry.get("frame")) is int:
        fr = [entry["frame"], entry["frame"]]
    elif isinstance(entry.get("frames"), list) and len(entry["frames"]) == 2 \
            and all(type(v) is int for v in entry["frames"]):
        fr = list(entry["frames"])
    if fr is not None:
        sa, sb = SH.segment_of_frame(segs, fr[0]), SH.segment_of_frame(segs, fr[1])
        if sa is None or sb is None:
            raise ValidationError(f"{where}: source frames {fr[0]}..{fr[1]} are not inside the clip "
                                  f"(0..{segs[-1]['last_frame']})", code="invalid_corrections")
        if sid is None:
            if sa["id"] != sb["id"]:
                raise ValidationError(f"{where}: source frames {fr[0]}..{fr[1]} lie in shots {sa['id']} and "
                                      f"{sb['id']}: a correction never reaches across a cut; give one entry per shot",
                                      code="crosses_shot_boundary")
            sid = sa["id"]
        elif sa["id"] != sid or sb["id"] != sid:
            sg = by_id[sid]
            raise ValidationError(f"{where}: source frames {fr[0]}..{fr[1]} are not inside shot {sid} (source frames "
                                  f"{sg['first_frame']}..{sg['last_frame']})"
                                  + (f", the shot of {char}" if own else "")
                                  + ": a correction never reaches across a cut", code="crosses_shot_boundary")
    if sid is None and len(ids) == 1:
        sid = ids[0]
    if sid is None:
        raise ValidationError(f"{where} ({entry.get('kind')}): the entry names no character, frame or segment; say "
                              f"which shot it is for (\"segment\": one of {ids})", code="segment_required")
    return sid


def _previous_solution(res: dict, sensor_width: float) -> dict:
    """A stored solver result as `solve(previous=...)`: its camera track and every character's poses."""
    from .projection import Camera
    cams = {c["frame"]: Camera(tuple(c["location"]), tuple(c["rotation_deg"]), c["lens"], sensor_width)
            for c in res["camera"]["per_frame"]}
    xs = {ch["character"]: {d["frame"]: _x_from_doc(d["x"]) for d in ch["per_frame"]} for ch in res["characters"]}
    # (v0.7 R4-C/D) a partial refit keeps the record's floor height and selected postures: frames outside the refit
    # must not move. Records made before R4 have neither; the constraints' floor and declared postures then apply.
    postures = {ch["character"]: ch["solver_posture"] for ch in res["characters"] if ch.get("solver_posture")}
    # (v0.8 R2) also its landmark mapping (one per track: a refit must not compare with other points) and its open
    # findings (a partial refit must not drop a warning it did not resolve)
    return {"cameras": cams, "x": xs, "floor_z": res.get("floor_z"), "postures": postures,
            "placement": res.get("placement"),
            "mapping": {ch["character"]: ch["landmark_mapping"] for ch in res["characters"] if ch.get("landmark_mapping")},
            "body_contacts": {ch["character"]: ch["body_contacts"] for ch in res["characters"] if ch.get("body_contacts")},
            "flags": {ch["character"]: ch.get("flags") or [] for ch in res["characters"]}}


def camera_only_result(view: dict, c: dict, seg: dict) -> dict:
    """(v0.7 R4) The result of a shot in which no person is reconstructed, in the shape of a solver result: the
    camera of every source frame of the segment from its own constraints (`reconcamera.camera_track`, the same
    function the solver uses) and no characters. The solver does not run."""
    from .projection import Raster
    from .recon_solver import correspondence_errors
    from .reconcamera import camera_track
    t0 = time.perf_counter()
    src = view["source"]
    raster = Raster(src["width"], src["height"])
    frames = list(range(seg["first_frame"], seg["last_frame"] + 1))
    if c["camera"]["mode"] == "pan" and not view.get("frames"):
        raise ValidationError(f"shot {seg['id']}: camera mode 'pan' needs analysed frames in the shot")
    cam = camera_track(c, view, raster, frames)
    total = round(time.perf_counter() - t0, 3)
    return {"solver_version": None, "made_by": "reconstruct: camera only, the solver did not run (no character)",
            "no_character": True, "frames": frames, "floor_z": c["floor"]["z"]["value"] if c.get("floor") else 0.0,
            "camera": {"mode": c["camera"]["mode"], "diagnostics": cam["diagnostics"], "fit": None,
                       "correspondences": correspondence_errors(c, cam["cameras"], raster), "occluders": 0,
                       "used": {k: c["camera"].get(k) for k in ("lens", "location", "rotation_deg", "look_at")},
                       "per_frame": [{"frame": f, "location": list(cam["cameras"][f].location),
                                      "rotation_deg": [round(v, 5) for v in cam["cameras"][f].rotation_deg],
                                      "lens": cam["cameras"][f].lens, "status": cam["status"][f]} for f in frames],
                       "_cameras": cam["cameras"], "_base": cam["base"]},
            "characters": [], "score_floor": None,
            "performance": {"initialisation_s": total, "optimisation_s": 0.0, "total_s": total,
                            "frames": len(frames), "characters": 0, "seconds_per_character_frame": None,
                            "fits": 0, "iterations": 0, "convergence_rate": None, "failure_rate": None,
                            "peak_memory_mb": None}}


def split_shot_plan(plan: dict, sid: str) -> dict:
    """(v0.7 R4) The inverse of `merge_shot_plans` for one shot: the single-shot plan that shot `sid` of a merged
    plan was made from (its characters with every key, its camera as `Recon_Camera`, its environment objects, its
    notes). Used to carry an untouched shot from one record into the next without solving or rebuilding it:
    merging the result again gives the same characters, camera and objects, value for value."""
    shot = next((s for s in plan.get("shots") or [] if s.get("id") == sid), None)
    if shot is None:
        raise ValidationError(f"the scene plan has no shot {sid!r}", code="invalid_plan")
    cam = dict(shot["camera"])
    cam["name"] = "Recon_Camera"
    roots = set(shot.get("characters") or [])
    by_name = {e["name"]: e for e in plan.get("environment") or []}
    env = []
    for name in shot.get("environment") or []:
        e = dict(by_name[name])
        if name == f"Recon_Floor_{sid}":
            e["name"] = "Recon_Floor"
        env.append(e)
    tag = f"[{sid}] "
    notes = [{**n, "label": n["label"][len(tag):]} for n in plan.get("annotations") or []
             if str(n.get("label", "")).startswith(tag)]
    return {"schema": plan["schema"], "task_id": plan["task_id"], "description": plan.get("description"),
            "source": plan["source"], "scene": plan["scene"],
            "characters": [c for c in plan["characters"] if c["root"] in roots], "environment": env, "camera": cam,
            "lights": plan.get("lights") or [dict(PLAN_LIGHT)], "annotations": notes}


def segment_of(subs: list[dict], frame: int) -> dict | None:
    """The single-shot record (see `segment_records`) whose solved frames contain this source frame."""
    for sub in subs:
        frames = [c["frame"] for c in sub["solver_result"]["camera"]["per_frame"]]
        if frames and frames[0] <= frame <= frames[-1]:
            return sub
    return None


def _combined_performance(results: list) -> dict:
    perf = [r["performance"] for r in results]
    fits = sum(p["fits"] for p in perf)
    cf = sum(p["frames"] * p["characters"] for p in perf)
    total = sum(p["total_s"] for p in perf)

    def rate(key):
        known = [(p[key], p["fits"]) for p in perf if p.get(key) is not None and p["fits"]]
        return round(sum(v * n for v, n in known) / sum(n for _, n in known), 4) if known else None
    mem = [p["peak_memory_mb"] for p in perf if p.get("peak_memory_mb") is not None]
    return {"initialisation_s": round(sum(p["initialisation_s"] for p in perf), 3),
            "optimisation_s": round(sum(p["optimisation_s"] for p in perf), 3), "total_s": round(total, 3),
            "frames": sum(p["frames"] for p in perf), "characters": sum(p["characters"] for p in perf),
            "character_frames": cf, "seconds_per_character_frame": round(total / max(1, cf), 4),
            "fits": fits, "iterations": sum(p["iterations"] for p in perf), "convergence_rate": rate("convergence_rate"),
            "failure_rate": rate("failure_rate"), "peak_memory_mb": max(mem) if mem else None,
            "segments": len(perf), "note": "sums over the shot segments, each solved on its own"}


class Reconstruction:
    def __init__(self, pipeline):
        self.p = pipeline
        self.cfg = pipeline.cfg
        self.store = pipeline.store

    def _load(self, command):
        from .production import Production
        return Production(self.p)._load(command)

    def _observations(self, state, task_dir):
        rec = state.get("vision")
        if not rec:
            raise StateError("No video observations; run: yb vision analyze")
        if rec.get("status") != "valid":
            raise StateError(f"The video observations are {rec.get('status')} ({rec.get('stale_reason')}); "
                             f"run: yb vision analyze (the frame cache is reused)")
        path = task_dir / rec["observations"]
        sha = sha256_file(path)
        if sha != rec.get("observations_sha256"):
            raise StateError("The observations file differs from the recorded fingerprint")
        doc = read_json(path)
        problems = obs.validate(doc)
        if problems:
            raise ValidationError("The observations are not valid: " + "; ".join(problems[:5]))
        if doc["source"]["sha256"] != state["source_video"]["sha256"]:
            raise StateError("The observations were made from another source video")
        return path, sha, doc

    def _spec(self):
        path = self.cfg.base_model_spec()
        if not path.is_file():
            raise StateError(f"Base-model spec not found ({path}); run: yb build spec")
        return path, read_json(path)

    # ------------------------------------------------------------ initialize

    def initialize(self, *, out: Path | None = None) -> dict:
        with self.store.lock():
            task_id, state, task_dir = self._load("reconstruct initialize")
            path, sha, doc = self._observations(state, task_dir)
            if SH.is_multi(doc):                  # (v0.7 R3) one block per shot segment
                draft, notes = draft_shot_constraints(doc, sha)
                for sid, part in split_shot_constraints(draft, SH.segments_of(doc)):
                    # (v0.7 R4) a shot without a proposed track is a valid draft: camera only, no character
                    validate_constraints(part, observations=SH.view(doc, sid), allow_empty=True)
            else:
                draft, notes = draft_constraints(doc, sha)
                validate_constraints(draft, observations=doc)
            if out is None:
                folder = task_dir / "reconstruction" / "constraints"
                folder.mkdir(parents=True, exist_ok=True)
                out = unique_child(folder, f"constraints-draft-{stamp()}.json")
            write_json_new(Path(out), draft)
            add_history(state, "reconstruct_initialized", constraints=str(out))
            self.store.save(state)
        blocks = draft["shots"] if "shots" in draft else [draft]
        return {"constraints": Path(out), "notes": notes, "draft": draft,
                "confirmation_required": [s["track_id"] for b in blocks for s in b["tracks"]["selected"]] +
                                         [e["track_id"] for b in blocks for e in b["tracks"]["excluded"]]}

    # ------------------------------------------------------------ fit

    def _corrections(self, items, task_id):
        """Load and validate correction documents (paths or in-memory dicts) -> [(source, sha256 | None, doc)]."""
        out = []
        for i, it in enumerate(items or ()):
            if isinstance(it, dict):
                doc, src, sha = it, "(generated by refine)", canonical_sha(it)
            else:
                path = Path(it).resolve()
                try:
                    doc = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError) as exc:
                    raise ValidationError(f"Cannot read corrections {path}: {exc}") from None
                src, sha = str(path), sha256_file(path)
            validate_corrections(doc)
            if doc["task_id"] != task_id:
                raise ValidationError(f"The corrections {src} are for {doc['task_id']}, the active task is {task_id}")
            doc = dict(doc)
            doc.setdefault("id", Path(src).stem if not isinstance(it, dict) else f"generated-{i + 1}")
            out.append((src, sha, doc))
        return out

    def _arm_evidence(self, task_dir, obs_sha, solvers) -> tuple:
        """(v0.8 R3A) (evidence document, its entry in the record's inputs) when a solver setting asks for it."""
        for s in solvers:
            isolation.enforce_profile(self.cfg, s.get("profile"))
        if not any(s.get("arm_visibility") for s in solvers):
            return None, None
        path = AE.find(task_dir, obs_sha)
        if path is None:
            raise StateError("The solver settings use the arm evidence of the pictures and there is no current record of it; run "
                             "`yb vision arm-evidence` first", code="arm_evidence_missing")
        return read_json(path), {"path": path.relative_to(task_dir).as_posix(), "sha256": sha256_file(path)}

    def _previous(self, state, task_dir, ref, obs_sha, sensor_width_check=True):
        """(v0.6) A previous VALID record as `solve(previous=...)`: its camera track and per-character poses."""
        ppath, pdoc = self._record(state, task_dir, ref)
        if pdoc.get("multi_shot"):                # multi-shot records are refitted shot by shot (`_fit_shots`)
            raise StateError(f"Record {pdoc.get('id')} has several shots and the current observations have one: "
                             "it cannot be the base of a single-shot refit", code="base_record_mismatch")
        if pdoc.get("status") != "valid" or not pdoc.get("solver_result"):
            raise StateError(f"Record {pdoc.get('id')} is not a valid reconstruction ({pdoc.get('status')})")
        if pdoc["inputs"]["observations_sha256"] != obs_sha:
            raise StateError(f"Record {pdoc['id']} was made from other observations; a partial refit needs the same "
                             "observations")
        return ppath, pdoc, _previous_solution(pdoc["solver_result"],
                                               pdoc["camera_assumptions"]["sensor_width"]["value"])

    def fit(self, constraints_path: Path, *, note: str | None = None, progress=None, corrections=(),
            refit_from: str | None = None, frames=None, character: str | None = None, reinit: bool = False,
            solver_overrides: dict | None = None, make_current: bool = True, session: str | None = None,
            segment: str | None = None, inherit: bool = True) -> dict:
        """Fit and store an immutable record. v0.6: `corrections` (files or dicts) are merged into the constraints
        (both stored in the record); `refit_from` + `character` + `frames` [a, b] refit only that range of that
        character (camera and everything else inherited from the previous record); `make_current=False` stores a
        candidate without replacing the current reconstruction (refinement).
        v0.7 R4, clips with several shots (`_fit_shots`): corrections, partial refits and `segment` (solve this
        shot again) each concern exactly one shot; the other shots are carried over unchanged from the base record
        (`refit_from`, else the current record; `inherit=False`: solve every shot)."""
        constraints_path = Path(constraints_path).resolve()
        with self.store.lock():
            task_id, state, task_dir = self._load("reconstruct fit")
            obs_path, obs_sha, doc = self._observations(state, task_dir)
            spec_path, spec = self._spec()
            try:
                raw = json.loads(constraints_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise ValidationError(f"Cannot read constraints {constraints_path}: {exc}") from None
            if is_shot_constraints(raw) or SH.is_multi(doc):       # (v0.7 R3) every shot solved on its own
                return self._fit_shots(task_id, state, task_dir, obs_path, obs_sha, doc, spec_path, spec, raw,
                                       constraints_path, note=note, progress=progress,
                                       solver_overrides=solver_overrides, make_current=make_current,
                                       session=session, corrections=corrections, refit_from=refit_from,
                                       frames=frames, character=character, reinit=reinit, segment=segment,
                                       inherit=inherit)
            if segment not in (None, "A"):
                raise ValidationError(f"The observations have one shot (segment A); there is no segment {segment!r}",
                                      code="unknown_segment")
            corr = self._corrections(corrections, task_id)
            for _, _, d in corr:                  # (v0.7 R4) a correction may name its shot; here there is only A
                named = {d.get("segment")} | {e.get("segment") for e in d["entries"]}
                if named - {None, "A"}:
                    raise ValidationError(f"Corrections {d['id']} name shot segment(s) {sorted(named - {None, 'A'})}"
                                          "; the observations have one shot (segment A)", code="unknown_segment")
            eff, corr_log = apply_corrections(raw, [d for _, _, d in corr]) if corr else (raw, [])
            if solver_overrides:
                eff = json.loads(json.dumps(eff))
                eff.setdefault("solver", {}).update(solver_overrides)
            c = validate_constraints(eff, observations=doc, spec=spec)
            if c["observations"]["sha256"] != obs_sha:
                raise ValidationError("The constraints refer to other observations (observations.sha256 differs from "
                                      "the current observations file); re-run `yb reconstruct initialize` or update "
                                      "the fingerprint after checking the tracks", code="constraints_mismatch")
            if c["task_id"] != task_id:
                raise ValidationError(f"The constraints are for {c['task_id']}, the active task is {task_id}")
            previous, refit, partial_doc = None, None, None
            if refit_from:
                if not character or not frames:
                    raise ValidationError("A partial refit needs --character ROOT and --frames FIRST-LAST")
                ppath, pdoc, previous = self._previous(state, task_dir, refit_from, obs_sha)
                if character not in previous["x"]:
                    raise ValidationError(f"{character} is not in record {pdoc['id']}")
                missing = [s["character"] for s in c["tracks"]["selected"] if s["character"] not in previous["x"]]
                if missing:
                    raise ValidationError(f"Characters {missing} are not in record {pdoc['id']}: fit them fully")
                a, b = int(frames[0]), int(frames[-1])
                if a > b:
                    raise ValidationError("--frames must be FIRST-LAST with FIRST <= LAST")
                refit = {character: [a, b]}
                partial_doc = {"from": pdoc["id"], "from_record_sha256": sha256_file(ppath), "character": character,
                               "frames": [a, b], "reinit": bool(reinit)}
            elif character or frames or reinit:
                raise ValidationError("--character/--frames/--reinit need --refit-from RECORD")
            arm_ev, arm_ref = self._arm_evidence(task_dir, obs_sha, [c["solver"]])
            root = task_dir / "reconstruction"
            root.mkdir(parents=True, exist_ok=True)
            rec_id = f"rec-{stamp()}"
            partial = unique_child(root, f".partial-{rec_id}")
            partial.mkdir()
            write_json_new(partial / "constraints.json", eff)
            if corr or solver_overrides:
                write_json_new(partial / "constraints_base.json", raw)
            corr_files = []
            if corr:
                (partial / "corrections").mkdir()
                for i, (src, sha, d) in enumerate(corr):
                    name = f"{i + 1:02d}-{''.join(ch if ch.isalnum() or ch in '-_' else '_' for ch in d['id'])[:60]}.json"
                    write_json_new(partial / "corrections" / name, d)
                    corr_files.append({"source": src, "sha256": sha, "stored": f"corrections/{name}", "id": d["id"]})
            inputs = {"observations": obs_path.relative_to(task_dir).as_posix(), "observations_sha256": obs_sha,
                      "constraints_source": str(constraints_path),
                      "constraints_source_sha256": sha256_file(constraints_path),
                      "spec_sha256": sha256_file(spec_path), "spec_content_sha256": spec.get("spec_sha256"),
                      "solver_sha256": solver_sha256(), "solver_version": SOLVER_VERSION,
                      "solver_config_sha256": canonical_sha(c["solver"]),
                      "source_sha256": state["source_video"]["sha256"],
                      "corrections": corr_files, "solver_overrides": solver_overrides or None,
                      "partial_refit": partial_doc, **({"arm_evidence": arm_ref} if arm_ref else {})}
            assume = assumptions(c)
            record = {"schema": RECORD_SCHEMA, "id": rec_id, "task_id": task_id, "created_at": utc_now(),
                      "pipeline_version": __version__, "note": note, "inputs": inputs,
                      "experimental": c["experimental"], "candidate": not make_current, "refine_session": session,
                      "corrections_applied": corr_log, "partial_refit": partial_doc,
                      "tracks": {"selected": c["tracks"]["selected"], "excluded": c["tracks"]["excluded"],
                                 "unlisted": c["tracks"].get("unlisted", [])},
                      "camera_assumptions": {k: c["camera"].get(k) for k in ("mode", "lens", "sensor_width",
                                                                             "location", "rotation_deg", "look_at",
                                                                             "pan", "fit")},
                      "assumptions": assume, "config": c["solver"], "frame_start": FRAME_START}
            try:
                result = solve(doc, c, spec, masks=MaskStore(obs_path.parent), progress=progress, previous=previous,
                               refit=refit, reinit=bool(reinit), arm_evidence=arm_ev)
                plan = build_plan(result, c, doc, frame_start=FRAME_START, assumptions=assume, record_id=rec_id)
                normalised = check_plan(plan, spec=spec, task=state)
            except (SolverError, ValidationError) as exc:
                record.update(status="failed", error=str(exc), assessment=assessment(c, None))
                write_json_new(partial / "reconstruction.json", record)
                final = move_new(partial, unique_child(root, rec_id + "-FAILED"))
                if make_current:
                    state["reconstruction"] = {"status": "failed", "id": rec_id, "created_at": record["created_at"],
                                               "dir": final.relative_to(task_dir).as_posix(), "error": str(exc)}
                record_error(state, "reconstruct fit", "reconstruction_failed", str(exc))
                add_history(state, "reconstruction_failed", id=rec_id, error=str(exc)[:500])
                self.store.save(state)
                raise ToolError(f"Reconstruction failed: {exc} (record {final})", code="reconstruction_failed")
            plan_file = write_json_new(partial / "scene_plan.json", plan)
            psha = plan_sha256(normalised)          # same fingerprint as `yb build` records for this plan
            assess = assessment(c, result)
            record["experimental"] = assess["experimental"]
            record.update(status="valid", solver_result=_result_doc(result), assessment=assess, scene_plan={
                "file": "scene_plan.json", "file_sha256": sha256_file(plan_file), "plan_sha256": psha,
                "validated": True, "frame_start": FRAME_START})
            write_json_new(partial / "reconstruction.json", record)
            for f in sorted(partial.rglob("*"), key=lambda q: -len(q.parts)):
                if f.is_file():
                    make_read_only(f)
            final = move_new(partial, unique_child(root, rec_id))
            entry = _state_entry(task_dir, final, record)
            if make_current:
                state["reconstruction"] = entry
            else:
                state.setdefault("reconstruction_candidates", []).append(
                    {k: entry[k] for k in ("id", "dir", "record", "record_sha256", "plan_sha256", "created_at")}
                    | {"session": session})
            add_history(state, "reconstructed" if make_current else "reconstruction_candidate", id=rec_id,
                        experimental=assess["experimental"], plan_sha256=psha,
                        actor_mapping=assess["actor_mapping"]["status"], partial_refit=partial_doc,
                        corrections=[cf["id"] for cf in corr_files])
            self.store.save(state)
        self.p._event("info", "reconstructed", command="reconstruct fit", task_id=task_id, id=rec_id)
        return {"record": final / "reconstruction.json", "plan": final / "scene_plan.json", "dir": final,
                "state": entry, "document": record, "result": result, "id": rec_id}

    def _base_record(self, state, task_dir, ref, *, obs_sha, segs, spec_sha):
        """(v0.7 R4) The multi-shot record whose untouched shots a fit carries over -> (base | None, note | None).
        `ref` given (--refit-from): the record must fit these observations, segments and base-model spec, or the
        fit is refused; its shots are inherited as stored even when the solver code changed since (the record then
        says `mixed_solver`). `ref` None: the current record, and only if it was also made by the current solver
        code; otherwise nothing is inherited and the note says why."""
        explicit = ref is not None
        if not explicit and (state.get("reconstruction") or {}).get("status") != "valid":
            return None, "no current valid record to inherit from: every shot was solved"
        try:
            path, pdoc = self._record(state, task_dir, ref)
        except StateError:
            if explicit:
                raise
            return None, "the current record could not be read: every shot was solved"
        want = [[sg["id"], sg["first_frame"], sg["last_frame"]] for sg in segs]
        inp = pdoc.get("inputs") or {}
        problem, code = None, "base_record_mismatch"
        if pdoc.get("status") != "valid":
            problem = f"is not a valid reconstruction ({pdoc.get('status')})"
        elif not pdoc.get("multi_shot") or not pdoc.get("segments"):
            problem, code = "has one shot, the observations have shot segments", "not_multi_shot"
        elif inp.get("observations_sha256") != obs_sha:
            problem = "was made from other observations"
        elif inp.get("segments") != want:
            problem = f"has other shot segments {inp.get('segments')} than the observations {want}"
        elif inp.get("spec_sha256") != spec_sha:
            problem = "was made with another base-model spec"
        elif not explicit and inp.get("solver_sha256") != solver_sha256():
            problem = ("was made by another version of the solver code (name it with --refit-from to inherit its "
                       "shots as they are)")
        if problem:
            if explicit:
                raise StateError(f"Record {pdoc.get('id')} {problem}: its shots cannot be inherited", code=code)
            return None, f"the current record {pdoc.get('id')} {problem}: every shot was solved"
        plan_path = path.parent / pdoc["scene_plan"]["file"]
        if sha256_file(plan_path) != pdoc["scene_plan"]["file_sha256"]:
            raise StateError(f"The stored scene plan of record {pdoc['id']} differs from its recorded fingerprint")
        return {"path": path, "dir": path.parent, "doc": pdoc, "id": pdoc["id"], "sha256": sha256_file(path),
                "explicit": explicit, "segments": {sg["id"]: sg for sg in pdoc["segments"]},
                "plan": read_json(plan_path)}, None

    def _fit_shots(self, task_id, state, task_dir, obs_path, obs_sha, doc, spec_path, spec, raw, constraints_path,
                   *, note, progress, solver_overrides, make_current, session, corrections=(), refit_from=None,
                   frames=None, character=None, reinit=False, segment=None, inherit=True) -> dict:
        """(v0.7 R3) One record for a clip with several shots. Every segment is solved by the unchanged solver on
        its own view of the observations (only that segment's frames, detections and tracks; the camera step into
        its first frame removed) with its own constraints, so the first key frame, the facing hypotheses, the
        camera track and every temporal term start again at each boundary. The results are stored side by side
        (`segments`); nothing is interpolated, smoothed or averaged across a cut. Called under the task lock.

        (v0.7 R4) Corrections, partial refits and segment refits. Every correction entry and every refit is for
        exactly ONE shot (`correction_segment`); anything that would reach across a boundary is refused. With a
        base record (`refit_from`, or the current record when corrections or `segment` are given), a shot that is
        not named and whose constraints are the ones stored in the base record is NOT solved again: its segment
        document, its constraints file and its part of the scene plan are carried over as they are. So a correction
        in shot B cannot change shot A. Every segment says where its result comes from (`origin`). A shot without a
        selected track gets its camera and no character (`no_character`)."""
        segs = SH.segments_of(doc)
        if not is_shot_constraints(raw):
            raise ValidationError(
                f"The observations have {len(segs)} shot segments ("
                + ", ".join(f"{sg['id']}: {sg['first_frame']}..{sg['last_frame']}" for sg in segs)
                + "); a single-shot constraints file cannot describe them. Draft shot constraints with "
                  "`yb reconstruct initialize`", code="shot_constraints_required")
        if raw.get("task_id") != task_id:
            raise ValidationError(f"The constraints are for {raw.get('task_id')}, the active task is {task_id}")
        if (raw.get("observations") or {}).get("sha256") != obs_sha:
            raise ValidationError("The constraints refer to other observations (observations.sha256 differs from "
                                  "the current observations file); re-run `yb reconstruct initialize` or update "
                                  "the fingerprint after checking the tracks", code="constraints_mismatch")
        by_id = {sg["id"]: sg for sg in segs}
        if segment is not None and segment not in by_id:
            raise ValidationError(f"There is no shot segment {segment!r} (segments {list(by_id)})",
                                  code="unknown_segment")
        if refit_from and not inherit:
            raise ValidationError("--no-inherit and --refit-from RECORD contradict each other")
        roots = _shot_roots(split_shot_constraints(raw, segs))        # also the structure check of the file
        # -- corrections: every entry is for exactly one shot
        corr = self._corrections(corrections, task_id)
        per_seg, entry_ref, corr_segments = {}, {}, {}
        for src, sha, d in corr:
            groups = {}
            for i, e in enumerate(d["entries"]):
                sid = correction_segment(e, d.get("segment"), roots, segs, where=f"{d['id']}#{i}")
                groups.setdefault(sid, []).append(i)
            corr_segments[d["id"]] = sorted(groups)
            for sid, idx in groups.items():
                one = {k: v for k, v in d.items() if k not in ("entries", "segment")}
                one["entries"] = [{k: v for k, v in d["entries"][i].items() if k != "segment"} for i in idx]
                per_seg.setdefault(sid, []).append(one)
                entry_ref.setdefault(sid, []).extend(f"{d['id']}#{i}" for i in idx)
        # -- a partial refit is for one character, inside its own shot
        partial_req = None
        if character or frames or reinit:
            if not refit_from:
                raise ValidationError("--character/--frames/--reinit need --refit-from RECORD")
            if not character or not frames:
                raise ValidationError("A partial refit needs --character ROOT and --frames FIRST-LAST")
            # (v0.7 R11-B) several characters of ONE shot: "P01_root,P02_root" (refitted together, so that the
            # character separation may move each of them)
            chars_req = [c.strip() for c in character.split(",") if c.strip()]
            for c_ in chars_req:
                if c_ not in roots:
                    raise ValidationError(f"{c_} is not a character of any shot of these constraints")
            if len({roots[c_] for c_ in chars_req}) > 1:
                raise ValidationError(f"{character}: the characters of a partial refit must belong to one shot",
                                      code="crosses_shot_boundary")
            character = chars_req[0] if len(chars_req) == 1 else ",".join(chars_req)
            sid = roots[chars_req[0]]
            sg = by_id[sid]
            if segment not in (None, sid):
                raise ValidationError(f"{character} belongs to shot {sid} (source frames {sg['first_frame']}.."
                                      f"{sg['last_frame']}), not to shot {segment}: a partial refit is for one shot",
                                      code="crosses_shot_boundary")
            a, b = int(frames[0]), int(frames[-1])
            if a > b:
                raise ValidationError("--frames must be FIRST-LAST with FIRST <= LAST")
            if a < sg["first_frame"] or b > sg["last_frame"]:
                raise ValidationError(f"Source frames {a}..{b} are not inside shot {sid} (source frames "
                                      f"{sg['first_frame']}..{sg['last_frame']}), the shot of {character}: a partial "
                                      "refit never reaches across a cut", code="crosses_shot_boundary")
            partial_req = {"segment": sid, "character": character, "frames": [a, b], "reinit": bool(reinit)}
        # -- effective constraints: corrections merged into their own shot block, overrides into the named shot(s)
        eff, corr_log = raw, []
        if per_seg or solver_overrides:
            eff = json.loads(json.dumps(raw))
            for n, sh in enumerate(eff["shots"]):
                sid = sh.get("segment")
                if sid in per_seg:
                    sh, log_ = apply_corrections(sh, per_seg[sid])
                    eff["shots"][n] = sh
                    corr_log += [dict(item, entry=ref, segment=sid) for item, ref in zip(log_, entry_ref[sid])]
                if solver_overrides and segment in (None, sid):
                    sh.setdefault("solver", {}).update(solver_overrides)
        work = []
        for sid, part in split_shot_constraints(eff, segs):
            view = SH.view(doc, sid)
            try:
                c = validate_constraints(part, observations=view, spec=spec, allow_empty=True)
            except ValidationError as exc:
                raise ValidationError(f"Shot {sid}: {exc}", code=exc.code, detail=exc.detail) from None
            if not c["tracks"]["selected"] and c["camera"].get("fit"):
                raise ValidationError(f"Shot {sid}: camera.fit needs a character in the shot; a shot without a "
                                      "selected track takes its camera from the constraints as they are",
                                      code="invalid_constraints")
            work.append({"seg": by_id[sid], "view": view, "part": part, "c": c,
                         "empty": not c["tracks"]["selected"]})
        if all(w["empty"] for w in work):
            raise ValidationError("No shot has a selected track: a scene plan needs at least one character. A shot "
                                  "without a person is accepted only next to a shot with one", code="no_characters")
        # -- the base record, and for every shot: solved again, or carried over as it is
        spec_sha = sha256_file(spec_path)
        base, base_note = None, None
        if refit_from:
            base, _ = self._base_record(state, task_dir, refit_from, obs_sha=obs_sha, segs=segs, spec_sha=spec_sha)
        elif inherit and (corr or segment is not None):
            base, base_note = self._base_record(state, task_dir, None, obs_sha=obs_sha, segs=segs,
                                                spec_sha=spec_sha)
        forced = {sid: f"corrections {entry_ref[sid]}" for sid in per_seg}
        if segment is not None:
            forced[segment] = (forced[segment] + "; " if segment in forced else "") + "named for this fit (segment)"
        for w in work:
            sid = w["seg"]["id"]
            if base is None:
                w["mode"], w["reason"] = "solved", forced.get(sid) or base_note or "full fit: every shot is solved"
            elif partial_req and sid == partial_req["segment"]:
                w["mode"] = "partial_refit"
                w["reason"] = (f"{partial_req['character']} source frames {partial_req['frames'][0]}.."
                               f"{partial_req['frames'][1]} "
                               + ("re-initialised" if partial_req["reinit"] else "warm-started")
                               + (f"; {forced[sid]}" if sid in forced else ""))
            elif sid in forced:
                w["mode"], w["reason"] = "solved", forced[sid]
            elif read_json(base["dir"] / base["segments"][sid]["constraints"]) == json.loads(json.dumps(w["part"])):
                w["mode"], w["reason"] = "inherited", "not named, and the same constraints as in the base record"
            else:
                w["mode"], w["reason"] = "solved", "its constraints differ from the base record"
        if base is not None and all(w["mode"] == "inherited" for w in work):
            raise ValidationError(f"Nothing to fit: every shot has the constraints stored in record {base['id']}. "
                                  "Name what is to change: --corrections FILE, --segment ID, or --character ROOT "
                                  "--frames FIRST-LAST", code="nothing_to_refit")
        previous = None
        if partial_req:
            sid = partial_req["segment"]
            bseg = base["segments"][sid]
            previous = _previous_solution(bseg["solver_result"], bseg["camera_assumptions"]["sensor_width"]["value"])
            w = next(x for x in work if x["seg"]["id"] == sid)
            missing = [s["character"] for s in w["c"]["tracks"]["selected"] if s["character"] not in previous["x"]]
            if any(c_ not in previous["x"] for c_ in partial_req["character"].split(",")) or missing:
                raise ValidationError(f"Characters {missing or [partial_req['character']]} are not in shot {sid} of "
                                      f"record {base['id']}: fit the shot fully (--segment {sid})")
        partial_doc = None if not partial_req else {"from": base["id"], "from_record_sha256": base["sha256"],
                                                    **partial_req}
        root = task_dir / "reconstruction"
        root.mkdir(parents=True, exist_ok=True)
        arm_ev, arm_ref = self._arm_evidence(task_dir, obs_sha, [w["c"]["solver"] for w in work if w["mode"] != "inherited"])
        rec_id = f"rec-{stamp()}"
        partial = unique_child(root, f".partial-{rec_id}")
        partial.mkdir()
        write_json_new(partial / "constraints.json", eff)
        if corr or solver_overrides:
            write_json_new(partial / "constraints_base.json", raw)
        corr_files = []
        if corr:
            (partial / "corrections").mkdir()
            for i, (src, sha, d) in enumerate(corr):
                name = f"{i + 1:02d}-{''.join(ch if ch.isalnum() or ch in '-_' else '_' for ch in d['id'])[:60]}.json"
                write_json_new(partial / "corrections" / name, d)
                corr_files.append({"source": src, "sha256": sha, "stored": f"corrections/{name}", "id": d["id"],
                                   "segments": corr_segments[d["id"]]})
        for w in work:
            folder = partial / "segments" / w["seg"]["id"]
            folder.mkdir(parents=True)
            if w["mode"] == "inherited":          # the very file of the base record, byte for byte
                copy_new(base["dir"] / base["segments"][w["seg"]["id"]]["constraints"], folder / "constraints.json")
            else:
                write_json_new(folder / "constraints.json", w["part"])
        frame_count = doc["source"]["frame_count"]
        tracks = {"selected": [dict(x, segment=w["seg"]["id"]) for w in work for x in w["c"]["tracks"]["selected"]],
                  "excluded": [dict(x, segment=w["seg"]["id"]) for w in work for x in w["c"]["tracks"]["excluded"]],
                  "unlisted": sorted(t for w in work for t in w["c"]["tracks"].get("unlisted", []))}
        blk = doc.get("segments") or {}
        cur_solver = solver_sha256()
        inputs = {"observations": obs_path.relative_to(task_dir).as_posix(), "observations_sha256": obs_sha,
                  "constraints_source": str(constraints_path),
                  "constraints_source_sha256": sha256_file(constraints_path),
                  "spec_sha256": spec_sha, "spec_content_sha256": spec.get("spec_sha256"),
                  "solver_sha256": cur_solver, "solver_version": SOLVER_VERSION,
                  "solver_config_sha256": canonical_sha({w["seg"]["id"]: w["c"]["solver"] for w in work}),
                  "source_sha256": state["source_video"]["sha256"], "corrections": corr_files,
                  "solver_overrides": solver_overrides or None,
                  "solver_overrides_segment": segment if solver_overrides else None, "partial_refit": partial_doc,
                  "base_record": None if base is None else {"id": base["id"], "record_sha256": base["sha256"],
                                                            "explicit": base["explicit"]},
                  "segments": [[sg["id"], sg["first_frame"], sg["last_frame"]] for sg in segs],
                  "segments_settings_sha256": (blk.get("detector") or {}).get("settings_sha256"),
                  "shot_boundaries": [{"frame": b["frame"], "status": b["status"], "by": b.get("by"),
                                       "detectors": b["detectors"]} for b in blk.get("boundaries", [])],
                  **({"arm_evidence": arm_ref} if arm_ref else {})}
        cuts = [sg["first_frame"] for sg in segs[1:]]
        record = {"schema": RECORD_SCHEMA, "id": rec_id, "task_id": task_id, "created_at": utc_now(),
                  "pipeline_version": __version__, "note": note, "inputs": inputs, "multi_shot": True,
                  "experimental": True, "candidate": not make_current, "refine_session": session,
                  "corrections_applied": corr_log, "partial_refit": partial_doc, "tracks": tracks,
                  "frame_start": FRAME_START,
                  "frame_conversion": {"rule": "Blender frame = frame_start + source frame (source frames count "
                                               "from 0)", "frame_start": FRAME_START,
                                       "cuts": [{"source_frame": f, "blender_frame": SH.blender_frame(f, FRAME_START)}
                                                for f in cuts]},
                  "coverage": SH.coverage([(sg["id"], sg["first_frame"], sg["last_frame"]) for sg in segs],
                                          frame_count)}
        log = progress or (lambda m: None)
        pseudo = {"tracks": tracks}
        current = None
        try:
            for w in work:
                seg = w["seg"]
                current = seg["id"]
                span = f"source frames {seg['first_frame']}..{seg['last_frame']} ({seg['frames']} frame(s))"
                if w["mode"] == "inherited":
                    log(f"shot {seg['id']}: {span}, carried over from {base['id']} as it is ({w['reason']})")
                    w["plan"] = split_shot_plan(base["plan"], seg["id"])
                    continue
                if w["empty"]:
                    log(f"shot {seg['id']}: {span}, no selected track: camera only")
                    w["result"] = camera_only_result(w["view"], w["c"], seg)
                elif w["mode"] == "partial_refit":
                    log(f"shot {seg['id']}: {span}, partial refit of {w['reason']}; the rest from {base['id']}")
                    w["result"] = solve(w["view"], w["c"], spec, masks=MaskStore(obs_path.parent),
                                        progress=lambda m, sid=seg["id"]: log(f"  [{sid}] {m}"), previous=previous,
                                        refit={c_: list(partial_req["frames"])
                                               for c_ in partial_req["character"].split(",")},
                                        reinit=partial_req["reinit"], arm_evidence=arm_ev)
                else:
                    log(f"shot {seg['id']}: {span}, solved on its own")
                    w["result"] = solve(w["view"], w["c"], spec, masks=MaskStore(obs_path.parent),
                                        progress=lambda m, sid=seg["id"]: log(f"  [{sid}] {m}"), arm_evidence=arm_ev)
                w["assume"] = assumptions(w["c"])
                w["plan"] = build_plan(w["result"], w["c"], w["view"], frame_start=FRAME_START,
                                       assumptions=w["assume"], record_id=rec_id)
            current = None
            plan = merge_shot_plans([(w["seg"], w["plan"]) for w in work], frame_start=FRAME_START,
                                    record_id=rec_id)
            normalised = check_plan(plan, spec=spec, task=state)
        except (SolverError, ValidationError) as exc:
            msg = (f"shot {current}: " if current else "") + str(exc)
            record.update(status="failed", error=msg, failed_segment=current, assessment=assessment(pseudo, None))
            write_json_new(partial / "reconstruction.json", record)
            final = move_new(partial, unique_child(root, rec_id + "-FAILED"))
            if make_current:
                state["reconstruction"] = {"status": "failed", "id": rec_id, "created_at": record["created_at"],
                                           "dir": final.relative_to(task_dir).as_posix(), "error": msg}
            record_error(state, "reconstruct fit", "reconstruction_failed", msg)
            add_history(state, "reconstruction_failed", id=rec_id, error=msg[:500])
            self.store.save(state)
            raise ToolError(f"Reconstruction failed: {msg} (record {final})", code="reconstruction_failed")
        bounds = {b["frame"]: b for b in blk.get("boundaries", [])}
        seg_docs = []
        for w in work:
            seg, c = w["seg"], w["c"]
            sid = seg["id"]
            if w["mode"] == "inherited":
                # the stored segment document, every value as it is; only `origin` says where it comes from
                bseg = base["segments"][sid]
                sd = copy.deepcopy(bseg)
                was = bseg.get("origin") or {}
                sd["origin"] = {"mode": "inherited", "from": base["id"], "from_record_sha256": base["sha256"],
                                "record": was.get("record") or base["id"],
                                "solver_sha256": was.get("solver_sha256", base["doc"]["inputs"].get("solver_sha256")),
                                "solver_version": was.get("solver_version",
                                                          base["doc"]["inputs"].get("solver_version")),
                                "reason": w["reason"]}
                seg_docs.append(sd)
                continue
            result = w["result"]
            b = bounds.get(seg["first_frame"])
            single = seg["first_frame"] == seg["last_frame"]
            origin = {"mode": w["mode"], "from": base["id"] if base else None,
                      "from_record_sha256": base["sha256"] if base else None, "record": rec_id,
                      "solver_sha256": None if w["empty"] else cur_solver,
                      "solver_version": None if w["empty"] else SOLVER_VERSION, "reason": w["reason"]}
            if w["mode"] == "partial_refit":
                origin.update(character=partial_req["character"], frames=partial_req["frames"],
                              reinit=partial_req["reinit"])
            seg_docs.append({
                "id": sid, "source_frames": [seg["first_frame"], seg["last_frame"]], "frames": seg["frames"],
                "single_frame": single, "starts_at": seg.get("starts_at"),
                "blender_frames": [SH.blender_frame(seg["first_frame"], FRAME_START),
                                   SH.blender_frame(seg["last_frame"], FRAME_START)],
                "boundary": None if b is None else {"frame": b["frame"], "status": b["status"], "by": b.get("by"),
                                                    "detectors": b["detectors"], "evidence": b.get("evidence")},
                "constraints": f"segments/{sid}/constraints.json",
                "constraints_sha256": sha256_file(partial / "segments" / sid / "constraints.json"),
                "tracks": {"selected": c["tracks"]["selected"], "excluded": c["tracks"]["excluded"],
                           "unlisted": c["tracks"].get("unlisted", [])},
                "camera_assumptions": {k: c["camera"].get(k) for k in ("mode", "lens", "sensor_width", "location",
                                                                       "rotation_deg", "look_at", "pan", "fit")},
                "assumptions": w["assume"], "config": c["solver"], "status": "valid",
                **({"no_character": True} if w["empty"] else {}),
                "independence": {
                    "observations": "only this segment's frames, detections and tracks (shots.view)",
                    "initialisation": "none: the shot has no character" if w["empty"] else
                                      "the solver's first key frame is this segment's first frame; pose "
                                      "initialisation and facing hypotheses start again",
                    "camera": "this segment's own camera constraints and track; the image step into its first "
                              "frame is not used",
                    "temporal_terms": "none: the shot has no character" if w["empty"] else
                                      "none: the segment has one frame" if single else
                                      "inside the segment only; no term reaches a frame of another shot",
                    "solved_frames": [result["frames"][0], result["frames"][-1]],
                    "key_frames": {ch["character"]: ch["key_frames"] for ch in result["characters"]}},
                "solver_result": _result_doc(result), "assessment": assessment(c, result), "origin": origin})
        plan_file = write_json_new(partial / "scene_plan.json", plan)
        psha = plan_sha256(normalised)
        all_chars = [ch for sd in seg_docs for ch in sd["solver_result"]["characters"]]
        assess = assessment(pseudo, {"characters": all_chars})
        perf = _combined_performance([w["result"] for w in work if w["mode"] != "inherited"])
        modes = {sd["id"]: sd["origin"]["mode"] for sd in seg_docs}
        perf.update(solved_segments=[s for s, m in modes.items() if m != "inherited"],
                    inherited_segments=[s for s, m in modes.items() if m == "inherited"])
        solvers = {sd["origin"]["solver_sha256"] for sd in seg_docs if sd["origin"]["solver_sha256"]}
        record.update(status="valid", segments=seg_docs, assessment=assess, performance=perf,
                      inheritance={"base": base["id"] if base else None,
                                   "base_record_sha256": base["sha256"] if base else None,
                                   "explicit": bool(base and base["explicit"]), "note": base_note,
                                   "segments": modes, "mixed_solver": len(solvers) > 1,
                                   "rule": "a shot is carried over from the base record as it is when it is not "
                                           "named (corrections, segment, partial refit) and its constraints are "
                                           "the ones stored there; every other shot is solved again"},
                      assumptions=[dict(a, segment=sd["id"]) for sd in seg_docs for a in sd["assumptions"]],
                      scene_plan={"file": "scene_plan.json", "file_sha256": sha256_file(plan_file),
                                  "plan_sha256": psha, "validated": True, "frame_start": FRAME_START,
                                  "shots": [[sh["id"], sh["source_frames"], sh["frames"], sh["camera"]["name"]]
                                            for sh in normalised["shots"]]})
        write_json_new(partial / "reconstruction.json", record)
        for f in sorted(partial.rglob("*"), key=lambda q: -len(q.parts)):
            if f.is_file():
                make_read_only(f)
        final = move_new(partial, unique_child(root, rec_id))
        entry = _state_entry(task_dir, final, record)
        if make_current:
            state["reconstruction"] = entry
        else:
            state.setdefault("reconstruction_candidates", []).append(
                {k: entry[k] for k in ("id", "dir", "record", "record_sha256", "plan_sha256", "created_at")}
                | {"session": session})
        add_history(state, "reconstructed" if make_current else "reconstruction_candidate", id=rec_id,
                    experimental=True, plan_sha256=psha, actor_mapping=assess["actor_mapping"]["status"],
                    segments=inputs["segments"], partial_refit=partial_doc,
                    corrections=[cf["id"] for cf in corr_files], base_record=base["id"] if base else None,
                    segment_origins=modes)
        self.store.save(state)
        self.p._event("info", "reconstructed", command="reconstruct fit", task_id=task_id, id=rec_id,
                      segments=len(segs))
        result = {"multi_shot": True, "performance": perf, "characters": all_chars,
                  "segments": {w["seg"]["id"]: w.get("result") or sd["solver_result"]
                               for w, sd in zip(work, seg_docs)}}
        return {"record": final / "reconstruction.json", "plan": final / "scene_plan.json", "dir": final,
                "state": entry, "document": record, "result": result, "id": rec_id}

    # ------------------------------------------------------------ v0.6: corrections, measurements, selection

    def correct(self, path: Path, *, out: Path | None = None) -> dict:
        """Validate a corrections document and store an immutable, versioned copy under
        <task>/reconstruction/corrections/. Observations and earlier records are never touched; a fit uses the
        corrections only when given them (`fit --corrections`)."""
        with self.store.lock():
            task_id, state, task_dir = self._load("reconstruct correct")
            ((src, sha, d),) = self._corrections([path], task_id)
            folder = task_dir / "reconstruction" / "corrections"
            folder.mkdir(parents=True, exist_ok=True)
            dst = Path(out) if out else unique_child(folder, f"corr-{stamp()}-{Path(src).stem[:40]}.json")
            d = dict(d)
            d.setdefault("created_at", utc_now())
            write_json_new(dst, d)
            make_read_only(dst)
            add_history(state, "reconstruction_corrections_stored", file=str(dst), source=src, sha256=sha,
                        entries=len(d["entries"]))
            self.store.save(state)
        kinds = {}
        for e in d["entries"]:
            kinds[e["kind"]] = kinds.get(e["kind"], 0) + 1
        return {"stored": dst, "sha256": sha256_file(dst), "entries": kinds, "author": d["author"]}

    def _measure_all(self, state, task_dir, ref) -> tuple:
        """(path, record, observations, [per segment: {"segment", "source_frames", "record" (single-shot view of
        the record), "observations" (the segment's view), "constraints", "metrics"}]). A single-shot record is one
        entry with segment None. Every figure is computed inside one segment: the frame-to-frame steps of the
        temporal measurements never include the step across a cut."""
        from . import reconmetrics as RM
        path, doc = self._record(state, task_dir, ref)
        if doc.get("status") != "valid":
            raise StateError(f"Record {doc.get('id')} is not valid ({doc.get('status')})")
        obs_path = task_dir / doc["inputs"]["observations"]
        if sha256_file(obs_path) != doc["inputs"]["observations_sha256"]:
            raise StateError(f"The observations used by record {doc['id']} changed")
        odoc = read_json(obs_path)
        _, spec = self._spec()
        out = []
        for sub in segment_records(doc):
            sid = sub.get("segment")
            view = SH.view(odoc, sid) if sid else odoc
            c = validate_constraints(read_json(path.parent / (sub.get("constraints_file") or "constraints.json")),
                                     observations=view, spec=spec, allow_empty=bool(sid))
            m = RM.record_metrics(sub, c, view, spec, masks=MaskStore(obs_path.parent))
            if sid:
                m["segment"], m["source_frames"] = sid, sub["segment_frames"]
                if not sub["solver_result"]["characters"]:       # (v0.7 R4) a shot with its camera and nobody in it
                    m["no_character"] = True
            out.append({"segment": sid, "source_frames": sub.get("segment_frames"), "record": sub,
                        "observations": view, "constraints": c, "metrics": m})
        return path, doc, odoc, out

    def _measure(self, state, task_dir, ref, segment: str | None = None):
        """(path, record, observations, constraints, metrics) of a single-shot record, or of ONE segment of a
        multi-shot record (`segment` required then: its single-shot view of the record and of the observations)."""
        path, doc, odoc, parts = self._measure_all(state, task_dir, ref)
        if not doc.get("multi_shot"):
            if segment not in (None, "A"):
                raise StateError(f"Record {doc['id']} has one shot; it has no segment {segment!r}")
            p = parts[0]
            return path, doc, odoc, p["constraints"], p["metrics"]
        ids = [p["segment"] for p in parts]
        if segment is None:
            raise StateError(f"Record {doc['id']} has several shots {ids}; name one (--segment)",
                             code="segment_required")
        if segment not in ids:
            raise StateError(f"Record {doc['id']} has no segment {segment!r} (segments {ids})")
        p = parts[ids.index(segment)]
        return path, p["record"], p["observations"], p["constraints"], p["metrics"]

    def physical(self, record: str | None = None, *, contacts=None, _cmd: str = "reconstruct findings") -> dict:
        """(v0.8 R2-E) `yb.visual-findings/1` of a stored record: geometry of its final scene plan plus its open solver
        flags. A measurement that fails is reported as not_checked, never as clean."""
        from . import visualfindings as VF
        _, state, task_dir = self._load(_cmd)
        path, doc = self._record(state, task_dir, record)
        _, spec = self._spec()
        c, plan, why, fps = None, None, None, 24.0
        try:
            c = read_json(path.parent / "constraints.json")
            plan = validate_plan(read_json(path.parent / "scene_plan.json"), spec=spec)
            src = read_json(task_dir / doc["inputs"]["observations"])["source"]["fps"]
            fps = src["num"] / src["den"]
        except (OSError, ValueError, KeyError, PipelineError) as e:
            why = str(e)
        res = VF.build(plan, spec, record=doc, constraints=c, contacts=contacts, fps=fps)
        if why:
            res["checks"]["self_penetration"].setdefault("reason", why)
            res["checks"]["self_penetration"]["error"] = why
        return res

    def arm_visibility(self, record: str | None = None, *, every: int = 1) -> dict:
        """(v0.8 R3A) `yb.arm-visibility/1` of a stored record: is each arm segment as visible in the final pose as in the
        picture (classes of `armvis.judge`), what hides it, and does its direction in the image agree with the detection.
        Reads only. It never says that more visible is better."""
        import math
        from . import armvis as AV
        from .kinematics import character_pose, model_for
        from .projection import plan_camera, plan_raster, project
        _, state, task_dir = self._load("reconstruct arm-visibility")
        path, doc = self._record(state, task_dir, record)
        _, spec = self._spec()
        ref = AE.find(task_dir, doc["inputs"]["observations_sha256"])
        if ref is None:
            raise StateError("No current arm evidence for this record's observations; run `yb vision arm-evidence` first",
                             code="arm_evidence_missing")
        plan = validate_plan(read_json(path.parent / "scene_plan.json"), spec=spec)
        tracks = {t["track_id"]: {r["frame"]: r for r in t["observations"]}
                  for t in read_json(task_dir / doc["inputs"]["observations"])["tracks"]}
        mapping = {ch["character"]: ch["track_id"] for sg in segment_records(doc)
                   for ch in (sg.get("solver_result") or {}).get("characters", [])}
        first, last = plan["scene"]["frame_start"], plan["scene"]["frame_end"]
        res = AV.check(plan, spec, read_json(ref), mapping, range(first, last + 1, max(1, every)))
        ras = plan_raster(plan)
        for ch in plan["characters"]:
            m, rows = model_for(spec, ch), tracks.get(mapping.get(ch["root"])) or {}
            for part, per in (res["segments"].get(ch["root"]) or {}).items():
                s, seg = part.split("_", 1)
                for f, e in per.items():
                    a, b = ((rows.get(f, {}).get("keypoints") or {}).get(f"{s}_{j}") or {} for j in AE.SEGMENTS[seg])
                    e["direction_difference_deg"] = None
                    if a.get("status") != "detected" or b.get("status") != "detected" or math.dist(a["px"], b["px"]) < 25:
                        continue
                    w, n = character_pose(ch, f + first, m)[part], m.bbox[part][1][1]
                    p, q = project(plan_camera(plan, f + first), ras, [tuple(w[1][i] + y * w[0][3 * i + 1] for i in range(3))
                                                                      for y in (0.0, n)])
                    d = math.degrees(math.atan2(q[1] - p[1], q[0] - p[0]) - math.atan2(b["px"][1] - a["px"][1], b["px"][0] - a["px"][0]))
                    e["direction_difference_deg"] = round(abs((d + 180) % 360 - 180), 1)
        for sg in segment_records(doc):                     # depths the solver could not decide, for the same reader
            for ch in (sg.get("solver_result") or {}).get("characters", []):
                res["findings"] += [{"character": ch["character"], "part": x["flag"].split(":", 1)[1], "finding": "arm_depth_unresolved",
                                     "source_frames": x.get("frames") or []}
                                    for x in ch.get("flags", []) if x["flag"].startswith("limb_depth_unresolved:")]
        return {**res, "record": doc.get("id"), "arm_evidence": ref.relative_to(task_dir).as_posix(), "every": every}

    def assess(self, *, record: str | None = None, segment: str | None = None) -> dict:
        res = self._assess(record=record, segment=segment)
        res["physical"] = self.physical(record, _cmd="reconstruct assess")      # (v0.8 R2) the final pose geometry
        return res

    def _assess(self, *, record: str | None = None, segment: str | None = None) -> dict:
        task_id, state, task_dir = self._load("reconstruct assess")
        path, doc, odoc, parts = self._measure_all(state, task_dir, record)
        if not doc.get("multi_shot"):
            return {"path": str(path), "metrics": parts[0]["metrics"], "assessment": doc.get("assessment")}
        if segment is not None:
            parts = [p for p in parts if p["segment"] == segment]
            if not parts:
                raise StateError(f"Record {doc['id']} has no segment {segment!r}")
        return {"path": str(path), "multi_shot": True, "assessment": doc.get("assessment"),
                "coverage": doc.get("coverage"), "frame_conversion": doc.get("frame_conversion"),
                "inheritance": doc.get("inheritance"),
                "segments": [{"segment": p["segment"], "source_frames": p["source_frames"],
                              "metrics": p["metrics"], "assessment": p["record"].get("assessment"),
                              "origin": p["record"].get("origin"),
                              "no_character": not p["record"]["solver_result"]["characters"]} for p in parts],
                "temporal_note": "every temporal figure is measured inside one segment; the step across a cut is "
                                 "in none of them"}

    def problems(self, *, record: str | None = None, segment: str | None = None) -> dict:
        """Worst frames and body regions, and the human inputs that would remove assumptions (with reference
        frames). Requests values; never supplies them. A multi-shot record is reported shot by shot."""
        task_id, state, task_dir = self._load("reconstruct problems")
        path, doc, odoc, parts = self._measure_all(state, task_dir, record)
        if not doc.get("multi_shot"):
            p = parts[0]
            return {"path": str(path), "id": doc["id"], **problems_report(doc, p["constraints"], odoc, p["metrics"])}
        if segment is not None and segment not in [p["segment"] for p in parts]:
            raise StateError(f"Record {doc['id']} has no segment {segment!r}")
        chars, requests, note, shots = [], [], None, []
        for p in parts:
            if segment is not None and p["segment"] != segment:
                continue
            rep_ = problems_report(p["record"], p["constraints"], p["observations"], p["metrics"])
            chars += [dict(c, segment=p["segment"]) for c in rep_["characters"]]
            requests += [dict(r, segment=p["segment"]) for r in rep_["required_inputs"]]
            note = rep_["note"]
            shots.append({"segment": p["segment"], "source_frames": p["source_frames"],
                          "characters": [c["character"] for c in rep_["characters"]],
                          "no_character": not rep_["characters"]})
        return {"path": str(path), "id": doc["id"], "multi_shot": True, "segments": shots, "characters": chars,
                "required_inputs": requests, "note": note}

    def compare(self, records: list[str], *, baselines: list[str] | None = None,
                segment: str | None = None) -> dict:
        """The comparison of `_compare` (selection rules unchanged) and, next to it, every record's physical findings."""
        res = self._compare(records, baselines=baselines, segment=segment)
        res["physical"] = {}
        for ref in records:
            d = self.physical(ref, _cmd="reconstruct compare")
            res["physical"][d["record"] or ref] = d
        res["physical_note"] = "shown for the operator; the ranking and the recommendation do not use it (v0.8 R2)"
        return res

    def _compare(self, records: list[str], *, baselines: list[str] | None = None,
                 segment: str | None = None) -> dict:
        """Measure records the same way; legacy ranking plus the (v0.6.1) balanced assessment. Baselines: the given
        ones, else the first record and every record made with the v0.5 or v0.6.0 solver profile. Rendered IoU is
        used when every record has a diagnostics report on the same frames (`yb reconstruct diagnose`).
        (v0.7 R3) Multi-shot records are compared on ONE segment (`segment`); a single-shot record given with
        them is measured over its own frames - check that the frame ranges agree before reading the result."""
        from . import reconmetrics as RM
        task_id, state, task_dir = self._load("reconstruct compare")
        loaded = []
        for ref in records:
            _, doc, _, parts = self._measure_all(state, task_dir, ref)
            loaded.append((doc, parts))
        named = [self._record(state, task_dir, b)[1]["id"] for b in baselines] if baselines else None

        def one(ms):
            ids = [m["record"] for m in ms]
            base = [b for b in named if b in ids] if named else \
                [ids[0]] + [m["record"] for m in ms[1:] if m.get("profile") in ("v0.5", "v0.6.0")]
            rendered, rframes = _rendered(task_dir, ids)
            return {"metrics": ms, "ranking": RM.rank(ms), "rule": RM.RANK_RULE,
                    "assessment": RM.assess_candidates(ms, list(dict.fromkeys(base)), rendered=rendered),
                    "rendered_frames": rframes}
        multi = [(doc, parts) for doc, parts in loaded if doc.get("multi_shot")]
        if not multi:
            if segment not in (None, "A"):
                raise StateError(f"These records have one shot; there is no segment {segment!r}")
            return one([parts[0]["metrics"] for _, parts in loaded])
        # (v0.7 R4) every shot is compared on its own frames; the records must agree on where the shots are
        layout = [[p["segment"], *p["source_frames"]] for p in multi[0][1]]
        for doc, parts in multi[1:]:
            other = [[p["segment"], *p["source_frames"]] for p in parts]
            if other != layout:
                raise StateError(f"Records {multi[0][0]['id']} and {doc['id']} have different shot segments "
                                 f"({layout} and {other}): they cannot be compared shot by shot",
                                 code="segments_differ")
        ids = [s[0] for s in layout]
        if segment is not None and segment not in ids:
            raise StateError(f"Record {multi[0][0]['id']} has no segment {segment!r} (segments {ids})")
        out = []
        for sid, first, last in layout:
            if segment is not None and sid != segment:
                continue
            ms, notes = [], []
            for doc, parts in loaded:
                if doc.get("multi_shot"):
                    ms.append(next(p["metrics"] for p in parts if p["segment"] == sid))
                    continue
                per = doc["solver_result"]["camera"]["per_frame"]
                span = [per[0]["frame"], per[-1]["frame"]]
                if span != [first, last]:
                    if segment is None:           # all shots asked for: it belongs to the shot it covers, or none
                        notes.append(f"single-shot record {doc['id']} covers source frames {span[0]}..{span[1]}, "
                                     f"not shot {sid} ({first}..{last}): left out of this shot")
                        continue
                    notes.append(f"single-shot record {doc['id']} is measured over source frames {span[0]}.."
                                 f"{span[1]}, shot {sid} is {first}..{last}: the figures are not over the same "
                                 "frames")
                ms.append(dict(parts[0]["metrics"], source_frames=span, single_shot_record=True))
            res = one(ms) if ms else {"metrics": [], "ranking": [], "rule": RM.RANK_RULE, "assessment": None,
                                      "rendered_frames": None}
            out.append({"segment": sid, "source_frames": [first, last],
                        "no_character": all(not m["characters"] for m in ms), "notes": notes, **res})
        left_out = [doc["id"] for doc, _ in loaded if not doc.get("multi_shot")
                    and not any(m["record"] == doc["id"] for s in out for m in s["metrics"])]
        if left_out:
            raise StateError(f"Single-shot record(s) {left_out} cover the frames of no shot of {multi[0][0]['id']} "
                             f"({layout}); name the shot to compare them on (--segment)",
                             code="frame_range_mismatch")
        note = ("every shot is measured and compared on its own frames; no figure, ranking or recommendation mixes "
                "frames of two shots")
        if segment is not None:                   # one shot: the result has the shape of a single-shot comparison
            return {**out[0], "multi_shot": True, "segments": out, "note": note}
        return {"multi_shot": True, "segments": out, "rule": RM.RANK_RULE, "note": note}

    def select(self, ref: str, *, note: str | None = None, by: str | None = None) -> dict:
        """Make a VALID record (e.g. a refinement candidate) the current reconstruction. Recorded in the history;
        a build made from the previously current plan becomes stale (provenance)."""
        with self.store.lock():
            task_id, state, task_dir = self._load("reconstruct select")
            path, doc = self._record(state, task_dir, ref)
            if doc.get("status") != "valid":
                raise StateError(f"Record {doc.get('id')} is not valid ({doc.get('status')})")
            if sha256_file(path.parent / doc["scene_plan"]["file"]) != doc["scene_plan"]["file_sha256"]:
                raise StateError("The stored scene plan differs from its recorded fingerprint")
            vis = state.get("vision") or {}
            if vis.get("observations") != doc["inputs"]["observations"] or vis.get("status") != "valid":
                raise StateError("The record was made from observations that are not the current valid ones")
            prev = state.get("reconstruction") or {}
            entry = _state_entry(task_dir, path.parent, doc)
            entry["superseded_plan_sha256"] = _superseded(prev, entry)
            entry["selected"] = {"at": utc_now(), "by": by, "note": note, "previous": prev.get("id")}
            state["reconstruction"] = entry
            add_history(state, "reconstruction_selected", id=doc["id"], previous=prev.get("id"), note=note)
            from .provenance import refresh
            changes = refresh(state, task_dir)
            self.store.save(state)
        return {"selected": doc["id"], "previous": prev.get("id"), "changes": changes, "state": entry}

    def refine(self, *, record: str | None = None, limits: dict | None = None, progress=None,
               note: str | None = None, v05_baseline: bool = True, rendered_frames: list[int] | None = None,
               segment: str | None = None) -> dict:
        """(v0.6) Bounded iterative refinement from a valid record (default: the current one). Every candidate is a
        new record (not current); the session (candidates, measurements, ranking, recommendation) is stored in
        <task>/reconstruction/refine-<stamp>/session.json. Nothing is selected automatically.
        (v0.7 R4) A multi-shot record is refined shot by shot (`_refine_shots`; `segment`: only that shot)."""
        from . import reconrefine as RF
        task_id, state, task_dir = self._load("reconstruct refine")
        path, base = self._record(state, task_dir, record)
        if base.get("status") != "valid":
            raise StateError(f"Record {base.get('id')} is not valid ({base.get('status')})")
        if base.get("multi_shot"):
            return self._refine_shots(task_id, state, task_dir, path, base, segment=segment, limits=limits,
                                      progress=progress, note=note, v05_baseline=v05_baseline,
                                      rendered_frames=rendered_frames)
        if segment not in (None, "A"):
            raise StateError(f"Record {base.get('id')} has one shot; it has no segment {segment!r}",
                             code="unknown_segment")
        folder = unique_child(task_dir / "reconstruction", f"refine-{stamp()}")
        folder.mkdir()
        sid = folder.name
        dirs = {base["id"]: path.parent}
        log = progress or (lambda m: None)

        def fit(spec, parent):
            pdir = dirs[parent]
            kw = {"corrections": [{"schema": "yb.reconstruction-corrections/1", "task_id": task_id,
                                   "author": "yb reconstruct refine (generated alternative)",
                                   "entries": spec["corrections"], "note": f"{sid}: {spec['name']}"}]
                  } if spec.get("corrections") else {}
            if spec["kind"] == "partial":
                kw.update(refit_from=str(pdir), character=spec["character"], frames=spec["frames"],
                          reinit=spec.get("reinit", False))
            r = self.fit(pdir / "constraints.json", note=f"refine {sid}: {spec['name']}",
                         solver_overrides=spec.get("solver_overrides"), make_current=False, session=sid,
                         progress=lambda m: log(f"    {m}"), **kw)
            dirs[r["id"]] = r["dir"]
            return r["id"]

        def measure(rid):
            return self._measure(state, task_dir, str(dirs[rid]))[4]

        def facing(rid):
            rd = read_json(dirs[rid] / "reconstruction.json")
            out = {}
            for ch in rd["solver_result"]["characters"]:
                for h in ch.get("hypotheses") or []:
                    if h.get("kind") == "facing" and h.get("ambiguous") and h.get("alternatives"):
                        out[ch["character"]] = [a["yaw"] for a in h["alternatives"]]
            return out
        extra = {}
        if v05_baseline and (base.get("config") or {}).get("profile", "v0.5") != "v0.5":
            log("baseline: the same constraints with the v0.5 solver profile")
            r = self.fit(path.parent / "constraints.json", note=f"refine {sid}: v0.5 profile baseline",
                         solver_overrides={"profile": "v0.5"}, make_current=False, session=sid,
                         progress=lambda m: log(f"    {m}"))
            dirs[r["id"]] = r["dir"]
            extra[r["id"]] = "baseline_v0.5_profile"
        render = None
        if rendered_frames:
            from .recondiag import Diagnostics

            def render(rid):
                rep = Diagnostics(self).run(record=str(dirs[rid]), frames=list(rendered_frames),
                                                    progress=lambda m: log(f"    {m}"))["report"]
                return {k: v["rendered_iou_visible_mean"] for k, v in rep["rendered_summary"].items()}
        frames = [d["frame"] for d in base["solver_result"]["camera"]["per_frame"]]
        doc = RF.run(fit, measure, base["id"], frames, limits=limits, log=log, extra_baselines=extra,
                     facing=facing, render=render)
        doc.update(task_id=task_id, created_at=utc_now(), note=note, id=sid,
                   records={rid: str(d.relative_to(task_dir).as_posix()) for rid, d in dirs.items()})
        write_json_new(folder / "session.json", doc)
        make_read_only(folder / "session.json")
        with self.store.lock():
            st = self._load("reconstruct refine")[1]
            add_history(st, "reconstruction_refined", session=sid, baseline=base["id"], fits=doc["fits"],
                        recommended=doc["recommended"], decision=doc["decision"], stopped=doc["stopped"])
            self.store.save(st)
        return {"session": folder / "session.json", "document": doc}

    def _refine_shots(self, task_id, state, task_dir, path, base, *, segment, limits, progress, note,
                      v05_baseline, rendered_frames) -> dict:
        """(v0.7 R4) Refinement of a multi-shot record, one shot at a time. For every shot with a character (or
        only `segment`) the unchanged refinement loop (`reconrefine.run`) proposes alternatives from that shot's
        own measurements; every candidate is a multi-shot candidate record in which ONLY that shot is solved again
        and every other shot is carried over from its parent as it is (`fit(refit_from=parent, segment=...)`).
        Candidates are measured, ranked and assessed inside their shot. The limits `max_candidates` and
        `time_budget_s` are shared by the shots, `max_rounds` applies to each. Nothing is selected, and no record
        combining the recommended candidates of two shots is made: refine the recommended candidate of one shot
        again with `--record CANDIDATE --segment OTHER` to get one."""
        from . import reconrefine as RF
        subs = segment_records(base)
        ids = [s["segment"] for s in subs]
        if segment is not None and segment not in ids:
            raise StateError(f"Record {base['id']} has no segment {segment!r} (segments {ids})",
                             code="unknown_segment")
        targets = [s for s in subs if segment in (None, s["segment"])]
        if segment is not None and not targets[0]["solver_result"]["characters"]:
            raise StateError(f"Shot {segment} of record {base['id']} has no character: there is nothing to refine",
                             code="no_characters")
        lim = {**RF.DEFAULT_LIMITS, **(limits or {})}
        folder = unique_child(task_dir / "reconstruction", f"refine-{stamp()}")
        folder.mkdir()
        session = folder.name
        dirs = {base["id"]: path.parent}
        log = progress or (lambda m: None)
        t0 = time.monotonic()
        used = 0
        seg_docs, flat = [], []
        for sub in targets:
            sid = sub["segment"]
            head = {"segment": sid, "source_frames": sub["segment_frames"]}
            if not sub["solver_result"]["characters"]:
                seg_docs.append({**head, "no_character": True, "skipped": "no character in this shot", "fits": 0,
                                 "candidates": [], "recommended": None, "decision": None, "stopped": None})
                continue
            left_n = int(lim["max_candidates"]) - used
            left_t = float(lim["time_budget_s"]) - (time.monotonic() - t0)
            if left_n <= 0 or left_t <= 0:
                seg_docs.append({**head, "skipped": "the shared limits (max_candidates / time_budget_s) were used "
                                                    "up by the shots before it; refine it with --segment " + sid,
                                 "fits": 0, "candidates": [], "recommended": None, "decision": None,
                                 "stopped": "limits reached before this shot"})
                continue
            log(f"shot {sid}: source frames {sub['segment_frames'][0]}..{sub['segment_frames'][1]}")

            def fit(spec, parent, sid=sid):
                pdir = dirs[parent]
                kw = {"corrections": [{"schema": "yb.reconstruction-corrections/1", "task_id": task_id,
                                       "author": "yb reconstruct refine (generated alternative)", "segment": sid,
                                       "entries": spec["corrections"],
                                       "note": f"{session} shot {sid}: {spec['name']}"}]
                      } if spec.get("corrections") else {}
                if spec["kind"] == "partial":
                    kw.update(character=spec["character"], frames=spec["frames"], reinit=spec.get("reinit", False))
                r = self.fit(pdir / "constraints.json", note=f"refine {session} shot {sid}: {spec['name']}",
                             solver_overrides=spec.get("solver_overrides"), make_current=False, session=session,
                             refit_from=str(pdir), segment=sid, progress=lambda m: log(f"    {m}"), **kw)
                dirs[r["id"]] = r["dir"]
                return r["id"]

            def measure(rid, sid=sid):
                return self._measure(state, task_dir, str(dirs[rid]), sid)[4]

            def facing(rid, sid=sid):
                rd = read_json(dirs[rid] / "reconstruction.json")
                out = {}
                for ch in next(sg for sg in rd["segments"] if sg["id"] == sid)["solver_result"]["characters"]:
                    for h in ch.get("hypotheses") or []:
                        if h.get("kind") == "facing" and h.get("ambiguous") and h.get("alternatives"):
                            out[ch["character"]] = [a["yaw"] for a in h["alternatives"]]
                return out
            extra = {}
            if v05_baseline and (sub.get("config") or {}).get("profile", "v0.5") != "v0.5":
                log(f"shot {sid} baseline: the same constraints with the v0.5 solver profile")
                r = self.fit(path.parent / "constraints.json", solver_overrides={"profile": "v0.5"},
                             note=f"refine {session} shot {sid}: v0.5 profile baseline", make_current=False,
                             session=session, refit_from=str(path.parent), segment=sid,
                             progress=lambda m: log(f"    {m}"))
                dirs[r["id"]] = r["dir"]
                extra[r["id"]] = "baseline_v0.5_profile"
            frames = [d["frame"] for d in sub["solver_result"]["camera"]["per_frame"]]
            render = None
            mine = [f for f in (rendered_frames or []) if f in frames]      # rendered frames of this shot only
            if mine:
                from .recondiag import Diagnostics

                def render(rid, sid=sid, mine=mine):
                    rep = Diagnostics(self).run(record=str(dirs[rid]), frames=list(mine),
                                                progress=lambda m: log(f"    {m}"))["report"]
                    own = next(sg for sg in rep["segments"] if sg["segment"] == sid)["rendered_summary"]
                    return {k: v["rendered_iou_visible_mean"] for k, v in own.items()}
            d = RF.run(fit, measure, base["id"], frames, log=log, extra_baselines=extra, facing=facing,
                       render=render, limits={**lim, "max_candidates": left_n, "time_budget_s": left_t})
            used += d["fits"]
            for c in d["candidates"]:
                flat.append({"segment": sid, "record": c["record"], "parent": c["parent"], "round": c["round"],
                             "name": c["spec"]["name"], "status": c["status"]})
            seg_docs.append({**head, "rendered_frames": mine or None,
                             **{k: v for k, v in d.items() if k not in ("schema", "baseline", "rank_rule")}})
        from . import reconmetrics as RM
        doc = {"schema": RF.SESSION_SCHEMA, "multi_shot": True, "baseline": base["id"], "limits": lim,
               "limits_note": "max_candidates and time_budget_s are shared by the shots; max_rounds is per shot",
               "elapsed_s": round(time.monotonic() - t0, 2), "fits": used, "rank_rule": RM.RANK_RULE,
               "segment": segment, "segments": seg_docs, "candidates": flat,
               "recommended": {s["segment"]: s["recommended"] for s in seg_docs},
               "decision": {s["segment"]: s["decision"] for s in seg_docs},
               "stopped": {s["segment"]: s["stopped"] for s in seg_docs},
               "recommendation_note": "recommendations only, one per shot: no candidate was made current. Every "
                                      "candidate record differs from its parent in ONE shot; the other shots are "
                                      "carried over as they are. To combine the candidates of two shots, refine "
                                      "the chosen candidate again for the other shot (`yb reconstruct refine "
                                      "--record CANDIDATE --segment ID`), then `yb reconstruct select RECORD`",
               "task_id": task_id, "created_at": utc_now(), "note": note, "id": session,
               "records": {rid: str(d.relative_to(task_dir).as_posix()) for rid, d in dirs.items()}}
        write_json_new(folder / "session.json", doc)
        make_read_only(folder / "session.json")
        with self.store.lock():
            st = self._load("reconstruct refine")[1]
            add_history(st, "reconstruction_refined", session=session, baseline=base["id"], fits=used,
                        recommended=doc["recommended"], decision=doc["decision"], stopped=doc["stopped"],
                        segments=[s["segment"] for s in seg_docs])
            self.store.save(st)
        return {"session": folder / "session.json", "document": doc}

    # ------------------------------------------------------------ inspect / export / preview

    def _record(self, state, task_dir, rec: str | None):
        if rec:
            path = Path(rec)
            if not path.is_absolute():
                path = task_dir / "reconstruction" / rec
            if path.is_dir():
                path = path / "reconstruction.json"
        else:
            r = state.get("reconstruction")
            if not r:
                raise StateError("No reconstruction; run: yb reconstruct fit CONSTRAINTS.json")
            path = task_dir / (r.get("record") or (r["dir"] + "/reconstruction.json"))
        if not path.is_file():
            raise StateError(f"Reconstruction record not found: {path}")
        return path, read_json(path)

    def inspect(self, *, record: str | None = None) -> dict:
        task_id, state, task_dir = self._load("reconstruct inspect")
        path, doc = self._record(state, task_dir, record)
        cur = state.get("reconstruction") or {}
        is_current = cur.get("id") == doc.get("id")
        out = {"path": str(path), "id": doc.get("id"), "status": cur.get("status") if is_current else
               f"{doc.get('status')} (not the current record)", "stale_reason": cur.get("stale_reason")
               if is_current else None,
               # a record from before v0.5.1 has no assessment: its `experimental` may only reflect the mappings
               "experimental": doc.get("experimental") if doc.get("assessment") else True,
               "assessment": doc.get("assessment") or {"note": "pre-v0.5.1 record: no independent status records; "
                                                               "treated as an experimental candidate"},
               "tracks": doc.get("tracks"),
               "assumptions": doc.get("assumptions"), "error": doc.get("error")}
        if doc.get("multi_shot") and doc.get("segments"):
            out.update(multi_shot=True, coverage=doc.get("coverage"), frame_conversion=doc.get("frame_conversion"),
                       performance=doc.get("performance"), scene_plan=doc.get("scene_plan"), segments=[],
                       inheritance=doc.get("inheritance"), partial_refit=doc.get("partial_refit"))
            for sg in doc["segments"]:
                r = sg["solver_result"]
                out["segments"].append({
                    "id": sg["id"], "source_frames": sg["source_frames"], "blender_frames": sg["blender_frames"],
                    # (v0.7 R4) solved in this record, or carried over (and from which record); nobody in the shot
                    "origin": sg.get("origin"), "no_character": bool(sg.get("no_character")),
                    "single_frame": sg["single_frame"], "boundary": sg.get("boundary"),
                    "camera": r["camera"]["diagnostics"], "performance": r["performance"],
                    "independence": sg.get("independence"), "assessment": sg.get("assessment"),
                    "characters": [{k: ch[k] for k in ("character", "track_id", "mapping_status", "posture",
                                                        "observed_frames", "summary", "convergence", "foot_slide",
                                                        "flags")} | {"hypotheses": ch["hypotheses"][:6]}
                                   for ch in r["characters"]]})
            out["characters"] = [dict(c, segment=sg["id"]) for sg in out["segments"] for c in sg["characters"]]
        res = doc.get("solver_result")
        if res:
            out["camera"] = res["camera"]["diagnostics"]
            out["characters"] = [{k: ch[k] for k in ("character", "track_id", "mapping_status", "posture",
                                                      "observed_frames", "summary", "convergence", "foot_slide",
                                                      "flags")} | {"hypotheses": ch["hypotheses"][:6]}
                                 for ch in res["characters"]]
            out["performance"] = res["performance"]
            out["scene_plan"] = doc.get("scene_plan")
        return out

    def export_plan(self, out: Path, *, record: str | None = None) -> dict:
        task_id, state, task_dir = self._load("reconstruct export-plan")
        path, doc = self._record(state, task_dir, record)
        if doc.get("status") != "valid":
            raise StateError(f"Record {doc.get('id')} has no valid plan ({doc.get('status')})")
        cur = state.get("reconstruction") or {}
        if cur.get("id") == doc["id"] and cur.get("status") != "valid":
            raise StateError(f"The reconstruction is {cur.get('status')}: {cur.get('stale_reason')}; fit again")
        plan_path = path.parent / doc["scene_plan"]["file"]
        if sha256_file(plan_path) != doc["scene_plan"]["file_sha256"]:
            raise StateError("The stored scene plan differs from its recorded fingerprint")
        out = Path(out)
        write_json_new(out, read_json(plan_path))
        return {"plan": out, "plan_sha256": doc["scene_plan"]["plan_sha256"], "experimental": doc["experimental"]}

    def preview(self, *, record: str | None = None, frames: list[int] | None = None, count: int = 6) -> dict:
        from .projection import Camera
        from .vision import PALETTE, Vision
        from . import posefit as PF
        from . import silhouette as SIL
        from . import kinematics as K
        with self.store.lock():
            task_id, state, task_dir = self._load("reconstruct preview")
            path, doc = self._record(state, task_dir, record)
            # (v0.7 R3) one or several single-shot records; a frame is always drawn from its own shot
            subs = segment_records(doc)
            if not subs or not all(sb.get("solver_result") for sb in subs):
                raise StateError("This record has no solver result")
            obs_path = task_dir / doc["inputs"]["observations"]
            if sha256_file(obs_path) != doc["inputs"]["observations_sha256"]:
                raise StateError("The observations used by this record changed")
            odoc = read_json(obs_path)
            spec_path, spec = self._spec()
            source = self.p._verify_source(state, task_dir)
            w, h = odoc["source"]["width"], odoc["source"]["height"]
            from .projection import Raster
            raster = Raster(w, h)
            seg_frames = [[c["frame"] for c in sb["solver_result"]["camera"]["per_frame"]] for sb in subs]
            all_frames = [f for fr in seg_frames for f in fr]
            if frames:
                bad = [f for f in frames if f not in all_frames]
                if bad:
                    raise ValidationError(f"Frames {bad} are not in this reconstruction")
                chosen = sorted(set(frames))
            else:
                chosen = set()
                for fr in seg_frames:                  # spread inside every shot, so a one-frame shot is shown too
                    k = max(1, min(count if len(subs) == 1 else max(1, round(count * len(fr) / len(all_frames))),
                                   len(fr)))
                    chosen |= {fr[round(i * (len(fr) - 1) / max(k - 1, 1))] for i in range(k)}
                chosen = sorted(chosen)
            tracks = {t["track_id"]: t for t in odoc["tracks"]}
            specs = {}
            for f in chosen:
                sb = segment_of(subs, f)
                res = sb["solver_result"]
                c = next(cf for cf in res["camera"]["per_frame"] if cf["frame"] == f)
                cam = Camera(tuple(c["location"]), tuple(c["rotation_deg"]), c["lens"],
                             sb["camera_assumptions"]["sensor_width"]["value"])
                items = []
                for i, ch in enumerate(res["characters"]):
                    col = list(PALETTE[i % len(PALETTE)])
                    pf = next(d for d in ch["per_frame"] if d["frame"] == f)
                    x = _x_from_doc(pf["x"])
                    model = K.model_for(spec, ch)
                    prob = PF.FrameProblem(model, cam, raster, keypoints={}, scale_px=100, solver=sb["config"],
                                           posture="unknown", floor_z=res["floor_z"])
                    grid = SIL.model_grid(prob, x, 4)
                    lm2d, _ = prob.landmarks_2d(x)
                    pts = [[lm2d[n][0], lm2d[n][1], "interpolated"] if lm2d[n][2] > 0 else None
                           for n in obs.COCO_KEYPOINTS]
                    iou = (pf.get("silhouette") or {}).get("after", {}).get("iou")
                    us = [lm2d[n][0] for n in lm2d]
                    vs = [lm2d[n][1] for n in lm2d]
                    items.append({"color": col, "box": [min(us), min(vs), max(us), max(vs)], "dashed": True,
                                  "mask": SIL.grid_to_rle(grid, 4, w, h) if grid else None,
                                  "label": f"{ch['character']} model ({pf['source']}"
                                           + (f", IoU {iou:.2f}" if iou is not None else "") + ")",
                                  "keypoints": pts, "skeleton": [list(s) for s in obs.SKELETON]})
                    row = next((r for r in tracks[ch["track_id"]]["observations"] if r["frame"] == f), None)
                    if row and not row["predicted"]:
                        kps = row.get("keypoints") or {}
                        items.append({"color": [255, 255, 255], "box": row["box_px"], "dashed": False, "mask": None,
                                      "label": f"{ch['track_id']} observed",
                                      "keypoints": [[kps[n]["px"][0], kps[n]["px"][1], kps[n]["status"]]
                                                    if kps.get(n) and kps[n]["px"] else None
                                                    for n in obs.COCO_KEYPOINTS], "skeleton": []})
                specs[str(f)] = {"title": f"frame {f}  {doc['id']}"
                                          + (f"  shot {sb['segment']}" if sb.get("segment") else "")
                                          + f"  camera {c['status']}  (yellow x = model landmarks, dots = observed)",
                                 "items": items}
            out_dir = unique_child(path.parent.parent, f"preview-{doc['id']}-{stamp()}")
            out_dir.mkdir()
            vision = Vision(self.p)
            job = {"mode": "preview", "source": str(source), "width": w, "height": h,
                   "ffmpeg": str(self.p._tool("ffmpeg")), "overlays": specs, "out_dir": str(out_dir / "images"),
                   "sheet": True, "report": str(out_dir / "report.json")}
            run, report = vision._run_worker(job, out_dir)
            if run.returncode != 0 or not report or report.get("status") != "ok":
                raise ToolError(f"Preview failed: {(report or {}).get('error')} (log {out_dir / 'worker.log'})")
            charts = []
            for sb in subs:
                cdir = out_dir / f"shot-{sb['segment']}" if sb.get("segment") else out_dir
                cdir.mkdir(exist_ok=True)
                charts += write_charts(sb["solver_result"], cdir)
            add_history(state, "reconstruction_preview", id=doc["id"], frames=chosen,
                        folder=out_dir.relative_to(task_dir).as_posix())
            self.store.save(state)
        return {"folder": out_dir, "files": report.get("written", []) + charts, "frames": chosen}


def _state_entry(task_dir: Path, folder: Path, record: dict) -> dict:
    """The `state["reconstruction"]` entry of a stored VALID record (fit and select use the same)."""
    rel = folder.relative_to(task_dir).as_posix()
    inp, assess = record["inputs"], record["assessment"]
    return {
        "status": "valid", "id": record["id"], "created_at": record["created_at"], "dir": rel,
        "record": f"{rel}/reconstruction.json", "record_sha256": sha256_file(folder / "reconstruction.json"),
        "plan": f"{rel}/scene_plan.json", "plan_file_sha256": sha256_file(folder / "scene_plan.json"),
        "plan_sha256": record["scene_plan"]["plan_sha256"], "constraints": f"{rel}/constraints.json",
        "constraints_sha256": sha256_file(folder / "constraints.json"),
        **{k: inp[k] for k in ("observations", "observations_sha256", "constraints_source",
                               "constraints_source_sha256", "spec_sha256", "solver_sha256")},
        "corrections": [{"source": cf["source"], "sha256": cf["sha256"]} for cf in inp.get("corrections") or []
                        if not cf["source"].startswith("(")],
        "partial_refit": record.get("partial_refit"),
        "experimental": assess["experimental"],
        "mappings": {s["track_id"]: [s["character"], s["mapping_status"]] for s in record["tracks"]["selected"]},
        "assessment": {k: (v["status"] if isinstance(v, dict) and "status" in v else v)
                       for k, v in assess.items() if k != "schema"},
        "performance": record.get("performance") or record["solver_result"]["performance"],
        **({"multi_shot": True, "segments": record["inputs"]["segments"]} if record.get("multi_shot") else {})}


def _superseded(prev: dict, entry: dict) -> list:
    out = list(prev.get("superseded_plan_sha256") or [])
    if prev.get("plan_sha256") and prev["plan_sha256"] != entry["plan_sha256"]:
        out.append(prev["plan_sha256"])
    return [p for i, p in enumerate(out) if p not in out[:i] and p != entry["plan_sha256"]][-50:]


def _reference_frames(track: dict, n: int = 3, prefer=None) -> list[int]:
    """Frames a person should look at: the largest observed boxes (most detail), spread over the track."""
    rows = [r for r in track["observations"] if not r.get("predicted")]
    if prefer:
        rows = [r for r in rows if prefer(r)] or rows
    if not rows:
        return []
    rows = sorted(rows, key=lambda r: -(r["box_px"][2] - r["box_px"][0]) * (r["box_px"][3] - r["box_px"][1]))
    out = []
    for r in rows:
        if all(abs(r["frame"] - f) > 10 for f in out):
            out.append(r["frame"])
        if len(out) >= n:
            break
    return sorted(out)


def _rendered(task_dir: Path, ids: list[str]):
    """{record: {character: rendered IoU mean}} from the latest diagnostics report of every record, only if all of
    them were rendered on the same frames; else (None, None)."""
    out, frames = {}, None
    for rid in ids:
        reps = sorted((task_dir / "reconstruction").glob(f"diagnostics-{rid}-*/report.json"))
        if not reps:
            return None, None
        rep = read_json(reps[-1])
        if frames is None:
            frames = rep["frames"]
        elif rep["frames"] != frames:
            return None, None
        out[rid] = {k: v["rendered_iou_visible_mean"] for k, v in rep["rendered_summary"].items()}
    return out, frames


def problems_report(record: dict, c: dict, observations: dict, metrics: dict) -> dict:
    """Worst frames / regions per character and the HUMAN INPUTS that would replace assumptions. Each request names
    the evidence and reference frames and gives a corrections entry template with the value left empty."""
    tracks = {t["track_id"]: t for t in observations["tracks"]}
    chars, requests = [], []
    for ch in record["solver_result"]["characters"]:
        root = ch["character"]
        cc = c["characters"][root]
        m = metrics["characters"][root]
        track = tracks[ch["track_id"]]
        rel = m["reliability"]
        hidden_legs = {r: v for r, v in rel["regions"].items() if r.endswith("_leg")}
        chars.append({"character": root, "track_id": ch["track_id"],
                      "worst_frames_plausibility": m["plausibility"]["worst_frames"],
                      "worst_frames_keypoint_error": m["worst_frames_keypoint_error"],
                      "worst_body_regions": m["worst_body_regions"],
                      "joint_limit_saturation": m["joint_limit_saturation"],
                      "torso_estimate": rel.get("torso_estimate"), "regions": rel["regions"]})
        posture = cc["posture"]
        if posture["status"] not in ("confirmed", "user_confirmed", "measured"):
            requests.append({"character": root, "input": "posture", "why": f"posture {posture['value']!r} is "
                             f"{posture['status']}", "reference_frames": _reference_frames(track),
                             "entry": {"kind": "posture", "character": root, "value": None,
                                       "status": "user_confirmed"}})
        if posture["value"] == "seated" and not cc.get("seat"):
            requests.append({"character": root, "input": "seat height (and location / orientation if visible)",
                             "why": "seated with no seat: the pelvis height is an ASSUMED prior (0.50 +- 0.10 m); "
                                    "no seat geometry is reconstructed automatically",
                             "reference_frames": _reference_frames(track),
                             "entry": {"kind": "seat", "character": root, "height": None, "status": "user_confirmed",
                                       "note": "metres in scene units above the floor; only if it can be judged"}})
        fac = cc.get("facing")
        amb = [h for h in ch["hypotheses"] if h.get("kind") == "facing" and h.get("ambiguous")]
        torso_bad = (rel.get("torso_estimate") or {}).get("unreliable", 0) +             (rel.get("torso_estimate") or {}).get("shoulders_only", 0)
        if (not fac or fac.get("status") not in ("confirmed", "user_confirmed", "measured")) and                 (amb or torso_bad > 0.3 * max(m["frames"], 1)):
            requests.append({"character": root, "input": "facing direction",
                             "why": ("the facing hypotheses were ambiguous" if amb else
                                     f"the torso is unreliable or shoulders-only in {torso_bad} frames"),
                             "reference_frames": _reference_frames(track),
                             "entry": {"kind": "facing", "character": root, "value": None,
                                       "status": "user_confirmed", "frames": None,
                                       "note": "toward_camera | away_from_camera | left | right, or yaw degrees"}})
        hidden_frac = min((sum(n for st, n in v.items() if st.startswith("hidden")) / max(m["frames"], 1)
                           for v in hidden_legs.values()), default=0.0)
        if hidden_frac > 0.5:
            requests.append({"character": root, "input": "leg pose range (optional)",
                             "why": f"the legs are hidden or out of frame in most frames ({hidden_legs}); they are "
                                    f"inferred from the posture template {ch.get('template')!r}",
                             "reference_frames": _reference_frames(track),
                             "entry": {"kind": "pose_constraint", "character": root, "frames": None,
                                       "parts": {"left_shin": [None], "right_shin": [None]},
                                       "status": "user_confirmed"}})
    cam = c["camera"]
    conf = ("confirmed", "user_confirmed", "measured")
    if any((cam.get(k) or {}).get("status") not in conf for k in ("location", "rotation_deg") if cam.get(k)):
        requests.append({"character": None, "input": "camera height and tilt, or 2+ reference correspondences",
                         "why": "camera location/rotation are assumed or estimated: metric scale and floor contact "
                                "depend on them",
                         "reference_frames": [f["frame"] for f in observations["frames"][:1]],
                         "entry": {"kind": "correspondence", "frame": None, "px": [None, None],
                                   "world": [None, None, None], "status": "measured"}})
    return {"characters": chars, "required_inputs": requests,
            "note": "values are requested, never filled in: supply them in a yb.reconstruction-corrections/1 file "
                    "(`yb reconstruct correct`), then refit (`fit --corrections`, or a partial refit)"}


def _x_from_doc(d: dict) -> list:
    from . import posefit as PF
    return PF.from_pose((d["root_xy"][0], d["root_xy"][1]), d["root_yaw_deg"], d["parts"], d["torso_z"])


CONVERGED_MIN_RATE = 0.99       # solver_convergence "converged" when every character's key fits converged at this rate


def assessment(constraints: dict, result: dict | None) -> dict:
    """(v0.5.1) Independent status records. Each one is a separate fact; none implies another:
    actor mapping (user confirmation), solver convergence (optimiser), reconstruction quality (no ground truth:
    residuals are fit diagnostics, not accuracy -> always `unverified` here), visual review, official QC and
    submission readiness (none of which a fit can produce). `production_ready` needs all of them."""
    sel = constraints["tracks"]["selected"]
    n_conf = sum(s["mapping_status"] == "confirmed" for s in sel)
    mapping = {"status": "confirmed" if sel and n_conf == len(sel) else "partially_confirmed" if n_conf else "proposed",
               "tracks": {s["track_id"]: {"character": s["character"], "status": s["mapping_status"],
                                          "confirmed_by": s.get("confirmed_by"), "confirmed_at": s.get("confirmed_at")}
                          for s in sel},
               "excluded": {e["track_id"]: e["status"] for e in constraints["tracks"]["excluded"]}}
    if result is None:
        conv = {"status": "failed", "per_character": {}}
        quality = {"status": "not_available", "flags": {}}
    else:
        rates = {ch["character"]: ch["convergence"].get("convergence_rate") for ch in result["characters"]}
        known = [r for r in rates.values() if r is not None]
        conv = {"status": "converged" if known and min(known) >= CONVERGED_MIN_RATE else
                "partial" if known and max(known) > 0 else "not_converged",
                "threshold": CONVERGED_MIN_RATE, "per_character": rates}
        quality = {"status": "unverified",
                   "reason": "no ground truth for a real clip; reprojection and silhouette figures are fit "
                             "residuals, not accuracy",
                   "per_character": {ch["character"]: {k: ch["summary"].get(k) for k in
                                                       ("reprojection_px_mean", "reprojection_px_p90",
                                                        "silhouette_iou_mean", "flags")}
                                     for ch in result["characters"]}}
    out = {"schema": "yb.reconstruction-assessment/1", "actor_mapping": mapping, "solver_convergence": conv,
           "reconstruction_quality": quality,
           "visual_review": {"status": "not_reviewed"},
           "official_qc": {"status": "not_run"},
           "submission_readiness": {"status": "not_ready",
                                    "reason": "a reconstruction is a candidate scene plan; readiness comes only from "
                                              "the packed submission's QC and review chain"}}
    out["production_ready"] = (mapping["status"] == "confirmed" and conv["status"] == "converged"
                               and quality["status"] == "verified" and out["visual_review"]["status"] == "approved"
                               and out["official_qc"]["status"] == "passed"
                               and out["submission_readiness"]["status"] == "ready")
    out["experimental"] = not out["production_ready"]
    return out


def _result_doc(result: dict) -> dict:
    """The JSON part of a solver result (private `_` fields dropped)."""
    def clean(v):
        if isinstance(v, dict):
            return {k: clean(x) for k, x in v.items() if not str(k).startswith("_")}
        if isinstance(v, list):
            return [clean(x) for x in v]
        return v
    return clean(result)


# ---------------------------------------------------------------- diagnostic charts (static SVG)

def _line_chart(series: list, title: str, ylabel: str, path: Path, *, width=900, height=320):
    """series = [(name, color, [(x, y | None), ...])]; one axis; legend + end labels; recessive grid."""
    pts = [(x, y) for _, _, s in series for x, y in s if y is not None]
    if not pts:
        return None
    x0, x1 = min(p[0] for p in pts), max(p[0] for p in pts)
    y1 = max(p[1] for p in pts) * 1.1 or 1.0
    ml, mr, mt, mb = 64, 120, 40, 44
    pw, ph = width - ml - mr, height - mt - mb

    def sx(x):
        return ml + (x - x0) / max(x1 - x0, 1) * pw

    def sy(y):
        return mt + ph - y / y1 * ph
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'viewBox="0 0 {width} {height}" font-family="sans-serif" font-size="12">',
           f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
           f'<text x="{ml}" y="22" fill="#191919" font-size="14">{title}</text>']
    for i in range(5):
        y = y1 * i / 4
        out.append(f'<line x1="{ml}" x2="{ml + pw}" y1="{sy(y):.1f}" y2="{sy(y):.1f}" stroke="#e6e6e6"/>')
        out.append(f'<text x="{ml - 6}" y="{sy(y) + 4:.1f}" text-anchor="end" fill="#666666">{y:.1f}</text>')
    for i in range(6):
        x = x0 + (x1 - x0) * i / 5
        out.append(f'<text x="{sx(x):.1f}" y="{mt + ph + 18}" text-anchor="middle" fill="#666666">{x:.0f}</text>')
    out.append(f'<text x="{ml + pw / 2}" y="{height - 6}" text-anchor="middle" fill="#666666">source frame</text>')
    out.append(f'<text x="14" y="{mt + ph / 2}" transform="rotate(-90 14 {mt + ph / 2})" text-anchor="middle" '
               f'fill="#666666">{ylabel}</text>')
    for name, color, s in series:
        segs, cur = [], []
        for x, y in s:
            if y is None:
                if cur:
                    segs.append(cur)
                cur = []
            else:
                cur.append(f"{sx(x):.1f},{sy(y):.1f}")
        if cur:
            segs.append(cur)
        for seg in segs:
            out.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round" '
                       f'points="{" ".join(seg)}"/>')
        last = [p for p in s if p[1] is not None]
        if last:
            out.append(f'<text x="{sx(last[-1][0]) + 6:.1f}" y="{sy(last[-1][1]) + 4:.1f}" fill="#191919">{name}</text>')
    lx = ml
    for name, color, _ in series:
        out.append(f'<rect x="{lx}" y="{mt - 14}" width="12" height="3" fill="{color}"/>')
        out.append(f'<text x="{lx + 16}" y="{mt - 9}" fill="#191919">{name}</text>')
        lx += 16 + 8 * len(name) + 16
    out.append("</svg>")
    path.write_text("\n".join(out), encoding="utf-8")
    return str(path)


def write_charts(res: dict, folder: Path) -> list:
    chars = res["characters"][:3]
    files = []
    rep = [(c["character"], SERIES[i], [(d["frame"], (d.get("reprojection_px") or {}).get("weighted_mean"))
                                        for d in c["per_frame"]]) for i, c in enumerate(chars)]
    p = _line_chart(rep, "Weighted mean reprojection error per frame (observed keypoints)", "pixels",
                    folder / "reprojection.svg")
    if p:
        files.append(p)
    depth = [(c["character"], SERIES[i], [(d["frame"], d["uncertainty"]["depth_along_view_std_m"])
                                          for d in c["per_frame"] if (d.get("uncertainty") or {}).get(
                                              "depth_along_view_std_m") is not None]) for i, c in enumerate(chars)]
    p = _line_chart(depth, "Local depth uncertainty at key frames (1 std, given the assumed camera)", "metres",
                    folder / "depth_uncertainty.svg")
    if p:
        files.append(p)
    return files
