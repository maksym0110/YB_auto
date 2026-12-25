"""(v1.0 MVP) The stages of `yb run`. Every stage calls the existing command classes; none has its own way of analysing, solving, building or checking.

A stage is a function run(w) -> outputs. It asks with w.ask(questions), stops with Blocked, and names its result by content in outputs["key"]
(workflow.py explains what follows from that). Only three stages wait for a person: `cast` (who is who), `review` (does it look right) and `deliver`
(may it go out); `qc` waits only when the official QC itself asks for a look (one-picture shots)."""
from __future__ import annotations

import contextlib
import copy
import shutil
import threading
import time
from pathlib import Path

from . import autocorrect as AC
from . import envpropose as EP
from . import wfset as WS
from .errors import PipelineError, StateError, ToolError, ValidationError
from .findinggroups import digest
from .fsutil import copy_new, read_json, sha256_file, stamp, unique_child, utc_now, write_json_new
from .proc import run_tool, tail
from .sceneplan import one_shot, validate_plan
from .workflow import Blocked, Stage, code_sha, exclusive, question

INSPECT_CODE = ("visualinspect", "findinggroups", "inspectrun", "inspecthtml", "inspect_draw", "armreach", "selfcollision", "collisions", "heading", "headpose", "bodycontact", "contactscope")


# ---------------------------------------------------------------- small helpers

def _roles(w) -> tuple:
    from .appearance import load_profile
    p = load_profile(w.cfg.appearance_profile())
    return p, p["roles"]["order"]


def _spec(w) -> dict:
    return read_json(w.cfg.base_model_spec())


def _latest(w, qid, stage) -> dict | None:
    """The answer a stage has accepted (its evidence was right when the stage ran)."""
    return (w.out(stage).get("answers") or {}).get(qid)


@contextlib.contextmanager
def gpu(w):
    """One user of the graphics card at a time, over all tasks of this computer."""
    t = time.time()
    with exclusive(w.folder.parent / ".gpu.lock", wait_s=6 * 3600, what="another task is using the graphics card", log=w.log):
        w.waited(time.time() - t)
        yield


# ---------------------------------------------------------------- 1-4 the clip

def ingest(w):
    store = w.pipe.store
    z = w.doc["zip"]
    if store.active_task_id() != w.task_id:
        p = Path(z["path"])
        if not p.is_file() or sha256_file(p) != z["sha256"]:
            raise StateError(f"The task ZIP {p} is not there any more, or it changed. Put the same file back and run: yb run --resume", code="zip_missing")
        w.pipe.init_task(p, task_id=w.doc.get("explicit_task_id"))
    s = w.state
    return {"key": digest([z["sha256"], s["source_video"]["sha256"]]), "video": w.rel(w.task_dir / s["source_video"]["path"]), "video_sha256": s["source_video"]["sha256"]}


def _ingest_valid(w, o):
    p = w.abs(o["video"])
    return None if w.pipe.store.active_task_id() == w.task_id and p.is_file() else "the unpacked clip is missing"


def tools(w):
    rep = w.pipe.doctor()
    bad = [c for c in rep["checks"] if c["status"] == "fail"]
    if bad:
        raise ToolError("The working environment is not complete: " + "; ".join(f"{c['name']}: {c['detail']}" for c in bad), code="environment")
    for c in rep["checks"]:
        if c["status"] == "warn":
            w.warn(f"{c['name']}: {c['detail']}")
    return {"key": digest([[c["name"], c["status"]] for c in rep["checks"]]), "checks": len(rep["checks"])}


def analyze(w):
    v = w.pipe.analyze()["video"]
    keep = {k: v.get(k) for k in ("width", "height", "fps_fraction", "frame_count", "duration_s", "has_audio")}
    w.log(f"  {keep['width']}x{keep['height']}, {keep['fps_fraction']} frames per second, {keep['frame_count']} frames")
    return {"key": digest(v), **keep}


def frames(w):
    """Every picture of the clip once, for the pages, the furniture editor and the object detector."""
    s = w.pipe.extract(mode="every_n", every_n=1, fmt="jpg", width=min(1280, w.out("analyze")["width"]))
    run = s["frame_runs"][-1]
    return {"key": digest([w.out("ingest")["key"], run["count"], "jpg"]), "folder": w.rel(w.task_dir / run["path"]), "count": run["count"]}


def picture(w, frame: int) -> Path:
    return w.abs(w.out("frames")["folder"]) / f"frame_{frame:06d}.jpg"


# ---------------------------------------------------------------- 5 what is seen

def _cuts(w) -> dict:
    """{frame: confirmed-by-a-person says rejected | proposed} from every answer about who is who."""
    out = {}
    for a in w.decisions.load()["answers"]:
        if a["question"] == "cast":
            out.update({f: "rejected" for f in a["answer"].get("wrong_cuts") or []})
            out.update({f: "confirmed" for f in a["answer"].get("missing_cuts") or []})
    return dict(sorted(out.items()))


def vision(w):
    from .shots import segments_of
    from .vision import Vision
    v = Vision(w.pipe)
    cuts = _cuts(w)
    if cuts:
        who = next(a["by"] for a in reversed(w.decisions.load()["answers"]) if a["question"] == "cast")
        have = {b[0]: b[1] for b in (w.state.get("vision") or {}).get("shot_boundaries") or []}
        no, yes = [f for f, s in cuts.items() if s == "rejected" and have.get(f) != "rejected"], [f for f, s in cuts.items() if s == "confirmed" and have.get(f) != "confirmed"]
        if no or yes:
            v.shots(confirm=yes or None, reject=no or None, by=who, note="yb run, answer to `cast`")
    with gpu(w):
        res = v.analyze(device=w.cfg.vision.device)
    rec, doc = res["record"], res["document"]
    probe = ((res["worker_report"] or {}).get("probe") or {})
    if rec["device"] != "cuda" and w.cfg.vision.device != "cpu":
        w.warn(f"The graphics card was NOT used; the pictures were read on the processor, which is much slower. Reason: {rec['device_fallback']}")
    if rec["frames_failed"]:
        w.warn(f"{len(rec['frames_failed'])} pictures could not be read: {rec['frames_failed'][:10]}")
    segs = [{"id": s["id"], "first": s["first_frame"], "last": s["last_frame"]} for s in segments_of(doc)]
    tracks = [{"track": t["track_id"], "first": t["first_frame"], "last": t["last_frame"], "seen": t["observed_frames"], "shot": next((s["id"] for s in segs if s["first"] <= t["first_frame"] <= s["last"]), None)} for t in doc["tracks"]]
    if not tracks:
        raise Blocked("No person was found in this clip.", ["Look at the clip: this workflow needs at least one visible person."])
    show = {round((s["first"] + s["last"]) / 2) for s in segs} | {_middle(doc, t["track_id"]) for t in doc["tracks"]}
    pics = v.preview(frames=sorted(show), sheet=False)
    folder = Path(pics["folder"]) / "images"
    n = rec["frames_analyzed"]
    w.log(f"  {len(segs)} shot(s), {len(tracks)} track(s), read on {rec['device']}" + (f" ({probe.get('name')})" if probe.get("name") else ""))
    return {"key": digest([rec["source_sha256"], segs, tracks, rec["observations_sha256"]]), "observations": w.rel(w.task_dir / rec["observations"]), "observations_sha256": rec["observations_sha256"], "device": rec["device"],
            "fallback": rec["device_fallback"], "frames": n, "shots": segs, "tracks": tracks, "cuts": [[b[0], b[1]] for b in rec["shot_boundaries"]], "pictures": {str(f): w.rel(folder / f"frame_{f:06d}.png") for f in pics["frames"]}}


def _middle(doc, tid) -> int:
    seen = [o["frame"] for t in doc["tracks"] if t["track_id"] == tid for o in t["observations"] if not o.get("predicted")]
    return seen[len(seen) // 2]


def _vision_valid(w, o):
    p = w.abs(o["observations"])
    if not p.is_file():
        return "the observations are missing"
    v = w.state.get("vision") or {}
    if v.get("observations_sha256") != o["observations_sha256"]:
        return "other observations were made meanwhile"
    from .production import Production
    s = Production(w.pipe)._load("run")[1]                                        # hashes the models and the worker, as every command does
    return None if s["vision"]["status"] == "valid" else s["vision"].get("stale_reason") or "stale"


# ---------------------------------------------------------------- 6 camera and picture evidence (before the first question: nobody waits for it)

def _lens(w) -> float:
    a = w.decisions.latest("cast")
    return float((a or {"answer": {}})["answer"].get("lens_mm") or 35.0)


def measure(w):
    from .camcalib import CameraCalibration
    from .vision import Vision
    res, errors = {}, []

    def cam():
        res["cal"] = CameraCalibration(w.pipe).calibrate(lens_mm=_lens(w))

    def arms():
        v = Vision(w.pipe)
        for name, f in (("arms", v.arm_evidence), ("points", v.reliability)):
            try:
                res[name] = f()["folder"]
            except PipelineError as e:                                           # evidence for the inspection and the smoothing; the solver works without it
                w.warn(f"{'arm evidence' if name == 'arms' else 'reliability of the points'} is missing: {e}")

    def safe(f):
        def g():
            try:
                f()
            except Exception as e:                                               # noqa: BLE001 - raised below in the main thread
                errors.append(e)
        return g
    jobs = [threading.Thread(target=safe(f)) for f in (cam, arms)]
    for j in jobs:
        j.start()
    for j in jobs:
        j.join()
    if errors:
        raise errors[0]
    path = CameraCalibration(w.pipe).find()
    cal = read_json(path)
    says = [{"shot": s["name"], "motion": (s.get("motion") or {}).get("model"), "tilt": (s.get("orientation") or {}).get("status"), "lens": (s.get("focal") or {}).get("status")} for s in cal["shots"]]
    return {"key": digest([sha256_file(path), str(res.get("arms")), str(res.get("points"))]), "calibration": w.rel(path), "lens_mm": _lens(w), "arm_evidence": w.rel(res["arms"]) if res.get("arms") else None,
            "reliability": w.rel(res["points"]) if res.get("points") else None, "shots": says}


# ---------------------------------------------------------------- 7 who is who

def cast(w):
    from .reconstruct import Reconstruction
    from .reconschema import POSTURES
    v = w.out("vision")
    r = Reconstruction(w.pipe).initialize(out=w.new_file("constraints-draft.json"))
    draft = r["draft"]
    blocks = draft["shots"] if "shots" in draft else [draft]
    use = {s["track_id"]: True for b in blocks for s in b["tracks"]["selected"]}
    why = {e["track_id"]: e["reason"] for b in blocks for e in b["tracks"]["excluded"]}
    roles = _roles(w)[1]
    rows = [{**t, "proposed": use.get(t["track"], False), "why": why.get(t["track"])} for t in v["tracks"]]
    cuts = [f for f, s in v["cuts"] if s in ("detected", "confirmed", "proposed")]
    text = ("Say for every box what it is: a person of the scene (give a short name and, if you know it, the role), or not (a photograph, an arm of somebody else, a mistake). "
            "The same person in two shots gets the same name. Your answer is also the confirmation of the actor list that goes into the package.")
    q = question("cast", "Who is who?", text, kind="cast", stage="cast", evidence=[v["shots"], v["tracks"], w.out("ingest")["video_sha256"]], tracks=rows, roles=roles, postures=list(POSTURES), cuts=cuts, shots=v["shots"],
                 pictures=[{"path": p, "frame": int(f), "label": f"source frame {f}"} for f, p in v["pictures"].items()], fps=w.out("analyze")["fps_fraction"])
    got = w.ask([q])["cast"]
    a = got["answer"]
    if any(f not in cuts for f in a.get("wrong_cuts") or []) and not _cuts(w):
        raise ValidationError(f"wrong_cuts names a frame that is no cut of this clip (cuts: {cuts})")
    doc, cast_ = _constraints(w, draft, a, got)
    path = write_json_new(w.new_file("constraints.json"), doc)
    return {"key": digest(doc), "constraints": w.rel(path), "cast": cast_, "answers": {"cast": got}}


def _constraints(w, draft, a, got) -> tuple:
    """The draft with the answers of a person: tracks, names, posture, height, lens; and the solver this workflow uses."""
    doc = copy.deepcopy(draft)
    doc["description"] = "Written by `yb run` from the observations and the answers of a person (workflow/decisions.json)."
    info = {t["track"]: t for t in w.out("vision")["tracks"]}
    n, cast_, by_name = 0, [], {}
    who = got["by"] if got["source"] == "person" else f"{got['by']} (validation run)"
    for b in doc["shots"] if "shots" in doc else [doc]:
        ids = sorted([s["track_id"] for s in b["tracks"]["selected"]] + [e["track_id"] for e in b["tracks"]["excluded"]])
        sel, exc, chars = [], [], {}
        for tid in ids:
            e = a["people"][tid]
            if not e["use"]:
                exc.append({"track_id": tid, "status": "confirmed", "reason": (e.get("name") or "not a person of the scene")[:200]})
                continue
            n += 1
            root, name, t = f"P{n:02d}_root", " ".join(e["name"].split()), info[tid]
            sel.append({"track_id": tid, "character": root, "mapping_status": "confirmed", "confirmed_by": who, "confirmed_at": got["at"], "note": f"{name}; `yb run`, question `cast`", **({"height_m": float(e["height_m"])} if e.get("height_m") else {})})
            p = e.get("posture") or "unknown"
            chars[root] = {"posture": {"value": p, "status": "assumed" if p == "unknown" else "user_confirmed"}}
            same = by_name.get(name.casefold())
            cast_.append({"root": root, "track": tid, "shot": b.get("segment", "A"), "name": name, "role": e.get("role"), "same_as": same, "actor": f"{name} (track {tid}, shot {b.get('segment', 'A')}, source frames {t['first']}-{t['last']})"})
            by_name.setdefault(name.casefold(), root)
        b["tracks"] = {"selected": sel, "excluded": exc}
        b["characters"] = chars
        if a.get("lens_mm"):
            b["camera"]["lens"] = {"value": float(a["lens_mm"]), "status": "user_confirmed", "note": f"given by {who}"}
        if sel:
            b["solver"] = {"profile": w.cfg.workflow.solver_profile}
    twice = {}
    for c in cast_:
        if twice.setdefault((c["shot"], c["name"].casefold()), c["track"]) != c["track"]:
            raise ValidationError(f"Two people of shot {c['shot']} have the name {c['name']!r}; one person cannot be there twice", code="invalid_answer")
    people = len({c["name"].casefold() for c in cast_})
    if people > len(_roles(w)[1]):
        raise Blocked(f"{people} different people, but the company's colour list has {len(_roles(w)[1])} role colours.", ["Leave out people of the background in the answer `cast` (yb run --reopen cast), or add a confirmed colour to the appearance profile."])
    return doc, cast_


# ---------------------------------------------------------------- 8 the poses

def corrections_of(w) -> list:
    """Correction files a person put into `<workspace>/corrections/` (yb.recon-corrections, docs/RECONSTRUCTION_SPEC.md): the manual way into the solver."""
    return sorted((w.folder / "corrections").glob("*.json")) if (w.folder / "corrections").is_dir() else []


def _with_camera(w, cons: Path, *, weak_tilt: bool) -> tuple:
    """(constraints with the measured camera, shots whose weakly measured tilt is used, notes). The measured turning is used too when the camera also moves a little
    (an approximation, written into the file; it follows the background far better than an assumed camera). A weak tilt is used only as a second try."""
    from .camcalib import CameraCalibration
    tool, cal = CameraCalibration(w.pipe), w.abs(w.out("measure")["calibration"])
    path, tilted, notes = cons, [], []
    for s in read_json(cal)["shots"]:
        o, h = s.get("orientation") or {}, {"rotation_only": True}
        if weak_tilt and o.get("status") == "weak" and o.get("tilt_deg") is not None:
            h.update(tilt_deg=o["tilt_deg"], roll_deg=o.get("roll_deg"), label=f"weak estimate of the calibration, tilt +- {o.get('tilt_sd_deg')} deg")
            tilted.append(s["name"])
        out = w.work / "files" / f"constraints-camera-{digest([sha256_file(path), sha256_file(cal), s['name'], h])[:16]}.json"
        if not out.is_file():
            try:
                tool.apply(calibration=str(cal), constraints=path, out=out, shots=[s["name"]], hypothesis=h)
            except StateError as e:
                notes.append(f"shot {s['name']}: the measured camera is not used, a fixed camera is assumed ({e})")
                continue
        path = out
    return path, tilted, notes


def _solve(w, cons: Path, corr: list) -> dict:
    """The solver run of exactly these inputs: found again, continued where it was interrupted, or new."""
    from .reconauto import AutoReconstruction
    auto, c, root = AutoReconstruction(w.pipe), w.cfg.workflow, w.task_dir / "reconstruction"
    say = lambda m: w.log(f"  {m}")
    fp = auto._fingerprints(w.task_dir, cons.resolve(), [p.resolve() for p in corr], None, c.stabilize or None, w.abs(w.out("vision")["observations"]))
    for old in sorted(root.glob("auto-*"), reverse=True):
        if not (old / "inputs.json").is_file() or read_json(old / "inputs.json")["fingerprints"] != fp:
            continue
        if not (old / "result.json").is_file():
            try:
                return auto.run(constraints=cons, corrections=corr, stabilize=c.stabilize or None, run=old.name, progress=say)
            except StateError as e:
                say(f"{old.name} is not continued: {e}")
                continue
        doc = read_json(old / "result.json")
        made = [r for f in (old / "stages").glob("[0-9][0-9]-*.json") for r in read_json(f).get("records") or []]
        if doc.get("final_record") and all(auto._record_ok(w.task_dir, r["id"], r.get("record_sha256")) for r in made):
            say(f"{old.name} solved exactly these inputs already; it is not repeated")
            return {"folder": old, "document": doc}
    return auto.run(constraints=cons, corrections=corr, stabilize=c.stabilize or None, note="yb run", progress=say)


def poses(w):
    """Solve with the measured camera. Only when the result has a serious defect and a second camera is supported by a measurement, solve once more with that one and
    keep the better of the two (fewer serious defects, then fewer points to look at; both stay on disk)."""
    from . import inspectrun as IR
    from .reconschema import EXPERIMENTAL_PROFILES
    c = w.cfg.workflow
    if c.solver_profile in EXPERIMENTAL_PROFILES and w.cfg.isolation.role != "benchmark":
        raise ValidationError(f"[workflow] solver_profile = {c.solver_profile} is experimental and is not used for real work", code="isolation_error")
    corr, root, base = corrections_of(w), w.task_dir / "reconstruction", w.abs(w.out("cast")["constraints"])

    def one(name, cons):
        res = _solve(w, cons, corr)
        rid = res["document"].get("final_record")
        if not rid:
            raise PipelineError("The poses could not be solved: " + "; ".join(res["document"].get("review_reasons") or ["no record"]))
        plan = root / rid / read_json(root / rid / "reconstruction.json")["scene_plan"]["file"]
        seen = _remembered(w, plan, [sha256_file(root / rid / "reconstruction.json")], lambda: IR.run(w.cfg, plan, record=root / rid, workers=c.inspect_workers)[0])["policy"]
        w.log(f"  {name}: {seen['blocking_findings']} serious, {seen['review_findings']} to look at")
        return {"camera": name, "record": rid, "blocking": seen["blocking_findings"], "review": seen["review_findings"], "_run": res, "_plan": plan}

    cons, _, notes = _with_camera(w, base, weak_tilt=False)
    for n in notes:
        w.warn(n)
    tried = [one("measured camera", cons)]
    if tried[0]["blocking"]:
        cons2, tilted, _ = _with_camera(w, base, weak_tilt=True)
        if tilted:
            w.log(f"  a serious defect: second try with the weakly measured tilt of shot {', '.join(tilted)}")
            tried.append(one("measured camera with its weak tilt", cons2))
    best = min(tried, key=lambda t: (t["blocking"], t["review"]))
    rid, plan, res = best["record"], best["_plan"], best["_run"]
    return {"key": digest([rid, sha256_file(plan)]), "record": rid, "folder": w.rel(root / rid), "record_sha256": sha256_file(root / rid / "reconstruction.json"), "plan": w.rel(plan), "run": w.rel(res["folder"]), "profile": c.solver_profile,
            "stabilize": c.stabilize, "camera": best["camera"], "tried": [{k: v for k, v in t.items() if k[0] != "_"} for t in tried], "corrections": [p.name for p in corr], "notes": res["document"].get("review_reasons") or []}


def _poses_valid(w, o):
    p = w.abs(o["folder"]) / "reconstruction.json"
    return None if p.is_file() and sha256_file(p) == o["record_sha256"] and w.abs(o["plan"]).is_file() else "the record is missing or changed"


# ---------------------------------------------------------------- 9 the set and the colours

def _sampled(w, shot) -> list:
    a, b = shot["first"], shot["last"]
    return sorted({a + round(i * (b - a) / 4) for i in range(5)})


def _objects(w) -> dict | None:
    """Things that are not people, from the installed detector, once per clip (kept in workflow/files)."""
    if not w.cfg.workflow.detect_objects:
        return None
    here = Path(__file__).resolve().parent / "object_worker" / "detect.py"
    path, sha = w.cfg.vision_models()["detector"]
    frames_ = sorted({f for s in w.out("vision")["shots"] for f in _sampled(w, s)})
    key = digest([w.out("ingest")["video_sha256"], frames_, sha, sha256_file(here)])[:16]
    rep = w.work / "files" / f"objects-{key}.json"
    if not rep.is_file():
        rep.parent.mkdir(parents=True, exist_ok=True)
        device = w.out("vision")["device"]
        job = write_json_new(w.new_file("objects-job.json"), {"frames": {str(f): str(picture(w, f)) for f in frames_}, "weights": str(path), "weights_sha256": sha, "min_score": 0.5, "device": device, "report": str(rep)})
        with gpu(w):
            r = run_tool([w.cfg.vision_interpreter(device), "-I", "-B", here, job], timeout=w.cfg.vision.timeout_s, check=False, runner=w.pipe.runner)
        if r.returncode != 0 or not rep.is_file():
            w.warn("Furniture could not be proposed (the object detector did not run); the set starts with floor and wall. " + tail(r.stderr, 300).strip())
            return None
    return read_json(rep)


def set_(w):
    from .appearance import apply_profile
    spec, raw = _spec(w), WS.base_plan(w)
    vplan = validate_plan(raw, spec=spec)
    have, base = WS.load(w), digest([w.out("poses")["key"], code_sha(("envpropose",))])    # a proposal nobody touched is made again for other poses or a better proposer
    if have is None or not have["by_person"] and have["base"] != base:
        shots = {s["id"]: s for s in w.out("vision")["shots"]}
        got = EP.propose(vplan, spec, _objects(w), w.task_id, frames_of=lambda sid: _sampled(w, shots[sid]))
        have = WS.store(w, got["inventory"], by=None, what="proposed from the pictures", suggestions=got["suggestions"], base=base)
        for q in got["suggestions"]:
            w.log(f"  not placed: {q['label']} in shot {q['shot']} ({q['why']})")
    raw = EP.merged(raw, have["inventory"], spec)
    prof, _ = _roles(w)
    cast_ = w.out("cast")["cast"]
    same = {c["root"]: c["same_as"] for c in cast_ if c["same_as"]}
    roles = {}
    for c in cast_:
        if c["role"]:
            roles[c["same_as"] or c["root"]] = c["role"]
    raw = apply_profile(raw, prof, roles or None, same=same or None)
    plan = write_json_new(w.new_file("plan-set.json"), raw)
    objs = have["inventory"]["objects"]
    w.log(f"  {len(objs)} objects, {sum(o['status'] == 'user_confirmed' for o in objs)} confirmed by a person, {len(have['suggestions'])} only suggested")
    return {"key": digest(raw), "plan": w.rel(plan), "revision": have["revision"], "objects": len(objs), "confirmed": sum(o["status"] == "user_confirmed" for o in objs), "suggestions": len(have["suggestions"])}


# ---------------------------------------------------------------- 10 inspection and bounded correction

def statements(w) -> list:
    """What people said about hands on bodies, in the form of contactscope.py. An answer of a validation run stays an assumption."""
    out = {}
    for a in w.decisions.load()["answers"]:
        if a["question"].startswith("contact:") and a["scope"].get("cast") == digest(w.out("cast").get("cast")):
            out[a["question"]] = a
    rows = []
    for a in out.values():
        s, v = a["scope"], a["answer"]
        if v["touch"] == "unknown":
            continue
        person = a["source"] == "person"
        rows.append({"character": s["character"], "shot": s["shot"], "part": "hand", "side": s["side"], "target": {"character": s["character"], "part": "torso"}, "frames": v.get("frames") or s["shot_frames"],
                     "source": {"kind": "person", "by": a["by"], "date": a["at"][:10]} if person else {"kind": "experiment", "by": a["by"]},
                     "status": ("confirmed" if v["touch"] == "yes" else "rejected") if person else "assumed" if v["touch"] == "yes" else "proposed", "note": f"yb run, {a['question']}"})
    return [r for r in rows if r["status"] != "proposed"]


def _taken(w) -> list:
    """Offers of the correction loop a person accepted, as long as the poses are the ones they were made for."""
    last = {}
    for a in w.decisions.load()["answers"]:
        if a["question"].startswith("offer:") and a["scope"].get("poses") == w.out("poses").get("key"):
            last[a["question"][6:]] = a["answer"]
    return sorted(k for k, v in last.items() if v == "use")


def _remembered(w, plan, basis: list, make) -> dict:
    """An inspection document by the content of everything it reads: the plan, `basis`, the observations, the arm evidence and the code."""
    key = digest([sha256_file(plan), *basis, w.out("vision")["observations_sha256"], w.out("measure").get("arm_evidence"), code_sha(INSPECT_CODE)])[:24]
    path = w.work / "cache" / f"inspect-{key}.json"
    if not path.is_file():
        doc = make()
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json_new(path, doc)
    return read_json(path)


def inspector(w, said: list):
    """(inspect(plan) -> document, the file with the statements of people)."""
    from . import inspectrun as IR
    folder = w.abs(w.out("poses")["folder"])
    conf = write_json_new(w.new_file("statements.json"), said) if said else None
    return lambda plan: _remembered(w, plan, [w.out("poses")["record_sha256"], *said], lambda: IR.run(w.cfg, plan, record=folder, confirmed=conf, workers=w.cfg.workflow.inspect_workers)[0]), conf


def correct(w):
    from . import inspectrun as IR
    c, said = w.cfg.workflow, statements(w)
    inspect, _ = inspector(w, said)
    plan = w.abs(w.out("set")["plan"])
    rec = read_json(w.abs(w.out("poses")["folder"]) / "reconstruction.json")
    folder = unique_child(w.work / "corrections", stamp())
    folder.parent.mkdir(parents=True, exist_ok=True)
    r = AC.run(plan, folder, inspect=inspect, spec=_spec(w), record=rec, observations=read_json(w.abs(w.out("vision")["observations"])), mapping=IR.mapping_of(rec), statements=said, taken=_taken(w), trial_types=c.trial_types,
               rounds=c.correction_rounds, attempts=c.correction_attempts, trials=c.correction_trials, budget_s=c.correction_budget_s, log=lambda m: w.log(f"  {m}"))
    doc = r.pop("inspection")
    r.pop("first_inspection")
    path = write_json_new(w.new_file("inspection.json"), doc)
    w.log(f"  inspection: {r['before']['blocking']} -> {r['after']['blocking']} serious, {r['before']['review']} -> {r['after']['review']} to look at; {r['accepted']} repair(s) kept, {r['rejected']} dropped, {len(r['offers'])} offered")
    return {"key": digest([doc["input"]["plan_sha256"], [o["candidate"] for o in r["offers"]], doc["policy"]]), "plan": w.rel(r["plan"]), "inspection": w.rel(path), "report": w.rel(folder / "corrections.json"), "folder": w.rel(folder), "accepted": r["accepted"], "rejected": r["rejected"],
            "attempts": len(r["attempts"]), "offers": r["offers"], "before": r["before"], "after": r["after"], "stopped": r["stopped"], "statements": len(said)}


# ---------------------------------------------------------------- 11-13 Blender

def build(w):
    from .builder import Builder
    plan = w.abs(w.out("correct")["plan"])
    s = Builder(w.pipe).build(plan, note="yb run")
    b, wb = s["build"], s["working_blend"]
    return {"key": wb["sha256"], "blend": w.rel(w.task_dir / wb["path"]), "blend_sha256": wb["sha256"], "build": b["id"], "characters": b["characters"]}


def _build_valid(w, o):
    p = w.abs(o["blend"])
    if not p.is_file() or sha256_file(p) != o["blend_sha256"]:
        return "the scene file is missing or changed"
    return None if (w.state.get("working_blend") or {}).get("sha256") == o["blend_sha256"] else "another scene was registered meanwhile"


def check(w):
    """The saved scene against its plan, in Blender, and the page of the inspection."""
    from . import inspectrun as IR
    from . import rendercheck as RD
    plan = w.abs(w.out("correct")["plan"])
    doc = read_json(w.abs(w.out("correct")["inspection"]))
    _, conf = inspector(w, statements(w))
    g = IR.gather(w.cfg, plan, record=w.abs(w.out("poses")["folder"]), confirmed=conf)
    g["cells"] = IR.mask_reader(g["observations"], g["observations_path"].parent)[1]
    folder = unique_child(w.work / "scenecheck", stamp())
    with gpu(w):
        r = RD.run(w.cfg, doc, g, w.abs(w.out("build")["blend"]), folder, cells=g["cells"])
    path = write_json_new(w.new_file("inspection-scene.json"), doc)
    page = IR.page(w.cfg, doc, g, unique_child(w.folder / "review", f"inspection-{stamp()}.html"))
    w.log(f"  {doc['policy']['status']}: {doc['policy']['blocking_findings']} serious, {doc['policy']['review_findings']} to look at, {len(doc['decisions'])} question(s); {len(r['problems'])} difference(s) between scene and plan")
    return {"key": digest([doc["policy"], [[d["shot"], d["character"], d["topic"], d["severity"], d["source_intervals"], d["reasons"]] for d in doc["decisions"]], doc["input"]["plan_sha256"]]), "inspection": w.rel(path), "page": w.rel(page), "status": doc["policy"]["status"],
            "blocking": doc["policy"]["blocking_findings"], "review": doc["policy"]["review_findings"], "missing": doc["policy"]["missing_checks"], "pictures": {k: w.rel(p) for k, p in r["pictures"].items()}}


def render(w):
    from .production import Production
    with gpu(w):                                                                 # Eevee draws on the graphics card
        s = Production(w.pipe).render()
    r = s["render"]
    out = w.task_dir / r["output"]
    side = unique_child(w.folder / "review", f"source-and-scene-{stamp()}.mp4")
    side.parent.mkdir(parents=True, exist_ok=True)
    src = w.abs(w.out("ingest")["video"])
    run = run_tool([w.cfg.resolve_tool("ffmpeg"), "-v", "error", "-n", "-i", src, "-i", out, "-filter_complex", "[0:v]scale=960:-2,setsar=1[a];[1:v]scale=960:-2,setsar=1[b];[a][b]hstack=inputs=2,format=yuv420p[v]", "-map", "[v]", "-map", "0:a?",
                    "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-movflags", "+faststart", "-c:a", "aac", side], timeout=w.cfg.render.timeout_s, check=False, runner=w.pipe.runner)
    if run.returncode != 0 or not side.is_file():
        w.warn("The side-by-side video could not be written: " + tail(run.stderr, 300))
        side = None
    shots_ = unique_child(w.work / "scene-frames", stamp())                       # the scene beside the source in every question
    shots_.mkdir(parents=True)
    run = run_tool([w.cfg.resolve_tool("ffmpeg"), "-v", "error", "-n", "-i", out, "-vf", "scale=min(1280\\,iw):-2", "-fps_mode", "passthrough", "-start_number", "0", "-q:v", "3", shots_ / "frame_%06d.jpg"], timeout=w.cfg.render.timeout_s, check=False, runner=w.pipe.runner)
    if run.returncode != 0:
        w.warn("The pictures of the scene for the review page could not be written: " + tail(run.stderr, 300))
    return {"key": r["video_packet_sha256"], "scene_frames": w.rel(shots_), "video": w.rel(out), "video_sha256": r["output_sha256"], "side_by_side": w.rel(side) if side else None, "matches_source": r["matches_source"]}


def _render_valid(w, o):
    from .production import Production
    p = Production(w.pipe)
    v = p.verify_render(w.state, w.task_dir)
    return None if v["ok"] else "; ".join(v["problems"])


# ---------------------------------------------------------------- 14 the review by a person

def _poses_digest(plan, root, shot) -> str:
    """What one person does in one shot, and the camera that looks at it."""
    from . import projection as P
    s = next((q for q in plan["shots"] if q["id"] == shot), None)
    ch = next((c for c in plan["characters"] if c["root"] == root), None)
    a, b = s["frames"] if s else (0, 0)
    cut = lambda keys: [k for k in keys if a - 1 <= k["frame"] <= b + 1]
    cams = [P.plan_camera_doc(plan, f) for f in sorted({a, (a + b) // 2, b})] if s else []
    return digest([ch and cut(ch["root_keys"]), ch and {k: cut(v) for k, v in ch["part_keys"].items()}, cams])


def review_questions(w) -> tuple:
    """(questions, serious points that no answer can wave through). With a serious point only what can remove it is asked: hands, prepared repairs, the set."""
    doc = read_json(w.abs(w.out("check")["inspection"]))
    plan = one_shot(validate_plan(read_json(w.abs(w.out("correct")["plan"])), spec=_spec(w)))
    cast_ = {c["root"]: c for c in w.out("cast")["cast"]}
    names = {r: c["name"] for r, c in cast_.items()}
    shots = {s["id"]: [s["first"], s["last"]] for s in w.out("vision")["shots"]}
    fps, qs, serious = doc["fps"], [], []
    page = {"path": w.out("check")["page"], "label": "inspection with pictures"}
    seen = {}
    for f in doc["findings"]:                                                      # 1 does the hand touch
        if f["detector"] == "body_contact" and f["severity"] != "info" and f["confidence"] == "ambiguous":
            k = (f["character"], f["shot"], f["part"].split("_")[0])
            seen.setdefault(k, []).append(f)
    for (root, shot, side), fs in sorted(seen.items()):
        f = max(fs, key=lambda q: q["source_frames"][1] - q["source_frames"][0])
        a, b = f["source_frames"]
        qs.append(question(f"contact:{shot}:{root}:{side}", f"{names.get(root, root)}: does the {side} hand touch the own body?", f"In the source the {side} hand seems to rest on the {f['evidence'].get('region') or 'body'}, about source frames {a}-{b} ({a / fps:.1f}-{b / fps:.1f} s). One camera cannot show "
                           "whether it really touches. Say yes only if you can see it, and on which frames (first and last).", kind="contact", stage="review", evidence=[w.out("ingest")["video_sha256"], shot, w.out("cast")["cast"], side, root],
                           scope={"character": root, "shot": shot, "side": side, "shot_frames": shots[shot], "frames": [a, b], "cast": digest(w.out("cast")["cast"])}, pictures=_pics(w, (a + b) // 2)))
    rep = w.out("correct")
    for o in rep["offers"]:                                                        # 2 repairs that need a yes
        n = o.get("numbers") or {}
        qs.append(question(f"offer:{o['signature']}", f"{names.get(o['character'], o['character'])}: use the prepared repair?", f"The program prepared a repair ({o['defect_type'].replace('_', ' ')}, {str(o['part']).replace('_', ' ')}, source frames {o['interval'][0]}-{o['interval'][1]}). Checked on its own it is "
                           + ("better and nothing else got worse." if o["state"] == "accepted" else "a trade: " + "; ".join(o["reasons"])[:400]) + (f" Serious / to look at: {n['before'][0]}/{n['before'][1]} before, {n['after'][0]}/{n['after'][1]} after." if n else ""), kind="choice", stage="review", evidence=[o["candidate"]],
                           options=[{"value": "use", "label": "Use the repair"}, {"value": "leave", "label": "Leave it as it is"}], scope={"character": o["character"], "shot": o["shot"], "frames": o["interval"], "poses": w.out("poses")["key"]}, pictures=_pics(w, (o["interval"][0] + o["interval"][1]) // 2)))
    inv = WS.load(w)["inventory"]
    if any(o["status"] != "user_confirmed" for o in inv["objects"]):               # a set a person confirmed piece by piece needs no second yes
        qs.append(question("set", "Is the set good enough?", f"{len(inv['objects'])} objects, {sum(o['status'] == 'user_confirmed' for o in inv['objects'])} of them confirmed. Sizes and distances are estimates. Accept the set, or change it first in the furniture editor (the scene is then built again).", kind="set", stage="review",
                           evidence=[[{k: v for k, v in o.items() if k not in ("status", "evidence")} for o in inv["objects"]]], options=[{"value": "accept", "label": "Accept the set"}], scope={"revision": w.out("set")["revision"]}))
    contact_ids = {f["id"] for fs in seen.values() for f in fs}
    for d in doc["decisions"]:                                                     # 3 what the program cannot decide
        rest = [i for i in d["findings"] if i not in contact_ids]
        if not rest:
            continue
        name = names.get(d["character"], d["character"] or "scene")
        when = ", ".join(f"{a}-{b}" if a != b else str(a) for a, b in d["source_intervals"][:6])
        if d["severity"] == "blocking":
            serious.append(f"{name}, shot {d['shot']}: {d['question']} " + "; ".join(d["reasons"][:3]) + f" (source frames {when})")
            continue
        qs.append(question(f"look:{d['shot']}:{d['character'] or 'scene'}:{d['topic'].replace(' ', '_')}", f"{name}: {d['question']}", "The program noticed: " + "; ".join(d["reasons"]) + f". Source frames {when}; the clearest is {d['worst_frame']} ({d['worst_seconds']} s).", kind="choice", stage="review",
                           evidence=[_poses_digest(plan, d["character"], d["shot"]), d["topic"], d["source_intervals"], d["reasons"]], options=[{"value": "acceptable", "label": "Fine as it is"}, {"value": "repair", "label": "Must be repaired"}],
                           scope={"character": d["character"], "shot": d["shot"], "frames": d["source_intervals"][0], "topic": d["topic"], "decision": d["id"], "group": f"{name}, shot {d['shot']}"}, pictures=[*_pics(w, d["worst_frame"]), page]))
    return [q for q in qs if not serious or not q["id"].startswith("look:")], serious


def _pics(w, frame) -> list:
    """The source and the scene on one frame."""
    out = [{"path": w.rel(picture(w, frame)), "frame": frame, "label": f"source, frame {frame}"}]
    scene = w.out("render").get("scene_frames")
    if scene and (w.abs(scene) / f"frame_{frame:06d}.jpg").is_file():
        out.append({"path": f"{scene}/frame_{frame:06d}.jpg", "frame": frame, "label": f"scene, frame {frame}"})
    return out


HOW = {"place": "Move or remove the furniture (`yb run --review`, furniture editor), or correct height and posture in the answer `cast` (`yb run --reopen cast`).",
       "body": "Give posture, height or the lens in the answer `cast` (`yb run --reopen cast`), or put a correction file into the folder `corrections` of the task (docs/MVP_QUICK_START.md).",
       "head": "Put a correction file into the folder `corrections` of the task.", "left arm": "Answer the contact question if there is one, or put a correction file into the folder `corrections` of the task.",
       "legs": "Give the posture in the answer `cast`, or put a correction file into the folder `corrections` of the task.", "scene": "Run the stage `build` again: yb run --reopen build"}
HOW["right arm"] = HOW["left arm"]


def review(w):
    qs, serious = review_questions(w)
    if serious:                                                                  # a yes to the set repairs nothing: the person may change it, but is not made to accept it first
        qs = [{**q, "optional": True} if q["id"] == "set" else q for q in qs]
        w.warn(f"{len(serious)} serious defect(s): nothing can be packed until they are repaired. " + " | ".join(serious))
    got = w.ask(qs)
    todo = [(q, got[q["id"]]) for q in qs if q["id"] in got and got[q["id"]]["answer"] == "repair"]
    if serious or todo:
        acts = [f"{s}" for s in serious] + [f"{q['title']} You asked for a repair. {HOW.get(q['scope']['topic'], '')}" for q, _ in todo]
        if serious:
            acts.append("A serious defect cannot be accepted. Ways to repair: " + " ".join(dict.fromkeys(HOW[k] for k in ("place", "body"))))
        raise Blocked(f"{len(serious)} serious defect(s) and {len(todo)} point(s) you want repaired are open; nothing is packed.", acts, {"serious": serious, "repair": [q["id"] for q, _ in todo]})
    return {"key": digest([[k, v["answer"]] for k, v in sorted(got.items())]), "answers": got, "asked": len(qs), "missing_checks": w.out("check")["missing"]}


# ---------------------------------------------------------------- 15-17 package, official QC, delivery

def pack(w):
    from .production import Production
    if w.cfg.isolation.role == "benchmark":
        raise Blocked("A benchmark workspace does not make packages.", ["Use a configuration with [isolation] role = \"validation\" for a whole test run."])
    p = Production(w.pipe)
    s = p.discover_characters()
    found = s["actor_mapping"]["discovered"]["characters"]
    cast_ = {c["root"]: c for c in w.out("cast")["cast"]}
    if set(found) != set(cast_):
        raise ValidationError(f"The scene has the characters {sorted(found)}, the answer `cast` names {sorted(cast_)}")
    got = _latest(w, "cast", "cast")
    who = got["by"] if got["source"] == "person" else f"{got['by']} (validation run)"
    p.set_actors([f"{r}={c['actor']}" for r, c in sorted(cast_.items())], entered_by=who)
    p.confirm_actors(confirm=w.task_id, by=who)
    pkg = p.pack()["output_package"]
    return {"key": pkg["sha256"], "package": w.rel(w.task_dir / pkg["path"]), "sha256": pkg["sha256"], "size": pkg["size"], "actors": {r: c["actor"] for r, c in cast_.items()}, "confirmed_by": who}


def _pack_valid(w, o):
    p, s = w.abs(o["package"]), w.state.get("output_package") or {}
    return None if p.is_file() and sha256_file(p) == o["sha256"] and s.get("sha256") == o["sha256"] and s.get("status") == "valid" else "the package is missing, changed or out of date"


def qc(w):
    from .production import Production
    from .readiness import alignment_review_items
    p, pkg = Production(w.pipe), w.out("pack")["sha256"]
    s = w.state
    done = (s.get("official_qc") or {}).get("status") == "valid" and s["official_qc"].get("package_sha256") == pkg
    if done:
        w.log("  the official QC of exactly this package is there already; it is not repeated")
    else:
        s = p.qc()
    if not s["readiness"]["ready"] and [b["id"] for b in s["readiness"]["blockers"]] == ["R2.7"]:
        _, loaded = p._stored_qc(s, w.task_dir)
        items = alignment_review_items(loaded["raw"])
        if items and all(i["single_frame"] for i in items.values()):
            start = (read_json(w.abs(w.out("correct")["plan"])).get("scene") or {}).get("frame_start", 1)
            items = {r: {**i, "frame": None if i["frame"] is None else i["frame"] - start} for r, i in items.items()}    # the kit counts scene frames, a person sees the source
            names = {c["root"]: c["name"] for c in w.out("cast")["cast"]}
            low = [r for r, i in items.items() if i["mean_iou"] is None or i["mean_iou"] < 0.5]
            q = question("align", "One-picture shot: does it match?", "The official QC cannot judge people who are in the clip for a single picture; it asks for a look by a person. Compare source and scene and approve or reject. " + "; ".join(f"{names.get(r, r)}: overlap {i['mean_iou']}, source frame {i['frame']}" for r, i in items.items())
                         + (f". Low overlap, accept by name if you agree: {', '.join(low)}" if low else ""), kind="align", stage="qc", evidence=[pkg, sorted(items)], scope={"characters": sorted(items), "low": low}, pictures=[p_ for i in list(items.values())[:1] if i["frame"] is not None for p_ in _pics(w, i["frame"])])
            a = w.ask([q])["align"]
            v = a["answer"]
            who = a["by"] if a["source"] == "person" else f"{a['by']} (validation run, no approval by a person)"
            s = p.align_review(by=who, decision=v["decision"], reason=v["reason"], accept_low=v.get("accept_low") or (), confirm=w.task_id)
    o, r = s["official_qc"]["kit"], s["readiness"]
    out = {"key": digest([pkg, o.get("status"), r["ready"]]), "official": {k: o.get(k) for k in ("status", "score", "qc_version", "verdict")}, "warnings": [f"{f['id']}: {f['msg']}" for f in o.get("findings") or [] if f.get("level") != "info"] + list(o.get("incomplete_reasons") or []), "ready": r["ready"], "blockers": r["blockers"], "report": w.rel(w.task_dir / r["report"])}
    for m in out["warnings"]:
        w.log(f"  official QC warns: {m}")
    w.log(f"  official QC: {o.get('status')}, score {o.get('score')}; ready for release: {'yes' if r['ready'] else 'no'}")
    if not r["ready"]:
        raise Blocked(f"The package is not ready: official QC {o.get('status')} (score {o.get('score')}).", [f"{b['id']}: {b.get('detail') or b.get('title') or ''}" for b in r["blockers"]] + ["Nothing is released. Repair the cause and run: yb run --resume"], out)
    return out


def _qc_valid(w, o):
    r = w.state.get("readiness") or {}
    return None if r.get("ready") is True and r.get("package_sha256") == w.out("pack").get("sha256") else "the official QC is not the one of this package"


def deliver(w):
    from .production import Production
    pkg, qc_, r = w.out("pack"), w.out("qc"), w.out("render")
    folder = next((p for p in sorted((w.folder / "candidate").glob("*")) if (p / "candidate.json").is_file() and read_json(p / "candidate.json")["sha256"] == pkg["sha256"]), None) if (w.folder / "candidate").is_dir() else None
    if folder is None:
        folder = unique_child(w.folder / "candidate", stamp())
        folder.mkdir(parents=True)
        for src, name in ((pkg["package"], f"{w.task_id}.zip"), (r["video"], "white_model.mp4"), (r["side_by_side"], "source_and_scene.mp4"), (w.out("check")["page"], "inspection.html"), (qc_["report"], "qc_readiness.json")):
            if src:
                copy_new(w.abs(src), folder / name)
        write_json_new(folder / "candidate.json", {"schema": "yb.workflow-candidate/1", "task_id": w.task_id, "sha256": pkg["sha256"], "official_qc": qc_["official"], "released": False, "at": utc_now(), "note": "A checked candidate. Not released, not uploaded."})
    q = question("release", "Release this package?", f"The official QC says {qc_['official']['status']}, score {qc_['official']['score']}{', with ' + str(len(qc_['warnings'])) + ' warning(s): ' + ' | '.join(qc_['warnings']) if qc_.get('warnings') else ', without warnings'}. Watch {w.rel(folder / 'source_and_scene.mp4')} first. `Release` copies the package into the delivery folder; it uploads nothing.", kind="release", stage="deliver", evidence=[pkg["sha256"]],
                 options=[{"value": "release", "label": "Release"}, {"value": "hold", "label": "Not yet"}], scope={"package": pkg["sha256"]})
    a = w.ask([q])["release"]
    if a["answer"] != "release":
        raise Blocked("You decided not to release this package yet.", [f"The candidate stays in {w.rel(folder)}. To decide again: yb run --reopen deliver, then yb run --resume"], {"candidate": w.rel(folder)})
    done = (w.state.get("output_package") or {}).get("released")
    if not done or not Path(done["path"]).is_file():
        dest = w.cfg.paths.output_dir / f"{w.task_id}.zip"
        if dest.exists():
            raise Blocked(f"{dest} exists from an earlier release and is never overwritten.", [f"Move the folder {dest.parent} away (for example into YB_Archive), then run: yb run --resume"])
        done = Production(w.pipe).release(confirm=w.task_id)["output_package"]["released"]
    return {"key": digest([pkg["sha256"], done["path"]]), "candidate": w.rel(folder), "delivered": done["path"], "uploaded": False, "released_by": a["by"], "source": a["source"]}


def _deliver_valid(w, o):
    return None if Path(o["delivered"]).is_file() else "the released package is not in the delivery folder any more"


# ---------------------------------------------------------------- the order

_solver = lambda w: [w.cfg.workflow.solver_profile, w.cfg.workflow.stabilize, [[p.name, sha256_file(p)] for p in corrections_of(w)]]


def _solver_code(w):
    from .reconstruct import solver_sha256
    from .reconstabilize import stabilizer_module
    return [solver_sha256(), stabilizer_module(w.cfg.workflow.stabilize).stabilizer_sha256() if w.cfg.workflow.stabilize else None]


STAGES = (
    Stage("ingest", "Task ZIP unpacked and checked", ingest, config=lambda w: w.doc["zip"]["sha256"], valid=_ingest_valid),
    Stage("tools", "Working environment", tools, needs=("ingest",), config=lambda w: [vars(w.cfg.tools), vars(w.cfg.kit), vars(w.cfg.blender)]),
    Stage("analyze", "Clip measured", analyze, needs=("ingest",), config=lambda w: vars(w.cfg.analyze)),
    Stage("frames", "Pictures extracted", frames, needs=("analyze",), valid=lambda w, o: None if w.abs(o["folder"]).is_dir() else "the pictures are missing"),
    Stage("vision", "People, points and shots found", vision, needs=("analyze", "tools"), config=lambda w: [vars(w.cfg.vision), vars(w.cfg.shots)], answers=_cuts, valid=_vision_valid, kind="gpu"),
    Stage("measure", "Camera and picture evidence measured", measure, needs=("vision",), config=_lens, code=("camcalib", "camera_worker", "armevidence", "armevidence_worker", "landmarkrel", "reliability_worker"), valid=lambda w, o: None if w.abs(o["calibration"]).is_file() else "the camera file is missing"),
    Stage("cast", "Who is who", cast, needs=("vision",), config=lambda w: [w.cfg.workflow.solver_profile, w.cfg.build.appearance_profile], answers=lambda w: (w.decisions.latest("cast") or {}).get("answer"), valid=lambda w, o: None if w.abs(o["constraints"]).is_file() else "missing", kind="person"),
    Stage("poses", "Camera and poses solved", poses, needs=("cast", "measure"), config=lambda w: [_solver(w), _solver_code(w)], code=("camcalib",), valid=_poses_valid),
    Stage("set", "Set and colours", set_, needs=("poses", "frames", "cast"), config=lambda w: [(WS.load(w) or {}).get("inventory"), w.cfg.workflow.detect_objects], code=("envpropose", "envinventory", "envmacros", "envplace", "appearance"), valid=lambda w, o: None if w.abs(o["plan"]).is_file() else "missing"),
    Stage("correct", "Inspected and corrected", correct, needs=("poses", "set", "measure"), config=lambda w: [getattr(w.cfg.workflow, k) for k in ("correction_rounds", "correction_attempts", "correction_trials", "trial_types")],
          code=("autocorrect", "correction", "contactphase", "selfguard", "stabilize2", *INSPECT_CODE), answers=lambda w: [statements(w), _taken(w)], valid=lambda w, o: None if w.abs(o["plan"]).is_file() and w.abs(o["inspection"]).is_file() else "missing"),
    Stage("build", "Blender scene built", build, needs=("correct",), config=lambda w: [vars(w.cfg.build), vars(w.cfg.blender), sha256_file(w.cfg.paths.character_model)], valid=_build_valid),
    Stage("check", "Scene compared with its plan", check, needs=("correct", "build"), code=("rendercheck", *INSPECT_CODE), valid=lambda w, o: None if w.abs(o["page"]).is_file() and w.abs(o["inspection"]).is_file() else "missing"),
    Stage("render", "White-model video rendered", render, needs=("build",), config=lambda w: vars(w.cfg.render), valid=_render_valid, kind="render"),
    Stage("review", "Your review", review, needs=("check", "render", "set"), answers=lambda w: digest([a for a in w.decisions.load()["answers"] if a["question"] == "set" or a["question"].split(":")[0] in ("contact", "offer", "look")]), kind="person"),
    Stage("pack", "Package made", pack, needs=("review", "render", "build", "cast", "tools"), config=lambda w: vars(w.cfg.pack), valid=_pack_valid, kind="pack"),
    Stage("qc", "Official QC", qc, needs=("pack",), config=lambda w: {k: v for k, v in vars(w.cfg.qc).items()}, answers=lambda w: (w.decisions.latest("align") or {}).get("answer"), valid=_qc_valid, kind="qc"),
    Stage("deliver", "Release", deliver, needs=("qc",), answers=lambda w: (w.decisions.latest("release") or {}).get("answer"), valid=_deliver_valid, kind="person"),
)
