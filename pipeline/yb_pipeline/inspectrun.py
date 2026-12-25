"""(v0.8 R4A) Inputs and pictures of `yb inspect`: finds the observations, the people and the arm evidence that belong to a scene plan, runs
`visualinspect.inspect` and draws evidence sheets. Reads only: no task state, no log, no record is written; output goes where the caller says.

An input that is missing or belongs to other data is not used, and the checks that need it are `not_checked` with that reason."""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from . import armevidence as AE
from . import contacts as CT
from . import contactscope as CSC
from . import kinematics as K
from . import projection as P
from . import silhouette as SI
from . import visualinspect as VI
from .basemodel import PARTS
from .errors import StateError, ToolError, ValidationError
from .fsutil import read_json, sha256_file
from .sceneplan import one_shot, validate_plan

DRAW = Path(__file__).resolve().parent / "inspect_draw.py"
FACES = ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))      # of the 8 corners x*4 + y*2 + z
VIEW_M = 2.3                       # height of the side and top view


def record_of(cfg, record, plan_path: Path):
    """(record.json path, document) of --record (a folder, a file or an id of the configured workspace) or of the folder the plan lies in."""
    if record:
        p = Path(record)
        found = [q for q in (p, p / "reconstruction.json") if q.is_file()]
        if not found and p.name == str(record):
            found = sorted((cfg.paths.tasks_dir / "active").glob(f"*/reconstruction/{record}/reconstruction.json"))
        if len(found) != 1:
            raise StateError(f"No reconstruction record {record!r}")
        return found[0], read_json(found[0])
    q = plan_path.parent / "reconstruction.json"
    return (q, read_json(q)) if q.is_file() else (None, None)


def mapping_of(doc: dict, pairs=()) -> dict:
    from .reconstruct import segment_records
    out = {ch["character"]: ch["track_id"] for sg in (segment_records(doc) if doc else []) for ch in (sg.get("solver_result") or {}).get("characters", [])}
    for p in pairs or ():
        root, _, tid = p.partition("=")
        if not tid:
            raise ValidationError(f"--map {p}: expected CHARACTER=TRACK")
        out[root] = tid
    return out


def gather(cfg, plan_path, *, record=None, observations=None, maps=(), contacts=None, confirmed=None, evidence=None) -> dict:
    plan_path = Path(plan_path)
    spec = read_json(cfg.base_model_spec())
    plan = validate_plan(read_json(plan_path), spec=spec)
    rec_path, doc = record_of(cfg, record, plan_path)
    notes, obs_path, task_dir = [], None, rec_path.parents[2] if rec_path else None
    if observations:
        obs_path = Path(observations)
        obs_path = obs_path / "observations.json" if obs_path.is_dir() else obs_path
        task_dir = obs_path.resolve().parents[2]
    elif doc:
        obs_path = task_dir / doc["inputs"]["observations"]
    obs, sha = None, None
    if obs_path and obs_path.is_file():
        obs, sha = read_json(obs_path), sha256_file(obs_path)
        if doc and not observations and sha != doc["inputs"]["observations_sha256"]:
            obs, notes = None, notes + ["the observations changed since the record was made; not used"]
        elif plan["source"].get("sha256") and obs["source"]["sha256"] != plan["source"]["sha256"]:
            raise ValidationError("The observations and the plan belong to different source videos", code="wrong_source")
    else:
        notes.append("no observations of the source given (--record or --observations)")
    mapping = mapping_of(doc, maps)
    known = {t["track_id"] for t in (obs or {}).get("tracks", [])}
    if obs:
        for c in plan["characters"]:
            if mapping.get(c["root"]) not in known:
                notes.append(f"{c['root']}: no track of the source is known (--map {c['root']}=TRACK)")
            else:
                n = sum(1 for t in obs["tracks"] if t["track_id"] == mapping[c["root"]] for o in t["observations"] if not o.get("predicted"))
                own = sum(q["frames"][1] - q["frames"][0] + 1 for q in one_shot(plan)["shots"] if c["root"] in (q.get("characters") or []))
                if n < 0.5 * own:
                    notes.append(f"{c['root']}: its track {mapping[c['root']]} was seen on {n} frames, the person is in the scene on {own}; check --map")
    ev, ev_path = None, Path(evidence) if evidence else AE.find(task_dir, sha) if task_dir and sha else None
    if ev_path:
        ev = read_json(ev_path)
        ref = ((ev.get("inputs") or {}).get("observations") or {}).get("sha256")
        if ref and ref != sha:
            ev, notes = None, notes + ["the arm evidence belongs to other observations; not used"]
        elif not ref:
            notes.append("the arm evidence does not say which observations it was made from")
    statements = []
    cons = rec_path.parent / "constraints.json" if rec_path else None
    if cons and cons.is_file():
        c = read_json(cons)
        for part in (c, *(c.get("shots") or [])):
            statements += [e for e in (part.get("solver") or {}).get("body_contact_confirmed") or [] if e not in statements]
    if confirmed:
        extra = read_json(Path(confirmed))
        if not isinstance(extra, list):
            raise ValidationError("--confirmed: a JSON list of statements is expected")
        statements += extra
    bad = [f"[{i}] {w}" for i, e in enumerate(statements) if (w := CSC.problem(e))]
    if bad:
        raise ValidationError("contact statements: " + "; ".join(bad))
    return {"plan": plan, "spec": spec, "observations": obs, "observations_path": obs_path if obs else None, "task_dir": task_dir, "record": doc, "mapping": mapping, "evidence": ev, "statements": statements,
            "contacts": CT.validate(read_json(Path(contacts))) if contacts else None, "notes": notes,
            "inputs": {"plan": str(plan_path), "plan_file_sha256": sha256_file(plan_path), "record": doc.get("id") if doc else None, "observations": str(obs_path) if obs else None,
                       "observations_sha256": sha if obs else None, "arm_evidence": str(ev_path) if ev else None, "contacts": str(contacts) if contacts else None, "statements": len(statements)}}


def mask_reader(obs: dict, folder: Path):
    from .reconstruct import MaskStore
    store = MaskStore(folder)
    dets = {(t["track_id"], o["frame"]): o.get("detection") for t in obs["tracks"] for o in t["observations"]}

    def cells(track, frames, px):
        out = {}
        for f in frames:
            rle = store(f, dets[(track, f)]) if dets.get((track, f)) else None
            if rle:
                out[f] = SI.decode_grid(rle, px)
        return out
    return store, cells


def run(cfg, plan_path, *, workers: int = 0, every_s: float = 0.5, **kw) -> tuple:
    g = gather(cfg, plan_path, **kw)
    store, cells = mask_reader(g["observations"], g["observations_path"].parent) if g["observations"] else (None, None)
    doc = VI.inspect(g["plan"], g["spec"], observations=g["observations"], mask_cells=cells, masks=store, evidence=g["evidence"], mapping=g["mapping"], contacts=g["contacts"],
                     statements=g["statements"], record=g["record"], workers=workers, every_s=every_s)
    doc["inputs"], doc["notes"], g["cells"] = g["inputs"], g["notes"], cells
    return doc, g


# ---------------------------------------------------------------- pictures

def highlight(row: dict) -> set:
    """Body parts a finding is about."""
    p, out = row["part"] or "", set()
    if p in PARTS:
        out.add(p)
    elif p == "feet":
        out |= {"left_shin", "right_shin"}
    elif "_" in p:
        s, j = p.split("_", 1)
        out |= {f"{s}_{q}" for q in {"elbow": ("upper_arm", "forearm"), "wrist": ("forearm",), "hand": ("forearm",), "knee": ("thigh", "shin"), "ankle": ("shin",)}.get(j, ())}
    return out


def _corners(model, part):
    lo, hi = model.bbox[part]
    return [(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]


def faces(plan, spec, frame: int, start: int) -> dict:
    """The bodies of one source frame as faces: in the camera picture, from the side (the camera looks from the left) and from above. Far to near."""
    f = frame + start
    shot = next(s for s in plan["shots"] if s["frames"][0] <= f <= s["frames"][1])
    cam, raster = P.plan_camera(plan, f), P.plan_raster(plan)
    inv, k = K.inverse(P.camera_transform(cam)), P.intrinsics(cam, raster)
    out = {"camera": [], "side": [], "top": []}
    axis = None
    for ch in plan["characters"]:
        if ch["root"] not in (shot.get("characters") or []):
            continue
        model = K.model_for(spec, ch)
        w = K.character_pose(ch, f, model)
        for part in PARTS:
            pts = [K.apply(w[part], c) for c in _corners(model, part)]
            mid = [sum(p[i] for p in pts) / 8 for i in range(3)]
            if axis is None:
                d = [mid[0] - cam.location[0], mid[1] - cam.location[1]]
                n = math.hypot(*d) or 1.0
                axis = (d[0] / n, d[1] / n)
            for ids in FACES:
                q = [pts[i] for i in ids]
                c = [sum(p[i] for p in q) / 4 for i in range(3)]
                m = [a - b for a, b in zip(c, mid)]                                     # outwards
                if sum(a * (b - e) for a, b, e in zip(m, cam.location, c)) > 0:
                    uv = [P.project_camera_space(K.apply(inv, p), k) for p in q]
                    if all(uv):
                        out["camera"].append([math.dist(c, cam.location), ch["root"], part, [[round(v, 1) for v in p[:2]] for p in uv], _light(m)])
                side = [[p[0] * axis[0] + p[1] * axis[1], p[2]] for p in q]
                if m[0] * axis[1] - m[1] * axis[0] > 0:
                    out["side"].append([-(c[0] * axis[1] - c[1] * axis[0]), ch["root"], part, side, _light(m)])
                if m[2] > 0:
                    out["top"].append([-c[2], ch["root"], part, [[p[0] * axis[1] - p[1] * axis[0], p[0] * axis[0] + p[1] * axis[1]] for p in q], _light(m)])
    return {v: [r[1:] for r in sorted(rows, key=lambda r: -r[0])] for v, rows in out.items()}


def _light(n):
    m = math.hypot(*n) or 1.0
    return round(0.72 + 0.28 * abs(n[2]) / m, 2)


def pages(doc: dict, g: dict, limit: int, *, strip: int = 0) -> list:
    """What to draw: one picture per finding, the blocking ones first, two frames for a movement; `strip`: also that many frames on each side."""
    plan, start = one_shot(g["plan"]), doc["frame_start"]
    tracks = {t["track_id"]: {o["frame"]: o for o in t["observations"]} for t in (g["observations"] or {}).get("tracks", [])}
    todo, seen = [], set()
    rows = [r for r in doc["findings"] if r["severity"] != "info" and r["character"]]
    again = {r["id"] for r in rows if (r["detector"], r["character"]) in seen or seen.add((r["detector"], r["character"]))}
    for r in sorted(rows, key=lambda r: (r["severity"] != "blocking", r["id"] in again)):                       # every blocking one, then every kind once
        if len(todo) == limit:
            break
        w, (a, b) = r["worst_frame"], r["source_frames"]
        shot = next(s for s in plan["shots"] if s["frames"][0] <= w + start <= s["frames"][1])
        lo, hi = shot["frames"][0] - start, shot["frames"][1] - start
        before = w - 1 if r["category"] == "temporal" and r["detector"] != "vibration" or "step_deg" in r["evidence"] else None
        show = [w] if before is None or before < lo else [before, w]
        tid = g["mapping"].get(r["character"])
        def item(f):
            o = tracks.get(tid, {}).get(f) or {}
            return {"frame": f, "faces": faces(plan, g["spec"], f, start), "points": {n: p["px"] for n, p in (o.get("keypoints") or {}).items() if p.get("status") == "detected"}, "box": o.get("box_px")}
        items = [item(f) for f in show]
        ev = [f"{k.replace('_', ' ')}: {v}" for k, v in r["evidence"].items() if isinstance(v, (int, float, str)) and k != "worst_value"]
        ev += [f"source movement: {r['evidence']['source']['state']}"] if isinstance(r["evidence"].get("source"), dict) else []
        todo.append({"id": r["id"], "severity": r["severity"], "title": f"{r['detector'].replace('_', ' ')}: {r['character']} {(r['part'] or '').replace('_', ' ')}{' / ' + r['other'].replace('_', ' ') if r.get('other') else ''}",
                     "when": f"source frames {a}-{b}, shown {w} ({w / doc['fps']:.2f} s, Blender {w + start})", "evidence": ev, "confidence": r["confidence"], "action": r["suggested_action"],
                     "character": r["character"], "parts": sorted(highlight(r)), "other": r.get("other"), "frames": items, "worst": w,
                     **({"strip": [item(f) for f in range(max(lo, w - strip), min(hi, w + strip) + 1)]} if strip and before is not None and hi > lo else {})})
    return todo


def _draw(cfg, doc: dict, g: dict, todo: list, folder: Path, **more) -> None:
    """Source pictures from the task's own clip, drawn in the vision interpreter."""
    if not g["observations"]:
        raise StateError("Evidence pictures need the observations and the clip of the source (--record or --observations)")
    clip = g["task_dir"] / g["observations"]["source"]["path"]
    if not clip.is_file() or sha256_file(clip) != g["observations"]["source"]["sha256"]:
        raise StateError(f"The source clip {clip} is missing or changed")
    folder.mkdir(parents=True, exist_ok=True)
    wanted = sorted({i["frame"] for p in todo for i in p["frames"] + p.get("strip", [])} | {int(f) for f in more.get("finals") or {}})
    if not wanted:
        return
    with tempfile.TemporaryDirectory(prefix="yb_inspect_") as tmp:
        sel = "+".join(f"eq(n\\,{f})" for f in wanted)
        cmd = [str(cfg.resolve_tool("ffmpeg")), "-v", "error", "-i", str(clip), "-vf", f"select='{sel}'", "-vsync", "0", str(Path(tmp) / "s_%04d.png")]
        r = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
        got = sorted(Path(tmp).glob("s_*.png"))
        if r.returncode or len(got) != len(wanted):
            raise ToolError(f"The source frames could not be read: {r.stderr[-300:]}")
        job = {"size": [g["observations"]["source"]["width"], g["observations"]["source"]["height"]], "frames": {f: str(p) for f, p in zip(wanted, got)}, "pages": todo, "out": str(folder),
               "head": f"{Path(doc['inputs']['plan']).parent.name}/{Path(doc['inputs']['plan']).name}", "view_m": VIEW_M, **more}
        path = Path(tmp) / "job.json"
        path.write_text(json.dumps(job), encoding="utf-8")
        r = subprocess.run([str(cfg.vision_python()), "-I", "-B", str(DRAW), str(path)], capture_output=True, text=True, stdin=subprocess.DEVNULL, env={**os.environ, "PYTHONUTF8": "1"})
        if r.returncode:
            raise ToolError(f"The pictures could not be drawn: {r.stderr[-500:]}")


def sheets(cfg, doc: dict, g: dict, folder, *, limit: int = 12) -> dict:
    """One picture per finding (`limit` at most) and an overview; writes `picture` into the findings."""
    folder = Path(folder)
    if folder.exists() and any(folder.iterdir()):
        raise ValidationError(f"{folder} is not empty; nothing is overwritten", code="exists")
    todo = pages(doc, g, limit)
    if not todo:
        return {"folder": None, "pictures": 0}
    _draw(cfg, doc, g, todo, folder)
    made = {p["id"]: str(folder / f"{p['id']}.png") for p in todo}
    for row in doc["findings"]:
        row["picture"] = made.get(row["id"])
    return {"folder": str(folder), "pictures": len(made), "overview": str(folder / "overview.png")}


def page(cfg, doc: dict, g: dict, path: Path, *, limit: int = 60) -> Path:
    """The report for a person: one file with everything in it, readable without this workspace."""
    import base64

    from . import inspecthtml as IH
    with tempfile.TemporaryDirectory(prefix="yb_page_") as tmp:
        out = Path(tmp) / "p"
        todo = pages(doc, g, limit, strip=3)
        _draw(cfg, doc, g, todo, out, bare=True, finals=(doc.get("render_validation") or {}).get("pictures") or {})
        pics = {p.stem: "data:image/jpeg;base64," + base64.b64encode(p.read_bytes()).decode() for p in sorted(out.glob("*.jpg"))}
        text = IH.build(doc, g["plan"], pics)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    return path
