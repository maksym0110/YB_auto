"""(v0.6.1) Human-review evidence: labelled contact sheets of ORIGINAL source frames next to the reconstruction
previews of several records (`yb reconstruct review-sheet SPEC.json --out DIR`).

SPEC (`yb.reconstruction-review-spec/1`):
    {"schema": ..., "records": [{"label": "v0.5", "record": "rec-..."}, ...],
     "sheets": [{"name": "p01_posture_seat", "title": "...", "question": "...", "notes": [...],
                 "frames": [101, 113, 125], "characters": ["P01_root"] | null}]}

For every record, the newest `yb reconstruct diagnose` run covering ALL requested frames is reused; otherwise one
is made (staging build + Blender render; the record, its plan and the observations are only read). The sheets are
drawn by diag_worker/review_sheet.py in the vision venv into a NEW directory (it must not exist). The banner on every
sheet states that the previews are experimental, not official QC, and that estimated / assumed values shown are not
measurements; the questions ask for values, they never fill them in.

(v0.7 R4) Clips with several shots: every sheet shows ONE shot (`expand_sheets`). A sheet may name its `segment`;
frames of two shots in one sheet are split into `<name>_<ID>` per shot; `frames` may be left out, then `count`
(default 4) frames are taken evenly from inside each shot. The title of every sheet names the shot and its source
frames. The drawing worker is unchanged.
"""
from __future__ import annotations

from pathlib import Path

from .errors import StateError, ToolError, ValidationError
from .fsutil import read_json, utc_now, write_json_new
from .proc import run_tool

SCHEMA = "yb.reconstruction-review-spec/1"
WORKER = Path(__file__).parent / "diag_worker" / "review_sheet.py"
BANNER = ("EXPERIMENTAL reconstruction previews for human review - not official QC, not a deliverable. Values marked "
          "estimated / assumed are NOT measurements.")


def validate_spec(spec, *, multi_shot: bool = False) -> dict:
    """`multi_shot` (v0.7 R4, the observations have several shot segments): a sheet may name its `segment`, and
    its `frames` may be left out (they are then chosen inside each shot, `count` per shot, default 4)."""
    if not isinstance(spec, dict) or spec.get("schema") != SCHEMA:
        raise ValidationError(f"review spec: schema must be {SCHEMA}")
    if not spec.get("records") or not spec.get("sheets"):
        raise ValidationError("review spec: records and sheets are required")
    names = set()
    for s in spec["sheets"]:
        for k in ("name", "title", "question") + (() if multi_shot else ("frames",)):
            if not s.get(k):
                raise ValidationError(f"review spec: sheet field {k!r} is required")
        if not str(s["name"]).replace("_", "").replace("-", "").isalnum() or s["name"] in names:
            raise ValidationError(f"review spec: sheet name {s['name']!r} must be unique and alphanumeric")
        names.add(s["name"])
        if not isinstance(s.get("frames") or [], list) or \
                not all(type(f) is int and f >= 0 for f in s.get("frames") or []):
            raise ValidationError("review spec: frames must be non-negative integers")
        if s.get("segment") is not None and not multi_shot and s["segment"] != "A":
            raise ValidationError(f"review spec: sheet {s['name']!r} names shot segment {s['segment']!r}; the "
                                  "observations have one shot (segment A)", code="unknown_segment")
        if "count" in s and not (type(s["count"]) is int and 1 <= s["count"] <= 24):
            raise ValidationError("review spec: count must be an integer from 1 to 24")
    for r in spec["records"]:
        if not r.get("label") or not r.get("record"):
            raise ValidationError("review spec: every record needs a label and a record")
    return spec


def _even(first: int, last: int, count: int) -> list[int]:
    n = last - first + 1
    k = min(count, n)
    return sorted({first + round(i * (n - 1) / max(k - 1, 1)) for i in range(k)})


def expand_sheets(sheets: list, segs: list, *, characters: dict | None = None) -> list:
    """(v0.7 R4) The sheets of a review spec for a clip with several shots: one sheet per shot, never a sheet
    with frames of two shots. `segs`: the observations' segments (shots.segments_of). `characters`:
    {segment id: [roots]} of the records (a sheet's `characters` are limited to those of its shot).

    - a sheet that names its `segment`: its frames must lie inside that shot (`crosses_shot_boundary` otherwise);
      without frames, `count` (default 4) frames are taken evenly from the shot;
    - a sheet without `segment` and with frames in one shot: that shot's sheet;
    - a sheet without `segment` and with frames in several shots: split into `<name>_<ID>` per shot, each with its
      own frames; without frames: one sheet per shot, frames chosen inside each.
    Every title says which shot and which source frames the sheet shows. With one segment the sheets are returned
    as they are."""
    if len(segs) <= 1:
        return [dict(s) for s in sheets]
    by_id = {sg["id"]: sg for sg in segs}
    out, names = [], set()

    def add(s, sg, frames, name):
        if name in names:
            raise ValidationError(f"review spec: sheet name {name!r} is used twice after the sheets were split by "
                                  "shot")
        names.add(name)
        e = {k: v for k, v in s.items() if k not in ("count",)}
        e.update(name=name, segment=sg["id"], frames=frames,
                 source_frames=[sg["first_frame"], sg["last_frame"]],
                 title=f"Shot {sg['id']} (source frames {sg['first_frame']}..{sg['last_frame']}): {s['title']}")
        if s.get("characters") and characters is not None:
            own = [c for c in s["characters"] if c in (characters.get(sg["id"]) or [])]
            e["characters"] = own or None
            if not own:
                e["notes"] = list(s.get("notes") or []) + [f"none of {s['characters']} is in shot {sg['id']}: "
                                                           "every character of the shot is shown"]
        out.append(e)

    for s in sheets:
        frames, count = sorted(set(s.get("frames") or [])), s.get("count", 4)
        if s.get("segment") is not None:
            sg = by_id.get(s["segment"])
            if sg is None:
                raise ValidationError(f"review spec: sheet {s['name']!r}: there is no shot segment "
                                      f"{s['segment']!r} (segments {list(by_id)})", code="unknown_segment")
            bad = [f for f in frames if not sg["first_frame"] <= f <= sg["last_frame"]]
            if bad:
                raise ValidationError(f"review spec: sheet {s['name']!r} is for shot {sg['id']} (source frames "
                                      f"{sg['first_frame']}..{sg['last_frame']}); frames {bad} are outside it. A "
                                      "sheet never shows two shots", code="crosses_shot_boundary")
            add(s, sg, frames or _even(sg["first_frame"], sg["last_frame"], count), s["name"])
            continue
        groups = []
        for sg in segs:
            mine = [f for f in frames if sg["first_frame"] <= f <= sg["last_frame"]] if frames else \
                _even(sg["first_frame"], sg["last_frame"], count)
            if mine:
                groups.append((sg, mine))
        outside = [f for f in frames if not any(f in g for _, g in groups)]
        if outside:
            raise ValidationError(f"review spec: sheet {s['name']!r}: frames {outside} are not inside the clip")
        for sg, mine in groups:
            add(s, sg, mine, s["name"] if len(groups) == 1 else f"{s['name']}_{sg['id']}")
    return out


def _diagnostics_for(task_dir: Path, rid: str, frames: set) -> Path | None:
    for rep in sorted((task_dir / "reconstruction").glob(f"diagnostics-{rid}-*/report.json"), reverse=True):
        if frames <= set(read_json(rep)["frames"]) and (rep.parent / "panel-job.json").is_file():
            return rep.parent
    return None


def make_sheets(recon, spec: dict, out_dir: Path, progress=None) -> dict:
    from .recondiag import Diagnostics
    from .vision import Vision
    log = progress or (lambda m: None)
    from . import shots as SH
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise StateError(f"Review directory already exists (never overwritten): {out_dir}")
    task_id, state, task_dir = recon._load("reconstruct review-sheet")
    odoc = read_json(task_dir / (state.get("vision") or {}).get("observations", ""))
    segs = SH.segments_of(odoc)
    multi = len(segs) > 1
    validate_spec(spec, multi_shot=multi)
    loaded = [recon._record(state, task_dir, r["record"]) for r in spec["records"]]
    sheets = spec["sheets"]
    if multi:                                     # (v0.7 R4) one sheet per shot; frames chosen inside each shot
        chars = {}
        for _, doc in loaded:
            for sg in doc.get("segments") or []:
                chars.setdefault(sg["id"], [])
                chars[sg["id"]] += [c["character"] for c in sg["solver_result"]["characters"]
                                    if c["character"] not in chars[sg["id"]]]
        sheets = expand_sheets(spec["sheets"], segs, characters=chars or None)
    frames = {f for s in sheets for f in s["frames"]}
    recs = []
    for r, (path, doc) in zip(spec["records"], loaded):
        diag = _diagnostics_for(task_dir, doc["id"], frames)
        if diag is None:
            log(f"rendering {r['label']} ({doc['id']}) on frames {sorted(frames)}")
            diag = Diagnostics(recon).run(record=str(path.parent), frames=sorted(frames), progress=log)["folder"]
        recs.append({"label": r["label"], "record": doc["id"], "panel_job": str(Path(diag) / "panel-job.json"),
                     "diagnostics": str(diag)})
    src = recon.p._verify_source(state, task_dir)          # the original clip, hash-checked, read only
    job_dir = out_dir.parent / f".{out_dir.name}-job"
    job_dir.mkdir(parents=True, exist_ok=False)
    job = {"source": str(src), "ffmpeg": str(recon.p._tool("ffmpeg")), "width": odoc["source"]["width"], "height": odoc["source"]["height"],
           "out_dir": str(out_dir), "report": str(job_dir / "report.json"), "banner": BANNER,
           "records": recs, "sheets": sheets}
    write_json_new(job_dir / "job.json", job)
    python = Vision(recon.p)._python()
    log("drawing review sheets (vision venv)")
    run = run_tool([python, "-I", "-B", WORKER, job_dir / "job.json"], timeout=1800, check=False,
                   runner=recon.p.runner)
    (job_dir / "worker.log").write_text(f"exit {run.returncode}\n{run.stdout[-20000:]}\n{run.stderr[-20000:]}",
                                        encoding="utf-8")
    rep = read_json(job_dir / "report.json") if (job_dir / "report.json").is_file() else None
    if run.returncode != 0 or not rep or rep.get("status") != "ok":
        raise ToolError(f"Review sheet worker failed: {(rep or {}).get('error')} (log {job_dir / 'worker.log'})")
    index = {"schema": "yb.reconstruction-review/1", "created_at": utc_now(), "task_id": task_id, "banner": BANNER,
             "records": recs, "sheets": [{**s, "file": str(out_dir / f"{s['name']}.png")} for s in sheets],
             "files": rep["written"],
             **({"multi_shot": True, "segments": [[sg["id"], sg["first_frame"], sg["last_frame"]] for sg in segs],
                 "note": "one sheet per shot: no sheet shows frames of two shots"} if multi else {})}
    write_json_new(out_dir / "index.json", index)
    return {"out_dir": out_dir, "index": index}
