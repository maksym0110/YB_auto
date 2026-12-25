"""(v0.7 R3) Shot segments: where a clip is cut, and everything that follows from it. Pure Python.

A source clip may contain several shots (p956a0115_t001-1: one leftover frame of another scene, a hard cut, then
134 frames of the real shot). A segment is a run of source frames between two cuts. Nothing is ever carried across a
boundary: no track, no pose, no camera state, no temporal term, no statistic.

Evidence for a cut at source frame k (the step k-1 -> k):
  worker cue           the observation worker's existing cue (`cut_candidate`: grey-histogram distance, or a large
                       mean difference when the background match fails)
  picture correlation  diag_worker/shots.py: correlation of the two pictures; a cut when it is below
                       `cut_correlation` AND at least `cut_drop` below the median of the neighbouring steps
Either one makes a DETECTED boundary. A person can add boundaries (`proposed`, or `confirmed` with a name) and
reject detected ones, in a `yb.shot-boundaries/1` file; `yb vision shots` writes it.

Frames: source frames are 0-based. Blender frame = scene frame_start + source frame (`blender_frame`). With
frame_start 1, source frame 0 is Blender frame 1, and a cut at source frame 1 switches cameras at Blender frame 2.

A document without `segments` (made before R3) is one segment: `segments_of` says so, and every consumer goes
through it.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

SEGMENTS_SCHEMA = "yb.shot-segments/1"
BOUNDARIES_SCHEMA = "yb.shot-boundaries/1"
BOUNDARY_STATUSES = ("detected", "proposed", "confirmed")      # in effect; `rejected` entries are kept apart
MANUAL_STATUSES = ("proposed", "confirmed", "rejected")
WORKER = Path(__file__).resolve().parent / "diag_worker" / "shots.py"
SETTING_KEYS = ("cut_correlation", "cut_drop", "window", "min_contrast", "width", "max_shift")


def canonical_sha(data) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def settings(cfg) -> dict:
    return {k: getattr(cfg.shots, k) for k in SETTING_KEYS}


def segment_id(index: int) -> str:
    """0 -> A, 1 -> B, ... 25 -> Z, 26 -> AA."""
    out = ""
    n = index
    while True:
        out = chr(ord("A") + n % 26) + out
        n = n // 26 - 1
        if n < 0:
            return out


def blender_frame(source_frame: int, frame_start: int) -> int:
    """The Blender frame that shows source frame `source_frame` (0-based)."""
    return int(frame_start) + int(source_frame)


def source_frame(frame: int, frame_start: int) -> int:
    return int(frame) - int(frame_start)


# ---------------------------------------------------------------- detection

def _median(values):
    s = sorted(values)
    n = len(s)
    return None if not n else s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def picture_cuts(steps: list[dict], prm: dict) -> dict:
    """{frame k: evidence} for every step the picture rule calls a cut. `steps` as written by diag_worker/shots.py.
    A step with a flat picture on either side (contrast below `min_contrast`) is never a cut by this rule: the
    correlation of two flat pictures is noise (fades to black)."""
    by = {s["frame"]: s for s in steps}
    out = {}
    for k, s in by.items():
        c = s["picture_correlation"]
        if min(s["contrast"]) < prm["min_contrast"]:
            continue
        near = [by[j]["picture_correlation"] for j in range(k - prm["window"], k + prm["window"] + 1)
                if j != k and j in by and min(by[j]["contrast"]) >= prm["min_contrast"]]
        ref = _median(near)
        ref = 1.0 if ref is None else ref
        if c < prm["cut_correlation"] and ref - c >= prm["cut_drop"]:
            out[k] = {"picture_correlation": c, "neighbour_median": round(ref, 5),
                      "drop": round(ref - c, 5)}
    return out


RULE_VERSION = 2
RULE_TEXT = ("picture correlation below cut_correlation and at least cut_drop below the median of the neighbouring "
             "steps; OR the observation worker's cue (histogram distance / mean difference), unless the picture "
             "evidence of that step overrules it: both pictures flat (contrast below min_contrast), or both "
             "pictures textured with a correlation of cut_correlation or more (the same picture, brighter or "
             "darker)")


def cue_overruled(step: dict | None, prm: dict) -> str | None:
    """Why the picture evidence of a step overrules the observation worker's cut cue there, or None.
    The cue reacts to a change of brightness (flash, fade, exposure). It stays a cut when the pictures differ, when
    exactly one of them is flat (a cut to or from black), and when there is no picture evidence for the step.
    Uses the frozen settings only: no number of its own."""
    if not step:
        return None
    lo, hi = min(step["contrast"]), max(step["contrast"])
    if hi < prm["min_contrast"]:
        return "both_pictures_flat"
    if lo >= prm["min_contrast"] and step["picture_correlation"] >= prm["cut_correlation"]:
        return "same_picture"
    return None


def validate_boundaries(doc, *, frame_count: int | None = None) -> dict:
    """A `yb.shot-boundaries/1` document: {"schema", "task_id", "entries": [{"frame", "status", "by", "note",
    "at"}]}. `frame` is the FIRST source frame of the new segment (1 .. frame_count - 1)."""
    from .errors import ValidationError
    problems = []
    if not isinstance(doc, dict) or doc.get("schema") != BOUNDARIES_SCHEMA:
        raise ValidationError(f"Shot boundaries must be a {BOUNDARIES_SCHEMA} document", code="invalid_boundaries")
    unknown = sorted(set(doc) - {"schema", "task_id", "entries", "created_at", "note", "previous"})
    if unknown:
        problems.append(f"unknown keys {unknown}")
    entries = doc.get("entries")
    if not isinstance(entries, list):
        problems.append("entries must be a list")
        entries = []
    seen = set()
    out = []
    for i, e in enumerate(entries):
        w = f"entries[{i}]"
        if not isinstance(e, dict) or set(e) - {"frame", "status", "by", "note", "at"}:
            problems.append(f"{w}: must be an object with frame, status, by, note, at")
            continue
        f = e.get("frame")
        if type(f) is not int or f < 1 or (frame_count is not None and f > frame_count - 1):
            problems.append(f"{w}.frame: {f!r} must be the first source frame of a new segment "
                            f"(1..{(frame_count or 0) - 1 if frame_count else 'last'})")
            continue
        if f in seen:
            problems.append(f"{w}: frame {f} is listed twice")
        seen.add(f)
        st = e.get("status")
        if st not in MANUAL_STATUSES:
            problems.append(f"{w}.status: must be one of {MANUAL_STATUSES}")
        by = e.get("by")
        if st in ("confirmed", "rejected") and not (isinstance(by, str) and by.strip()):
            problems.append(f"{w}: a {st} boundary must name who decided it (by)")
        out.append({"frame": f, "status": st, "by": by, "note": e.get("note"), "at": e.get("at")})
    if problems:
        raise ValidationError("Invalid shot boundaries: " + "; ".join(problems[:20]), code="invalid_boundaries",
                              detail={"problems": problems})
    return {"schema": BOUNDARIES_SCHEMA, "task_id": doc.get("task_id"), "entries": sorted(out, key=lambda e: e["frame"])}


def resolve(*, frame_count: int, analysed: list[int], worker_cues: dict, steps: list[dict] | None, prm: dict,
            manual: dict | None = None, evidence_error: str | None = None, worker_sha256: str | None = None,
            worker_version=None, manual_ref: dict | None = None) -> dict:
    """The `segments` block of an observations document.
    `analysed`: analysed source frames (sorted). `worker_cues`: {frame: frame["camera"]} of the observation worker.
    `steps`: picture evidence (None when the evidence worker could not run -> only the worker cue is used, and the
    block says the evidence is incomplete). `manual`: a validated yb.shot-boundaries/1 document or None."""
    pic = picture_cuts(steps, prm) if steps else {}
    by_step = {s["frame"]: s for s in steps or []}
    detected = {}
    overruled = []
    for f in range(1, frame_count):
        cue = worker_cues.get(f) or {}
        dets = []
        if cue.get("cut_candidate"):
            why = None if f in pic else cue_overruled(by_step.get(f), prm)
            if why:
                st = by_step[f]
                overruled.append({"frame": f, "reason": why, "picture_correlation": st.get("picture_correlation"),
                                  "contrast": st.get("contrast"), "worker_hist_l1": cue.get("hist_l1"),
                                  "worker_mean_abs_diff": cue.get("mean_abs_diff")})
            else:
                dets.append("worker_cue")
        if f in pic:
            dets.append("picture_correlation")
        if dets:
            detected[f] = dets
    man = {e["frame"]: e for e in (manual or {}).get("entries", [])}
    boundaries, rejected = [], []
    for f in sorted(set(detected) | set(man)):
        cue = worker_cues.get(f) or {}
        st = by_step.get(f) or {}
        ev = {"picture_correlation": st.get("picture_correlation"), "unshifted_correlation": st.get("unshifted"),
              "neighbour_median": (pic.get(f) or {}).get("neighbour_median"),
              "histogram_correlation": st.get("histogram_correlation"),
              "picture_mean_abs_diff": st.get("mean_abs_diff"),
              "worker_cut_candidate": bool(cue.get("cut_candidate")) if cue else None,
              "worker_hist_l1": cue.get("hist_l1"), "worker_mean_abs_diff": cue.get("mean_abs_diff")}
        m = man.get(f)
        item = {"frame": f, "detectors": detected.get(f, []), "evidence": ev,
                "source": "manual" if m and f not in detected else "automatic+manual" if m else "automatic",
                "by": (m or {}).get("by"), "note": (m or {}).get("note"), "at": (m or {}).get("at")}
        if m and m["status"] == "rejected":
            rejected.append({**item, "status": "rejected"})
            continue
        item["status"] = m["status"] if m else "detected"
        boundaries.append(item)
    cuts = [b["frame"] for b in boundaries]
    segs = []
    starts = [0] + cuts
    for i, a in enumerate(starts):
        b = (starts[i + 1] - 1) if i + 1 < len(starts) else frame_count - 1
        inside = [f for f in analysed if a <= f <= b]
        segs.append({"id": segment_id(i), "first_frame": a, "last_frame": b, "frames": b - a + 1,
                     "single_frame": a == b, "analysed_frames": len(inside),
                     "starts_at": "clip start" if i == 0 else f"{boundaries[i - 1]['status']} cut"})
    covered = sum(s["frames"] for s in segs)
    block = {"schema": SEGMENTS_SCHEMA, "count": len(segs), "segments": segs, "boundaries": boundaries,
             "rejected": rejected, "overruled_cues": overruled,
             "detector": {"rule": RULE_TEXT, "rule_version": RULE_VERSION,
                          "settings": dict(prm), "settings_sha256": canonical_sha(prm),
                          "worker": "diag_worker/shots.py", "worker_sha256": worker_sha256,
                          "worker_version": worker_version,
                          "evidence_complete": steps is not None and len(steps) == frame_count - 1,
                          "evidence_error": evidence_error,
                          "picture_correlation_by_frame": [[s["frame"], s["picture_correlation"]] for s in steps or []]},
             "manual": manual_ref,
             "coverage": {"source_frames": frame_count, "covered_frames": covered,
                          "complete": covered == frame_count and segs[0]["first_frame"] == 0,
                          "segments_without_analysed_frames": [s["id"] for s in segs if not s["analysed_frames"]]}}
    return block


def block_problems(doc: dict) -> list[str]:
    """Problems of the `segments` block of an observations document: the segments must cover every source frame
    exactly once, in order, and no track may contain a frame of two segments."""
    blk = doc.get("segments")
    if not isinstance(blk, dict) or blk.get("schema") != SEGMENTS_SCHEMA:
        return [f"segments: must be a {SEGMENTS_SCHEMA} block"]
    segs = blk.get("segments")
    if not isinstance(segs, list) or not segs:
        return ["segments.segments: must be a non-empty list"]
    p = []
    n = doc["source"]["frame_count"]
    expect = 0
    ids = set()
    for i, s in enumerate(segs):
        a, b = s.get("first_frame"), s.get("last_frame")
        if type(a) is not int or type(b) is not int or a != expect or b < a:
            p.append(f"segment {s.get('id')!r}: frames {a}..{b} do not continue at source frame {expect}")
            return p
        if s.get("id") != segment_id(i) or s["id"] in ids:
            p.append(f"segment {i}: id {s.get('id')!r} is not {segment_id(i)!r}")
        ids.add(s.get("id"))
        if s.get("frames") != b - a + 1 or s.get("single_frame") is not (a == b):
            p.append(f"segment {s.get('id')}: frames/single_frame do not match its range")
        expect = b + 1
    if expect != n:
        p.append(f"segments cover source frames 0..{expect - 1}, the clip has {n}")
    cuts = [b.get("frame") for b in blk.get("boundaries") or []]
    if cuts != [s["first_frame"] for s in segs[1:]]:
        p.append("segments.boundaries do not match the segment starts")
    for b in blk.get("boundaries") or []:
        if b.get("status") not in BOUNDARY_STATUSES:
            p.append(f"boundary at {b.get('frame')}: status {b.get('status')!r}")
        if b.get("status") == "confirmed" and not b.get("by"):
            p.append(f"boundary at {b.get('frame')}: confirmed without a name")
    for t in doc.get("tracks") or []:
        rows = t.get("observations") or []
        if not rows:
            continue
        sa = segment_of_frame(segs, rows[0].get("frame"))
        sb = segment_of_frame(segs, rows[-1].get("frame"))
        if sa is None or sb is None or sa["id"] != sb["id"]:
            p.append(f"track {t.get('track_id')}: crosses a shot boundary")
        elif t.get("segment") not in (None, sa["id"]):
            p.append(f"track {t.get('track_id')}: segment {t.get('segment')!r} is not {sa['id']!r}")
    return p


# ---------------------------------------------------------------- reading

def segments_of(doc: dict) -> list[dict]:
    """The segments of an observations document; a document from before R3 is one segment over the whole clip."""
    blk = doc.get("segments")
    if blk and blk.get("segments"):
        return blk["segments"]
    if doc.get("shot_view"):                       # a single-segment view made by `view`
        return [doc["shot_view"]["segment"]]
    n = doc["source"]["frame_count"]
    return [{"id": "A", "first_frame": 0, "last_frame": n - 1, "frames": n, "single_frame": n == 1,
             "analysed_frames": len([f for f in doc["frames"] if f.get("status") == "analyzed"]),
             "starts_at": "clip start", "implicit": True}]


def is_multi(doc: dict) -> bool:
    return len(segments_of(doc)) > 1


def segment_of_frame(segs: list[dict], frame: int) -> dict | None:
    for s in segs:
        if s["first_frame"] <= frame <= s["last_frame"]:
            return s
    return None


def segment_ranges(doc: dict) -> list[tuple[int, int]]:
    return [(s["first_frame"], s["last_frame"]) for s in segments_of(doc)]


def track_segment(doc: dict, track: dict) -> str:
    """The segment a track lies in. Tracks never span a boundary (tracking.track resets at every boundary)."""
    if track.get("segment"):
        return track["segment"]
    s = segment_of_frame(segments_of(doc), track["first_frame"])
    return s["id"] if s else "A"


def view(doc: dict, seg_id: str) -> dict:
    """The observations of ONE segment as a self-contained single-shot document: only its frames, detections,
    tracks and events. Frame numbers stay source frame numbers. The first frame's camera measurement (which compares
    it with the last frame of the previous shot) is dropped, so nothing of the other shot is left in the view."""
    segs = segments_of(doc)
    seg = next((s for s in segs if s["id"] == seg_id), None)
    if seg is None:
        raise KeyError(f"no segment {seg_id!r}")
    if len(segs) == 1:
        return doc
    a, b = seg["first_frame"], seg["last_frame"]
    out = {k: v for k, v in doc.items() if k not in ("frames", "detections", "tracks", "events", "segments",
                                                     "discarded_tentative_tracks", "camera")}
    frames = []
    for f in doc["frames"]:
        if a <= f["frame"] <= b:
            if f["frame"] == a and f.get("camera"):
                f = dict(f)
                f["camera"] = {"state": "unknown", "reason": "first frame of the segment: nothing to compare with",
                               "confidence": 0.0}
                f["camera_measurement"] = None
            frames.append(f)
    out["frames"] = frames
    out["detections"] = [d for d in doc["detections"] if a <= d["frame"] <= b]
    out["tracks"] = [t for t in doc["tracks"] if a <= t["first_frame"] and t["last_frame"] <= b]
    ids = {t["track_id"] for t in out["tracks"]}
    out["events"] = [e for e in doc.get("events", []) if a <= e.get("frame", -1) <= b and
                     all(i in ids for i in ([e["track_id"]] if "track_id" in e else e.get("track_ids", [])))]
    out["discarded_tentative_tracks"] = [d for d in doc.get("discarded_tentative_tracks", [])
                                         if a <= d["first_frame"] <= b]
    out["camera"] = seg.get("camera") or doc.get("camera")
    # no `segments` block in a view: it is one shot. What it is a view of is said here.
    out["shot_view"] = {"segment": copy.deepcopy(seg), "of": len(segs), "run_id": doc.get("run_id")}
    return out


def coverage(segment_frames: list[tuple[str, int, int]], frame_count: int) -> dict:
    """Do the given (id, first, last) ranges cover source frames 0..frame_count-1 exactly once?"""
    seen = {}
    overlaps = []
    for sid, a, b in segment_frames:
        for f in range(a, b + 1):
            if f in seen:
                overlaps.append(f)
            seen[f] = sid
    gaps = [f for f in range(frame_count) if f not in seen]
    outside = sorted(f for f in seen if not 0 <= f < frame_count)

    def runs(fr):
        out, cur = [], None
        for f in sorted(fr):
            if cur and f == cur[1] + 1:
                cur[1] = f
            else:
                cur = [f, f]
                out.append(cur)
        return out
    return {"source_frames": frame_count, "covered_frames": len([f for f in seen if 0 <= f < frame_count]),
            "gaps": runs(gaps), "overlaps": runs(set(overlaps)), "outside": runs(outside),
            "exact": not gaps and not overlaps and not outside,
            "segments": [{"id": sid, "source_frames": [a, b], "frames": b - a + 1} for sid, a, b in segment_frames]}


# ---------------------------------------------------------------- running the evidence worker

def measure_evidence(*, python, ffmpeg, source: Path, folder: Path, prm: dict, runner=None, timeout: int = 3600):
    """Run diag_worker/shots.py in a vision interpreter. Returns (steps | None, error | None, worker_version)."""
    from .fsutil import read_json, write_json_new
    from .proc import run_tool, tail
    folder.mkdir(parents=True, exist_ok=True)
    job = {"mode": "shots", "source": str(source), "ffmpeg": str(ffmpeg), "width": prm["width"],
           "max_shift": prm["max_shift"], "report": str(folder / "shots-report.json")}
    job_path = write_json_new(folder / "shots-job.json", job)
    try:
        run = run_tool([python, "-I", "-B", WORKER, job_path], timeout=timeout, check=False, runner=runner)
    except Exception as exc:  # noqa: BLE001 - evidence is optional; the caller records the reason
        return None, f"{type(exc).__name__}: {exc}", None
    (folder / "shots.log").write_text(f"exit {run.returncode}\n--- stdout ---\n{tail(run.stdout, 4000)}\n"
                                      f"--- stderr ---\n{tail(run.stderr, 4000)}", encoding="utf-8")
    rep_path = folder / "shots-report.json"
    rep = read_json(rep_path) if rep_path.is_file() else None
    if run.returncode != 0 or not rep or rep.get("status") != "ok":
        return None, (rep or {}).get("error") or f"shot evidence worker exit {run.returncode}", \
            (rep or {}).get("worker_version")
    return rep["steps"], None, rep.get("worker_version")
