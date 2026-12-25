"""Video observation records (v0.4): `yb.vision-frame/1` (worker cache, one per frame) and
`yb.video-observations/1` (one per analysis run). Pure Python: validation, mask RLE checks, timing, coordinates.

Coordinates: pixel coordinates are in the source frame (origin top-left, x right, y down, units = source pixels,
continuous: pixel i spans [i, i+1)). Normalised coordinates are pixel / (width, height), so 0..1 across the frame.
Boxes are [x1, y1, x2, y2]. Times are seconds from the source's own timestamps (FFprobe best_effort_timestamp_time).
Schema documentation: docs/PIPELINE_v0.4_SCHEMAS.md.
"""
from __future__ import annotations

import hashlib
import json
import math

SCHEMA = "yb.video-observations/1"
FRAME_SCHEMA = "yb.vision-frame/1"
RLE_FORMAT = "yb-rle-rowmajor/1"
COCO_KEYPOINTS = ("nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder",
                  "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee",
                  "right_knee", "left_ankle", "right_ankle")
KEYPOINT_STATUSES = ("detected", "low_confidence", "unavailable")
VISIBILITY = ("visible", "partially_occluded", "not_observed")
SKELETON = ((5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (11, 12), (5, 11), (6, 12), (11, 13), (13, 15), (12, 14),
            (14, 16), (0, 5), (0, 6))


# ---------------------------------------------------------------- masks

def rle_canonical(rle: dict) -> str:
    return json.dumps(rle, sort_keys=True, separators=(",", ":"))


def rle_fingerprint(rle: dict) -> str:
    return hashlib.sha256(rle_canonical(rle).encode("ascii")).hexdigest()


def rle_problems(rle, width: int | None = None, height: int | None = None) -> list[str]:
    if not isinstance(rle, dict):
        return ["mask is not an object"]
    p = []
    if rle.get("format") != RLE_FORMAT:
        p.append(f"mask format {rle.get('format')!r} is not {RLE_FORMAT}")
    size = rle.get("size")
    if not (isinstance(size, list) and len(size) == 2 and all(type(v) is int and v > 0 for v in size)):
        return p + ["mask size must be [height, width]"]
    if (height, width) != (None, None) and size != [height, width]:
        p.append(f"mask size {size} is not the frame size {[height, width]}")
    counts = rle.get("counts")
    if not (isinstance(counts, list) and all(type(c) is int and c >= 0 for c in counts)):
        return p + ["mask counts must be non-negative integers"]
    if sum(counts) != size[0] * size[1]:
        p.append(f"mask counts sum to {sum(counts)}, not {size[0] * size[1]}")
    return p


def rle_area_bbox(rle: dict):
    """(area, [x1, y1, x2, y2] exclusive) of a row-major RLE (runs alternate background/foreground, starting with
    background). bbox is None for an empty mask."""
    h, w = rle["size"]
    pos = area = 0
    x1 = y1 = 10 ** 12
    x2 = y2 = -1
    for k, run in enumerate(rle["counts"]):
        if k % 2 and run:
            s, e = pos, pos + run - 1
            r0, r1 = s // w, e // w
            area += run
            y1, y2 = min(y1, r0), max(y2, r1)
            if r0 == r1:
                x1, x2 = min(x1, s % w), max(x2, e % w)
            else:
                x1, x2 = 0, w - 1
        pos += run
    if not area:
        return 0, None
    return area, [x1, y1, x2 + 1, y2 + 1]


# ---------------------------------------------------------------- coordinates / time

def norm_point(x: float, y: float, w: int, h: int):
    return [round(x / w, 6), round(y / h, 6)]


def norm_box(box, w: int, h: int):
    return [round(box[0] / w, 6), round(box[1] / h, 6), round(box[2] / w, 6), round(box[3] / h, 6)]


def frame_time(index: int, pts: list | None, fps_num: int, fps_den: int):
    """(time_s, basis): the source timestamp when known, else index / fps."""
    if pts and 0 <= index < len(pts) and pts[index] is not None:
        return pts[index], "pts"
    return round(index * fps_den / fps_num, 6), "index/fps"


def _box_ok(box, w, h, slack=1.0) -> bool:
    return (isinstance(box, list) and len(box) == 4 and all(isinstance(v, (int, float)) and math.isfinite(v)
                                                            for v in box)
            and box[2] > box[0] and box[3] > box[1] and box[0] >= -slack and box[1] >= -slack
            and box[2] <= w + slack and box[3] <= h + slack)


# ---------------------------------------------------------------- frame record (worker output)

def frame_problems(rec, *, width: int, height: int, cache_key: str | None = None) -> list[str]:
    """Problems of one worker frame record; a record with problems is not used (the frame is re-analysed)."""
    if not isinstance(rec, dict):
        return ["frame record is not an object"]
    p = []
    if rec.get("schema") != FRAME_SCHEMA:
        p.append(f"schema {rec.get('schema')!r}")
    if type(rec.get("frame")) is not int or rec["frame"] < 0:
        p.append("frame index missing")
    if cache_key is not None and rec.get("cache_key") != cache_key:
        p.append("cache key differs")
    if rec.get("width") != width or rec.get("height") != height:
        p.append("frame size differs")
    for key in ("detections", "poses", "errors"):
        if not isinstance(rec.get(key), list):
            p.append(f"{key} missing")
    if p:
        return p
    for d in rec["detections"]:
        if not _box_ok(d.get("box"), width, height) or not (0 <= d.get("score", -1) <= 1):
            p.append(f"detection {d.get('id')}: bad box or score")
        if "mask" in d:
            mp = rle_problems(d["mask"], width, height)
            p += [f"detection {d.get('id')}: {x}" for x in mp]
            if not mp:
                area, bbox = rle_area_bbox(d["mask"])
                if area != d.get("mask_area") or bbox != d.get("mask_bbox"):
                    p.append(f"detection {d.get('id')}: mask area/bbox do not match the RLE")
                if rle_fingerprint(d["mask"]) != d.get("mask_sha256"):
                    p.append(f"detection {d.get('id')}: mask fingerprint does not match")
    for q in rec["poses"]:
        kp, ks = q.get("keypoints"), q.get("keypoint_scores")
        if not _box_ok(q.get("box"), width, height) or not (isinstance(kp, list) and len(kp) == 17
                                                            and isinstance(ks, list) and len(ks) == 17):
            p.append(f"pose {q.get('id')}: bad box or keypoints")
        elif not all(isinstance(v, (int, float)) and math.isfinite(v) for pt in kp for v in pt) \
                or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in ks):
            p.append(f"pose {q.get('id')}: non-finite keypoint")
    return p


# ---------------------------------------------------------------- keypoints

def keypoint_status(x: float, y: float, score: float, w: int, h: int, min_score: float) -> str:
    """detected: score >= threshold and inside the frame; low_confidence: inside the frame but below threshold;
    unavailable: outside the frame (the model's coordinate is kept only as raw evidence)."""
    if not (0 <= x <= w and 0 <= y <= h):
        return "unavailable"
    return "detected" if score >= min_score else "low_confidence"


def keypoint_set(pose: dict, w: int, h: int, min_score: float) -> dict:
    out = {}
    for name, (x, y), s in zip(COCO_KEYPOINTS, pose["keypoints"], pose["keypoint_scores"]):
        st = keypoint_status(x, y, s, w, h, min_score)
        out[name] = {"status": st, "score": s,
                     "px": None if st == "unavailable" else [x, y],
                     "norm": None if st == "unavailable" else norm_point(x, y, w, h)}
        if st == "unavailable":
            out[name]["model_px"] = [x, y]
    return out


def missing_keypoints(names=COCO_KEYPOINTS) -> dict:
    """Keypoints of a track observation without an associated pose: all unavailable, no coordinates."""
    return {n: {"status": "unavailable", "score": None, "px": None, "norm": None} for n in names}


def interpolate_keypoints(rows: list[dict], max_gap: int, w: int, h: int) -> list[dict]:
    """Derived layer: linear fill of a keypoint between two `detected` observations of the same track when the
    source-frame distance minus one is <= max_gap. Fills sampled rows of the track in between whose keypoint is not
    detected (low_confidence, unavailable, or the whole person not observed). Never replaces a detected value;
    marked `interpolated` and kept apart from the observed keypoints."""
    out = []
    if max_gap <= 0:
        return out
    for name in COCO_KEYPOINTS:
        seq = [(r["frame"], r["keypoints"][name] if r.get("keypoints") else
                {"status": "not_observed", "px": None}) for r in rows]
        det = [(f, k["px"]) for f, k in seq if k["status"] == "detected"]
        frames_with = {f: k for f, k in seq}
        for (fa, pa), (fb, pb) in zip(det, det[1:]):
            if fb - fa <= 1 or fb - fa - 1 > max_gap:
                continue
            for f, k in seq:
                if fa < f < fb and k["status"] != "detected":
                    u = (f - fa) / (fb - fa)
                    x, y = pa[0] + (pb[0] - pa[0]) * u, pa[1] + (pb[1] - pa[1]) * u
                    out.append({"frame": f, "keypoint": name, "status": "interpolated", "from_frames": [fa, fb],
                                "px": [round(x, 3), round(y, 3)], "norm": norm_point(x, y, w, h),
                                "replaces_status": frames_with[f]["status"]})
    out.sort(key=lambda r: (r["frame"], COCO_KEYPOINTS.index(r["keypoint"])))
    return out


# ---------------------------------------------------------------- the observations document

REQUIRED = ("schema", "task_id", "run_id", "created_at", "pipeline_version", "source", "request", "config",
            "models", "cache", "coordinates", "frames", "detections", "tracks", "events", "camera", "uncertainty",
            "errors", "provenance")


def validate(doc) -> list[str]:
    """Structural and consistency problems of a `yb.video-observations/1` document; empty = valid."""
    if not isinstance(doc, dict):
        return ["document is not an object"]
    p = [f"missing {k}" for k in REQUIRED if k not in doc]
    if p:
        return p
    if doc["schema"] != SCHEMA:
        p.append(f"schema {doc['schema']!r} is not {SCHEMA}")
    src = doc["source"]
    w, h, n = src.get("width"), src.get("height"), src.get("frame_count")
    if not (type(w) is int and type(h) is int and w > 0 and h > 0 and type(n) is int and n > 0):
        return p + ["source width/height/frame_count missing"]
    if not (isinstance(src.get("sha256"), str) and len(src["sha256"]) == 64):
        p.append("source.sha256 missing")
    fps = src.get("fps") or {}
    if not (type(fps.get("num")) is int and type(fps.get("den")) is int and fps["num"] > 0 and fps["den"] > 0):
        p.append("source.fps num/den missing")
    for role in ("detector", "pose"):
        m = (doc["models"] or {}).get(role) or {}
        if m.get("provider") not in ("mock_detector", "mock_pose") and not (
                isinstance(m.get("weights_sha256"), str) and len(m["weights_sha256"]) == 64):
            p.append(f"models.{role}.weights_sha256 missing")
    frames = doc["frames"]
    idx = [f.get("frame") for f in frames]
    if idx != sorted(set(idx)) or any(type(i) is not int or not 0 <= i < n for i in idx):
        p.append("frames must be unique, increasing source indices inside the clip")
    analysed = {f["frame"] for f in frames if f.get("status") == "analyzed"}
    prev_t = None
    for f in frames:
        t = f.get("time_s")
        if not isinstance(t, (int, float)) or (prev_t is not None and t <= prev_t):
            p.append(f"frame {f.get('frame')}: time_s missing or not increasing")
        prev_t = t if isinstance(t, (int, float)) else prev_t
        if f.get("status") not in ("analyzed", "failed"):
            p.append(f"frame {f.get('frame')}: status {f.get('status')!r}")
    det_ids = set()
    for d in doc["detections"]:
        if d.get("frame") not in analysed:
            p.append(f"detection {d.get('id')}: frame not analysed")
        if d.get("id") in det_ids:
            p.append(f"detection {d.get('id')}: duplicate id")
        det_ids.add(d.get("id"))
        if not _box_ok(d.get("box_px"), w, h):
            p.append(f"detection {d.get('id')}: bad box")
        elif d.get("box_norm") != norm_box(d["box_px"], w, h):
            p.append(f"detection {d.get('id')}: normalised box does not match the pixel box")
        seg = d.get("segmentation")
        if seg is not None and not (isinstance(seg.get("file"), str) and isinstance(seg.get("mask_sha256"), str)):
            p.append(f"detection {d.get('id')}: bad segmentation reference")
    seen_tracks = set()
    for t in doc["tracks"]:
        tid = t.get("track_id")
        if tid in seen_tracks:
            p.append(f"track {tid}: duplicate")
        seen_tracks.add(tid)
        if t.get("temporary") is not True:
            p.append(f"track {tid}: must be marked temporary (not an identity)")
        rows = t.get("observations") or []
        frs = [r.get("frame") for r in rows]
        if frs != sorted(set(frs)) or not rows:
            p.append(f"track {tid}: observation frames must be unique and increasing")
            continue
        for r in rows:
            if r.get("visibility") not in VISIBILITY:
                p.append(f"track {tid} frame {r.get('frame')}: visibility {r.get('visibility')!r}")
            if r.get("predicted") is False and r.get("detection") not in det_ids:
                p.append(f"track {tid} frame {r.get('frame')}: unknown detection {r.get('detection')!r}")
            if r.get("predicted") is True and (r.get("detection") is not None or r.get("visibility") != "not_observed"):
                p.append(f"track {tid} frame {r.get('frame')}: a predicted row cannot carry a detection")
            kps = r.get("keypoints")
            if kps is not None:
                if set(kps) != set(COCO_KEYPOINTS):
                    p.append(f"track {tid} frame {r.get('frame')}: keypoint names")
                    continue
                for name, k in kps.items():
                    if k.get("status") not in KEYPOINT_STATUSES:
                        p.append(f"track {tid} frame {r['frame']} {name}: status {k.get('status')!r}")
                    elif k["status"] == "unavailable" and k.get("px") is not None:
                        p.append(f"track {tid} frame {r['frame']} {name}: unavailable keypoint has coordinates")
                    elif k["status"] != "unavailable" and (k.get("px") is None or
                                                           k.get("norm") != norm_point(k["px"][0], k["px"][1], w, h)):
                        p.append(f"track {tid} frame {r['frame']} {name}: coordinates missing or inconsistent")
                    if r.get("predicted") and k.get("status") != "unavailable":
                        p.append(f"track {tid} frame {r['frame']} {name}: keypoints on a predicted row")
        for ip in t.get("interpolated_keypoints") or []:
            if ip.get("status") != "interpolated" or ip.get("frame") not in frs:
                p.append(f"track {tid}: bad interpolated keypoint at {ip.get('frame')}")
            else:
                row = rows[frs.index(ip["frame"])]
                if (row.get("keypoints") or {}).get(ip.get("keypoint"), {}).get("status") == "detected":
                    p.append(f"track {tid} frame {ip['frame']}: interpolation over a detected keypoint")
    for e in doc["events"]:
        ids = [e["track_id"]] if "track_id" in e else e.get("track_ids", [])
        if any(i not in seen_tracks for i in ids):
            p.append(f"event {e.get('event')} at {e.get('frame')}: unknown track")
    if doc.get("segments") is not None:          # (v0.7 R3) optional; a document without it is one segment
        from . import shots
        p.extend(shots.block_problems(doc))
    return p
