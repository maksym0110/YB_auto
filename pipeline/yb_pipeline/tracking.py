"""Person tracking over per-frame detections (v0.4). Pure Python, deterministic.

Method (documented in docs/PIPELINE_v0.4_SCHEMAS.md §5):
- Each track keeps its last observed box and a per-frame box velocity (exponentially smoothed); its expected box in
  a later frame is the constant-velocity prediction.
- Association per sampled frame is two-stage, as in ByteTrack: first the high-confidence detections
  (score >= det_min_score) against all live tracks, then the low-confidence detections (det_low_score <= score <
  det_min_score) against the tracks still unmatched. Both stages use an optimal assignment (Hungarian) on IoU between
  predicted track boxes and detection boxes; pairs below `iou_gate` are never matched.
- Low-confidence detections never start a track. A new track is tentative until it has `min_hits` matched frames;
  tentative tracks that never confirm are reported as discarded, not as people.
- A track that has not been matched for more than `max_gap` source frames ends; a later detection starts a new
  track. Re-acquisition inside the gap keeps the ID and is reported as an event.
- Track IDs (T001, ...) are temporary labels numbered by first appearance. They are NOT actor identities and not a
  verified mapping to Blender characters.
- (v0.7 R3) Shot segments: with `segments` given, the tracker starts again at every boundary. No track continues
  from one segment into the next, whatever the boxes look like, and re-acquisition never reaches across a boundary.
  A segment with fewer analysed frames than `min_hits` (a one-frame shot) confirms a track on that many frames, so
  its people are tracks of length one instead of discarded tentative tracks. Every track carries its `segment`.
Visibility / occlusion are inferred from geometry only (box overlap, frame edges, missing detections), so they are
labelled as inferences. Nothing here invents a detection: frames without a matched detection carry the predicted box
flagged `predicted`, status `not_observed`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

INF = float("inf")


def iou(a, b) -> float:
    ix = min(a[2], b[2]) - max(a[0], b[0])
    iy = min(a[3], b[3]) - max(a[1], b[1])
    if ix <= 0 or iy <= 0:
        return 0.0
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def overlap_fraction(a, b) -> float:
    """Fraction of box a covered by box b."""
    ix = min(a[2], b[2]) - max(a[0], b[0])
    iy = min(a[3], b[3]) - max(a[1], b[1])
    if ix <= 0 or iy <= 0:
        return 0.0
    area = (a[2] - a[0]) * (a[3] - a[1])
    return ix * iy / area if area > 0 else 0.0


def hungarian(cost) -> list[tuple[int, int]]:
    """Minimum-cost assignment for a rectangular cost matrix (list of rows). Returns (row, col) pairs; every row is
    assigned when rows <= cols, otherwise every column. O(n^3), deterministic."""
    n_rows = len(cost)
    n_cols = len(cost[0]) if n_rows else 0
    if not n_rows or not n_cols:
        return []
    transpose = n_rows > n_cols
    if transpose:
        cost = [list(col) for col in zip(*cost)]
        n_rows, n_cols = n_cols, n_rows
    n, m = n_rows, n_cols
    u, v = [0.0] * (n + 1), [0.0] * (m + 1)
    p, way = [0] * (m + 1), [0] * (m + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [INF] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], INF, 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if not j0:
                break
    pairs = [(p[j] - 1, j - 1) for j in range(1, m + 1) if p[j]]
    if transpose:
        pairs = [(c, r) for r, c in pairs]
    return sorted(pairs)


def match_iou(boxes_a, boxes_b, gate: float) -> list[tuple[int, int, float]]:
    """Optimal IoU matching; returns (i, j, iou) with iou >= gate only."""
    if not boxes_a or not boxes_b:
        return []
    ious = [[iou(a, b) for b in boxes_b] for a in boxes_a]
    pairs = hungarian([[1.0 - x for x in row] for row in ious])
    return [(i, j, ious[i][j]) for i, j in pairs if ious[i][j] >= gate]


@dataclass
class _Track:
    key: int
    first: int
    last: int
    box: list
    vel: list = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    hits: int = 1
    obs: dict = field(default_factory=dict)          # frame -> {"det": id, "box", "score", "match_iou", "stage"}
    reacquired: list = field(default_factory=list)   # (frame, gap)
    segment: object = None                           # (v0.7 R3) the shot segment the track lives in

    def predict(self, frame: int):
        dt = frame - self.last
        return [b + v * dt for b, v in zip(self.box, self.vel)]

    def update(self, frame, box, alpha=0.5):
        dt = frame - self.last
        if dt > 0:
            inst = [(n - o) / dt for n, o in zip(box, self.box)]
            self.vel = [alpha * i + (1 - alpha) * v for i, v in zip(inst, self.vel)] if self.hits > 1 else inst
        self.box, self.last = list(box), frame
        self.hits += 1


def near_border(box, w, h, margin=0.01) -> list[str]:
    mx, my = w * margin, h * margin
    sides = []
    if box[0] <= mx:
        sides.append("left")
    if box[1] <= my:
        sides.append("top")
    if box[2] >= w - mx:
        sides.append("right")
    if box[3] >= h - my:
        sides.append("bottom")
    return sides


def track(frames, *, width: int, height: int, det_min_score: float, det_low_score: float, iou_gate: float,
          max_gap: int, min_hits: int, segments: list | None = None) -> dict:
    """frames: [{"frame": int, "detections": [{"id", "box", "score"}]}] sorted by frame (sampled frames only).
    `segments` (v0.7 R3): [{"id", "first_frame", "last_frame"}] in order; None or one segment = the whole clip.
    Returns {"tracks": [...], "assignments": {frame: {det_id: track_id}}, "discarded": [...], "events": [...]}."""
    order = [f["frame"] for f in frames]
    if order != sorted(set(order)):
        raise ValueError("frames must be strictly increasing")
    segs = list(segments or [])
    seg_of = {}
    if len(segs) > 1:
        for fr in frames:
            hit = [s for s in segs if s["first_frame"] <= fr["frame"] <= s["last_frame"]]
            if len(hit) != 1:
                raise ValueError(f"frame {fr['frame']} is not in exactly one segment")
            seg_of[fr["frame"]] = hit[0]["id"]
    seg_frames = {}
    for f in order:
        seg_frames[seg_of.get(f)] = seg_frames.get(seg_of.get(f), 0) + 1
    live: list[_Track] = []
    done: list[_Track] = []
    next_key = 0
    current = object()
    for fr in frames:
        n = fr["frame"]
        if seg_of.get(n) is not current:          # a shot boundary: every live track ends here
            if live:
                done.extend(live)
                live = []
            current = seg_of.get(n)
        dets = [d for d in fr["detections"] if d["score"] >= det_low_score]
        for t in [t for t in live if n - t.last > max_gap]:
            live.remove(t)
            done.append(t)
        preds = [t.predict(n) for t in live]
        high = [d for d in dets if d["score"] >= det_min_score]
        low = [d for d in dets if d["score"] < det_min_score]
        matched_t: set[int] = set()
        for stage, group in (("high", high), ("low", low)):
            idx_t = [i for i in range(len(live)) if i not in matched_t]
            for i, j, ov in match_iou([preds[i] for i in idx_t], [d["box"] for d in group], iou_gate):
                t, d = live[idx_t[i]], group[j]
                gap = n - t.last
                if gap > 1 and t.last in t.obs and not _consecutive(order, t.last, n):
                    t.reacquired.append((n, gap))
                t.update(n, d["box"])
                t.obs[n] = {"det": d["id"], "box": list(d["box"]), "score": d["score"], "match_iou": ov,
                            "stage": stage}
                matched_t.add(idx_t[i])
            if stage == "high":
                used = {live[i].obs[n]["det"] for i in matched_t}
                for d in group:
                    if d["id"] not in used:
                        t = _Track(key=next_key, first=n, last=n, box=list(d["box"]), hits=1, segment=current)
                        t.obs[n] = {"det": d["id"], "box": list(d["box"]), "score": d["score"], "match_iou": None,
                                    "stage": "new"}
                        next_key += 1
                        live.append(t)
                        matched_t.add(len(live) - 1)
                        preds.append(t.box)
    done.extend(live)

    def need(t):                                  # a short segment cannot ask for more hits than it has frames
        return min(min_hits, seg_frames.get(t.segment, len(order))) if seg_of else min_hits
    kept = sorted((t for t in done if t.hits >= need(t)), key=lambda t: (t.first, t.obs[t.first]["box"][0], t.key))
    discarded = sorted((t for t in done if t.hits < need(t)), key=lambda t: (t.first, t.key))
    names = {t.key: f"T{k + 1:03d}" for k, t in enumerate(kept)}
    out = _describe(kept, discarded, names, order, width, height, max_gap,
                    seg_order={s["id"]: [f for f in order if seg_of[f] == s["id"]] for s in segs} if seg_of else None)
    if seg_of:
        seg_by_name = {names[t.key]: t.segment for t in kept}
        for t in out["tracks"]:
            t["segment"] = seg_by_name[t["track_id"]]
    return out


def _consecutive(order, a, b) -> bool:
    """True when no sampled frame lies strictly between a and b (the track was not missed, just not sampled)."""
    ia, ib = order.index(a), order.index(b)
    return ib == ia + 1


def _describe(kept, discarded, names, order, w, h, max_gap, seg_order=None):
    """`seg_order` (v0.7 R3): {segment id: its analysed frames}; "first / last analysed frame" notes then refer to
    the track's own segment, not to the clip."""
    events = []
    by_frame: dict[int, dict] = {}
    for t in kept:
        for n, o in t.obs.items():
            by_frame.setdefault(n, {})[names[t.key]] = o["box"]
    tracks = []
    assignments: dict[int, dict] = {}
    for t in kept:
        tid = names[t.key]
        rows = []
        span = [n for n in order if t.first <= n <= t.last]
        last_obs = None
        for n in span:
            o = t.obs.get(n)
            others = {k: b for k, b in by_frame.get(n, {}).items() if k != tid}
            if o:
                box = o["box"]
                covered = sorted((k for k, b in others.items() if overlap_fraction(box, b) > 0.15))
                edges = near_border(box, w, h)
                occl = []
                if covered:
                    occl.append("overlaps:" + ",".join(covered))
                if edges:
                    occl.append("truncated:" + ",".join(edges))
                vis = "partially_occluded" if (covered or edges) else "visible"
                mi = o["match_iou"] if o["match_iou"] is not None else 1.0
                conf = o["score"] * mi * (0.75 if covered else 1.0)
                rows.append({"frame": n, "detection": o["det"], "box": [round(v, 3) for v in box], "predicted": False,
                             "detection_confidence": round(o["score"], 6), "association_iou":
                             None if o["match_iou"] is None else round(o["match_iou"], 4),
                             "association_stage": o["stage"], "tracking_confidence": round(conf, 4),
                             "visibility": vis, "occlusion": occl or ["none"]})
                assignments.setdefault(n, {})[o["det"]] = tid
                last_obs = (n, box)
            else:
                pb = _interp_box(t, n)
                covering = sorted(k for k, b in others.items() if overlap_fraction(pb, b) > 0.3)
                outside = pb[2] <= 0 or pb[0] >= w or pb[3] <= 0 or pb[1] >= h
                if outside:
                    reason = ["possibly_out_of_frame"]
                elif covering:
                    reason = ["possibly_occluded_by:" + ",".join(covering)]
                elif near_border(pb, w, h):
                    reason = ["possibly_leaving_frame"]
                else:
                    reason = ["missed_detection"]
                gap = n - (last_obs[0] if last_obs else t.first)
                rows.append({"frame": n, "detection": None, "box": [round(v, 3) for v in pb], "predicted": True,
                             "detection_confidence": None, "association_iou": None, "association_stage": None,
                             "tracking_confidence": round(max(0.0, 1.0 - gap / (max_gap + 1)) * 0.5, 4),
                             "visibility": "not_observed", "occlusion": reason})
        first_box = t.obs[t.first]["box"]
        last_box = t.obs[t.last]["box"]
        start_edges = near_border(first_box, w, h)
        end_edges = near_border(last_box, w, h)
        own = seg_order[t.segment] if seg_order else order
        where = " of the segment" if seg_order else ""
        events.append({"event": "track_start", "track_id": tid, "frame": t.first,
                       "note": ("entered at frame edge: " + ",".join(start_edges)) if start_edges and t.first != own[0]
                       else (f"present at the first analysed frame{where}" if t.first == own[0]
                             else "appeared inside the frame")})
        events.append({"event": "track_end", "track_id": tid, "frame": t.last,
                       "note": f"present at the last analysed frame{where}" if t.last == own[-1] else
                       ("left at frame edge: " + ",".join(end_edges)) if end_edges else
                       f"lost (no detection for more than {max_gap} frames or the analysis ended)"})
        for n, gap in t.reacquired:
            events.append({"event": "reacquired", "track_id": tid, "frame": n, "gap_frames": gap,
                           "note": "matched again after missed frames; identity continuity is an IoU inference"})
        observed = [r for r in rows if not r["predicted"]]
        tracks.append({"track_id": tid, "temporary": True, "first_frame": t.first, "last_frame": t.last,
                       "observed_frames": len(observed), "missing_frames": len(rows) - len(observed),
                       "mean_detection_confidence": round(sum(r["detection_confidence"] for r in observed)
                                                          / len(observed), 6),
                       "observations": rows})
    # identity-switch risk: two tracks overlapping strongly in a frame, or a re-acquisition next to another track
    for n in sorted(by_frame):
        ids = sorted(by_frame[n])
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                ov = iou(by_frame[n][a], by_frame[n][b])
                if ov > 0.3:
                    events.append({"event": "switch_risk", "track_ids": [a, b], "frame": n, "iou": round(ov, 4),
                                   "note": "boxes overlap strongly; the IDs may swap here"})
    for t in kept:
        tid = names[t.key]
        for n, _gap in t.reacquired:
            near = [k for k, b in by_frame.get(n, {}).items() if k != tid and iou(t.obs[n]["box"], b) > 0.1]
            if near:
                events.append({"event": "switch_risk", "track_ids": sorted([tid] + near), "frame": n,
                               "note": "re-acquired next to another track"})
    events.sort(key=lambda e: (e["frame"], e["event"], e.get("track_id") or ",".join(e.get("track_ids", []))))
    disc = [{"first_frame": t.first, "last_frame": t.last, "hits": t.hits,
             "detections": [t.obs[n]["det"] for n in sorted(t.obs)]} for t in discarded]
    return {"tracks": tracks, "assignments": assignments, "discarded": disc, "events": events}


def _interp_box(t: _Track, n: int):
    """Box for an unobserved frame inside the track span: linear between the surrounding observations."""
    before = max(k for k in t.obs if k < n)
    after = min(k for k in t.obs if k > n)
    a, b = t.obs[before]["box"], t.obs[after]["box"]
    u = (n - before) / (after - before)
    return [x + (y - x) * u for x, y in zip(a, b)]
