"""Pipeline v0.5.1: compare two sets of vision results (typically CPU vs CUDA) — standard library only.

Inputs are worker frame records (`yb.vision-frame/1`: detections with RLE masks, poses with 17 keypoints) or two
observation documents (`yb.video-observations/1`, for the track level). Nothing is tuned here: the same detections
the models produced are compared, at the thresholds the pipeline already uses.

Detections and poses of the two sides are matched per frame by box IoU (greedy, highest IoU first, IoU >= 0.5).
Reported: counts per side (all, and at the high-confidence threshold), unmatched instances with their scores, box
coordinate differences (px), score differences, silhouette mask IoU (exact, from the RLEs), keypoint distances (px),
keypoint score (logit) differences, and agreement of the detected / low-confidence keypoint status.
"""
from __future__ import annotations

import math


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def rle_runs(rle: dict) -> list[tuple[int, int]]:
    """Foreground runs [start, end) of a yb-rle-rowmajor/1 mask."""
    out, pos = [], 0
    for k, n in enumerate(rle["counts"]):
        if k % 2 and n:
            out.append((pos, pos + n))
        pos += n
    return out


def rle_iou(a: dict, b: dict) -> float:
    if a["size"] != b["size"]:
        raise ValueError("mask sizes differ")
    ra, rb = rle_runs(a), rle_runs(b)
    area_a = sum(e - s for s, e in ra)
    area_b = sum(e - s for s, e in rb)
    i = j = inter = 0
    while i < len(ra) and j < len(rb):
        s = max(ra[i][0], rb[j][0])
        e = min(ra[i][1], rb[j][1])
        if e > s:
            inter += e - s
        if ra[i][1] < rb[j][1]:
            i += 1
        else:
            j += 1
    union = area_a + area_b - inter
    return inter / union if union else 1.0


def match(items_a: list, items_b: list, min_iou: float = 0.5) -> list[tuple[int, int, float]]:
    pairs = sorted(((_iou(x["box"], y["box"]), i, j) for i, x in enumerate(items_a) for j, y in enumerate(items_b)),
                   reverse=True)
    used_a, used_b, out = set(), set(), []
    for ov, i, j in pairs:
        if ov < min_iou:
            break
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        out.append((i, j, ov))
    return out


def _stats(vals: list[float]) -> dict | None:
    if not vals:
        return None
    s = sorted(vals)
    p95 = s[min(len(s) - 1, int(math.ceil(0.95 * len(s))) - 1)]
    return {"n": len(s), "mean": round(sum(s) / len(s), 6), "median": round(s[len(s) // 2], 6),
            "p95": round(p95, 6), "max": round(s[-1], 6), "min": round(s[0], 6)}


def compare_frames(recs_a: dict, recs_b: dict, *, high_score: float = 0.5, pose_min_score: float = 0.5,
                   keypoint_min_score: float = 2.0) -> dict:
    """Compare worker frame records {frame: record} of side A (reference, e.g. CPU) and side B (e.g. CUDA)."""
    frames = sorted(set(recs_a) & set(recs_b))
    box_d, score_d, mask_iou, kp_d, kps_d = [], [], [], [], []
    match_iou = []
    status_same = status_all = 0
    unmatched = []
    counts = {"a_all": 0, "b_all": 0, "a_high": 0, "b_high": 0, "frames_count_differs_all": 0,
              "frames_count_differs_high": 0, "a_poses": 0, "b_poses": 0}
    per_frame = []
    for n in frames:
        da, db = recs_a[n]["detections"], recs_b[n]["detections"]
        ha = [d for d in da if d["score"] >= high_score]
        hb = [d for d in db if d["score"] >= high_score]
        counts["a_all"] += len(da)
        counts["b_all"] += len(db)
        counts["a_high"] += len(ha)
        counts["b_high"] += len(hb)
        counts["frames_count_differs_all"] += len(da) != len(db)
        counts["frames_count_differs_high"] += len(ha) != len(hb)
        pairs = match(da, db)
        fm = []
        for i, j, ov in pairs:
            match_iou.append(ov)
            box_d.extend(abs(x - y) for x, y in zip(da[i]["box"], db[j]["box"]))
            score_d.append(abs(da[i]["score"] - db[j]["score"]))
            if "mask" in da[i] and "mask" in db[j]:
                mi = rle_iou(da[i]["mask"], db[j]["mask"])
                mask_iou.append(mi)
                fm.append(round(mi, 4))
        ma, mb = {i for i, _, _ in pairs}, {j for _, j, _ in pairs}
        for i, d in enumerate(da):
            if i not in ma:
                unmatched.append({"frame": n, "side": "a", "score": d["score"], "box": d["box"]})
        for j, d in enumerate(db):
            if j not in mb:
                unmatched.append({"frame": n, "side": "b", "score": d["score"], "box": d["box"]})
        pa = [p for p in recs_a[n]["poses"] if p["score"] >= pose_min_score]
        pb = [p for p in recs_b[n]["poses"] if p["score"] >= pose_min_score]
        counts["a_poses"] += len(pa)
        counts["b_poses"] += len(pb)
        for i, j, _ in match(pa, pb):
            for (xa, ya), (xb, yb), sa, sb in zip(pa[i]["keypoints"], pb[j]["keypoints"], pa[i]["keypoint_scores"],
                                                   pb[j]["keypoint_scores"]):
                kp_d.append(math.hypot(xa - xb, ya - yb))
                kps_d.append(abs(sa - sb))
                status_all += 1
                status_same += (sa >= keypoint_min_score) == (sb >= keypoint_min_score)
        per_frame.append({"frame": n, "a": len(da), "b": len(db), "a_high": len(ha), "b_high": len(hb),
                          "mask_iou": fm})
    return {"frames": len(frames), "frames_only_a": sorted(set(recs_a) - set(recs_b)),
            "frames_only_b": sorted(set(recs_b) - set(recs_a)), "counts": counts,
            "matched_detections": len(match_iou), "match_box_iou": _stats(match_iou),
            "box_abs_diff_px": _stats(box_d), "score_abs_diff": _stats(score_d), "mask_iou": _stats(mask_iou),
            "keypoint_dist_px": _stats(kp_d), "keypoint_score_abs_diff": _stats(kps_d),
            "keypoint_status_agreement": round(status_same / status_all, 6) if status_all else None,
            "unmatched": unmatched, "unmatched_high": [u for u in unmatched if u["score"] >= high_score],
            "per_frame": per_frame,
            "thresholds": {"match_iou": 0.5, "high_score": high_score, "pose_min_score": pose_min_score,
                           "keypoint_min_score": keypoint_min_score}}


def compare_tracks(doc_a: dict, doc_b: dict) -> dict:
    """Track-level comparison of two observation documents of the same frames (IDs are matched by box overlap)."""
    def rows(doc):
        return {t["track_id"]: {r["frame"]: r for r in t["observations"] if not r.get("predicted")}
                for t in doc["tracks"]}
    ta, tb = rows(doc_a), rows(doc_b)
    pairs = []
    for ia, ra in ta.items():
        for ib, rb in tb.items():
            common = set(ra) & set(rb)
            if not common:
                continue
            ov = [_iou(ra[f]["box_px"], rb[f]["box_px"]) for f in common]
            pairs.append((sum(o >= 0.5 for o in ov), ia, ib, sum(ov) / len(ov)))
    pairs.sort(reverse=True)
    used_a, used_b, mapping = set(), set(), []
    for n, ia, ib, mean_ov in pairs:
        if n == 0 or ia in used_a or ib in used_b:
            continue
        used_a.add(ia)
        used_b.add(ib)
        mapping.append({"a": ia, "b": ib, "frames_both": n, "mean_box_iou": round(mean_ov, 4),
                        "a_frames": len(ta[ia]), "b_frames": len(tb[ib])})

    def summary(doc):
        return [{"track_id": t["track_id"], "frames": [t["first_frame"], t["last_frame"]],
                 "observed": t["observed_frames"], "missing": t["missing_frames"]} for t in doc["tracks"]]
    ua = doc_a.get("uncertainty", {})
    ub = doc_b.get("uncertainty", {})
    return {"tracks_a": summary(doc_a), "tracks_b": summary(doc_b), "matched": mapping,
            "unmatched_a": sorted(set(ta) - used_a), "unmatched_b": sorted(set(tb) - used_b),
            "events_a": len(doc_a.get("events", [])), "events_b": len(doc_b.get("events", [])),
            "keypoint_status_counts": {"a": ua.get("keypoint_status_counts"), "b": ub.get("keypoint_status_counts")},
            "switch_risk_frames": {"a": ua.get("switch_risk_frames"), "b": ub.get("switch_risk_frames")},
            "untracked_detections": {"a": ua.get("untracked_detections"), "b": ub.get("untracked_detections")},
            "frames_failed": {"a": ua.get("frames_failed"), "b": ub.get("frames_failed")}}
