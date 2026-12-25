"""(v0.6) Consistent measurements of reconstruction records, for comparing candidates (including v0.5 records).

Everything is RECOMPUTED from a record's stored poses, camera and constraints with one method, so records made by
different solver versions are measured the same way. Kinds of figures, never mixed:

  proxy      the solver's own silhouette proxy (rasterised boxes); copied from the record, labelled `proxy`
  measured   keypoint reprojection against the observations, pose plausibility, temporal continuity, joint-limit
             saturation, contact violations - computed here from the stored solution
  rendered   Blender ID-render silhouettes (recondiag / `yb reconstruct diagnose`), stored separately
  official   the packing kit's QC - never produced or implied here

Ranking (`rank`): candidates are ordered by plausibility first (fraction of implausible frames, then questionable
frames, each rounded to 0.05 so noise does not decide), then by the median reprojection error of RELIABLE VISIBLE
keypoints, then by temporal discontinuity. It is a recommendation; selection is a separate, recorded act.
"""
from __future__ import annotations

import math

from . import kinematics as K
from . import posefit as PF
from . import poseprior as PP
from . import reconreliab as RL
from . import reconschema as RS
from .observations import COCO_KEYPOINTS
from .projection import Camera, Raster

LIMIT_EPS_DEG = 0.5
REGION_OF = {kp: r for r, kps in RL.REGIONS.items() for kp in kps}


def _x(d):
    return PF.from_pose((d["root_xy"][0], d["root_xy"][1]), d["root_yaw_deg"], d["parts"], d["torso_z"])


def _stats(v):
    if not v:
        return {"n": 0, "mean": None, "median": None, "p90": None, "max": None}
    s = sorted(v)
    return {"n": len(v), "mean": round(sum(v) / len(v), 3), "median": round(s[len(s) // 2], 3),
            "p90": round(s[int(0.9 * (len(s) - 1))], 3), "max": round(s[-1], 3)}


def _seat(ch, floor):
    st = ch.get("seat")
    if not st or not st.get("height"):
        return None
    return {"height": st["height"]["value"] - floor,
            "location": st["location"]["value"] if st.get("location") else None,
            "orientation_deg": st["orientation_deg"]["value"] if st.get("orientation_deg") else None}


def record_metrics(record: dict, constraints: dict, observations: dict, spec: dict, masks=None) -> dict:
    """Per-character measurements of one VALID record. `constraints` = the record's stored constraints, validated.
    "Reliable visible" keypoints follow the CURRENT reliability definition (v0.6.1 evidence cues, with `masks` when
    given) for every record, whatever solver made it, so records are measured the same way."""
    res = record["solver_result"]
    w, h = observations["source"]["width"], observations["source"]["height"]
    raster = Raster(w, h)
    sw = record["camera_assumptions"]["sensor_width"]["value"]
    cams = {c["frame"]: Camera(tuple(c["location"]), tuple(c["rotation_deg"]), c["lens"], sw)
            for c in res["camera"]["per_frame"]}
    floor = res["floor_z"]
    tracks = {t["track_id"]: t for t in observations["tracks"]}
    out = {"record": record["id"], "solver_version": record["inputs"].get("solver_version"),
           "profile": (record.get("config") or {}).get("profile", "v0.5"), "characters": {}}
    for ch in res["characters"]:
        root = ch["character"]
        cc = constraints["characters"][root]
        posture = cc["posture"]["value"]
        model = K.model_for(spec, ch)
        seat = _seat(cc, floor)
        lo, hi = PF.bounds(cc["limits"], posture, model, seat)
        track = tracks[ch["track_id"]]
        rel = RL.assess_track(track, observations, character=cc, posture=posture, masks=masks)
        relf = {fr["frame"]: fr for fr in rel["frames"]}
        rows = {r["frame"]: r for r in track["observations"]}
        per = {d["frame"]: d for d in ch["per_frame"]}
        frames = sorted(per)
        kp_all, kp_rel, by_region, pl_docs, steps, sat_frames, sat_params = [], [], {}, [], [], 0, {}
        frame_err = {}
        prev = None
        for f in frames:
            x = _x(per[f]["x"])
            pl = PP.assess(x, model, lo, hi, posture=posture, floor_z=floor,
                           seat_height=seat["height"] if seat else None)
            pl_docs.append({"frame": f, "plausibility": pl})
            near = [PF.NAMES[i] for i in range(3, PF.N) if lo[i] < hi[i] and
                    (x[i] - lo[i] <= LIMIT_EPS_DEG * (0.01 if i == 3 else 1) or
                     hi[i] - x[i] <= LIMIT_EPS_DEG * (0.01 if i == 3 else 1))]
            if near:
                sat_frames += 1
                for n in near:
                    sat_params[n] = sat_params.get(n, 0) + 1
            if prev is not None:
                steps.append(max(abs(x[i] - prev[i]) for i in range(4, PF.N)))
            prev = x
            row = rows.get(f)
            if not row or row.get("predicted") or f not in cams:
                continue
            prob = PF.FrameProblem(model, cams[f], raster, keypoints={}, scale_px=100, solver=record["config"],
                                   posture=posture, floor_z=floor)
            lm2d, _ = prob.landmarks_2d(x)
            errs = []
            for kn in COCO_KEYPOINTS:
                k = (row.get("keypoints") or {}).get(kn)
                if not k or k.get("status") != "detected" or not k.get("px") or kn not in lm2d or lm2d[kn][2] <= 0:
                    continue
                e = math.hypot(lm2d[kn][0] - k["px"][0], lm2d[kn][1] - k["px"][1])
                kp_all.append(e)
                state = ((relf.get(f) or {}).get("keypoints") or {}).get(kn, {}).get("state")
                if state == "visible":
                    kp_rel.append(e)
                    errs.append(e)
                    by_region.setdefault(REGION_OF.get(kn, "other"), []).append(e)
            if errs:
                frame_err[f] = sum(errs) / len(errs)
        seq = PP.sequence_summary(pl_docs)
        n = max(len(frames), 1)
        labels = seq.get("labels", {})
        regions = {r: _stats(v) for r, v in by_region.items()}
        worst_parts = sorted(((r, s["median"]) for r, s in regions.items() if s["median"] is not None),
                             key=lambda t: -t[1])[:3]
        worst_err = sorted(frame_err.items(), key=lambda t: -t[1])[:5]
        summ = ch.get("summary") or {}
        out["characters"][root] = {
            "frames": len(frames), "posture": posture, "template": ch.get("template"),
            "keypoint_error_px": {"kind": "measured", "detected_all": _stats(kp_all),
                                  "reliable_visible": _stats(kp_rel), "by_region_reliable": regions},
            "silhouette_proxy_iou_mean": {"kind": "proxy", "value": summ.get("silhouette_iou_mean"),
                                          "note": "solver proxy; v0.6 excludes hidden/inferred parts, v0.5 does not"},
            "plausibility": {"kind": "measured", "mean_score": seq.get("mean_score"),
                             "implausible_fraction": round(labels.get("implausible", 0) / n, 3),
                             "questionable_fraction": round(labels.get("questionable", 0) / n, 3),
                             "labels": labels, "issue_frames": seq.get("issue_frames", {}),
                             "worst_frames": seq.get("worst_frames", [])},
            "temporal": {"kind": "measured", "max_angle_step_deg": _stats(steps)},
            "joint_limit_saturation": {"kind": "measured", "frames": sat_frames,
                                       "fraction": round(sat_frames / n, 3),
                                       "parameters": dict(sorted(sat_params.items(), key=lambda t: -t[1])[:8])},
            "contact_violation_frames": {"kind": "measured",
                                         "value": seq.get("issue_frames", {}).get("contact", 0)},
            "worst_frames_keypoint_error": [{"frame": f, "error_px": round(e, 2)} for f, e in worst_err],
            "worst_body_regions": [{"region": r, "median_px": m} for r, m in worst_parts],
            "reliability": rel["summary"],
            "assumed_inputs": len([x for x in RS.assumptions(constraints)
                                   if str(x.get("where", "")).startswith(f"characters.{root}.")]),
            "facing": _facing_summary(ch, per),
        }
    return out


def _facing_summary(ch, per):
    """Circular mean root yaw (deg) and the first key frame's orientation search outcome."""
    ys = [math.radians(per[f]["x"]["root_yaw_deg"]) for f in per]
    mean = math.degrees(math.atan2(sum(math.sin(y) for y in ys), sum(math.cos(y) for y in ys))) if ys else None
    h = next((h for h in ch.get("hypotheses") or [] if h.get("kind") == "facing"), {})
    return {"kind": "measured", "circular_mean_yaw_deg": round(mean, 2) if mean is not None else None,
            "search": h.get("search", "legacy"), "ambiguous": h.get("ambiguous"),
            "distinct_solutions": h.get("distinct_solutions"), "second_best_ratio": h.get("second_best_ratio"),
            "alternatives": [a.get("yaw") for a in h.get("alternatives") or []]}


def rank_key(m: dict):
    """Sort key of one record's metrics (lower is better); see the module docstring."""
    chars = list(m["characters"].values())
    if not chars:
        return (1.0, 1.0, 1e9, 1e9)
    imp = max(c["plausibility"]["implausible_fraction"] for c in chars)
    que = max(c["plausibility"]["questionable_fraction"] for c in chars)
    kps = [c["keypoint_error_px"]["reliable_visible"]["median"] for c in chars]
    kp = max(k for k in kps if k is not None) if any(k is not None for k in kps) else 1e9
    tp = [c["temporal"]["max_angle_step_deg"]["p90"] for c in chars]
    tmp = max(t for t in tp if t is not None) if any(t is not None for t in tp) else 0.0
    return (round(imp * 20) / 20, round(que * 20) / 20, round(kp, 1), round(tmp, 1))


def rank(metrics: list) -> list:
    """[(record id, key)] best first."""
    return sorted(((m["record"], rank_key(m)) for m in metrics), key=lambda t: t[1])


RANK_RULE = ("plausibility first (implausible-frame fraction, then questionable-frame fraction, worst character, "
             "rounded to 0.05), then median reprojection error of reliable visible keypoints (px), then the p90 "
             "frame-to-frame joint-angle step (deg). Not the official QC score.")


# ---------------------------------------------------------------- (v0.6.1) balanced candidate assessment
#
# Every character is compared separately on separate criteria, each with a noise tolerance (abs, relative). A
# candidate is RECOMMENDED only if it passes the visible-alignment safeguards against every baseline and is no worse
# than every other eligible candidate on every criterion of every character (ties keep the baseline). Otherwise the
# trade-offs are reported and human review is requested. Not the official QC score.

CRITERIA = (
    # name, direction, abs tolerance, relative tolerance, what
    ("implausible_fraction", "lower", 0.05, 0.0, "fraction of implausible frames (measured)"),
    ("questionable_fraction", "lower", 0.05, 0.0, "fraction of questionable frames (measured)"),
    ("keypoint_median_px", "lower", 1.0, 0.05, "median error of reliable visible keypoints (measured)"),
    ("keypoint_p90_px", "lower", 3.0, 0.05, "p90 error of reliable visible keypoints (measured)"),
    ("silhouette_iou", "higher", 0.01, 0.0, "visible-region silhouette IoU (rendered when available)"),
    ("temporal_p90_deg", "lower", 1.0, 0.05, "p90 frame-to-frame joint-angle step (measured)"),
    ("limit_saturation_fraction", "lower", 0.05, 0.0, "frames with a joint at its limit (measured)"),
    ("contact_violation_frames", "lower", 1.0, 0.0, "frames with a contact violation (measured)"),
    ("assumed_inputs", "lower", 0.0, 0.0, "unconfirmed inputs the inferred parts rest on (constraints)"),
)
SAFEGUARDS = {"keypoint_median_px": (2.0, 0.10), "keypoint_p90_px": (5.0, 0.15), "silhouette_iou": (0.03, 0.0)}
ASSESS_RULE = ("per character and criterion with noise tolerances; a candidate is recommended only if it passes the "
               "visible-alignment safeguards (keypoint median +2 px/10 %, p90 +5 px/15 %, silhouette IoU -0.03 against "
               "every baseline) and is no worse than every other eligible candidate on every criterion of every "
               "character; otherwise the trade-offs are listed and human review is requested. Not the official QC "
               "score.")


def _get(d, *path):
    for p in path:
        if not isinstance(d, dict) or d.get(p) is None:
            return None
        d = d[p]
    return d


def criteria_values(m: dict, rendered: dict | None = None, use_proxy: bool = True) -> dict:
    """{character: {criterion: value or None, '_silhouette_kind': ...}} of one record's metrics."""
    out = {}
    for root, c in m["characters"].items():
        sil, kind = None, None
        if rendered is not None:
            sil, kind = (rendered.get(root), "rendered") if rendered.get(root) is not None else (None, None)
        elif use_proxy:
            sil, kind = _get(c, "silhouette_proxy_iou_mean", "value"), "proxy"
        out[root] = {
            "implausible_fraction": _get(c, "plausibility", "implausible_fraction"),
            "questionable_fraction": _get(c, "plausibility", "questionable_fraction"),
            "keypoint_median_px": _get(c, "keypoint_error_px", "reliable_visible", "median"),
            "keypoint_p90_px": _get(c, "keypoint_error_px", "reliable_visible", "p90"),
            "silhouette_iou": sil,
            "temporal_p90_deg": _get(c, "temporal", "max_angle_step_deg", "p90"),
            "limit_saturation_fraction": _get(c, "joint_limit_saturation", "fraction"),
            "contact_violation_frames": _get(c, "contact_violation_frames", "value"),
            "assumed_inputs": _get(c, "assumed_inputs"),
            "_silhouette_kind": kind}
    return out


def _cmp(name, a, b):
    """+1 a better than b, -1 worse, 0 within tolerance / not comparable."""
    if a is None or b is None:
        return 0
    _, direction, at, rt, _ = next(c for c in CRITERIA if c[0] == name)
    tol = max(at, rt * abs(b))
    d = (b - a) if direction == "lower" else (a - b)
    return 1 if d > tol + 1e-12 else -1 if d < -tol - 1e-12 else 0


def compare_pair(va: dict, vb: dict) -> dict:
    """{character: {criterion: +1/0/-1}} of candidate a against b (characters present in both)."""
    return {root: {c[0]: _cmp(c[0], va[root].get(c[0]), vb[root].get(c[0])) for c in CRITERIA}
            for root in va if root in vb}


def safeguard_failures(va: dict, vb: dict, against: str) -> list:
    out = []
    for root in va:
        if root not in vb:
            continue
        for name, (at, rt) in SAFEGUARDS.items():
            a, b = va[root].get(name), vb[root].get(name)
            if a is None or b is None:
                continue
            worse = (a - b) if name != "silhouette_iou" else (b - a)
            if worse > max(at, rt * abs(b)):
                out.append({"character": root, "criterion": name, "value": a, "baseline": b, "against": against,
                            "deterioration": round(worse, 3)})
    return out


def assess_candidates(metrics: list, baselines: list, *, rendered: dict | None = None) -> dict:
    """Balanced assessment of measured records. `baselines`: record ids that are references (the session baseline,
    the v0.5 / v0.6.0 profile baselines). `rendered`: {record: {character: rendered IoU}} measured on the SAME frames
    for every record, or None (then the solver proxy is used only if every record has the same profile family)."""
    ids = [m["record"] for m in metrics]
    use_rendered = rendered is not None and all(r in rendered for r in ids)
    profiles = {m.get("profile") for m in metrics}
    use_proxy = not use_rendered and len({("v0.5" if p == "v0.5" else "v0.6") for p in profiles}) <= 1
    vals = {m["record"]: criteria_values(m, rendered.get(m["record"]) if use_rendered else None, use_proxy)
            for m in metrics}
    sil_note = ("rendered IoU (same frames for every record)" if use_rendered else
                "solver proxy IoU (same profile family)" if use_proxy else
                "not used: no rendered IoU for every record and the proxy differs between v0.5 and v0.6 profiles")
    blocked = {}
    for rid in ids:
        fails = []
        for b in baselines:
            if b != rid and b in vals:
                fails += safeguard_failures(vals[rid], vals[b], b)
        if fails:
            blocked[rid] = fails
    eligible = [r for r in ids if r not in blocked]
    pair = {(a, b): compare_pair(vals[a], vals[b]) for a in ids for b in ids if a != b}

    def no_worse(a, b):
        return all(v >= 0 for ch in pair[(a, b)].values() for v in ch.values())

    def better_somewhere(a, b):
        return any(v > 0 for ch in pair[(a, b)].values() for v in ch.values())

    def dominates(a, b):
        return no_worse(a, b) and better_somewhere(a, b)
    front = [a for a in eligible if not any(dominates(b, a) for b in ids if b != a)]
    winners = [a for a in eligible if all(no_worse(a, b) for b in eligible if b != a)]
    recommended, decision = None, "human_review_required"
    if winners:
        base_w = [w for w in winners if w in baselines]
        recommended = base_w[0] if base_w else winners[0]
        decision = ("keep_baseline" if recommended in baselines and not any(
            dominates(recommended, b) for b in eligible if b != recommended) else "recommended")
    tradeoffs = []
    if recommended is None:
        for a in front:
            for b in front:
                if a < b:
                    t = {"a": a, "b": b, "a_better": {}, "b_better": {}}
                    for root, cr in pair[(a, b)].items():
                        for k, v in cr.items():
                            if v > 0:
                                t["a_better"].setdefault(root, []).append(k)
                            elif v < 0:
                                t["b_better"].setdefault(root, []).append(k)
                    tradeoffs.append(t)
    per_char = {}
    for root in sorted({r for v in vals.values() for r in v}):
        per_char[root] = {}
        for c in CRITERIA:
            vs = {rid: vals[rid][root][c[0]] for rid in ids if root in vals[rid]}
            known = {k: v for k, v in vs.items() if v is not None}
            best = (min if c[1] == "lower" else max)(known.values()) if known else None
            per_char[root][c[0]] = {"values": vs, "best": best}
    return {"rule": ASSESS_RULE, "criteria": [{"name": c[0], "better": c[1], "abs_tol": c[2], "rel_tol": c[3],
                                               "what": c[4]} for c in CRITERIA],
            "silhouette": sil_note, "baselines": [b for b in baselines if b in vals], "values": vals,
            "per_character": per_char, "blocked": blocked, "eligible": eligible, "pareto_front": front,
            "decision": decision, "recommended": recommended, "tradeoffs": tradeoffs,
            "note": ("recommendation only; `yb reconstruct select` is a separate, recorded act" if recommended else
                     "no candidate is at least as good as every alternative on every criterion of every character: "
                     "review the trade-offs and the diagnostics, then `yb reconstruct select` one (or none)")}
