"""(v0.6) Bounded, evidence-driven iterative refinement of a reconstruction.

    baseline record -> measure (reconmetrics) -> find weak alignment / implausible poses -> propose CONSTRAINED
    alternatives -> fit each as a NEW immutable record -> measure -> rank -> next round from the best -> stop

Limits: max_rounds, max_candidates (fits in the whole session) and time_budget_s (checked before every fit; a fit in
progress is not interrupted, its overrun is recorded). Nothing is overwritten: every candidate is its own record, the
current reconstruction does not change, and the session file lists every candidate, its parent, why it was proposed,
its measurements and the ranking. The outcome is a RECOMMENDATION; `yb reconstruct select` is the separate, recorded
act that makes a candidate current (and stales a build of the previous plan). The official QC score is never an
objective here (it is not even computed).

Alternatives are generic remedies for measured symptoms, never values for a specific clip:
  implausible / questionable frames  -> re-initialise that frame range (partial refit with hypotheses), stronger
                                        priors for inferred parts, the other posture-template variants
  joint-limit saturation             -> comfort barrier on every part (comfort_scope = all)
  temporal discontinuity             -> stronger temporal smoothing
They never add measurements (no seat, floor, facing or camera values): those are human inputs (`problems`).

v0.6.1: extra baselines (the same constraints fitted with the v0.5 solver profile) are measured with the candidates,
an ambiguous orientation is tried from its alternative basin (an ASSUMED initial yaw, never a facing value), and the
recommendation comes from the balanced assessment (reconmetrics.assess_candidates): per character, separate
criteria, visible-alignment safeguards, and human review when no candidate is at least as good as all others.
"""
from __future__ import annotations

import time

from . import poseprior as PP
from . import reconmetrics as RM

SESSION_SCHEMA = "yb.reconstruction-refine/1"
DEFAULT_LIMITS = {"max_rounds": 2, "max_candidates": 6, "time_budget_s": 3600.0}
PAD_FRAMES = 3
MAX_RANGE = 60


def problem_ranges(char_metrics: dict, frames: list[int], *, pad: int = PAD_FRAMES) -> list[list[int]]:
    """Contiguous ranges around the worst plausibility frames (implausible or questionable), padded, capped."""
    bad = sorted(w["frame"] for w in char_metrics["plausibility"]["worst_frames"] if w["score"] < 0.8)
    if not bad or not frames:
        return []
    lo_f, hi_f = min(frames), max(frames)
    out = []
    for f in bad:
        a, b = max(lo_f, f - pad), min(hi_f, f + pad)
        if out and a <= out[-1][1] + 1:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [[a, min(b, a + MAX_RANGE - 1)] for a, b in out]


def propose(metrics: dict, frames: list[int], templates: dict, *, round_no: int, tried: set,
            facing: dict | None = None) -> list[dict]:
    """Candidate specifications for one record's measured symptoms (deduplicated against `tried`). `facing`:
    {character: [alternative yaw, ...]} of ambiguous orientation searches (v0.6.1)."""
    out = []

    def add(spec):
        if spec["name"] not in tried:
            tried.add(spec["name"])
            out.append(spec)
    for root, alts in sorted((facing or {}).items()):
        for yaw in alts[:1]:
            add({"name": f"{root}:facing_alternative:{round(yaw)}", "kind": "full", "character": root,
                 "corrections": [{"kind": "initial", "character": root, "yaw_deg": round(yaw, 2), "status": "assumed",
                                  "note": f"refinement alternative (round {round_no}): the second distinct orientation "
                                          "basin of an ambiguous facing search"}],
                 "reason": f"{root}: the orientation search was ambiguous; fit from the alternative basin {yaw:.0f} deg"})
    for root, m in sorted(metrics["characters"].items()):
        pl = m["plausibility"]
        weak = pl["implausible_fraction"] > 0 or pl["questionable_fraction"] > 0.1
        if weak:
            for a, b in problem_ranges(m, frames)[:2]:
                add({"name": f"{root}:reinit:{a}-{b}", "kind": "partial", "character": root, "frames": [a, b],
                     "reinit": True, "reason": f"{root} implausible/questionable poses in frames {a}..{b} "
                                               f"(issues {pl['issue_frames']}): re-initialise that range"})
            add({"name": "inferred_prior_x4", "kind": "full", "solver_overrides": {"inferred_prior_weight": 4.0,
                                                                                  "partial_torso_prior_weight": 1.0},
                 "reason": f"{root}: implausible poses; trust posture priors more for parts without evidence"})
            current = m.get("template")
            posture = m.get("posture")
            for t in PP.VARIANTS.get(posture, ()):
                if t != current:
                    add({"name": f"{root}:template:{t}", "kind": "full", "character": root,
                         "corrections": [{"kind": "template", "character": root, "value": t, "status": "assumed",
                                          "note": f"refinement alternative (round {round_no})"}],
                         "reason": f"{root}: try posture template {t} instead of {current}"})
        if m["joint_limit_saturation"]["fraction"] > 0.2:
            add({"name": "comfort_all", "kind": "full", "solver_overrides": {"comfort_scope": "all"},
                 "reason": f"{root}: joint limits saturated in {m['joint_limit_saturation']['fraction']:.0%} of frames "
                           f"({list(m['joint_limit_saturation']['parameters'])[:4]})"})
        tp = m["temporal"]["max_angle_step_deg"]["p90"]
        if tp is not None and tp > 15:
            add({"name": "temporal_x2", "kind": "full", "solver_overrides": {"temporal_weight": 1.2},
                 "reason": f"{root}: p90 frame-to-frame joint step {tp} deg"})
    return out


def run(fit, measure, baseline: str, frames: list[int], *, limits: dict | None = None, templates=None,
        log=lambda m: None, clock=time.monotonic, extra_baselines: dict | None = None, facing=None,
        render=None) -> dict:
    """fit(spec, parent_record_id) -> new record id (raises on failure); measure(record_id) -> reconmetrics dict.
    `extra_baselines`: {record id: label} references measured with the candidates (not counted as fits);
    `facing(record_id)` -> {character: [alternative yaws]}; `render(record_id)` -> {character: rendered IoU} on
    fixed frames (optional). Returns the session document (the caller stores it)."""
    lim = {**DEFAULT_LIMITS, **(limits or {})}
    t0 = clock()
    base_m = measure(baseline)
    cands = [{"record": baseline, "parent": None, "round": 0, "spec": {"name": "baseline", "kind": "baseline",
                                                                        "reason": "starting record"},
              "metrics": base_m, "key": list(RM.rank_key(base_m)), "status": "measured"}]
    for rid, label in (extra_baselines or {}).items():
        try:
            em = measure(rid)
            cands.append({"record": rid, "parent": None, "round": 0, "status": "measured", "metrics": em,
                          "key": list(RM.rank_key(em)), "spec": {"name": label, "kind": "baseline",
                                                                 "reason": "reference baseline"}})
        except Exception as exc:
            cands.append({"record": rid, "parent": None, "round": 0, "status": "failed", "spec": {
                "name": label, "kind": "baseline", "reason": "reference baseline"},
                "error": f"{type(exc).__name__}: {exc}"[:500]})
    tried: set = set()
    best = cands[0]
    fits = 0
    stop = "max_rounds reached"
    for rnd in range(1, int(lim["max_rounds"]) + 1):
        specs = propose(best["metrics"], frames, templates or {}, round_no=rnd, tried=tried,
                        facing=facing(best["record"]) if facing else None)
        if not specs:
            stop = f"round {rnd}: no further alternative for the measured symptoms"
            break
        improved = False
        parent = best
        for spec in specs:
            if fits >= int(lim["max_candidates"]):
                stop = "max_candidates reached"
                break
            if clock() - t0 >= float(lim["time_budget_s"]):
                stop = "time_budget_s reached"
                break
            fits += 1
            log(f"round {rnd} candidate {fits}: {spec['name']} ({spec['reason']})")
            entry = {"record": None, "parent": parent["record"], "round": rnd, "spec": spec}
            try:
                rid = fit(spec, parent["record"])
                entry["record"] = rid
                entry["metrics"] = measure(rid)
                entry["key"] = list(RM.rank_key(entry["metrics"]))
                entry["status"] = "measured"
                if entry["key"] < best["key"]:
                    best, improved = entry, True
            except Exception as exc:                           # a failed candidate is recorded, never hidden
                entry["status"] = "failed"
                entry["error"] = f"{type(exc).__name__}: {exc}"[:500]
            cands.append(entry)
        if stop in ("max_candidates reached", "time_budget_s reached"):
            break
        if not improved:
            stop = f"round {rnd}: no candidate improved on {best['record']}"
            break
    measured = [c for c in cands if c["status"] == "measured"]
    ranked = sorted(measured, key=lambda c: c["key"])
    rendered = None
    if render is not None:
        rendered = {}
        for c in measured:
            try:
                rendered[c["record"]] = render(c["record"])
            except Exception as exc:                           # recorded; the assessment then falls back
                c["render_error"] = f"{type(exc).__name__}: {exc}"[:500]
    assessment = RM.assess_candidates([c["metrics"] for c in measured],
                                      [baseline] + [r for r in (extra_baselines or {}) if
                                                    any(c["record"] == r for c in measured)],
                                      rendered=rendered)
    rec = assessment["recommended"]
    return {"schema": SESSION_SCHEMA, "baseline": baseline, "limits": lim, "stopped": stop,
            "elapsed_s": round(clock() - t0, 2), "fits": fits, "rank_rule": RM.RANK_RULE,
            "candidates": [{k: v for k, v in c.items()} for c in cands],
            "ranking": [{"record": c["record"], "key": c["key"], "name": c["spec"]["name"]} for c in ranked],
            "assessment": assessment, "decision": assessment["decision"],
            "recommended": rec,
            "recommendation_note": ("recommendation only: no candidate was made current; use "
                                    "`yb reconstruct select RECORD` after reviewing the diagnostics" if rec else
                                    "recommendation only: no candidate dominates the alternatives - human review "
                                    "required (see assessment.tradeoffs); nothing was made current")}
