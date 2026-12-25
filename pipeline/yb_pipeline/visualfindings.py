"""(v0.8 R2-E) Physical findings of a reconstruction and the internal pose gate: `yb.visual-findings/1`
(docs/VISUAL_QA_ARCHITECTURE.md §5). Implemented part: self-penetration on every frame of the FINAL scene plan (independent of
the solver's cost), arm / heading cues, and the solver's own open doubts, which must reach the operator. Every other check of
the architecture is listed as `not_checked`, never as passed.

    severity   blocking  self-penetration a person would see: deeper than BLOCK_DEPTH_M, or beyond the tolerance for at least
                         BLOCK_SECONDS
               review    any other penetration beyond the tolerance; the solver's unresolved doubts
               info      cues
    gate       blocked (a blocking finding) | review (review findings: a person must look) | open (neither)
The limits are ours and provisional, not workbench rules; the gate selects nothing, changes nothing and is not official QC."""
from __future__ import annotations

from . import selfcollision as SC

SCHEMA = "yb.visual-findings/1"
BLOCK_DEPTH_M = 0.02
BLOCK_SECONDS = 0.5
SOLVER_FLAGS = {          # flag name (before ":") -> (check, suggested action)
    "limb_depth_unresolved": ("limb_depth", "compare the arm with the source; decide its depth with a correction"),
    "torso_depth_unresolved": ("torso_depth", "decide forward or backward lean from the source"),
    "posture_may_compensate_depth": ("torso_depth", "check height, camera and seat"),
    "limb_solution_change": ("limb_depth", "look at the limb around this frame"),
    "ambiguous_landmark_mapping": ("landmark_mapping", "the arm's length in the picture is not explained"),
    "insufficient_observations": ("landmark_mapping", "too few reliable elbow / wrist frames: existing mapping used"),
    "shoulder_width_not_separable_from_heading": ("heading", "check the body direction against the source"),
    "body_direction_unresolved": ("heading", "decide the direction of the body from the source"),
    "body_direction_uncertain": ("heading", "compare the direction of the body with the source"),
    "person_distance_unresolved": ("heading", "check the person's distance and size against the source"),
    "hand_on_body_possible": ("hand_on_own_body", "say whether the hand rests on the body (solver.body_contact_confirmed)"),
    "contact_statement_unplaced": ("hand_on_own_body", "say which person of the shot the stated contact is about (contactscope.py)"),
    "leg_depth_unresolved": ("limb_depth", "compare the legs with the source: another depth fits about as well"),
    "head_direction_unresolved": ("head_direction", "decide the direction of the head from the source"),
    "head_direction_assumed": ("head_direction", "check the head: no face was seen"),
    "single_frame_pose": ("single_frame", "check lean, depth order and head of this person against the frame"),
    "self_penetration_unresolved": ("self_penetration", "correct the arm on these frames"),
}
NOT_IMPLEMENTED = ("heading_independent_cues", "head_direction", "hand_on_own_body", "gesture_timing", "object_contact_missing",
                   "front_behind_order", "scene_elements", "final_appearance")


def _span(q):
    fr = q.get("frames") or ([q["frame"]] if q.get("frame") is not None else None)
    return ([min(fr), max(fr)], sorted(fr)) if fr else (None, None)


def record_flags(doc: dict) -> list:
    """[(segment, character, flag)] of a stored record, single- or multi-shot."""
    segs = doc.get("segments") if doc.get("segments") else [doc]
    return [(s.get("id") if doc.get("segments") else None, ch["character"], q) for s in segs
            for ch in (s.get("solver_result") or {}).get("characters") or [] for q in ch.get("flags") or []]


def declared_touches(constraints: dict | None) -> list:
    """Declared contacts of a body part with the own body: contacts of type "self" of the constraints."""
    docs = [constraints or {}, *((constraints or {}).get("shots") or [])]
    return [dict(c, character=root) for d in docs for root, ch in (d.get("characters") or {}).items() if isinstance(ch, dict)
            for c in ch.get("contacts") or [] if c.get("type") == "self"]


def build(plan: dict | None, spec: dict, *, record: dict | None = None, constraints: dict | None = None, contacts=None,
          fps: float = 24.0, tolerance_m: float = SC.TOLERANCE_M, report: dict | None = None, characters=None,
          frame_start: int = 1) -> dict:
    """plan: a VALIDATED scene plan (None: geometry is not_checked). report: an existing SC.check of the same plan."""
    checks, rows = {}, []
    if plan is None and report is None:
        checks["self_penetration"] = {"status": "not_checked", "reason": "no scene plan"}
    else:
        rep = report or SC.check(plan, spec, tolerance_m=tolerance_m, fps=fps, characters=characters, frame_start=frame_start,
                                 contacts=[*(contacts or []), *declared_touches(constraints)] or None)
        full = not rep.get("sampled")
        checks["self_penetration"] = {
            "status": "checked" if full else "not_checked", "pairs_tested": rep["pairs_tested"],
            **({} if full else {"reason": "only sampled frames"}), "character_frames": rep["character_frames"],
            "penetrating_character_frames": rep["penetration_frames"], "max_penetration_m": rep["max_penetration_m"],
            "between_frames": {"poses_tested": rep["between_frames"]["poses_tested"],
                               "penetrations": len(rep["between_frames"]["penetrations"])}}
        for e in rep["events"]:
            if e["class"] != "penetration":
                continue
            block = e["max_depth_m"] > BLOCK_DEPTH_M or e["frames"] >= BLOCK_SECONDS * fps
            arm = next((p for p in (e["part"], e["other_part"]) if "arm" in p), None)
            rows.append({"check": "self_penetration", "character": e["character"], "segment": e["shot"], "part": e["part"],
                         "other": e["other_part"], "source_frames": e["source_frames"], "worst_frame": e["worst_frame"],
                         "severity": "blocking" if block else "review", "confidence": "measured",
                         "evidence": {"depth_cm": round(100 * e["max_depth_m"], 2), "frames": e["frames"], "joint": e["joint"],
                                      "separation_direction_torso_frame": e.get("separation_direction_torso_frame")},
                         "suggested_action": {"kind": "limb_depth_alternative" if arm else "pose_correction",
                                              "part": arm or e["part"], "frames": e["source_frames"]},
                         "auto_correction": "trial"})
        for e in rep["between_frames"]["penetrations"]:
            rows.append({"check": "self_penetration_between_frames", "character": e["character"], "segment": e["shot"],
                         "part": e["part"], "other": e["other_part"], "source_frames": e["between_source_frames"],
                         "worst_frame": e["between_source_frames"][0], "severity": "info", "confidence": "measured",
                         "evidence": {"depth_cm": round(100 * e["depth_m"], 2), "at": e["at"],
                                      "note": "not visible in the delivered frames"}, "auto_correction": "human"})
        for e in rep["cues"]:
            rows.append({"check": "cue_" + e["cue"], "character": e["character"], "segment": e["shot"], "part": e["part"],
                         "source_frames": e["source_frames"], "severity": "info", "confidence": "measured",
                         "evidence": {"max": e["max"], "frames": e["frames"]}, "auto_correction": "human"})
    if record is None:
        checks["solver_uncertainty"] = {"status": "not_checked", "reason": "no reconstruction record given"}
    else:
        n = 0
        for sid, root, q in record_flags(record):
            if characters and root not in characters:
                continue
            name, _, part = str(q.get("flag")).partition(":")
            span, frames = _span(q)
            known = SOLVER_FLAGS.get(name)
            if name == "self_penetration_unresolved" and checks["self_penetration"]["status"] == "checked":
                continue                                          # the geometry above is the newer measurement
            n += 1
            rows.append({"check": "solver_" + (known[0] if known else name), "flag": q.get("flag"), "character": root,
                         "segment": sid, "part": part or None, "source_frames": span,
                         "severity": "review" if known else "info", "confidence": "ambiguous",
                         "evidence": {"detail": q.get("detail"), **({"frames": len(frames)} if frames else {}),
                                      **({"carried_from": q["carried_from"]} if q.get("carried_from") else {})},
                         "suggested_action": {"kind": "human_review", "text": known[1]} if known else None,
                         "auto_correction": "human"})
        checks["solver_uncertainty"] = {"status": "checked", "open_flags": n}
    chars = [ch for s in ((record or {}).get("segments") or [record or {}]) for ch in (s.get("solver_result") or {}).get("characters") or []]
    done = {"heading_independent_cues": lambda ch: (ch.get("landmark_mapping") or {}).get("heading"),       # (v0.8 R3B)
            "head_direction": lambda ch: ch.get("head_direction"), "hand_on_own_body": lambda ch: ch.get("body_contacts")}
    for k in NOT_IMPLEMENTED:
        if k in done and chars and all(done[k](ch) for ch in chars):
            checks[k] = {"status": "checked", "note": "by the solver, from the detected points; what stays open is listed as a finding"}
        else:
            checks[k] = {"status": "not_checked", "reason": "not implemented" if k not in done else "this record was solved without it (profile v0.8r3b)"}
    for k, cmd in (("character_to_character", "yb collision check"), ("character_to_environment", "yb collision check"),
                   ("vibration", "yb reconstruct stability"), ("occlusion", "yb occlusion check")):
        checks[k] = {"status": "not_checked", "reason": f"separate command: {cmd}"}
    order = {"blocking": 0, "review": 1, "info": 2}
    rows.sort(key=lambda r: (order[r["severity"]], -(r["evidence"].get("depth_cm") or 0), (r["source_frames"] or [0])[0]))
    rows = [{"id": f"F{i + 1:03d}", **r} for i, r in enumerate(rows)]
    return {"schema": SCHEMA, "record": (record or {}).get("id"), "tolerance_m": tolerance_m,
            "limits": {"blocking_depth_m": BLOCK_DEPTH_M, "blocking_seconds": BLOCK_SECONDS, "source": "ours, provisional"},
            "checks": checks, "findings": rows, "gate": gate(rows, checks)}


def gate(rows: list, checks: dict) -> dict:
    n = {s: sum(r["severity"] == s for r in rows) for s in ("blocking", "review", "info")}
    missing = checks["self_penetration"]["status"] != "checked"
    return {"status": "blocked" if n["blocking"] else "not_checked" if missing else "review" if n["review"] else "open", **n,
            "not_checked": sorted(k for k, v in checks.items() if v["status"] != "checked"),
            "note": "internal pose gate; provisional limits; not official QC; a person decides"}


def line(r: dict) -> str:
    where = f"source {r['source_frames'][0]}-{r['source_frames'][1]}" if r.get("source_frames") else "whole shot"
    what = f"{r['part']} / {r['other']}" if r.get("other") else (r.get("flag") or r["check"])
    ev = r["evidence"]
    return (f"{r['id']} {r['severity']:<8} {r['character']} {what} {where}" +
            (f", {ev['depth_cm']} cm deep (worst at {r['worst_frame']})" if "depth_cm" in ev else "") +
            (" [kept from an earlier solve]" if ev.get("carried_from") else ""))


def text(doc: dict, limit: int = 12) -> list:
    g, sp = doc["gate"], doc["checks"]["self_penetration"]
    out = [f"Physical findings: gate {g['status'].upper()} ({g['blocking']} blocking, {g['review']} to review, {g['info']} info); "
           + (f"self-penetration {sp['penetrating_character_frames']} of {sp['character_frames']} character-frames, max "
              f"{100 * sp['max_penetration_m']:.1f} cm" if sp["status"] == "checked" else "self-penetration NOT CHECKED")]
    shown = [r for r in doc["findings"] if r["severity"] != "info"]
    out += ["  " + line(r) for r in shown[:limit]]
    if len(shown) > limit:
        out.append(f"  ... and {len(shown) - limit} more (see --json)")
    out.append(f"  not checked here: {', '.join(g['not_checked'])}")
    return out
