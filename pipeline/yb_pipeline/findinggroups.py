"""(v0.8 R4B) What to do with the findings of `yb inspect`: few questions for a person, one status, and one entry per finding for the correction
loop of R5 (docs/CORRECTION_INTERFACE.md). Stdlib only. Nothing here corrects, selects, approves or changes an official rule.

    status    BLOCKED          a confirmed serious defect
              REVIEW_REQUIRED  something important that only a person can settle
              INCOMPLETE       a required check had no evidence
              PASS             every required check made, nothing open
The first that applies is the status; the others stay visible beside it. An official QC score never changes it, and it never changes a QC score."""
from __future__ import annotations

import hashlib
import json

SCHEMA = "yb.correction-request/1"
STATUS = ("BLOCKED", "REVIEW_REQUIRED", "INCOMPLETE", "PASS")
ELIGIBLE = {"SAFE": "a bounded correction that needs no assumption about the picture", "TRIAL": "a candidate may be made and must be inspected on its own", "HUMAN": "a person decides first",
            "UNSUPPORTED": "no correction exists for this"}
PER_SHOT = 5                                     # aim for questions per shot; never reached by leaving something out

# detector: (defect type, correction, constraints it needs, SAFE limit or None)
METHODS = {
    "self_penetration": ("body_clipping", "selfguard: turn the part out of the body by the smallest angle, spread over the neighbouring frames", ["joint limits", "wrist and elbow stay at their detected place within their error", "no other pair of parts may touch"]),
    "character_penetration": ("person_in_person", "character separation: move the less certain person", ["place on the floor", "outline of both people"]),
    "environment_penetration": ("person_in_object", "move the object when it is estimated, else the person", ["declared contacts", "place of the object in the picture"]),
    "floating": ("floating", "one of evidence.causes, applied alone", ["same line of sight", "body height 1.45 - 2.00 m"]),
    "floor_penetration": ("foot_in_floor", "stabilizer auto-v2 (grounding of legs)", ["knee limits", "root kept"]),
    "foot_slide": ("foot_sliding", "stabilizer auto-v2 (planted foot)", ["planted frames from the picture"]),
    "seat_contact": ("sitting_on_nothing", "place the seat under the body", ["place of the seat in the picture"]),
    "joint_limits": ("impossible_joint", "refit of the frames with the joint limits", ["detected points"]),
    "limb_configuration": ("impossible_stance", "refit with the other depth reading of torso or leg", ["same picture of the limb", "one reading for the whole movement"]),
    "arm_visibility": ("limb_hidden", "arms-only refit with the arm evidence", ["arm evidence of these frames", "body kept"]),
    "part_visibility": ("part_hidden", "refit of the part, or another place for what covers it", ["person masks", "detected points"]),
    "character_visibility": ("person_misplaced", "refit of place and distance of the person", ["person masks"]),
    "side_assignment": ("sides_exchanged", "exchange the two sides of the detections and refit", ["one assignment for the whole shot"]),
    "depth_order": ("wrong_order", "exchange the depth of the two people along their lines of sight", ["place on the floor", "outline of both people"]),
    "occlusion": ("person_covered", "move the person, or the object that covers", ["person masks"]),
    "limb_position": ("limb_misplaced", "refit of the limb on these frames", ["detected points", "no clipping"]),
    "limb_depth": ("depth_open", "keep the other depth reading for the whole movement", ["an answer about the depth"]),
    "body_direction": ("wrong_body_direction", "refit with the direction of the picture", ["direction and its uncertainty", "feet stay"]),
    "head_direction": ("wrong_head_direction", "head stage alone (head_evidence)", ["face points", "neck limits"]),
    "sudden_change": ("jump", "refit of the frames around the jump with both sides kept", ["movement of the source"]),
    "correction_jump": ("jump_of_a_correction", "spread the earlier correction over the neighbouring frames", ["no clipping"]),
    "depth_flip": ("depth_flip", "one depth reading for the whole movement", ["movement of the source"]),
    "vibration": ("shaking", "yb reconstruct stabilize --profile auto-v2", ["fast movements of the source kept"]),
    "gesture_timing": ("late_gesture", "refit without the smoothing that delays the gesture", ["detected wrist"]),
    "frozen_limb": ("frozen_limb", "refit of the limb on these frames", ["detected points"]),
    "resting_pose": ("artificial_rest", "refit of the arm without the resting prior on these frames", ["detected points"]),
    "acceleration": ("too_fast", "yb reconstruct stabilize, or refit of the frames", ["movement of the source"]),
    "object_contact": ("hand_off_object", "yb contact resolve, then a refit of the arm", ["contact document"]),
    "body_contact": ("missing_contact", "yb contact body (approach, contact, release)", ["a statement of a person: who, which hand, where, which frames"]),
    "render_mismatch": ("scene_differs_from_plan", "build the scene again from the plan", ["the plan is unchanged"]),
}
PROTECTED = ["other people", "cameras", "furniture", "frame count, frame rate and shot cuts", "frames outside the interval and its transitions", "L2 geometry and body height",
             "every check of this person that passes now"]
TOPICS = ("scene", "place", "body", "head", "left arm", "right arm", "legs")
QUESTION = {
    "scene": "The Blender scene differs from the plan. Build it again?",
    "place": "Does this person stand in the right place, in front of and behind the right things, and on the floor?", "body": "Does the body face and lean the way it does in the source?",
    "head": "Does the head look the way it does in the source?", "left arm": "Does the left arm do what it does in the source?", "right arm": "Does the right arm do what it does in the source?",
    "legs": "Are the legs where the source has them?"}


def topic(r: dict) -> str:
    p, d = r.get("part") or "", r["detector"]
    if d == "render_mismatch":
        return "scene"
    if d in ("character_visibility", "occlusion", "depth_order", "character_penetration", "environment_penetration", "floating", "floor_penetration", "seat_contact"):
        return "place"
    if d == "part_visibility" and p in ("head", "torso"):
        return "place"
    if p == "head":
        return "head"
    for s in ("left", "right"):
        if p.startswith(s) and any(q in p for q in ("arm", "elbow", "wrist", "hand")):
            return f"{s} arm"
    if any(q in p for q in ("thigh", "shin", "knee", "ankle", "feet")):
        return "legs"
    return "body"


def digest(doc) -> str:
    return hashlib.sha256(json.dumps(doc, sort_keys=True, default=str).encode()).hexdigest()


def identity(plan: dict, record: dict | None = None) -> dict:
    """What a request is about: exactly this plan, this version of this record, this source clip (correction.admit refuses everything else)."""
    return {"plan_sha256": digest(plan), "record": (record or {}).get("id"), "record_sha256": digest(record) if record else None, "source_sha256": (plan.get("source") or {}).get("sha256")}


# (v0.8 R4C) SAFE = a bounded automatic ATTEMPT without asking; the candidate is still inspected on its own. A small number alone is no safety.
SAFE_LIMITS = {"depth_cm": 1.5, "near_cm": 2.0, "seconds": 0.5, "joints_seen_share": 0.8, "edge_s": 0.17}
UNSURE = ("ambiguous", "unclear statement")
PLACE = ("floating", "floor_penetration")
ADAPTER = {"self_penetration": "self_guard", "body_contact": "contact_body", "vibration": "stabilize", "foot_slide": "stabilize"}
ACCEPT = ["the finding is gone in a new inspection with the same settings", "no new or larger finding of this person near these frames, no new blocking finding anywhere", "every check that ran before runs again",
          "wrist and elbow no farther from the source (1 % and 2 % of the body height)", "no new jump (3 degrees more in one frame)", "arm visibility, order in depth and stated contacts as before (their own checks)",
          "nothing outside the scope changed"]


def _meet(a, b, n: int = 0) -> bool:
    return a[0] <= b[1] + n and a[1] >= b[0] - n


def _limb(part) -> str:
    p = part or ""
    return next((f"{s} {'arm' if any(q in p for q in ('arm', 'elbow', 'wrist', 'hand')) else 'leg'}" for s in ("left", "right") if p.startswith(s)), p)


def beside(r: dict, rows, fps: float) -> list:
    """Other findings of this person whose correction would touch the same limb, or what it hangs on, on the same frames with their transitions."""
    n = round(SAFE_LIMITS["edge_s"] * fps)
    mine = _limb(r.get("part"))
    return [q for q in rows if q is not r and q["severity"] != "info" and q["character"] == r["character"] and q.get("shot") == r.get("shot") and _meet(q["source_frames"], r["source_frames"], 2 * n)
            and (_limb(q.get("part")) == mine or q.get("part") in (None, "torso") or mine in ("torso", ""))]


def eligibility(r: dict, rows=(), contacts=(), fps: float = 24.0, smoothed: bool | None = False) -> tuple:
    """(SAFE | TRIAL | HUMAN | UNSUPPORTED, why). rows = all findings of the inspection, contacts = its list of contacts, smoothed = the record was stabilized (None = not known)."""
    d, ev, L = r["detector"], r["evidence"], SAFE_LIMITS
    if d not in METHODS:
        return "UNSUPPORTED", "no correction exists"
    near = beside(r, rows, fps)
    if d == "render_mismatch":
        n = {q["character"] for q in rows if q["detector"] == d and q["severity"] != "info"}
        return ("HUMAN", "several people or things differ: this may be the scene of another plan; which one is meant?") if len(n) > 1 else ("SAFE", "the plan is unchanged and the result can be compared with it")
    if d == "body_contact":
        return ("TRIAL", "a person stated the contact, or only its start or end is wrong") if r["confidence"] in ("stated by a person", "measured") else ("HUMAN", "whether the hand touches cannot be seen by one camera")
    if r["confidence"] in UNSURE or r["confidence"] == "assumption of an experiment" or r.get("order") == "ambiguous depth":
        return "HUMAN", "the picture allows more than one reading"
    if d in PLACE + ("foot_slide",):
        off = [q for q in rows if q["detector"] in PLACE and q["severity"] != "info" and q.get("shot") == r.get("shot") and _meet(q["source_frames"], r["source_frames"], 0)]
        if len({q["character"] for q in off}) > 1 or len({q["detector"] for q in off}) > 1:
            return "HUMAN", "several signs that the floor itself is wrong: moving the feet onto it would move the error into the legs"
    if d == "self_penetration" and "arm" in (r["part"] or ""):
        side, n = r["part"].split("_")[0], round(L["edge_s"] * fps)
        mine = [c for c in contacts or () if c.get("character") == r["character"] and c.get("side") == side and c.get("status") != "rejected" and _meet(c["frames"], r["source_frames"], n)]
        if any(c.get("status") == "proposed" for c in mine):
            return "HUMAN", "the hand of the source seems to rest on the body here: pushing the arm out would undo a touch nobody has answered yet"
        if any(q["detector"] == "limb_depth" and _limb(q["part"]) == f"{side} arm" for q in near):
            return "HUMAN", "whether the arm is in front of or behind the body is not known: which way is out?"
        why = [text for yes, text in (
            (mine, "a stated contact lies on these frames: the correction must keep it"),
            (not isinstance(ev.get("depth_cm"), (int, float)) or ev["depth_cm"] > L["near_cm"], "deeper than a graze: the pose itself may be wrong"),
            (isinstance(ev.get("depth_cm"), (int, float)) and L["depth_cm"] < ev["depth_cm"] <= L["near_cm"], "near the limit"),
            (r["source_frames"][1] - r["source_frames"][0] + 1 > L["seconds"] * fps, "too long for a graze: the pose itself may be wrong"),
            (ev.get("shot_frames") == 1, "one picture: no movement shows whether the arm or the body is wrong"),
            ("arm" in (r.get("other") or ""), "two arms touch: either could be wrong"),
            ((ev.get("joints_seen_share") or 0.0) < L["joints_seen_share"], "the source does not show elbow and wrist well enough to notice a wrong push"),
            (near, "other findings change the same limb here: " + ", ".join(q.get("id") or q["detector"] for q in near[:4]))) if yes]
        return ("TRIAL", "; ".join(why)) if why else ("SAFE", f"at most {L['depth_cm']} cm for a moment, elbow and wrist seen, nothing else open on this arm: a turn of a few degrees")
    if d == "vibration":
        fast = [q for q in rows if q["character"] == r["character"] and q.get("shot") == r.get("shot") and _meet(q["source_frames"], r["source_frames"], 0)
                and (q["detector"] == "gesture_timing" or (q["detector"] == "sudden_change" and (q["evidence"].get("note") or "").startswith("fast, and the source")))]
        if smoothed:
            return "TRIAL", "the record was smoothed already: once more takes movement away"
        if smoothed is None:
            return "TRIAL", "whether this scene was smoothed already is not known: no record was given"
        if fast:
            return "TRIAL", "the source moves fast here: smoothing must not take a gesture away"
        return "SAFE", "smoothing with guards; no fast movement of the source on these frames"
    if d == "limb_position" and ev.get("cause") == "length":
        return "UNSUPPORTED", "this figure's arm cannot reach the place in the picture: no pose is clearly better"
    if d == "limb_position" and ev.get("cause") == "body_in_the_way":
        return "HUMAN", "only an arm inside the figure's own body would fit the picture: the place in the picture, or no clipping?"
    if d == "limb_position" and ev.get("cause") == "shoulder":
        return "TRIAL", "the shoulder is elsewhere: body direction or lean first, then the arm"
    if d == "arm_visibility" and ev.get("cause") == "fits":
        return "HUMAN", "the arm is where the picture shows it and no clearly different arm fits: the figure's wider body covers it"
    if d == "floating" and not any(c["plausible"] for c in ev.get("causes") or []):
        return "HUMAN", "no single cause explains it"
    if d == "limb_configuration" and r["source_frames"][0] == r["source_frames"][1]:
        return "HUMAN", "one frame does not decide between two readings"
    return "TRIAL", "the result must be inspected again"


def requests(rows: list, record: dict, *, contacts=(), fps: float = 24.0, smoothed: bool = False) -> None:
    """Writes `correction` into every finding that asks for something."""
    for r in rows:
        if r["severity"] == "info":
            r["correction"] = None
            continue
        kind, method, needs = METHODS.get(r["detector"], (r["detector"], "none", []))
        e, why = eligibility(r, rows, contacts, fps, smoothed)
        first = [q["id"] for q in beside(r, rows, fps) if q.get("part") in (None, "torso") and r.get("part") not in (None, "torso") and q["confidence"] not in UNSURE]
        r["correction"] = {"schema": SCHEMA, "finding_id": r["id"], "defect_type": kind, "character": r["character"], "shot": r["shot"], "body_part": r["part"], "source_interval": r["source_frames"],
                           "worst_frame": r["worst_frame"], "severity": r["severity"], "confidence": r["confidence"], "evidence": r["evidence"], "method": method, "adapter": ADAPTER.get(r["detector"]),
                           "required_constraints": needs, "protected": PROTECTED, "eligibility": e, "eligibility_reason": why, "after_findings": first, "acceptance": ACCEPT, "input": record}


def decisions(rows: list, fps: float) -> list:
    """One question per person, shot and topic, with every finding that belongs to it. Nothing is dropped: `findings` of all decisions together are
    all findings that are not information."""
    groups = {}
    for r in rows:
        if r["severity"] != "info":
            groups.setdefault((r["shot"], r["character"], topic(r)), []).append(r)
    out = []
    rank = {"SAFE": 0, "TRIAL": 1, "HUMAN": 2, "UNSUPPORTED": 3}
    for (shot, who, what), per in groups.items():
        clear = lambda r: r["confidence"] not in ("ambiguous", "unclear statement")
        lead = min(per, key=lambda r: (r["severity"] != "blocking", not clear(r), -(r["source_frames"][1] - r["source_frames"][0])))
        blocking = [r for r in per if r["severity"] == "blocking"]
        out.append({"shot": shot, "character": who, "topic": what, "severity": "blocking" if blocking else "review", "question": QUESTION[what], "findings": [r["id"] for r in per],
                    "source_intervals": sorted(r["source_frames"] for r in per), "worst_frame": lead["worst_frame"], "worst_seconds": round(lead["worst_frame"] / fps, 2), "lead": lead["id"],
                    "reasons": list(dict.fromkeys(plain(r) for r in sorted(per, key=lambda r: (r["severity"] != "blocking", not clear(r)))))[:6],
                    "eligibility": max((r["correction"]["eligibility"] for r in per), key=rank.get)})
    out.sort(key=lambda d: (d["severity"] != "blocking", d["shot"] or "", d["source_intervals"][0], d["character"] or ""))
    return [{"id": f"D{i + 1:02d}", **d} for i, d in enumerate(out)]


def policy(result: dict, groups: list) -> dict:
    """The one status, with everything that speaks against a pass."""
    s = "BLOCKED" if result["blocking_defects"] else "REVIEW_REQUIRED" if result["human_review_required"] else "INCOMPLETE" if result["missing_checks"] else "PASS"
    shots = {}
    for d in groups:
        if d["severity"] == "review":
            shots[d["shot"]] = shots.get(d["shot"], 0) + 1
    return {"status": s, "blocking_findings": result["blocking_defects"], "review_findings": result["human_review_required"], "blocking_decisions": sum(d["severity"] == "blocking" for d in groups),
            "review_decisions_per_shot": shots, "aim_per_shot": PER_SHOT, "aim_met": all(v <= PER_SHOT for v in shots.values()), "complete": not result["missing_checks"], "missing_checks": result["missing_checks"],
            "rule": "internal and provisional; official QC neither changes this status nor is changed by it, and no release rule reads it"}


SAY = {
    "render_mismatch": "the Blender scene differs from the plan ({what}): {note}",
    "self_penetration": "{part} goes {depth_cm} cm into the {other}", "character_penetration": "goes {depth_cm} cm into {other}", "environment_penetration": "{part} goes {depth_cm} cm into {other}",
    "floating": "stands {lowest_point_over_floor_cm} cm above the floor", "floor_penetration": "goes {depth_cm} cm into the floor", "foot_slide": "a standing foot slides at {speed_m_s} m/s",
    "arm_visibility": "{part} is seen in the source and mostly covered in the scene", "limb_position": "{part} is {away_px} px from where the source shows it", "limb_depth": "{part}: the source does not say whether it points to the camera or away",
    "sudden_change": "{part} turns {step_deg} degrees from one frame to the next", "correction_jump": "{part} is pushed out of the body in one frame ({step_deg} degrees)", "depth_flip": "{part} switches between towards and away from the camera",
    "vibration": "{part} shakes", "gesture_timing": "{part} moves earlier or later than in the source", "body_contact": "the hand seems to rest on the body in the source; it does not in the scene",
    "object_contact": "{note}", "joint_limits": "a joint is bent further than people can", "character_visibility": "{note}", "part_visibility": "{part}: {note}", "side_assignment": "{note}", "seat_contact": "{note}",
    "frozen_limb": "{note}", "resting_pose": "{note}", "acceleration": "{part} speeds up faster than people do", "occlusion": "much more of this person is covered than in the source", "depth_order": "{other} stands in front, in the source it is the other way round"}


def plain(r: dict) -> str:
    """One finding in words for a person who has not read any of this."""
    ev, d = r["evidence"], r["detector"]
    part = (r["part"] or "the body").replace("_", " ")
    if d == "body_direction":
        if "scene_turns_deg" in ev:
            return f"the body turns by {abs(ev['scene_turns_deg']):.0f} degrees within {r['source_frames'][1] - r['source_frames'][0]} frames; the source shows about {abs(ev['picture_turns_deg']):.0f}"
        if "scene_deg" in ev:
            return f"the body faces {ev['scene_deg']} degrees, the source shows {ev['picture_deg']} (+-{ev['uncertainty_deg']})"
        if "picture_allows_deg" in ev:
            return (f"the body is turned {ev['scene_turn_from_camera_deg']} degrees from the camera; the shoulders in the source allow only {ev['picture_allows_deg']}" if r["confidence"] != "ambiguous"
                    else f"the body may be turned by any angle from {ev['picture_allows_deg']} degrees; the source does not say more")
        return f"the direction of the body is known only to +-{ev.get('uncertainty_deg', '?')} degrees (source about {ev.get('picture_deg', '?')}, scene {ev.get('scene_deg_now', '?')})" + (f"; it could also be {ev['other_direction_deg']} degrees instead of {ev['picture_deg']}" if ev.get("other_direction_deg") is not None else "")
    if d == "head_direction" and "scene_deg" in ev:
        up = str(ev["angle"]).startswith("up")
        say = lambda v: f"{abs(v):.0f} degrees {('down' if v > 0 else 'up') if up else ('to the right' if v > 0 else 'to the left') + ' of the camera'}"
        return f"the head points {say(ev['scene_deg'])}; in the source {say(ev['picture_deg'])} (+-{ev['uncertainty_deg']:.0f})"
    if d == "limb_configuration":
        for k, text in (("leans_back_deg", "the body leans {} degrees backwards"), ("leans_forward_deg", "the body leans {} degrees forwards"), ("hips_beside_feet_cm", "the hips are {} cm beside the feet"),
                        ("thigh_forward_deg", "a straight leg is held {} degrees in front of (+) or behind (-) the body")):
            if k in ev:
                return text.format(ev[k])
    if d == "limb_position" and ev.get("note"):
        return f"{part}: {ev['note']}"
    if d == "body_contact" and r["confidence"] == "stated by a person":
        return "a person said the hand touches the body; in the scene it does not"
    if d == "body_contact" and r["confidence"] != "ambiguous":
        return f"{part}: {ev.get('note') or ev.get('state')}"
    class Safe(dict):
        def __missing__(self, k):
            return "?"
    out = SAY.get(d, d.replace("_", " ")).format_map(Safe({**{k: v for k, v in ev.items()}, "part": part, "other": (r.get("other") or "body").replace("_", " ")}))
    return out + (f" ({ev['why']})" if ev.get("why") else "")
