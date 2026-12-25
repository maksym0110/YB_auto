"""(v0.8 R4A) `yb inspect`: an independent visual inspection of a FINISHED scene plan. Stdlib only; reads, never changes anything.

Every detector looks at the plan (bodies, cameras, set) and at what was seen in the source (detected points, person masks, arm evidence). None
uses the solver's cost, its candidates or its opinion of itself; a record's own doubts are listed apart, as a supplement. What cannot be
measured is `not_checked` with the reason and can never end as a pass.

    severity   blocking  measured on the bodies and large enough that anybody sees it
               review    a person must look: measured but small, or the picture and the scene disagree, or the picture leaves it open
               info      context, for example a fast movement that the source shows as well
    result     blocking_defects | incomplete_inspection | human_review_required | all_required_checks_passed  (in this order)
The limits are ours, set on the reference clips and synthetic scenes, provisional; they are not workbench rules, not official QC, and nothing
here selects, corrects or blocks a command. No detector knows a task, a frame number or a reviewer's remark (docs/VISUAL_QA_ARCHITECTURE.md §9)."""
from __future__ import annotations

import concurrent.futures as cf
import copy
import math
import os
import time

from . import contactscope as CSC
from . import findinggroups as FG
from . import kinematics as K
from . import motionquality as MQ
from . import posefit as PF
from . import poseprior as PP
from . import projection as P
from . import selfcollision as SC
from .basemodel import PARTS
from .reconschema import DEFAULT_LIMITS
from .sceneplan import one_shot
from . import visualcheck as VC                            # after the names it uses are importable: it reads this module's helpers at call time

SCHEMA = "yb.visual-inspection/1"
FINDINGS = "yb.visual-findings/1"
LIMITS = {
    "self_block_m": 0.02, "touch_m": 0.005, "block_s": 0.5,                      # as visualfindings.py
    "body_block_m": 0.02,                                                        # person in person, person in furniture
    "float_m": 0.05, "float_block_m": 0.10, "hop_s": 0.6,                        # lowest sole over the floor; shorter = a step or a jump
    "sink_m": 0.01, "sink_block_m": 0.03,
    "slide_m_s": 0.30, "slide_s": 0.15,                                          # a planted, seen foot that moves
    "straight_leg_deg": 40.0, "straight_leg_back_deg": 30.0, "knee_straight_deg": 8.0, "leg_s": 0.4,
    "beyond_feet_m": 0.30, "beyond_s": 1.0,                                      # body centre beside the feet: nobody stands like that
    "lean_back_deg": 12.0, "lean_front_deg": 30.0,                                                       # standing people hardly lean backwards
    "share_gap": 0.45, "share_frames": 3, "share_long": 0.15, "share_long_s": 0.5,       # armvis.FINDING; a smaller gap counts when it lasts
    "covered_ratio": 0.6, "covered_iou": 0.5, "order_share": 0.7, "order_cells": 12, "set_cover": 0.15,
    "depth_open": 0.35, "depth_s": 0.4,
    "heading_deg": 15.0, "heading_sd_deg": 10.0, "heading_s": 0.2, "turn_deg": 15.0, "turn_gap_deg": 10.0, "turn_s": 1.0, "head_yaw_deg": 25.0, "head_pitch_deg": 18.0, "head_s": 0.25,
    "same_point": 0.035, "joint_away": 0.06, "joint_s": 0.25,                                         # share of the figure's height in the picture
    "step_deg": 15.0, "step_block_deg": 45.0, "support": 0.5, "seen_share": 0.35, "flip_deg": 30.0,
    "hf_deg": {"torso": 0.2, "head": 0.4, "limb": 0.7}, "hf_still_deg": 8.0,
    "lag_frames": 2, "gesture_amplitude": 0.05, "gesture_corr": 0.6,
    "contact_gap_m": 0.03, "entry_deg": 15.0,
}
REQUIRED = {
    "physical": ("self_penetration", "character_penetration", "environment_penetration", "floating", "floor_penetration", "foot_slide", "joint_limits",
                 "limb_configuration", "seat_contact"),
    "visual": ("character_visibility", "part_visibility", "side_assignment", "arm_visibility", "depth_order", "occlusion", "limb_position", "limb_depth", "body_direction", "head_direction"),
    "temporal": ("sudden_change", "depth_flip", "correction_jump", "vibration", "gesture_timing", "frozen_limb", "resting_pose", "acceleration"),
    "contact": ("object_contact", "body_contact"),
}
NOT_COVERED = {"hand_shape": "L2 has no hands", "scene_elements": "completeness and place of the furniture are not compared with the picture",
               "final_appearance": "colours, light and materials are judged on renders", "camera": "camera height, distance and focal length are assumed, not measured"}
SEGMENTS = {"upper_arm": ("shoulder", "elbow"), "forearm": ("elbow", "wrist"), "thigh": ("hip", "knee"), "shin": ("knee", "ankle")}
LIMBS = tuple(f"{s}_{p}" for s in ("left", "right") for p in SEGMENTS)
RASTER_CELL = 16                       # px of the coarse grid for occlusion and depth order


def _angle(u, v):
    return math.degrees(math.acos(max(-1.0, min(1.0, sum(a * b for a, b in zip(u, v)) / (math.hypot(*u) * math.hypot(*v) or 1.0)))))


def _wrap(d):
    return (d + 180.0) % 360.0 - 180.0


def _med(v):
    return sorted(v)[len(v) // 2] if v else None


def runs(frames, gap: int = 1) -> list:
    """Consecutive frames as [first, last]; up to `gap` missing frames do not split a run."""
    out = []
    for f in sorted(set(frames)):
        if out and f - out[-1][1] <= gap + 1:
            out[-1][1] = f
        else:
            out.append([f, f])
    return out


def pose_vector(ch: dict, frame: int, model) -> tuple:
    """(solver vector, floor) of a normalised plan character on a Blender frame."""
    mode = ch["interpolation"]
    loc = K.sample(K.channel(ch["root_keys"], "location"), frame, mode, (0.0, 0.0, 0.0))
    rot = K.sample(K.channel(ch["root_keys"], "rotation_deg"), frame, mode, (0.0, 0.0, 0.0))
    parts = {p: K.sample(K.channel(ch["part_keys"].get(p, []), "rotation_deg"), frame, mode, (0.0, 0.0, 0.0)) for p in PARTS}
    t = K.sample(K.channel(ch["part_keys"].get("torso", []), "location"), frame, mode, (0.0, 0.0, model.standing))
    return PF.from_pose(loc, rot[2], parts, t[2]), loc[2]


class Track:
    """One person in one shot: bodies of the plan, camera, and what the detector saw. Frames are SOURCE frames everywhere."""

    def __init__(self, plan, spec, shot, root, start, fps, observations=None, track_id=None):
        ch = next(c for c in plan["characters"] if c["root"] == root)
        self.root, self.shot, self.fps, self.track_id, self.ch = root, shot["id"], fps, track_id, ch
        self.model = K.model_for(spec, ch)
        self.frames = [f - start for f in range(shot["frames"][0], shot["frames"][1] + 1)]
        vec = {f: pose_vector(ch, f + start, self.model) for f in self.frames}
        self.x, self.floor = {f: v[0] for f, v in vec.items()}, vec[self.frames[0]][1]
        self.world = {f: K.character_pose(ch, f + start, self.model) for f in self.frames}
        self.cam, self.raster = {f: P.plan_camera(plan, f + start) for f in self.frames}, P.plan_raster(plan)
        self.inv = {f: K.inverse(P.camera_transform(self.cam[f])) for f in self.frames}
        self.k = {f: P.intrinsics(self.cam[f], self.raster) for f in self.frames}
        self.seen, self.mapping, self.solver, self.contacts = {}, None, None, None
        self.limits = PF.bounds(copy.deepcopy(DEFAULT_LIMITS), "standing", self.model)
        tr = next((t for t in (observations or {}).get("tracks", []) if t["track_id"] == track_id), None)
        if tr:
            self.seen = {f: d for f, d in MQ.detections_of(observations, track_id).items() if f in self.x}      # reliable points inside the picture
        self.height_px = _med([self._height(f) for f in self.frames[:: max(1, len(self.frames) // 12)]]) or 1.0

    def _height(self, f):
        """Height of the whole figure in the picture (also when the picture cuts it)."""
        d = -K.apply(self.inv[f], K.apply(self.world[f]["torso"], (0.0, 0.0, 0.0)))[2]
        return self.k[f]["fy"] * self.model.standing * 1.9 / max(d, 0.1)

    def joint(self, f, name):
        """Mapped joint in the world (the wrist where this person's wrist lies on L2's forearm, when that is known)."""
        part, q = self.model.landmarks[name]
        if name.endswith("_wrist") and self.mapping:
            q = (q[0], self.model.bbox[part][1][1] * self.mapping.get("wrist_share", 1.0), q[2])
        return K.apply(self.world[f][part], q)

    def pixel(self, f, p):
        uv = P.project_camera_space(K.apply(self.inv[f], p), self.k[f])
        return None if uv is None else (uv[0], uv[1])

    def segment(self, f, part):
        s, seg = part.split("_", 1)
        a, b = (self.joint(f, f"{s}_{j}") for j in SEGMENTS[seg])
        return a, b

    def drawn(self, f, part):
        a, b = (self.pixel(f, q) for q in self.segment(f, part))
        return None if a is None or b is None else (b[0] - a[0], b[1] - a[1])

    def detected(self, f, part):
        s, seg = part.split("_", 1)
        d = self.seen.get(f) or {}
        a, b = (d.get(f"{s}_{j}") for j in SEGMENTS[seg])
        return None if not a or not b else (b[0] - a[0], b[1] - a[1])

    def depth_share(self, f, part):
        """How far the segment points along the line of sight: -1 towards the camera, 1 away from it, 0 in the picture's plane."""
        a, b = self.segment(f, part)
        d = [q - p for p, q in zip(a, b)]
        ray = [p - c for p, c in zip(a, self.cam[f].location)]
        return sum(u * v for u, v in zip(d, ray)) / (math.hypot(*d) * math.hypot(*ray) or 1.0)

    def direction(self, f, part):
        r = self.world[f][part][0]
        return (r[1], r[4], r[7])

    def in_picture(self, p):
        return p is not None and 0 <= p[0] <= self.raster.width and 0 <= p[1] <= self.raster.height


class Report:
    def __init__(self, fps):
        self.fps, self.rows, self.checks, self.tracks = fps, [], {}, []

    def add(self, detector, t: Track | None, part, frames, *, worst=None, severity="review", confidence="measured", evidence=None, threshold=None, action="look at it",
            auto="human", other=None, character=None, shot=None, gap=1, order=None):
        """Consecutive frames become one finding each; `frames` may be {frame: value} (the worst is then the largest)."""
        val = frames if isinstance(frames, dict) else None
        out = []
        for a, b in runs(frames, gap):
            w = max((f for f in val if a <= f <= b), key=lambda f: abs(val[f])) if val else worst if worst is not None and a <= worst <= b else a
            ev = dict(evidence(a, b, w) if callable(evidence) else evidence or {})
            if val:
                ev.setdefault("worst_value", round(val[w], 4))
            sev = severity(a, b, w) if callable(severity) else severity
            row = {"detector": detector, "character": t.root if t else character, "shot": t.shot if t else shot, "part": part, **({"other": other} if other else {}), **({"order": order} if order else {}),
                   "source_frames": [a, b], "worst_frame": w, "severity": sev, "confidence": confidence, "evidence": ev, "threshold": threshold, "suggested_action": action,
                   "auto_correction": auto}
            self.rows.append(row)
            out.append(row)
        return out

    def done(self, detector, where=None, **facts):
        self._mark(detector, "checked", where, facts)

    def skip(self, detector, reason, where=None):
        self._mark(detector, "not_checked", where, {"reason": reason})

    def none(self, detector, reason, where):
        """For this person there is nothing to check (one picture has no movement)."""
        self._mark(detector, "not_applicable", where, {"reason": reason})

    def empty(self, detector, reason):
        """Nothing of this kind exists in the scene: that is known, not missing."""
        self.checks.setdefault(detector, {"status": "not_applicable", "reason": reason})

    def _mark(self, detector, status, where, facts):
        c = self.checks.get(detector)
        if c is None or c["status"] == "not_applicable":
            c = self.checks[detector] = {"status": status}
        if where:
            c.setdefault("by_character", {})[where] = {"status": status, **facts}
            st = {v["status"] for v in c["by_character"].values()} - {"not_applicable"}
            c["status"] = "not_applicable" if not st else "checked" if st == {"checked"} else "not_checked" if st == {"not_checked"} else "partly_checked"
            miss = {k: v["reason"] for k, v in c["by_character"].items() if v["status"] in ("not_checked", "partly_checked") and v.get("reason")}
            if miss:
                c["reason"] = "; ".join(f"{k}: {v}" for k, v in miss.items())
        else:
            c.update(status=status, **facts)


# ---------------------------------------------------------------- A physical

def _joints_seen(t: Track, e: dict) -> float | None:
    """Share of these frames on which the source shows elbow and wrist of the arm that is inside the body; None: no arm."""
    part = next((p for p in (e["part"], e["other_part"]) if "arm" in p), None)
    if part is None:
        return None
    s, fs = part.split("_")[0], [f for f in range(e["source_frames"][0], e["source_frames"][1] + 1) if f in t.x]
    return round(sum(all((t.seen.get(f) or {}).get(f"{s}_{j}") for j in ("elbow", "wrist")) for f in fs) / max(1, len(fs)), 2)


def physical(rep: Report, tracks, jobs, contacts):
    L, fps = LIMITS, rep.fps
    by = {t.root: t for t in tracks}
    r = jobs["self"]
    for e in r["events"]:
        if e["class"] != "penetration":
            continue
        t, d = by[e["character"]], e["max_depth_m"]
        block = d > L["self_block_m"] or e["frames"] >= L["block_s"] * fps
        rep.add("self_penetration", t, e["part"], range(e["source_frames"][0], e["source_frames"][1] + 1), worst=e["worst_frame"], other=e["other_part"],
                severity="blocking" if block else "review", evidence={"depth_cm": round(100 * d, 2), "frames": e["frames"], "shot_frames": len(t.frames), "joints_seen_share": _joints_seen(t, e)},
                threshold={"depth_cm": 100 * L["touch_m"], "blocking_depth_cm": 100 * L["self_block_m"], "blocking_seconds": L["block_s"]},
                action="move the part out of the body", auto="trial")
    for e in r["between_frames"]["penetrations"]:
        rep.add("self_penetration", by[e["character"]], e["part"], e["between_source_frames"], other=e["other_part"], severity="info",
                evidence={"depth_cm": round(100 * e["depth_m"], 2), "note": "only between two frames, not in the delivered pictures"},
                threshold={"depth_cm": 100 * L["touch_m"]}, action="none needed for the delivered frames")
    rep.done("self_penetration", pairs_tested=r["pairs_tested"], character_frames=r["character_frames"])
    c = jobs["bodies"]
    for kind, rows in (("environment_penetration", c["events"]), ("character_penetration", c["between_characters"])):
        for e in rows:
            a, b = e["source_frames"]
            d = e["max_depth_m"]
            rep.add(kind, by[e["character"]], e["part"], range(a, b + 1), worst=e["worst_frame"], other=e["other"],
                    severity="blocking" if d > L["body_block_m"] or b - a + 1 >= L["block_s"] * fps else "review", evidence={"depth_cm": round(100 * d, 2), "frames": b - a + 1},
                    threshold={"depth_cm": 0.5, "blocking_depth_cm": 100 * L["body_block_m"]}, action="move the person or the object", auto="trial")
    if c["solids"]:
        rep.done("environment_penetration", solids=c["solids"], character_frames=c["character_frames"])
    else:
        rep.empty("environment_penetration", "the scene has no furniture")
    if any(len([u for u in tracks if u.shot == t.shot]) > 1 for t in tracks):
        rep.done("character_penetration", character_frames=c["character_frames"])
    else:
        rep.empty("character_penetration", "no shot has two people")
    for t in tracks:
        grounding(rep, t)
        joints(rep, t)


def grounding(rep, t: Track):
    L, fps = LIMITS, rep.fps
    low = {f: t.model.lowest_point(t.world[f]) - t.floor for f in t.frames}
    feet_seen = [f for f in t.frames if any(n.endswith("ankle") for n in t.seen.get(f) or {})]
    up = {f: v for f, v in low.items() if v > L["float_m"]}
    for a, b in runs(up):
        n = b - a + 1
        whole = [a, b] == [t.frames[0], t.frames[-1]]
        if n < L["hop_s"] * fps and not whole:                       # off the ground for a moment: a jump or a running step when the feet are seen
            sev = "info"
        else:
            sev = "blocking" if max(up[f] for f in range(a, b + 1) if f in up) > L["float_block_m"] and set(range(a, b + 1)) & set(feet_seen) else "review"
        rep.add("floating", t, "feet", {f: up[f] for f in range(a, b + 1) if f in up}, severity=sev,
                evidence=lambda p, q, w: {"lowest_point_over_floor_cm": round(100 * low[w], 1), "feet_seen_in_source": bool(set(range(p, q + 1)) & set(feet_seen))},
                threshold={"cm": 100 * L["float_m"], "blocking_cm": 100 * L["float_block_m"], "a jump is shorter than s": L["hop_s"]},
                action="put the person on the floor: check floor height, body height and distance", auto="trial")
    under = {f: v for f, v in low.items() if v < -L["sink_m"]}
    rep.add("floor_penetration", t, "feet", under, severity=lambda a, b, w: "blocking" if low[w] < -L["sink_block_m"] else "review",
            evidence=lambda a, b, w: {"depth_cm": round(-100 * low[w], 1)}, threshold={"cm": 100 * L["sink_m"], "blocking_cm": 100 * L["sink_block_m"]},
            action="lift the foot onto the floor", auto="trial")
    rep.done("floating", t.root, floor_z=round(t.floor, 4), frames=len(low))
    rep.done("floor_penetration", t.root, frames=len(low))
    # a planted foot must not travel; only where the source shows the foot
    if len(t.frames) < 2:
        return rep.none("foot_slide", "one picture has no movement", t.root)
    if len(t.frames) < max(4, round(L["slide_s"] * fps)):
        return rep.skip("foot_slide", "too few frames for a movement", t.root)
    from . import footcontact as FC
    doc = FC.detect(t.model, t.x, fps=fps, floor=t.floor, floor_status_="assumed", detections=t.seen or None, cameras=t.cam, raster=t.raster)
    sure = 0
    for side, leg in doc["legs"].items():
        slide = {}
        for f, e in leg["per_frame"].items():
            if e["stance"] and e["seen"] and e["p_stance"] >= 0.8 and e["sole_mm"] < 30:
                sure += 1
                if e["sole_speed_m_s"] > L["slide_m_s"]:
                    slide[f] = e["sole_speed_m_s"]
        for a, b in runs(slide):
            if b - a + 1 >= max(2, round(L["slide_s"] * fps)):
                rep.add("foot_slide", t, f"{side}_shin", {f: slide[f] for f in range(a, b + 1) if f in slide}, evidence=lambda p, q, w: {"speed_m_s": round(slide[w], 2)},
                        threshold={"m_s": L["slide_m_s"], "s": L["slide_s"]}, action="hold the planted foot", auto="trial")
    if sure >= 3:
        rep.done("foot_slide", t.root, planted_seen_leg_frames=sure)
    else:
        rep.skip("foot_slide", "no planted foot is seen in the source", t.root)


def joints(rep, t: Track):
    """Limits and configurations of the joints, by anatomy only."""
    L, fps = LIMITS, rep.fps
    seated = t.model.standing - _med([t.x[f][3] for f in t.frames]) > 0.25
    lo, hi = t.limits
    label, why = {}, {}
    for f in t.frames:
        a = PP.assess(t.x[f], t.model, lo, hi, posture="unknown" if seated else "standing", floor_z=t.floor)
        label[f], why[f] = a["label"], [f"{i['kind']}: {i['detail']}" for i in a["issues"]]
    for name, sev in (("implausible", "blocking"), ("questionable", "review")):
        fr = {f: 1.0 for f, v in label.items() if v == name}
        rep.add("joint_limits", t, None, fr, severity=lambda a, b, w: sev if sev == "review" or b - a + 1 >= min(len(t.frames), LIMITS["block_s"] * fps) else "review", gap=2,
                evidence=lambda a, b, w: {"label": name, "issues": [str(i)[:90] for i in why[w]][:5]}, threshold={"label": "poseprior.assess"},
                action="compare this pose with the source", auto="trial")
    rep.done("joint_limits", t.root, frames=len(t.frames))
    I = PF.INDEX
    n = max(1, round(L["leg_s"] * fps))
    if seated:
        rep.done("limb_configuration", t.root, note="seated: no rule for the legs")
        return
    back, front = {}, {}
    for f in t.frames:
        r = t.world[f]["torso"][0]
        lean = math.degrees(math.atan2(r[1] * math.sin(h) - r[4] * math.cos(h), r[7])) if (h := math.atan2(r[3], r[0])) is not None else 0.0     # up axis against the front
        if lean < -L["lean_back_deg"]:
            back[f] = -lean
        elif lean > L["lean_front_deg"]:
            front[f] = lean
    for a, b in runs(back, 2):
        if b - a + 1 >= min(n, len(t.frames)):
            rep.add("limb_configuration", t, "torso", {f: back[f] for f in range(a, b + 1) if f in back}, gap=2, evidence=lambda p, q, w: {"leans_back_deg": round(back[w], 1)},
                    threshold={"deg": L["lean_back_deg"], "s": L["leg_s"]}, action="decide from the source whether the body leans forward or backward", auto="trial")
    for a, b in runs(front, 2):
        if b - a + 1 >= min(n, len(t.frames)):
            rep.add("limb_configuration", t, "torso", {f: front[f] for f in range(a, b + 1) if f in front}, gap=2,
                    evidence=lambda p, q, w: {"leans_forward_deg": round(front[w], 1), "note": "people bend like this over something; the picture alone does not show it"},
                    threshold={"deg": L["lean_front_deg"], "s": L["leg_s"]}, action="decide from the source whether the body bends so far", auto="trial")
    out = {}
    for f in t.frames:                                               # the body's middle over the line between the two feet, seen from above
        p = K.apply(t.world[f]["torso"], (0.0, 0.0, 0.0))[:2]
        a, b = (t.joint(f, f"{s}_ankle")[:2] for s in ("left", "right"))
        d = [b[0] - a[0], b[1] - a[1]]
        u = max(0.0, min(1.0, ((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1]) / (d[0] ** 2 + d[1] ** 2 or 1.0)))
        e = math.dist(p, (a[0] + u * d[0], a[1] + u * d[1]))
        if e > L["beyond_feet_m"]:
            out[f] = e
    for a, b in runs(out, 2):
        if b - a + 1 >= min(max(n, round(L["beyond_s"] * fps)), len(t.frames)):
            seen = sum(any(k.endswith("ankle") for k in t.seen.get(f) or {}) for f in range(a, b + 1))
            shown = sum(any(t.in_picture(t.pixel(f, t.joint(f, f"{s}_ankle"))) for s in ("left", "right")) for f in range(a, b + 1))
            rep.add("limb_configuration", t, "feet", {f: out[f] for f in range(a, b + 1) if f in out}, gap=2, severity="review" if seen or shown >= n else "info",
                    evidence=lambda p, q, w: {"hips_beside_feet_cm": round(100 * out[w], 1), "foot_seen_frames": seen, "note": "the body stands beside its feet and would fall"},
                    threshold={"cm": 100 * L["beyond_feet_m"], "s": L["beyond_s"]}, action="put the feet under the body, or lean the body less", auto="trial")
    for s in ("left", "right"):
        # with a straight knee a thigh goes about 40 deg forward (a kick) and hardly 20 - 30 deg back; standing and walking people stay far below
        bad = {f: t.x[f][I[f"{s}_thigh.x"]] for f in t.frames if abs(t.x[f][I[f"{s}_shin.x"]]) < L["knee_straight_deg"]
               and (t.x[f][I[f"{s}_thigh.x"]] > L["straight_leg_deg"] or t.x[f][I[f"{s}_thigh.x"]] < -L["straight_leg_back_deg"])}
        for a, b in runs(bad, 2):
            if b - a + 1 >= min(n, len(t.frames)):
                seen = sum(f"{s}_ankle" in (t.seen.get(f) or {}) for f in range(a, b + 1))
                rep.add("limb_configuration", t, f"{s}_thigh", {f: bad[f] for f in range(a, b + 1) if f in bad}, gap=2,
                        evidence=lambda p, q, w: {"thigh_forward_deg": round(bad[w], 1), "knee_deg": round(t.x[w][I[f"{s}_shin.x"]], 1), "foot_seen_frames": seen,
                                                  "note": "a straight leg held far in front of or behind the body; the picture alone does not show its depth"},
                        threshold={"forward_deg": L["straight_leg_deg"], "back_deg": L["straight_leg_back_deg"], "s": L["leg_s"]},
                        action="decide from the source whether this leg points to the camera or away from it", auto="trial")
    rep.done("limb_configuration", t.root, frames=len(t.frames))


# ---------------------------------------------------------------- B visual

def visual(rep: Report, tracks, jobs, evidence, observed):
    L, fps = LIMITS, rep.fps
    arms, raster, tables, angles = jobs.get("arms"), jobs.get("raster") or [], {}, {}
    for t in tracks:
        # arms: visible in the picture, covered in the scene (and the other way round)
        ev = ((evidence or {}).get("tracks") or {}).get(t.track_id)
        if not ev or arms is None:
            rep.skip("arm_visibility", "no arm evidence of the source for this person (yb vision arm-evidence)", t.root)
        else:
            sure = 0
            for part, per in (arms.get(t.root) or {}).items():
                gaps = {}
                for f, e in per.items():
                    pic = e["picture"]
                    if not pic or (pic["confidence"] or 0.0) < 0.4 or pic["state"] != "visible" or e["model_visible_share"] is None:
                        continue
                    sure += 1
                    d = (pic["visible_share"] if pic["visible_share"] is not None else 1.0) - e["model_visible_share"]
                    if d >= L["share_long"]:
                        gaps[f] = d
                for a, b in runs(gaps, 2):
                    n = sum(a <= f <= b for f in gaps)
                    if n >= min(len(t.frames), L["share_long_s"] * fps) or sum(gaps.get(f, 0.0) >= L["share_gap"] for f in range(a, b + 1)) >= min(L["share_frames"], len(t.frames)):
                        sure_ = max((per[f]["picture"]["confidence"] or 0.0) for f in range(a, b + 1) if f in gaps) >= 0.6 and max(gaps[f] for f in range(a, b + 1) if f in gaps) >= L["share_gap"]
                        rep.add("arm_visibility", t, part, {f: gaps[f] for f in range(a, b + 1) if f in gaps}, gap=2, confidence="picture evidence", order="confirmed mismatch" if sure_ else "probable mismatch",
                                evidence=lambda p, q, w: {"visible_in_picture": per[w]["picture"]["visible_share"], "visible_in_scene": per[w]["model_visible_share"],
                                                          "covered_by": per[w]["covered_by"], "frames": n, **reach(t, part.split("_")[0], w)},
                                threshold={"share": L["share_gap"], "frames": L["share_frames"], "or_share": L["share_long"], "for_s": L["share_long_s"]}, action="bring the arm in front of the body, as in the source", auto="trial")
                back = {f: 1.0 for f, e in per.items() if e["class"] == "C"}
                for a, b in runs(back, 2):
                    if sum(a <= f <= b for f in back) >= min(L["share_frames"], len(t.frames)):
                        rep.add("arm_visibility", t, part, {f: 1.0 for f in range(a, b + 1) if f in back}, gap=2, confidence="picture evidence", order="probable mismatch",
                                evidence={"note": "drawn in front of the body although the picture does not show it"}, threshold={"class": "C"}, action="check whether the arm is behind the body")
            if sure:
                rep.done("arm_visibility", t.root, segment_frames_with_evidence=sure)
            else:
                rep.skip("arm_visibility", "the picture evidence of the arms is not reliable enough", t.root)
        occluded(rep, t, tracks, raster, observed)
        VC.character(rep, t, raster, observed)
        tables[t.root] = VC.parts(rep, t, raster, observed, (arms or {}).get(t.root))
        VC.sides(rep, t)
        position(rep, t)
        depth_risk(rep, t)
        heading(rep, t)
        angles[t.root] = VC.measurements(t, head(rep, t) or {})
    if all(len([u for u in tracks if u.shot == t.shot]) == 1 for t in tracks):
        rep.empty("depth_order", "no shot has two people")
    return tables, angles


def occluded(rep, t, tracks, raster, observed):
    """Coarse picture of the scene against the person masks: how much of a person is covered, by whom, and who stands in front."""
    L = LIMITS
    rows = [r for r in raster if t.root in r["people"]]
    if not rows or not observed:
        rep.skip("occlusion", "no person masks of the source", t.root)
        if len([u for u in tracks if u.shot == t.shot]) > 1:
            rep.skip("depth_order", "no person masks of the source", t.root)
        return
    low, cover, order, n = {}, {}, {}, 0
    for r in rows:
        f, p = r["frame"], r["people"][t.root]
        if not p["observed"]:
            continue
        n += 1
        ratio, iou = p["visible"] / p["observed"], p["iou"]
        if p["visible"] < p["full"] * 0.98 and ratio < L["covered_ratio"] and iou < L["covered_iou"]:
            low[f] = (ratio, iou, p["hidden_by"], p["visible"] / max(1, p["full"]))
        for o, c in p["wrongly_covered"].items():
            (order if any(u.root == o for u in tracks) else cover).setdefault(o, {})[f] = c
    gap = max(1, max((b["frame"] - a["frame"] for a, b in zip(rows, rows[1:])), default=1))
    if low:
        rep.add("occlusion", t, None, {f: 1.0 - v[0] for f, v in low.items()}, gap=gap, confidence="person masks, coarse grid",
                evidence=lambda a, b, w: {"visible_in_scene_against_picture": round(low[w][0], 2), "iou": round(low[w][1], 2), "covered_by": low[w][2], "own_share_visible": round(low[w][3], 2)},
                threshold={"area_ratio": L["covered_ratio"], "iou": L["covered_iou"]}, action="move the person sideways or in depth so that as much is visible as in the source", auto="trial")
    for o, per in cover.items():
        bad = {f: c["cells"] / c["observed"] for f, c in per.items() if c["cells"] / c["observed"] > L["set_cover"]}
        rep.add("occlusion", t, None, bad, other=o, gap=gap, confidence="person masks, coarse grid", order="confirmed mismatch" if len(bad) >= min(3, len(rows)) else "probable mismatch", evidence={"note": "an object covers what the picture shows of the person"},
                threshold={"share": L["set_cover"]}, action="check place and height of the object")
    rep.done("occlusion", t.root, sampled_frames=n, of=len(t.frames), grid_px=RASTER_CELL)
    if len([u for u in tracks if u.shot == t.shot]) > 1:
        for o, per in order.items():
            bad = {f: c["cells"] / c["covered"] for f, c in per.items() if c["covered"] >= L["order_cells"] and c["cells"] / c["covered"] >= L["order_share"]}
            many = len(bad) >= min(3, len(rows)) and max((per[f]["cells"] for f in bad), default=0) >= 2 * L["order_cells"]
            rep.add("depth_order", t, None, bad, other=o, gap=gap, confidence="person masks, coarse grid", order="confirmed mismatch" if many else "probable mismatch",
                    evidence=lambda a, b, w: {"note": f"{o} stands in front of {t.root} in the scene; the picture shows {t.root} there", "share": round(bad[w], 2)},
                    threshold={"share": L["order_share"], "cells": L["order_cells"]}, action="exchange the depth of the two people", auto="trial")
        rep.done("depth_order", t.root, sampled_frames=n)


def reach(t, side, f) -> dict:
    """(v0.8 R4C) Why the arm is not where the source shows it (armreach.py), for the evidence of a finding."""
    from . import armreach as AR
    e = AR.explain(t.model, t.x[f], t.floor, t.cam[f], t.raster, t.seen.get(f), side, bounds=t.limits, height_px=t.height_px, wrist_share=(t.mapping or {}).get("wrist_share", 1.0))
    return {"cause": e["cause"], "why": e["say"], **({"arm_px": {k: e.get(k) for k in ("both_px", "least_px", "least_without_clipping_px")}} if "both_px" in e else {})}


def position(rep, t):
    """Joints far from where the detector saw them, over a stretch."""
    L, seen = LIMITS, 0
    if not t.seen:
        return rep.skip("limb_position", "no detected points", t.root)
    n = max(1, round(L["joint_s"] * rep.fps))
    for j in [f"{s}_{q}" for s in ("left", "right") for q in ("elbow", "wrist", "knee", "ankle")]:
        far = {}
        for f, d in t.seen.items():
            uv = t.pixel(f, t.joint(f, j)) if j in d else None
            if uv:
                seen += 1
                e = math.dist(uv, d[j][:2]) / t.height_px
                if e > L["joint_away"]:
                    far[f] = e
        for a, b in runs(far, 1):
            if b - a + 1 >= min(n, len(t.frames)):
                own = [o for f in range(a, b + 1) if f in far and (o := on_another(rep, t, f, j))]
                other = max({o[0] for o in own}, key=[o[0] for o in own].count) if len(own) >= 0.5 * sum(a <= f <= b for f in far) else None
                sure = other and sum(o[1] for o in own) >= 0.5 * len(own)                       # the other person's arm is the better seen one
                rep.add("limb_position", t, j, {f: far[f] for f in range(a, b + 1) if f in far}, confidence="ambiguous" if other else "detected points", severity="info" if sure else "review",
                        evidence=lambda p, q, w: {"away_px": round(far[w] * t.height_px), "share_of_height": round(far[w], 3), **(reach(t, j.split("_")[0], w) if j.endswith(("wrist", "elbow")) else {}),
                                                  **({"note": f"the detected point lies on the limb of {other}{', which is seen better' if sure else ''}: it may not belong to {t.root}"} if other else {})},
                        threshold={"share_of_height": L["joint_away"], "s": L["joint_s"]}, action="say whose limb this is" if other else "compare the limb with the source", auto="human" if other else "trial")
    if seen:
        rep.done("limb_position", t.root, joint_frames=seen)
    else:
        rep.skip("limb_position", "no detected limb points", t.root)


def on_another(rep, t, f, joint):
    """(person, seen better?) when the detected point lies on the same kind of limb of somebody else: detectors give one arm to two people."""
    mine, kind = t.seen[f][joint], (("shoulder", "elbow"), ("elbow", "wrist")) if joint.endswith(("elbow", "wrist")) else (("hip", "knee"), ("knee", "ankle"))
    for u in rep.tracks:
        d = u.seen.get(f) if u is not t and u.shot == t.shot else None
        for s in ("left", "right") if d else ():
            for a, b in kind:
                a, b = d.get(f"{s}_{a}"), d.get(f"{s}_{b}")
                if a and b and _to_segment(mine, a, b) <= LIMITS["same_point"] * min(t.height_px, u.height_px):
                    return u.root, min(a[2], b[2]) > mine[2]
    return None


def _to_segment(p, a, b) -> float:
    d = (b[0] - a[0], b[1] - a[1])
    k = max(0.0, min(1.0, ((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1]) / ((d[0] ** 2 + d[1] ** 2) or 1.0)))
    return math.hypot(p[0] - a[0] - k * d[0], p[1] - a[1] - k * d[1])


def depth_risk(rep, t):
    """Limbs whose mirror in depth draws the same picture. A straight or strongly foreshortened limb has two readings; the camera cannot tell them
    apart, only anatomy can. A leg is reported when the other reading is possible as well and the more ordinary one: a question, not a defect."""
    L, I = LIMITS, PF.INDEX
    n = max(1, round(L["depth_s"] * rep.fps))
    for s in ("left", "right"):
        for up, low, sign in (("thigh", "shin", -1.0), ("upper_arm", "forearm", 1.0)):
            part, open_ = f"{s}_{up}", {}
            for f in t.frames:
                d = t.depth_share(f, part)
                if abs(d) < L["depth_open"]:
                    continue
                a, b = t.segment(f, part)
                c = t.segment(f, f"{s}_{low}")[1]
                ray = [p - q for p, q in zip(a, t.cam[f].location)]
                nr = math.hypot(*ray)
                ray = [q / nr for q in ray]
                flip = lambda v: [p - 2.0 * sum(x * y for x, y in zip(v, ray)) * q for p, q in zip(v, ray)]
                u, v = [q - p for p, q in zip(a, b)], [q - p for p, q in zip(b, c)]
                mu, mv = flip(u), flip(v)                            # both segments mirrored: the picture (nearly) stays
                tb = t.world[f]["torso"][0]
                x, y, z = ([tb[0], tb[3], tb[6]], [tb[1], tb[4], tb[7]], [tb[2], tb[5], tb[8]])
                dot = lambda p, q: sum(i * j for i, j in zip(p, q))
                if up == "thigh":
                    fwd = math.degrees(math.atan2(dot(mu, z), -dot(mu, y)))
                    bend = math.degrees(math.atan2(dot(mv, z), -dot(mv, y))) - fwd     # a knee bends backwards only
                    now = math.degrees(math.atan2(dot(u, z), -dot(u, y)))
                    ok = -50.0 <= fwd <= 100.0 and bend <= 12.0 and abs(fwd) < abs(now) - 10.0     # and the other reading is the more ordinary one
                else:
                    ok = dot(mu, z) / math.hypot(*mu) > -0.75 and dot(mu, x) * (1 if s == "left" else -1) > -0.6 * math.hypot(*mu)
                if ok and _angle(u, mu) > 40.0:
                    open_[f] = d
            for a, b in runs(open_, 2):
                if b - a + 1 >= min(n, len(t.frames)):
                    rep.add("limb_depth", t, part, {f: open_[f] for f in range(a, b + 1) if f in open_}, severity="review" if up == "thigh" and any(t.detected(f, part) for f in range(a, b + 1)) else "info", gap=2, confidence="ambiguous", order="ambiguous depth",
                            evidence=lambda p, q, w: {"points": "away from the camera" if open_[w] > 0 else "towards the camera", "depth_share": round(open_[w], 2),
                                                      "note": "the same limb pointing the other way in depth would draw almost the same picture"},
                            threshold={"depth_share": L["depth_open"], "s": L["depth_s"]}, action="decide the depth of this limb from the source")
    rep.done("limb_depth", t.root, frames=len(t.frames))


def heading(rep, t):
    L = LIMITS
    doc = (t.mapping or {}).get("heading")
    if not doc:
        rep.skip("body_direction", "shoulders, hips and face are not seen well enough", t.root)
        return VC.direction_limit(rep, t, lambda f: facing(t, f))
    off, wide, n = {}, {}, max(1, round(L["heading_s"] * rep.fps))
    per = {int(f): e for f, e in doc["frames"].items() if int(f) in t.x}
    for f, e in per.items():
        r = t.world[f]["torso"][0]
        d = _wrap(math.degrees(math.atan2(r[3], r[0])) - e["heading"])
        if abs(d) > max(L["heading_deg"], 2.0 * e["sd"]):
            off[f] = d
        if e["sd"] > L["heading_sd_deg"]:
            wide[f] = e["sd"]
    amb = set(doc.get("ambiguous_frames") or [])
    ev = lambda a, b, w: {"scene_deg": round(_wrap(per[w]["heading"] + off.get(w, 0.0)), 1), "picture_deg": round(per[w]["heading"], 1), "uncertainty_deg": round(per[w]["sd"], 1)}
    for a, b in runs(off, 2):
        if b - a + 1 >= min(n, len(t.frames)):
            rep.add("body_direction", t, "torso", {f: off[f] for f in range(a, b + 1) if f in off}, gap=2, confidence="several cues of the picture", evidence=ev,
                    threshold={"deg": L["heading_deg"], "times_uncertainty": 2}, action="turn the body as in the source", auto="trial")
    turned(rep, t, per)
    for a, b in runs({**wide, **{f: per[f]["sd"] for f in amb if f in per}}, 6):
        if b - a + 1 >= min(n, len(t.frames)):
            rep.add("body_direction", t, "torso", {f: per[f]["sd"] for f in range(a, b + 1) if f in wide or f in amb}, gap=6, confidence="ambiguous",
                    severity=lambda p, q, w: "review" if per[w]["sd"] > 1.5 * L["heading_sd_deg"] or amb & set(range(p, q + 1)) else "info",
                    evidence=lambda p, q, w: {"picture_deg": round(per[w]["heading"], 1), "uncertainty_deg": round(per[w]["sd"], 1), "two_directions_possible": bool(amb & set(range(p, q + 1))),
                                              "scene_deg_now": round(_wrap(math.degrees(math.atan2(t.world[w]["torso"][0][3], t.world[w]["torso"][0][0]))), 1),
                                              **({"other_direction_deg": per[g]["alternative"]["heading"]} if (g := w if "alternative" in per[w] else next((h for h in range(p, q + 1) if "alternative" in per.get(h, {})), None)) is not None else {}),
                                              **VC._beside(rep, t, w)},
                    threshold={"uncertainty_deg": L["heading_sd_deg"]}, action="compare the direction of the body with the source")
    sd = sorted(e["sd"] for e in per.values())
    rep.done("body_direction", t.root, frames=len(per), uncertainty_deg={"median": round(sd[len(sd) // 2], 1), "max": round(sd[-1], 1)} if sd else None)


def turned(rep, t, per):
    """A turn of the body that the source does not show. A change of direction is known better than the direction itself, because an error of the
    shoulder width stays the same over a second: on synthetic people half of the turns are right to 9 degrees, but not all; so this is a question."""
    L, w = LIMITS, max(1, round(LIMITS["turn_s"] * rep.fps))
    sc = {f: math.degrees(math.atan2(t.world[f]["torso"][0][3], t.world[f]["torso"][0][0])) for f in per if per[f]["share"] >= 0.75}
    rows = []
    for f in sc:
        for g in range(f + max(2, w // 5), f + w + 1):
            if g in sc:
                a, b = _wrap(sc[g] - sc[f]), _wrap(per[g]["heading"] - per[f]["heading"])
                gap = abs(_wrap(a - b))
                if abs(a) >= L["turn_deg"] and b * math.copysign(1.0, a) < 0.5 * abs(a) and gap >= max(L["turn_gap_deg"], 0.5 * (per[f]["sd"] + per[g]["sd"])):
                    rows.append((gap, f, g, a, b))
    used = set()
    for gap, f, g, a, b in sorted(rows, reverse=True):
        if used & set(range(f, g + 1)):
            continue
        used |= set(range(f, g + 1))
        off = {k: _wrap(sc[k] - per[k]["heading"]) for k in range(f, g + 1) if k in sc}
        rep.add("body_direction", t, "torso", range(f, g + 1), worst=max(off, key=lambda k: abs(off[k])), confidence="change of direction", order="probable mismatch",
                evidence={"scene_turns_deg": round(a, 1), "picture_turns_deg": round(b, 1), "uncertainty_deg": round(0.5 * (per[f]["sd"] + per[g]["sd"]), 1)},
                threshold={"turn_deg": L["turn_deg"], "gap_deg": L["turn_gap_deg"], "within_s": L["turn_s"]}, action="keep the direction as steady as in the source, or say that the body turns here", auto="trial")


def facing(t, f) -> float:
    """World direction of "facing the camera" at this person's place in the picture."""
    from . import headpose as HP
    uv = t.pixel(f, K.apply(t.world[f]["torso"], (0.0, 0.0, 0.0))) or (t.raster.width / 2, t.raster.height / 2)
    rv = HP.view_rotation(t.cam[f], t.raster, *uv)
    return math.degrees(math.atan2(rv[2], -rv[5]))


def head(rep, t):
    """The head's direction from the face points of a few neighbouring frames, against the head of the scene."""
    from . import headpose as HP
    L, est = LIMITS, {}
    cs, inputs = t.solver or (None, {})
    head_px = {int(f): e.get("scale", 1.0) for f, e in (((t.mapping or {}).get("heading") or {}).get("frames") or {}).items()}
    for f in t.frames:
        inp = inputs.get(f)
        if not inp:
            continue
        fw = float(cs.solver.get("face_weight", 0.5)) or 1.0
        pts = {n: (v[0], v[1], min(1.0, v[2] / fw)) for n, v in (inp.get("kps") or {}).items() if n in HP.FACE}
        z = -K.apply(t.inv[f], K.apply(t.world[f]["head"], (0.0, 0.0, 0.0)))[2]
        tb = t.world[f]["torso"][0]
        e = HP.estimate(pts, t.cam[f], t.raster, t.k[f]["fx"] / z * head_px.get(f, 1.0) if z > 0.1 else None, body_yaw=math.degrees(math.atan2(tb[3], tb[0])))
        if e:
            est[f] = e
    if not est:
        return rep.skip("head_direction", "no usable face points", t.root)
    w = max(1, round(0.12 * rep.fps))
    off = {"yaw": {}, "pitch": {}}
    show = {}
    for f in est:
        near = [est[g] for g in range(f - w, f + w + 1) if g in est and est[g]["status"] != "ambiguous"]
        if not near:
            continue
        now = HP.world_angles(t.world[f]["head"][0])
        for i, k in enumerate(("yaw", "pitch")):
            d = sorted(_wrap(now[i] - e[k]) for e in near)[len(near) // 2]
            sd = _med([e[k + "_sd"] for e in near])
            show.setdefault(f, {})[k] = (now[i], _wrap(now[i] - d), sd)
            if abs(d) > max(L[f"head_{k}_deg"], 2.0 * sd):
                off[k][f] = d
    n = max(1, round(L["head_s"] * rep.fps))
    for k, per in off.items():
        for a, b in runs(per, 2):
            if b - a + 1 >= min(n, len(t.frames)):
                rep.add("head_direction", t, "head", {f: per[f] for f in range(a, b + 1) if f in per}, gap=2, confidence="face points",
                        evidence=lambda p, q, w: {"angle": {"yaw": "sideways", "pitch": "up / down (down +)"}[k], "scene_deg": round(show[w][k][0], 1), "picture_deg": round(show[w][k][1], 1),
                                                  "uncertainty_deg": round(show[w][k][2], 1)},
                        threshold={"deg": L[f"head_{k}_deg"], "times_uncertainty": 2}, action="turn the head as in the source", auto="trial")
    open_ = {f: est[f]["yaw_sd"] for f in est if est[f]["status"] == "ambiguous"}
    for a, b in runs(open_, 2):
        if b - a + 1 >= min(n, len(t.frames)):
            rep.add("head_direction", t, "head", {f: open_[f] for f in range(a, b + 1) if f in open_}, gap=2, severity="info", confidence="ambiguous",
                    evidence={"note": "the face points allow another direction of the head"}, threshold=None, action="compare the head with the source")
    miss = len(t.frames) - len(est)
    if len(show) >= 0.5 * len(t.frames):
        rep.done("head_direction", t.root, frames=len(show), without_face=miss)
    else:
        rep.skip("head_direction", f"a face direction could be measured on only {len(show)} of {len(t.frames)} frames", t.root)
    return {k: {f: {"off": _wrap(v[k][0] - v[k][1]), "sd": v[k][2]} for f, v in show.items() if k in v} for k in ("yaw", "pitch")}


# ---------------------------------------------------------------- C temporal

def movement(t: Track, part, f, w: int) -> dict:
    """Did the source move as the scene does between f - 1 and f? The part's drawn segment against the detected one, over a few frames, so that a
    movement one frame early or late still counts as the same movement."""
    if part not in LIMBS:                                    # head and torso have no two joints of their own to compare
        return {"state": "unseen"}
    a, b = max(t.frames[0], f - 1 - w), min(t.frames[-1], f + w)
    near = lambda g, lo, hi: next(((h, t.detected(h, part)) for h in sorted(range(lo, hi + 1), key=lambda h: abs(h - g)) if t.detected(h, part)), None)
    p, q = near(a, t.frames[0], f - 1), near(b, f, t.frames[-1])
    if not p or not q or a - p[0] > 3 or q[0] - b > 3 or f - 1 - p[0] > w + 3 or q[0] - f > w + 3:
        return {"state": "unseen"}
    m0, m1 = t.drawn(p[0], part), t.drawn(q[0], part)
    if not m0 or not m1:
        return {"state": "unseen"}
    dm, dd = (m1[0] - m0[0], m1[1] - m0[1]), (q[1][0] - p[1][0], q[1][1] - p[1][1])
    n = math.hypot(*dm)
    chord = 2.0 * math.sin(math.radians(_angle(t.direction(p[0], part), t.direction(q[0], part)) / 2)) * max(math.hypot(*m0), math.hypot(*m1), 0.02 * t.height_px)
    along = (dm[0] * dd[0] + dm[1] * dd[1]) / (n * n) if n > 1e-6 else 0.0
    if n < LIMITS["seen_share"] * chord:
        return {"state": "in_depth", "drawn_px": round(n, 1), "detected_px": round(math.hypot(*dd), 1)}
    return {"state": "supported" if along >= LIMITS["support"] else "unsupported", "drawn_px": round(n, 1), "detected_px": round(math.hypot(*dd), 1), "followed_share": round(along, 2)}


def temporal(rep: Report, tracks):
    L, fps = LIMITS, rep.fps
    for t in tracks:
        if len(t.frames) < 2:
            for d in REQUIRED["temporal"]:
                rep.none(d, "one picture has no movement", t.root)
            continue
        w, scale, jumps, fast = max(1, round(0.08 * fps)), 24.0 / fps, set(), {}
        for part in PARTS:
            step, state, touch = {}, {}, {}
            for f0, f in zip(t.frames, t.frames[1:]):
                a = _angle(t.direction(f0, part), t.direction(f, part))
                if a <= L["step_deg"] * scale:
                    continue
                step[f] = a
                state[f] = movement(t, part, f, w)
                if "arm" in part:                                    # beside the own body just before or after: a correction pushed it out
                    touch[f] = max((d for g in (f0, f) for q, d in SC.depths(t.model, t.world[g]).items() if part in q and "torso" in q), default=0.0) or near_body(t, f0, part) or near_body(t, f, part)
            for a, b in runs(step, 1):
                fr = {f: step[f] for f in range(a, b + 1) if f in step}
                top = max(fr, key=fr.get)
                total = _angle(t.direction(a - 1, part), t.direction(b, part))
                s = state[top]
                kinds = {state[f]["state"] for f in fr}
                ok = kinds <= {"supported"} or s["state"] == "supported"
                if ok:
                    fast.setdefault(part, set()).update(range(a - MQ.half_window(fps), b + MQ.half_window(fps) + 1))
                    rep.add("sudden_change", t, part, fr, severity="info", confidence="detected points", evidence={"step_deg": round(fr[top], 1), "over_deg": round(total, 1), "source": s,
                            "note": "fast, and the source moves as well"}, threshold={"deg_per_frame": round(L["step_deg"] * scale, 1)}, action="none: a genuine movement")
                    continue
                jumps.add(top)
                blocking = fr[top] >= L["step_block_deg"] and s["state"] in ("unsupported", "in_depth")
                name = "correction_jump" if touch.get(top) else "sudden_change"
                rep.add(name, t, part, fr, severity="blocking" if blocking else "review", confidence="detected points" if s["state"] != "unseen" else "not visible in the source",
                        evidence={"step_deg": round(fr[top], 1), "over_deg": round(total, 1), "source": s,
                                  **({"note": "the arm lies on the own body here: typical of a collision correction"} if touch.get(top) else {})},
                        threshold={"deg_per_frame": round(L["step_deg"] * scale, 1), "blocking_deg": L["step_block_deg"], "source_must_follow": L["support"]},
                        action="spread or remove the jump", auto="trial")
            if part in LIMBS:
                flip = {}
                for f in t.frames[w:]:
                    d0, d1 = t.depth_share(f - w, part), t.depth_share(f, part)
                    ang = _angle(t.direction(f - w, part), t.direction(f, part))
                    if d0 * d1 < 0 and min(abs(d0), abs(d1)) > 0.2 and ang > L["flip_deg"]:
                        s = movement(t, part, f, w)
                        if s["state"] != "supported":
                            flip[f] = ang
                rep.add("depth_flip", t, part, flip, gap=w + 1, evidence=lambda a, b, x: {"turn_deg": round(flip[x], 1), "from": round(t.depth_share(x - w, part), 2), "to": round(t.depth_share(x, part), 2),
                        "source": movement(t, part, x, w)}, threshold={"deg": L["flip_deg"], "frames": w}, action="one depth for the whole movement", auto="trial")
        for d in ("sudden_change", "depth_flip", "correction_jump"):
            rep.done(d, t.root, frames=len(t.frames))
        if len(t.frames) < 12:
            for d in ("vibration", "gesture_timing"):
                rep.skip(d, "fewer than 12 frames", t.root)
            continue
        hf, quick = MQ.part_hf(t.model, t.x, t.floor, fps), []
        for part, per in hf.items():
            real = set().union(*(fast.get(p, ()) for p in (part, part.replace("forearm", "upper_arm").replace("shin", "thigh"))))     # a genuine fast gesture is no shaking
            h = MQ.half_window(fps)                              # shaking goes to and fro on the spot; a limb that gets somewhere is moving
            still = {f for f in t.frames if _angle(t.direction(max(t.frames[0], f - h), part), t.direction(min(t.frames[-1], f + h), part)) < L["hf_still_deg"]}
            v = sorted(q for f, q in per.items() if q is not None and f in still and f not in real)
            if len(v) < 6:
                quick.append(part)
                continue
            m = v[len(v) // 2] if v else 0.0
            lim = L["hf_deg"].get(part, L["hf_deg"]["limb"])
            if m > lim:
                rep.add("vibration", t, part, [t.frames[0], t.frames[-1]], gap=len(t.frames), severity="blocking" if m > 3 * lim else "review", evidence={"shake_deg_median": round(m, 3)},
                        threshold={"deg": lim}, action="yb reconstruct stabilize", auto="stabilize")
        rep.done("vibration", t.root, frames=len(t.frames), **({"moving_fast_all_the_time": quick} if quick else {}))
        timing(rep, t)


def near_body(t, f, part) -> bool:
    """The forearm or upper arm lies within 1 cm of the torso block (sampled along its middle line)."""
    m, w = t.model, t.world[f]
    lo, hi = m.bbox["torso"]
    r = m.bbox[part][1][0]
    inv = K.inverse(w["torso"])
    n = m.bbox[part][1][1]
    for i in range(5):
        q = K.apply(inv, K.apply(w[part], (0.0, n * (0.3 + 0.7 * i / 4), 0.0)))
        d = math.hypot(*(max(0.0, lo[j] - q[j], q[j] - hi[j]) for j in range(3)))
        if d - r < 0.01:
            return True
    return False


def timing(rep, t):
    """Wrists against the shoulders: does the gesture of the scene run with the one of the source?"""
    L, n = LIMITS, 0
    for s in ("left", "right"):
        a, b = {}, {}
        for f, d in t.seen.items():
            if f"{s}_wrist" in d and f"{s}_shoulder" in d:
                p, q = t.pixel(f, t.joint(f, f"{s}_wrist")), t.pixel(f, t.joint(f, f"{s}_shoulder"))
                if p and q:
                    a[f], b[f] = [p[i] - q[i] for i in (0, 1)], [d[f"{s}_wrist"][i] - d[f"{s}_shoulder"][i] for i in (0, 1)]
        # only connected stretches: a hole in the detections is no movement
        for lo, hi in runs(b, 2):
            fr = [f for f in b if lo <= f <= hi]
            if len(fr) < 12:
                continue
            mean = [sum(b[f][i] for f in fr) / len(fr) for i in (0, 1)]
            amp = math.sqrt(sum(math.dist(b[f], mean) ** 2 for f in fr) / len(fr)) / t.height_px
            if amp < L["gesture_amplitude"]:
                continue
            n += 1
            r = MQ.amplitude_lag({f: a[f] for f in fr}, {f: b[f] for f in fr}, rep.fps)
            if r["correlation"] is None:
                continue
            late = abs(r["lag_frames"]) >= L["lag_frames"] and r["correlation"] >= 0.8
            if late or r["correlation"] < L["gesture_corr"]:
                rep.add("gesture_timing", t, f"{s}_wrist", [lo, hi], gap=hi - lo, confidence="detected points",
                        evidence={"lag_frames": r["lag_frames"], "agreement": r["correlation"], "size_against_source": r["amplitude_ratio"], "note": "early or late" if late else "another movement than the source"},
                        threshold={"lag_frames": L["lag_frames"], "agreement": L["gesture_corr"]}, action="compare the gesture with the source")
    if n:
        rep.done("gesture_timing", t.root, gestures=n)
    elif t.seen:
        rep.done("gesture_timing", t.root, gestures=0, note="the source shows no large gesture of a visible wrist")
    else:
        rep.skip("gesture_timing", "no detected points", t.root)


# ---------------------------------------------------------------- D contact

def contact(rep: Report, tracks, objects, statements, plan, spec, start):
    from . import contactphase as PH
    L = LIMITS
    by = {t.root: t for t in tracks}
    entry = lambda t, part, f: max((_angle(t.direction(g - 1, part), t.direction(g, part)) for g in range(f - 1, f + 2) if g - 1 in t.x and g in t.x), default=0.0)
    if objects:
        from . import contacts as CT
        from .errors import PipelineError
        try:
            res = CT.evaluate(plan, objects, CT.resolve(objects, plan), spec, frame_start=start)
        except PipelineError as e:                                    # for example an object that this scene does not have
            res = {"contacts": []}
            rep.skip("object_contact", f"the declared contacts do not fit this scene ({e})"[:200])
        for c in res["contacts"]:
            t, part = by.get(c["character"]), c["proxy"]["part"]
            if t is None:
                rep.skip("object_contact", f"contact {c['id']} names a person who is not in the scene", c["character"])
                continue
            for state, sev, text in (("penetrating", "review", "the hand goes into the object"), ("separated", "review", "the hand is not on the object"), ("near", "info", "just off the object")):
                fr = {r["source_frame"]: r["penetration_m"] if state == "penetrating" else r["outside_m"] for r in c["frames"] if r["enforced"] and r["state"] == state}
                rep.add("object_contact", t, part, fr, other=c["object"], severity=sev, evidence=lambda a, b, w: {"note": text, "cm": round(100 * fr[w], 1), "contact": c["id"]},
                        threshold={"tolerance": "contact document", "penetration_cm": 0.5}, action="bring the hand onto the object", auto="trial")
            for name, f in (("entry", c["interval"][0]), ("release", c["interval"][1] + 1)):
                d = entry(t, part, f) if f - 1 in t.x and f in t.x else 0.0
                m = movement(t, part, f, max(1, round(0.08 * rep.fps))) if d > L["entry_deg"] else None
                if m and m["state"] != "supported":
                    rep.add("object_contact", t, part, [f], other=c["object"], evidence={"note": f"abrupt {name}", "step_deg": round(d, 1), "source": m, "contact": c["id"]},
                            threshold={"deg_per_frame": L["entry_deg"]}, action=f"spread the {name} over more frames", auto="trial")
            rep.done("object_contact", t.root, contact=c["id"], enforced_frames=c["enforced_frames"], in_tolerance=c["frames_in_tolerance"])
    else:
        rep.skip("object_contact", "no contact with an object is declared (--contacts); whether one is missing is not known")
    # hands on the own body: found here from the picture (bodycontact.detect), stated by a person, and measured on the bodies: three things
    listed = []
    for t in tracks:
        doc = t.contacts
        if doc is None:
            rep.skip("body_contact", "no detected points of the hands", t.root)
        else:
            rep.done("body_contact", t.root, stretches=len(doc["intervals"]))
        mine, review = CSC.scoped(statements, character=t.root, shot=t.shot, selected=[u.root for u in tracks if u.shot == t.shot], frames=[t.frames[0], t.frames[-1]])
        for c in review:
            rep.add("body_contact", t, f"{c['side']}_hand", [max(c["frames"][0], t.frames[0])], severity="review", confidence="unclear statement", evidence={"note": "a stated contact was not used: " + c["why"]},
                    action="say which person, shot, hand and target the statement is about")
        told = [c for c in mine if PH.target_part(c)]
        rows = [(c["side"], c["frames"], c["status"], None, PH.target_part(c)) for c in told]
        for e in (doc or {}).get("intervals", []):
            if e["state"] in ("supported", "possible") and not any(c["side"] == e["side"] and c["frames"][0] <= e["frames"][1] and c["frames"][1] >= e["frames"][0] for c in told):
                rows.append((e["side"], e["frames"], "proposed", e, "torso"))
        for side, fr, status, e, goal in rows:
            v = PH.verify(t.model, t.world, side, fr, goal)
            listed.append({"character": t.root, "shot": t.shot, "part": "hand", "side": side, "target": {"character": t.root, "part": goal}, "frames": fr, "status": status, "proposed": status == "proposed",
                           "confirmed": status == "confirmed", "assumed": status == "assumed", "verified": v["state"] == "verified", "failed": status in ("confirmed", "assumed") and v["state"] == "failed", "measured": v})
            if status == "assumed":
                rep.add("body_contact", t, f"{side}_hand", [fr[0]], severity="review", confidence="assumption of an experiment",
                        evidence={"state": "assumed", "note": "this scene was made with a contact that nobody has confirmed", "frames": fr}, action="say whether this contact exists in the source")
            if v["state"] == "verified" and status in ("confirmed", "assumed"):
                part = f"{side}_forearm"
                for name, f in (("start", fr[0]), ("release", fr[1] + 1)):
                    d = entry(t, part, f) if f - 1 in t.x and f in t.x else 0.0
                    m = movement(t, part, f, max(1, round(0.08 * rep.fps))) if d > L["entry_deg"] else None
                    if m and m["state"] != "supported":
                        rep.add("body_contact", t, f"{side}_hand", [f], confidence="measured", evidence={"state": f"abrupt {name}", "step_deg": round(d, 1), "source": m}, threshold={"deg_per_frame": L["entry_deg"]},
                                action=f"spread the {name} of the contact over more frames", auto="trial")
            if v["state"] == "verified" or status == "rejected":
                continue
            rep.add("body_contact", t, f"{side}_hand", range(fr[0], fr[1] + 1), worst=v.get("worst_frame"), severity="review",
                    confidence={"confirmed": "stated by a person", "assumed": "assumption of an experiment"}.get(status, "ambiguous"),
                    evidence={"state": f"{status}, but the hand is not on the body" if status in ("confirmed", "assumed") else "the hand of the source rests over the body; the scene's hand does not touch it",
                              "gap_cm_median": round(100 * v.get("median_gap_m", 0.0), 1), **({"probability": e.get("probability"), "region": e.get("region")} if e else {})},
                    threshold={"gap_cm": 100 * CSC.HEIGHT_M, "share_of_frames": CSC.SHARE},
                    action="bring the hand onto the body" if status in ("confirmed", "assumed") else f"say whether the {side} hand touches the body (yb contact body, or solver.body_contact_confirmed)", auto="after an answer")
    return listed


# ---------------------------------------------------------------- the inspection

def _bodies(plan, spec, contacts, start):
    from . import collisions as CO
    r = CO.check(plan, spec, contacts=contacts, frame_start=start)
    rows = {"events": [{"character": e["character"], "part": e["part"], "other": e["object"], "source_frames": e["source_frames"], "max_depth_m": e["max_depth_m"], "worst_frame": e["source_frames"][0]}
                       for e in r["events"] if e["class"] == "penetration" and not e["between_characters"]], "between_characters": []}
    pairs = {}                                            # two people: one finding per pair and stretch, with the deepest pair of parts
    for e in r["events"]:
        if e["class"] == "penetration" and e["between_characters"]:
            o, op = e["object"].split(":")
            key = tuple(sorted((e["character"], o)))
            mine, his = (e["part"], op) if key[0] == e["character"] else (op, e["part"])
            for f in range(e["source_frames"][0], e["source_frames"][1] + 1):
                if e["max_depth_m"] > pairs.setdefault(key, {}).get(f, (0.0,))[0]:
                    pairs[key][f] = (e["max_depth_m"], mine, his)
    for (x, y), per in pairs.items():
        for a, b in runs(per):
            w = max((f for f in range(a, b + 1) if f in per), key=lambda f: per[f][0])    # a run may bridge a frame without contact
            rows["between_characters"].append({"character": x, "part": per[w][1], "other": f"{y}:{per[w][2]}", "source_frames": [a, b], "max_depth_m": per[w][0], "worst_frame": w})
    return {**rows, "solids": sum(len(v) for v in CO.shot_solids(plan).values()), "character_frames": sum((s["frames"][1] - s["frames"][0] + 1) * len(s.get("characters") or []) for s in plan["shots"])}


def _arms(plan, spec, evidence, mapping, frames):
    from . import armvis as AV
    return AV.check(plan, spec, evidence, mapping, frames)["segments"]


def _measure(tracks, observations, spec, masks=None):
    """The source measured again for this inspection, with fixed settings and the distances of the FINAL plan: direction of the body, place of the wrist,
    hands over the body. Uses the measuring parts of the solver (inputs, cues); no pose is fitted."""
    from . import reconschema as RS
    from . import reconstruct as RC
    from . import recon_solver as R
    from . import shots as SH
    lost = {}
    for shot in sorted({t.shot for t in tracks}):
        here = [t for t in tracks if t.shot == shot and t.seen]
        if not here:
            continue
        obs = SH.view(observations, shot) if len(SH.segments_of(observations)) > 1 else observations
        raw = RC.draft_constraints(obs, "0" * 64)[0]
        raw["tracks"] = {"selected": [{"track_id": t.track_id, "character": t.root, "mapping_status": "proposed",
                                       **({"height_m": t.ch["height_m"]} if t.ch.get("height_m") else {})} for t in here]}
        raw.pop("characters", None)
        raw["solver"] = {"profile": "v0.8r3b", "arm_visibility": False, "body_contact": "propose", "heading_momentum": True}
        con = RS.validate_constraints(copy.deepcopy(raw), observations=obs, spec=spec)
        tr = {q["track_id"]: q for q in obs["tracks"]}
        for t in here:
            ctx = {"solver": con["solver"], "spec": spec, "cameras": t.cam, "raster": t.raster, "observations": obs, "selected": [u.root for u in here], "occluder_boxes": None, "occluder_cells": None,
                   "floor_z": t.floor, "score_floor": float(obs["config"]["keypoint_min_score"]), "masks": masks, "arm_evidence": None,
                   "detections": {d["id"]: d for d in obs["detections"]}, "frame_detections": {}, "fps": t.fps, "events": []}
            sel = next(s for s in con["tracks"]["selected"] if s["character"] == t.root)
            try:
                cs = R.CharacterSolver(sel, con["characters"][t.root], tr[t.track_id], ctx)
                cs.estimate_mapping(t.x)
                t.mapping, t.contacts = cs.mapping_doc, getattr(cs, "body_contacts", None)
                t.solver = (cs, {f: cs.frame_inputs(f) for f in cs.rows if f in t.x and not cs.rows[f]["predicted"]})
            except Exception as e:                                       # a measurement that fails is a check that was not made, never a pass
                lost[t.root] = f"{type(e).__name__}: {e}"[:200]
    return lost


def inspect(plan: dict, spec: dict, *, observations: dict | None = None, mask_cells=None, masks=None, evidence: dict | None = None, mapping: dict | None = None,
            contacts: dict | None = None, statements=(), record: dict | None = None, workers: int = 0, every_s: float = 0.5) -> dict:
    """plan: a VALIDATED scene plan. mask_cells(track_id, frames, cell_px) -> {source frame: cells}. contacts: a validated contact document.
    statements: a person's answers (solver.body_contact_confirmed). record: only for its own open doubts."""
    t0 = time.perf_counter()
    given, plan = plan, one_shot(plan)
    start = plan["scene"].get("frame_start", 1)
    a, b = str(plan["source"]["fps"]).split("/") if "/" in str(plan["source"]["fps"]) else (plan["source"]["fps"], 1)
    fps, mapping = float(a) / float(b), mapping or {}
    rep, clock = Report(fps), {}
    tracks = [Track(plan, spec, s, r, start, fps, observations, mapping.get(r)) for s in plan["shots"] for r in s.get("characters") or []]
    lost = _measure(tracks, observations, spec, masks) if observations else {}
    clock["measure_source_s"] = round(time.perf_counter() - t0, 1)
    observed, wanted = {}, set()
    for s in plan["shots"]:
        n = max(1, round(every_s * fps))
        lo, hi = s["frames"]
        wanted |= {*range(lo, hi + 1, n), hi}
    if mask_cells:
        for t in tracks:
            if t.track_id:
                observed[t.root] = mask_cells(t.track_id, [f - start for f in wanted if f - start in t.x], RASTER_CELL)
    con = [c for c in (contacts or {}).get("contacts") or []] or None
    calls = {"self": (SC.check, (plan, spec), {"frame_start": start, "fps": fps}), "bodies": (_bodies, (plan, spec, con, start), {})}
    lists = {"raster": [(VC.raster, (plan, spec, f, start, observed), {}) for f in sorted(wanted)] if observed else [], "arms": []}
    if evidence:
        ev = evidence.get("measured") or evidence
        fr = list(range(plan["scene"]["frame_start"], plan["scene"]["frame_end"] + 1))
        lists["arms"] = [(_arms, (plan, spec, ev, mapping, fr[i::12]), {}) for i in range(12) if fr[i::12]]
    t1 = time.perf_counter()
    workers = workers or max(1, min(8, (os.cpu_count() or 2) - 2))
    jobs = {}
    if workers > 1:
        with cf.ProcessPoolExecutor(workers) as ex:
            one = {k: ex.submit(fn, *ar, **kw) for k, (fn, ar, kw) in calls.items()}
            many = {k: [ex.submit(fn, *ar, **kw) for fn, ar, kw in v] for k, v in lists.items()}
            jobs = {k: v.result() for k, v in one.items()}
            many = {k: [q.result() for q in v] for k, v in many.items()}
    else:
        jobs = {k: fn(*ar, **kw) for k, (fn, ar, kw) in calls.items()}
        many = {k: [fn(*ar, **kw) for fn, ar, kw in v] for k, v in lists.items()}
    jobs["raster"] = many["raster"]
    if many["arms"]:
        jobs["arms"] = {}
        for part in many["arms"]:
            for r, segs in part.items():
                for p, per in segs.items():
                    jobs["arms"].setdefault(r, {}).setdefault(p, {}).update(per)
    clock["bodies_and_raster_s"] = round(time.perf_counter() - t1, 1)
    t2 = time.perf_counter()
    rep.tracks = tracks
    physical(rep, tracks, jobs, contacts)
    tables, angles = visual(rep, tracks, jobs, (evidence or {}).get("measured") or evidence, observed)
    VC.placement(rep, tracks, plan, start)
    temporal(rep, tracks)
    VC.movement(rep, tracks)
    listed = contact(rep, tracks, contacts, statements, plan, spec, start)
    for r, why in lost.items():
        for d in ("body_direction", "head_direction", "body_contact"):
            rep.skip(d, f"the source could not be measured ({why})", r)
    clock["detectors_s"] = round(time.perf_counter() - t2, 1)
    doubts = supplement(record, {t.root for t in tracks}) if record else None
    order = {"blocking": 0, "review": 1, "info": 2}
    rows = sorted(rep.rows, key=lambda r: (order[r["severity"]], r["source_frames"][0], r["character"] or "", r["detector"], r["part"] or ""))
    rows = [{"id": f"I{i + 1:03d}", "category": next(c for c, d in REQUIRED.items() if r["detector"] in d), **r, "picture": None} for i, r in enumerate(rows)]
    who = FG.identity(given, record)
    smoothed = _smoothed(record)
    FG.requests(rows, who, contacts=listed, fps=fps, smoothed=smoothed)
    end = result(rows, rep.checks)
    groups = FG.decisions(rows, fps)
    clock["total_s"] = round(time.perf_counter() - t0, 1)
    return {"schema": SCHEMA, "policy": FG.policy(end, groups), "decisions": groups, "findings_schema": FINDINGS, "frames": plan["source"]["frame_count"], "fps": fps, "frame_start": start, "limits": LIMITS, "limits_source": "ours, provisional; not workbench rules",
            "coverage": coverage(rep.checks), "findings": rows, "contacts": listed, "result": end, "part_visibility": tables, "measurements": angles, "input": who, "smoothed": smoothed, "render_validation": {"status": "not_checked", "reason": "no Blender scene was given (--render SCENE.blend)"}, "kind": "geometry of the plan; not the rendered scene (yb inspect --render)",
            "solver_doubts": doubts, "seconds": clock,
            "independence": "no detector reads the solver's cost, candidates or flags; solver_doubts is a list beside the findings and changes no result"}


def _smoothed(record) -> bool | None:
    """Was the record made by `yb reconstruct stabilize`? (its frames then carry `stabilized`). None = no record was given: not known."""
    if record is None:
        return None
    shots = (record or {}).get("segments") or [record or {}]
    return any(d.get("stabilized") for sg in shots for ch in (sg.get("solver_result") or {}).get("characters") or [] for d in ch.get("per_frame") or [])


def supplement(record, roots) -> list:
    from . import visualfindings as VF
    return [{"character": r, "shot": s, "flag": q.get("flag"), "frames": q.get("frames") or ([q["frame"]] if q.get("frame") is not None else None), "detail": q.get("detail")}
            for s, r, q in VF.record_flags(record) if r in roots]


def coverage(checks: dict) -> dict:
    out = {c: {d: checks.get(d) or {"status": "not_checked", "reason": "the detector did not run"} for d in names} for c, names in REQUIRED.items()}
    out["not_covered"] = {k: {"status": "not_checked", "reason": v} for k, v in NOT_COVERED.items()}
    return out


def result(rows: list, checks: dict) -> dict:
    """One word for the whole, and every fact behind it: something missing stays visible beside a defect, and a missing check is never a pass."""
    n = {s: sum(r["severity"] == s for r in rows) for s in ("blocking", "review", "info")}
    gaps = {d: (checks.get(d) or {}).get("reason", "the detector did not run") for c in REQUIRED.values() for d in c
            if (checks.get(d) or {"status": "not_checked"})["status"] in ("not_checked", "partly_checked")}
    status = "blocking_defects" if n["blocking"] else "incomplete_inspection" if gaps else "human_review_required" if n["review"] else "all_required_checks_passed"
    return {"status": status, "blocking_defects": n["blocking"], "human_review_required": n["review"], "info": n["info"], "inspection_complete": not gaps, "missing_checks": gaps,
            "note": "internal inspection with provisional limits; not official QC, not an approval"}


def conclude(doc: dict) -> None:
    """Status, questions and correction entries again, after findings were added (rendercheck.py)."""
    checks = {d: c for cat, per in doc["coverage"].items() if cat != "not_covered" for d, c in per.items()}
    FG.requests(doc["findings"], doc["input"], contacts=doc.get("contacts") or (), fps=doc["fps"], smoothed=bool(doc.get("smoothed")))
    doc["result"] = result(doc["findings"], checks)
    doc["decisions"] = FG.decisions(doc["findings"], doc["fps"])
    doc["policy"] = FG.policy(doc["result"], doc["decisions"])


def text(doc: dict, limit: int = 25, *, every: bool = False) -> list:
    r = doc["result"]
    out = [f"Inspection: {r['status'].replace('_', ' ').upper()} ({r['blocking_defects']} blocking, {r['human_review_required']} to review, {r['info']} info; "
           f"{'all required checks made' if r['inspection_complete'] else str(len(r['missing_checks'])) + ' required checks missing or partial'}; {doc['seconds']['total_s']} s)"]
    p = doc.get("policy") or {}
    if p:
        out.insert(0, f"Status: {p['status']} (internal; official QC neither changes it nor is changed by it)")
    for d in doc.get("decisions") or []:
        a, b = min(i[0] for i in d["source_intervals"]), max(i[1] for i in d["source_intervals"])
        out.append(f"  {d['id']} {d['severity']:<8} shot {d['shot']} {d['character']} {d['topic']}: source {a}-{b}, look at {d['worst_frame']} ({d['worst_seconds']} s): {'; '.join(d['reasons'][:2])} [{', '.join(d['findings'])}] {d['eligibility']}")
    v = doc.get("render_validation") or {}
    out.append("  Blender scene: " + (f"not checked ({v['reason']})" if v.get("status") == "not_checked" else
                                      f"{v['status']} on {len(v['frames'])} frames ({v['blender_seconds']} s)" + "".join(f"; {b['text']}" for b in v["problems"][:3])))
    if not every:
        shown = []
    else:
        shown = [q for q in doc["findings"] if q["severity"] != "info"]
    for q in shown[:limit]:
        a, b = q["source_frames"]
        ev = ", ".join(f"{k} {v}" for k, v in q["evidence"].items() if isinstance(v, (int, float, str)) and k not in ("note", "worst_value"))
        out.append(f"  {q['id']} {q['severity']:<8} {q['detector']:<22} {q['character']} {q['part'] or ''}{' / ' + q['other'] if q.get('other') else ''} source {a}-{b} (worst {q['worst_frame']}): {ev[:150]}")
    if len(shown) > limit:
        out.append(f"  ... and {len(shown) - limit} more (see --json or --out)")
    for d, why in r["missing_checks"].items():
        out.append(f"  not checked: {d}: {why}")
    out.append("  not covered: " + "; ".join(f"{k} ({v['reason']})" for k, v in doc["coverage"]["not_covered"].items()))
    return out
