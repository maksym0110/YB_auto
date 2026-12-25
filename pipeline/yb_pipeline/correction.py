"""(v0.8 R4C) One form for every correction of a finished scene (docs/CORRECTION_INTERFACE.md). Stdlib only.

A finding of `yb inspect` carries a request (`yb.correction-request/1`). This module takes ONE request and carries it to ONE candidate:

    admit      is the request about exactly this plan, record and source, and may a correction be tried at all? else `Refused`
    adapter    an existing tool behind one signature; it gets the poses of one person in one shot and returns new poses of the same frames
    patch      the neutral form of the result (`yb.pose-patch/1`): only the values that changed; it can be put on a plan and on a record
    scope      what changed is compared with what was allowed to change, on the finished plan; anything else makes the candidate `failed`
    judge      two reports of `yb inspect` (before, after) and the direct measurements decide; the adapter's own opinion is not asked

It writes no task state, registers nothing, selects nothing, and never turns an assumption into a fact: a candidate that rests on an assumed statement
stays `needs_person`. It is not a correction loop: nothing here looks for the next finding or tries again."""
from __future__ import annotations

import copy
import math

from . import contactphase as CP
from . import contactscope as CSC
from . import findinggroups as FG
from . import kinematics as K
from . import motionquality as MQ
from . import posefit as PF
from . import visualinspect as VI
from .basemodel import PARTS
from .errors import ValidationError
from .findinggroups import digest, identity
from .sceneplan import one_shot, validate_plan

SCHEMA = "yb.correction-candidate/1"
PATCH = "yb.pose-patch/1"
STATES = ("failed", "candidate", "accepted", "rejected", "needs_person")
ARM = lambda side: [f"{side}_upper_arm", f"{side}_forearm"]
ROOT = ("root_x", "root_y", "root_yaw", "torso_z")
EDGE = 4                                 # frames a correction may ease in and out over (selfguard.REACH)
LIMITS = {"wrist_worse_share": 0.01, "elbow_worse_share": 0.02, "step_worse_deg": 3.0, "worse": 1.10, "same_deg": 0.01, "same_m": 1e-4}
MAGNITUDE = ("depth_cm", "away_px", "step_deg", "speed_m_s", "shake_deg_median", "gap_cm_median", "turn_deg", "m_s2")


class Refused(ValidationError):
    """The request must not be carried out; `reason` is one fixed word."""

    def __init__(self, reason: str, message: str):
        super().__init__(f"{reason}: {message}")
        self.reason = reason


class Target:
    """A plan (as written), optionally the record it was built from, and the detections of the source."""

    def __init__(self, raw: dict, spec: dict, *, record: dict | None = None, observations: dict | None = None, mapping: dict | None = None):
        self.raw, self.spec, self.record, self.observations, self.mapping = raw, spec, record, observations, mapping or {}
        self.plan = validate_plan(raw, spec=spec)
        self.id = identity(self.plan, record)
        self.view = one_shot(self.plan)
        self.start = self.view["scene"].get("frame_start", 1)
        a, _, b = str(self.view["source"]["fps"]).partition("/")
        self.fps = float(a) / float(b or 1)

    def shot(self, name):
        return next((s for s in self.view["shots"] if s["id"] == name), None)

    def track(self, root, shot, plan=None):
        return VI.Track(plan or self.view, self.spec, self.shot(shot), root, self.start, self.fps, self.observations, self.mapping.get(root))


# ---------------------------------------------------------------- 1 may it be tried

def admit(request: dict, target: Target, *, answer: dict | None = None) -> dict:
    """The scope of the correction, or `Refused`. answer = what a PERSON said about a finding that waits for one (a statement, contactscope.py)."""
    if not isinstance(request, dict) or request.get("schema") != FG.SCHEMA:
        raise Refused("schema", f"expected {FG.SCHEMA}")
    said = request.get("input") or {}
    for key, reason, what in (("plan_sha256", "stale_plan", "plan"), ("source_sha256", "wrong_source", "source clip")):
        if (key != "source_sha256" or said.get(key)) and said.get(key) != target.id[key]:
            raise Refused(reason, f"the request was written for another {what} ({str(said.get(key))[:12]}, here {str(target.id[key])[:12]})")
    if said.get("record") != target.id["record"]:
        raise Refused("wrong_record", f"the request names record {said.get('record')}, given is {target.id['record']}")
    if said.get("record") and said.get("record_sha256") != target.id["record_sha256"]:
        raise Refused("stale_record", "the record was changed after the inspection, or the request does not say which version it saw")
    shot = target.shot(request.get("shot"))
    if shot is None:
        raise Refused("wrong_shot", f"no shot {request.get('shot')!r} in this plan")
    root = request.get("character")
    if root not in (shot.get("characters") or []):
        raise Refused("wrong_character", f"{root!r} is not in shot {shot['id']}")
    lo, hi = (f - target.start for f in shot["frames"])
    a, b = request["source_interval"]
    if not lo <= a <= b <= hi:
        raise Refused("wrong_frames", f"source frames {a}-{b} do not lie in shot {shot['id']} ({lo}-{hi}); a correction never crosses a cut")
    e = request.get("eligibility")
    if e not in FG.ELIGIBLE or e == "UNSUPPORTED":
        raise Refused("unsupported", "no correction exists for this finding")
    if e == "HUMAN" and not (answer and answer.get("status") == "confirmed" and (answer.get("source") or {}).get("kind") == "person") and not (answer and answer.get("status") == "assumed"):
        raise Refused("needs_person", "a person decides this first")
    name = request.get("adapter")
    if name not in ADAPTERS:
        raise Refused("no_adapter", f"{request.get('method')}: not ready ({DISABLED.get(request.get('defect_type'), 'no adapter')})")
    parts, whole = ADAPTERS[name]["parts"](request), ADAPTERS[name].get("whole_shot")
    if not parts:
        raise Refused("wrong_part", f"{name} does not work on {request.get('body_part')!r}")
    if whole:
        a, b = lo, hi
    elif name == "contact_body" and answer:                                          # the statement says how long the hand rests, not the finding
        a, b = max(lo, answer["frames"][0]), min(hi, answer["frames"][1])
        if a > b:
            raise Refused("wrong_statement", f"source frames {answer['frames'][0]}-{answer['frames'][1]} of the statement do not lie in shot {shot['id']}")
    edge = ADAPTERS[name].get("edge", EDGE)
    n = 0 if whole else request.get("transition_frames") or (edge(target.fps) if callable(edge) else edge)
    return {"character": root, "shot": shot["id"], "shot_frames": [lo, hi], "parts": parts, "root": bool(ADAPTERS[name].get("root")), "frames": [a, b],
            "transitions": {"in": [max(lo, a - n), a - 1] if a > lo and n else None, "out": [b + 1, min(hi, b + n)] if b < hi and n else None},
            "allowed": [max(lo, a - n), min(hi, b + n)], "protected": request.get("protected") or FG.PROTECTED}


# ---------------------------------------------------------------- 2 adapters: (target, track, scope, request, statement) -> (new poses, facts)

def _self_guard(target, t, scope, request, statement):
    """The bounded turn of an arm out of the own body (selfguard.py), on the finished poses."""
    from . import selfguard as SG
    lo, hi = scope["allowed"]
    xs = {f: x for f, x in t.x.items() if lo <= f <= hi}
    touch = {}
    for c in [statement] if statement else []:
        for f in range(c["frames"][0], c["frames"][1] + 1):
            touch.setdefault(f, set()).add(f"{c['side']}_forearm")
    res = SG.guard_track(t.model, xs, contact_parts=touch, before=xs)
    mine = {PF.INDEX[n] for n in _channels(scope["parts"], False)}                 # the tool clears both arms; only the one that was asked for is taken
    side = scope["parts"][0].split("_")[0]
    done, left = [c for c in res["report"]["corrections"] if c["limb"] == f"{side}_arm"], res["report"]["unresolved"]
    deep = [u["depth_m"] for u in left if any(p.startswith(side) and "arm" in p for p in (u["part"], u["other_part"]))]
    why = {"failed": f"the arm is up to {1000 * max(deep):.0f} mm inside the body and a turn of at most {SG.MAX_DEG:.0f} degrees does not free it; the poses need a new solve or a correction by a person"} if deep and not done else {}
    return ({f: [v if i in mine else u for i, (u, v) in enumerate(zip(t.x[f], x))] for f, x in res["x"].items()}, {"corrections": done, "unresolved": left, **why})


def _contact_body(target, t, scope, request, statement):
    """A hand on the own body (contactphase.py). Needs a statement: confirmed by a person, or assumed for an experiment."""
    if not statement:
        raise Refused("needs_person", "a contact is carried out only for a statement: who, which hand, where, which frames")
    mine, back = CSC.scoped([statement], character=t.root, shot=t.shot, selected=target.shot(t.shot)["characters"], frames=scope["shot_frames"])
    if not mine:
        raise Refused("wrong_statement", back[0]["why"] if back else "the statement is about somebody else")
    if not t.seen:
        raise Refused("no_evidence", "no detected points of this person")
    VI._measure([t], target.observations, target.spec)
    xs, docs = CP.carry_out(t.model, t.x, floor=t.floor, cameras=t.cam, raster=t.raster, points=t.seen, fps=target.fps, statements=mine, bounds=t.limits, wrist_share=(t.mapping or {}).get("wrist_share", 1.0), height_px=t.height_px)
    return xs, {"contact": docs[0], **({"failed": docs[0].get("why") or docs[0]["state"]} if not docs[0].get("applied") else {})}


def _stabilize(target, t, scope, request, statement):
    """Smoothing of one person over one whole shot (stabilize2.py, auto-v2) with the own-body guard."""
    from . import selfguard as SG
    from . import stabilize as ST
    from . import stabilize2 as S2
    if len(t.x) < 12:
        raise Refused("too_short", "smoothing needs a movement")
    limits = ST._limits_for(None, t.root)
    a = S2.stabilize_track(t.model, t.x, fps=target.fps, floor=t.floor, limits=limits, detections=MQ.detections_of(target.observations, t.track_id) if target.observations and t.track_id else None,
                           cameras=t.cam, raster=t.raster, root=t.root)
    g = SG.guard_track(t.model, a["x"], limits=limits, before=t.x, between=True, legs=True)
    return g["x"], {"unresolved": g["report"]["unresolved"]}


_side = lambda r: next((s for s in ("left", "right") if (r.get("body_part") or "").startswith(s)), None)
_arms = lambda r: ARM(_side(r)) if _side(r) and any(q in r["body_part"] for q in ("arm", "hand")) else []
ADAPTERS = {
    "self_guard": {"run": _self_guard, "parts": _arms, "edge": EDGE, "state": "ready"},
    "contact_body": {"run": _contact_body, "parts": _arms, "edge": lambda fps: math.ceil(CP.RULES["longest_s"] * fps) + 1, "state": "ready"},
    "stabilize": {"run": _stabilize, "parts": lambda r: list(PARTS), "whole_shot": True, "root": True, "state": "ready"},
}
DISABLED = {                             # defect type -> why no adapter exists yet; shown to whoever asks
    "too_fast": "the cause is another finding (a jump or shaking): that one is corrected", "foot_in_floor": "the floor or the leg: needs a refit with the ground",
    "scene_differs_from_plan": "the scene is built again with `yb build`; that is not a change of poses",
    **{k: "needs a refit of a record with `yb reconstruct refine`; the frames of a finding are not handed over yet" for k in
       ("impossible_joint", "limb_hidden", "limb_misplaced", "jump", "frozen_limb", "artificial_rest", "late_gesture", "part_hidden", "wrong_body_direction", "wrong_head_direction", "impossible_stance", "depth_flip")},
    **{k: "no tool moves a person alone yet" for k in ("person_in_person", "floating", "person_misplaced", "wrong_order", "person_covered")},
    "depth_open": "waits for an answer about the depth", "hand_off_object": "`yb contact resolve` writes corrections for a refit, not poses", "sides_exchanged": "needs a new fit of the whole shot",
    "jump_of_a_correction": "no tool spreads an earlier correction yet", "person_in_object": "the object or the person: a person decides", "sitting_on_nothing": "the seat is furniture and protected here",
}


# ---------------------------------------------------------------- 3 the neutral form

def _channels(parts, root) -> list:
    return [n for n, i in sorted(PF.INDEX.items(), key=lambda q: q[1]) if n.split(".")[0] in parts] + (list(ROOT) if root else [])


def _get(x, name):
    return x[ROOT.index(name)] if name in ROOT else x[PF.INDEX[name]]


def make_patch(before: dict, after: dict, scope: dict) -> dict:
    """Only the values that changed. A change of any other value is kept in `outside` and fails the candidate."""
    mine, frames, outside = _channels(scope["parts"], scope["root"]), {}, []
    rest = [n for n in _channels(PARTS, True) if n not in mine]
    for f in sorted(after):
        if any(abs(_get(before[f], n) - _get(after[f], n)) > 1e-6 for n in rest):
            outside.append(f)
        d = {n: round(_get(after[f], n), 6) for n in mine if abs(_get(before[f], n) - _get(after[f], n)) > 1e-6}
        if d:
            frames[str(f)] = d
    return {"schema": PATCH, "character": scope["character"], "shot": scope["shot"], "units": "deg, m; names as in the solver's vector", "frames": frames, **({"outside": outside} if outside else {})}


def _patched(xs: dict, patch: dict) -> dict:
    out = {f: list(x) for f, x in xs.items()}
    for f, d in patch["frames"].items():
        for n, v in d.items():
            out[int(f)][ROOT.index(n) if n in ROOT else PF.INDEX[n]] = v
    return out


def patch_plan(target: Target, patch: dict) -> dict:
    """A new raw plan with the patch as keys; the frames beside it get keys of their own old pose, so that nothing moves in between."""
    out = copy.deepcopy(target.raw)
    t, start = target.track(patch["character"], patch["shot"]), target.start
    xs = _patched(t.x, patch)
    ch = next(c for c in out["characters"] if c["root"] == patch["character"])
    names = {n for d in patch["frames"].values() for n in d}
    fs = sorted(map(int, patch["frames"]))
    todo = sorted({g for f in fs for g in (f - 1, f, f + 1) if g in xs})
    r5 = lambda v: [round(q, 5) for q in v]

    def put(rows, f, vals):
        old = next((k for k in rows if k["frame"] == f + start), None)
        if old is None:
            rows.append({"frame": f + start, **vals})
        else:
            old.update(vals)
    for part in PARTS:
        mine = any(n.split(".")[0] == part for n in names) or (part == "torso" and "torso_z" in names)
        if not mine:
            continue
        rows = ch["part_keys"].setdefault(part, [])
        for f in todo:
            loc, yaw, rot, tl = _pose(xs[f], t.floor)
            put(rows, f, {"rotation_deg": r5(rot[part]), **({"location": r5(tl)} if part == "torso" and "torso_z" in names else {})})
        rows.sort(key=lambda k: k["frame"])
    if names & {"root_x", "root_y", "root_yaw"}:
        for f in todo:
            loc, yaw, rot, tl = _pose(xs[f], t.floor)
            put(ch["root_keys"], f, {"location": r5(loc), "rotation_deg": r5((0.0, 0.0, yaw))})
        ch["root_keys"].sort(key=lambda k: k["frame"])
    return out


def _pose(x, floor):
    loc, yaw, rot, tl = PF.to_pose(x, floor)[:4]
    return loc, yaw if not isinstance(yaw, (list, tuple)) else yaw[2], rot, tl if isinstance(tl, (list, tuple)) else (0.0, 0.0, tl)


def patch_record(record: dict, patch: dict, candidate_id: str) -> dict:
    """A new record document with the patched poses. The solver's numbers of these frames describe the old poses: they are marked, not kept as true."""
    from .reconstruct import segment_records
    out = copy.deepcopy(record)
    out.update(id=candidate_id, derived_from={"record": record["id"], "record_sha256": digest(record), "patch_sha256": digest(patch)}, status="candidate")
    for k in ("selected", "selected_at", "approved_by"):
        out.pop(k, None)
    done = 0
    for seg in segment_records(out):
        if seg.get("segment", patch["shot"]) != patch["shot"]:
            continue
        for ch in (seg.get("solver_result") or {}).get("characters") or []:
            if ch["character"] != patch["character"]:
                continue
            for d in ch["per_frame"]:
                p = patch["frames"].get(str(d["frame"]))
                if p:
                    old = MQ.vector(d["x"])
                    d["corrected"] = {"from_x": d["x"], "candidate": candidate_id, "solver_numbers": "of the pose before the correction"}
                    d["x"] = MQ.x_dict(_patched({0: old}, {"frames": {"0": p}})[0])
                    done += 1
    if done != len(patch["frames"]):
        raise ValidationError(f"The record has {done} of the {len(patch['frames'])} patched frames of {patch['character']} in shot {patch['shot']}")
    return out


# ---------------------------------------------------------------- 4 what changed, on the finished plans

def scope_check(before: dict, after: dict, spec: dict, scope: dict) -> dict:
    """before, after = validated plans. Everything that is not named in the scope must be the same."""
    bad, L = [], LIMITS
    for k in sorted(set(before) | set(after)):
        if k != "characters" and digest(before.get(k)) != digest(after.get(k)):
            bad.append({"what": {"environment": "furniture", "shots": "cameras or shot cuts", "camera": "camera"}.get(k, k), "note": f"plan.{k} differs"})
    A, B = ({c["root"]: c for c in p["characters"]} for p in (before, after))
    if list(A) != list(B):
        bad.append({"what": "people", "note": "the list of people differs"})
    for r in A:
        if r != scope["character"] and digest(A[r]) != digest(B.get(r)):
            bad.append({"what": "other person", "note": r})
    r = scope["character"]
    changed, parts = set(), set()
    if r in B:
        keep = lambda c: {k: v for k, v in c.items() if k not in ("root_keys", "part_keys")}
        if digest(keep(A[r])) != digest(keep(B[r])):
            bad.append({"what": "body", "note": "height, model or colour of the person differ"})
        va, model = one_shot(before), K.model_for(spec, A[r])
        start = va["scene"].get("frame_start", 1)
        for s in va["shots"]:
            if r not in (s.get("characters") or []):
                continue
            for bf in range(s["frames"][0], s["frames"][1] + 1):
                f, (x, fx), (y, fy) = bf - start, VI.pose_vector(A[r], bf, model), VI.pose_vector(B[r], bf, model)
                rel = [{p: K.euler_xyz([v[PF.INDEX[f"{p}.{a}"]] if f"{p}.{a}" in PF.INDEX else 0.0 for a in "xyz"]) for p in PARTS} for v in (x, y)]
                diff = {p for p in PARTS if _turn(rel[0][p], rel[1][p]) > L["same_deg"]}
                if max(abs(x[0] - y[0]), abs(x[1] - y[1]), abs(x[3] - y[3]), abs(fx - fy)) > L["same_m"] or abs((x[2] - y[2] + 180.0) % 360.0 - 180.0) > L["same_deg"]:
                    diff.add("root")
                if not diff:
                    continue
                changed.add(f)
                parts |= diff
                if s["id"] != scope["shot"] or not scope["allowed"][0] <= f <= scope["allowed"][1]:
                    bad.append({"what": "frame outside the interval", "note": f"source frame {f}", "parts": sorted(diff)})
                else:
                    more = diff - set(scope["parts"]) - ({"root"} if scope["root"] else set())
                    if more:
                        bad.append({"what": "part that is not editable", "note": f"source frame {f}", "parts": sorted(more)})
    return {"ok": not bad, "violations": bad[:20], "violation_count": len(bad), "changed_frames": [min(changed), max(changed)] if changed else None, "changed_frame_count": len(changed), "changed_parts": sorted(parts)}


def _turn(a, b) -> float:
    m = K.mat3_mul(K.mat3_t(a), b)
    c = max(-1.0, min(1.0, (m[0] + m[4] + m[8] - 1.0) / 2.0))
    s = math.sqrt((m[7] - m[5]) ** 2 + (m[2] - m[6]) ** 2 + (m[3] - m[1]) ** 2) / 2.0             # small angles: acos alone loses them
    return math.degrees(math.atan2(s, c))


def effect(target: Target, new: dict, scope: dict) -> dict:
    """The person before and after on the allowed frames, measured directly: joints against the source, turning speed, depth in the own body."""
    from . import selfcollision as SC
    a, b = target.track(scope["character"], scope["shot"]), target.track(scope["character"], scope["shot"], one_shot(new))
    if target.observations and a.seen:
        VI._measure([a], target.observations, target.spec)
        b.mapping = a.mapping
    lo, hi = scope["allowed"]
    out = {"height_px": round(a.height_px)}
    for name, t in (("before", a), ("after", b)):
        fs, d = [f for f in t.frames if lo <= f <= hi], {}
        for j in ("wrist", "elbow"):
            for s in ("left", "right"):
                e = [math.dist(p, q[:2]) for f in fs for q in [(t.seen.get(f) or {}).get(f"{s}_{j}")] for p in [t.pixel(f, t.joint(f, f"{s}_{j}"))] if q and p]
                d[f"{s}_{j}_px"] = round(sorted(e)[len(e) // 2], 1) if e else None
        d["largest_step_deg"] = round(max((VI._angle(t.direction(f - 1, p), t.direction(f, p)) for f in range(lo, hi + 2) if f in t.x and f - 1 in t.x for p in PARTS), default=0.0), 1)
        d["inside_own_body_cm"] = round(100 * max((max(SC.depths(t.model, t.world[f]).values(), default=0.0) for f in fs), default=0.0), 2)
        out[name] = d
    return out


# ---------------------------------------------------------------- 5 the candidate

def make(request: dict, target: Target, *, statement: dict | None = None) -> tuple:
    """(candidate document, new raw plan or None). Nothing is written, registered or selected; the target is not changed."""
    before = digest([target.raw, target.record, statement])
    scope = admit(request, target, answer=statement)
    ad = ADAPTERS[request["adapter"]]
    runs = []
    for _ in range(2):                                                       # the same request must give the same candidate
        t = target.track(scope["character"], scope["shot"])
        new, facts = ad["run"](target, t, scope, copy.deepcopy(request), copy.deepcopy(statement))
        runs.append((make_patch(t.x, new, scope), facts))
    patch, facts = runs[0]
    assumed = [statement] if statement and statement.get("status") == "assumed" else []
    doc = {"schema": SCHEMA, "request": request, "input": target.id, "adapter": request["adapter"], "scope": scope, "statement": statement, "assumptions": assumed, "patch": patch, "facts": facts,
           "reproducible": digest(runs[0][0]) == digest(runs[1][0]), "state": "candidate", "reasons": [], "registered": False, "selected": False}
    fail = []
    if digest([target.raw, target.record, statement]) != before:
        fail.append("the adapter changed its input")
    if not doc["reproducible"]:
        fail.append("two runs gave two results")
    if facts.get("failed"):
        fail.append(f"the tool refused: {facts['failed']}")
    elif not patch["frames"]:
        fail.append("the tool changed nothing")
    if patch.get("outside"):
        fail.append(f"the tool changed values outside its scope on {len(patch['outside'])} frames")
    plan = None
    if patch["frames"]:
        plan = patch_plan(target, patch)
        doc["scope_check"] = scope_check(target.plan, validate_plan(plan, spec=target.spec), target.spec, scope)
        if not doc["scope_check"]["ok"]:
            fail += [f"changed: {v['what']} ({v['note']})" for v in doc["scope_check"]["violations"][:5]]
        doc["effect"] = effect(target, validate_plan(plan, spec=target.spec), scope)
    if fail:
        doc.update(state="failed", reasons=fail)
        return doc, None
    doc["output"] = {"plan_sha256": digest(validate_plan(plan, spec=target.spec))}
    doc["id"] = "cor-" + digest([request, target.id, patch])[:16]
    return doc, plan


def judge(doc: dict, before: dict, after: dict) -> dict:
    """The verdict on a candidate from two inspections made with the same settings. Never `accepted` without them, and never on an assumption."""
    if doc["state"] != "candidate":
        return doc
    out, bad, q = copy.deepcopy(doc), [], doc["request"]
    g = ((doc.get("facts") or {}).get("contact") or {}).get("geometry") or {}
    side, known = _side(q), []                                               # `known`: the price of a contact this figure cannot pay less for; a person weighs it
    price = lambda r: g.get("conflict") and r["detector"] == "limb_position" and r["character"] == q["character"] and r["part"] in (f"{side}_wrist", f"{side}_elbow")
    if (before.get("input") or {}).get("plan_sha256") != doc["input"]["plan_sha256"] or (after.get("input") or {}).get("plan_sha256") != doc["output"]["plan_sha256"]:
        raise Refused("wrong_inspection", "the two reports are not about the plan before and after this correction")
    if before.get("limits") != after.get("limits"):
        raise Refused("wrong_inspection", "the two reports were made with different limits")
    ran = lambda d: {(c, k) for c, per in d["coverage"].items() if c != "not_covered" for k, v in per.items() if v.get("status") not in ("not_checked", "partly_checked")}
    lost = ran(before) - ran(after)
    if lost:
        bad.append("checks that ran before did not run now: " + ", ".join(sorted(k for _, k in lost)))
    ask = lambda d: [r for r in d["findings"] if r["severity"] != "info" and r["confidence"] != "assumption of an experiment"]        # that one only repeats doc["assumptions"]
    meet = lambda r, s, n=0: r["source_frames"][0] <= s[1] + n and r["source_frames"][1] >= s[0] - n
    kinds = {k for k, v in FG.METHODS.items() if v[0] == q["defect_type"]}
    left = [r for r in ask(after) if r["detector"] in kinds and r["character"] == q["character"] and r["part"] == q["body_part"] and meet(r, q["source_interval"])]
    if left:
        bad.append(f"the finding is still there ({left[0]['id']}: {FG.plain(left[0])})")
    if after["policy"]["blocking_findings"] > before["policy"]["blocking_findings"]:
        bad.append(f"blocking findings {before['policy']['blocking_findings']} -> {after['policy']['blocking_findings']}")
    size = lambda r: next((abs(r["evidence"][k]) for k in MAGNITUDE if isinstance(r["evidence"].get(k), (int, float))), None)
    for r in ask(after):
        if r in left:
            continue
        old = [o for o in ask(before) if (o["detector"], o["character"], o["part"], o.get("other")) == (r["detector"], r["character"], r["part"], r.get("other")) and meet(o, r["source_frames"], EDGE)]
        if not old:
            (known if price(r) else bad).append(f"new: {FG.plain(r)} ({r['character']}, source {r['source_frames'][0]}-{r['source_frames'][1]})")
        elif size(r) and max((size(o) or 0.0) for o in old) * LIMITS["worse"] < size(r) and r["character"] == q["character"]:
            (known if price(r) else bad).append(f"worse: {FG.plain(r)} (source {r['source_frames'][0]}-{r['source_frames'][1]})")
    e = doc.get("effect") or {}
    if e:
        u, v, h = e["before"], e["after"], e["height_px"]
        for s in ("left", "right"):
            for j in ("wrist", "elbow"):
                k = f"{s}_{j}_px"
                if u[k] is not None and v[k] is not None and v[k] > u[k] + LIMITS[f"{j}_worse_share"] * h:
                    (known if g.get("conflict") and s == side else bad).append(f"the {s} {j} is farther from the source: {u[k]} -> {v[k]} px")
        if v["largest_step_deg"] > u["largest_step_deg"] + LIMITS["step_worse_deg"]:
            bad.append(f"a new jump: {u['largest_step_deg']} -> {v['largest_step_deg']} degrees in one frame")
    out["inspection"] = {k: {"plan_sha256": d["input"]["plan_sha256"], "status": d["policy"]["status"], "blocking": d["policy"]["blocking_findings"], "review": d["policy"]["review_findings"]} for k, d in (("before", before), ("after", after))}
    ask_person = (["it rests on an assumption nobody has confirmed"] if doc["assumptions"] else []) + ([g["question"]] + known if g.get("conflict") else [])
    out["state"] = "rejected" if bad else "needs_person" if ask_person else "accepted"
    out["reasons"] = list(dict.fromkeys(bad or ask_person)) or ["the finding is gone, nothing else got worse"]
    out["note"] = "accepted = may replace the input as the next candidate of a correction loop; not an approval, not a selection"
    return out


def save(doc: dict, plan: dict | None, folder) -> list:
    """Writes candidate.json (and plan.json) into a NEW folder outside every production folder."""
    from pathlib import Path

    from . import isolation as ISO
    from .fsutil import write_json_new
    folder = ISO._r(folder)
    for name, root in ISO.protected_roots().items():
        if ISO._touch(folder, root):
            raise Refused("production_folder", f"{folder} lies in the production folder {name}")
    if folder.exists():
        raise Refused("exists", f"{folder} exists; a candidate is never overwritten")
    folder.mkdir(parents=True)
    out = [write_json_new(Path(folder) / "candidate.json", doc)]
    return out + ([write_json_new(Path(folder) / "plan.json", plan)] if plan is not None else [])
