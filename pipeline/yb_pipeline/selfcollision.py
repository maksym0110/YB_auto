"""(v0.7 R16, extended in v0.8 R2) A character against ITSELF: all 45 pairs of the ten rigid parts, on every frame of a
scene plan, plus arm / heading patterns that look wrong although every keypoint fits. `collisions.check` compares a
character only with the environment and with other characters.

Geometry (exact for L2: nine boxes and a head sphere): bounding spheres reject far pairs (broad phase), then the separating
axis test of two oriented boxes, or sphere against box (narrow phase). Depth = the smallest shift that separates the two
volumes, direction = the way the first part has to move. This is 3D overlap; two parts that merely cover each other in the
picture are not reported.

Joints. L2's parts overlap at their joints by construction (the hanging upper arm lies 2.7 cm inside the torso's side).
Nothing is subtracted globally. Each joint has a LOCAL region, derived from the model's own dimensions (`joint_rules`):
    shoulder   core: the upper arm's half diagonal around the pivot: exempt; from there to half the upper arm: overlap up to
               what the straight hanging arm has; beyond half its length: nothing is exempt
    elbow/knee the wedge two boxes on one hinge must share up to the joint's comfortable flexion
    hip        the thigh's part under the pelvis up to the comfortable hip flexion
    neck       L2's head does not touch the torso; nothing is exempt
Every other pair is `forbidden`: any overlap beyond the tolerance is a penetration, also a hand resting on the body: contact
means touching, so a declared contact changes the class of a TOUCH, never of a penetration.

Classes: numerical_tolerance (0 < depth <= tolerance), intended_contact (the same, declared) and penetration.
Between frames (`sweep`): only where a part moves further than its own half thickness in one frame, the pose half way (and at
quarters above twice that) is tested too. Limits: poses between frames are interpolated in Euler angles as the builder does;
a part that passes through another within a quarter frame is missed; the delivered video shows whole frames only.

Pose diagnostics (review cues, never a failure by themselves; the thresholds are ours, provisional, not workbench rules):
  elbow_in_front_of_torso   the elbow lies within the torso's width and in front of its face: the forearm seems to come
                            out of the chest
  resting_forearm_flexed    the upper arm hangs (<= 30 deg from down) and the forearm points down too (<= 55 deg) but the
                            elbow is bent more than RESTING_FLEXION_DEG
  heading_swing             the torso turns more than HEADING_SWING_DEG within half a second (reported with its frames, to be
                            compared with the picture)
Nothing is changed or hidden.
"""
from __future__ import annotations

import math

from . import kinematics as K
from .basemodel import PARTS
from .collisions import TOLERANCE_M

SCHEMA = "yb.self-collision-report/1"
JOINT_FREE_SHARE = 0.5
COMFORT_FLEXION_DEG = {"elbow": 140.0, "knee": 140.0, "hip": 115.0}     # poseprior.COMFORT
RESTING_FLEXION_DEG = 32.0
HEADING_SWING_DEG = 10.0
SIDES = ("left", "right")
JOINT_PAIRS = {("head", "torso"): "neck",
               **{(f"{s}_upper_arm", "torso"): "shoulder" for s in SIDES},
               **{(f"{s}_forearm", f"{s}_upper_arm"): "elbow" for s in SIDES},
               **{(f"{s}_thigh", "torso"): "hip" for s in SIDES},
               **{(f"{s}_shin", f"{s}_thigh"): "knee" for s in SIDES}}


def pairs() -> list:
    """All 45 unordered pairs, the smaller / more movable part first."""
    order = ["left_forearm", "right_forearm", "left_upper_arm", "right_upper_arm", "head", "left_shin", "right_shin",
             "left_thigh", "right_thigh", "torso"]
    return [(a, b) for i, a in enumerate(order) for b in order[i + 1:]]


def _box(model, part, first=None):
    """(centre, half sizes) of a part's box in its own frame; first = leave out everything nearer than this to the
    proximal joint (y = 0)."""
    lo, hi = list(model.bbox[part][0]), list(model.bbox[part][1])
    if first is not None:
        lo[1] = min(max(lo[1], first), hi[1] - 1e-4)
    return tuple((p + q) / 2 for p, q in zip(lo, hi)), tuple((q - p) / 2 for p, q in zip(lo, hi))


def joint_rules(model) -> dict:
    """{pair: [(box a, box b, allowance m)]} of a model: what is compared, with the local joint regions left out."""
    if "_self_rules" in model.__dict__:
        return model.__dict__["_self_rules"]
    out = {}
    for a, b in pairs():
        kind = JOINT_PAIRS.get((a, b))
        if kind == "shoulder":
            lo, hi = model.bbox[a]
            hx, hz = (hi[0] - lo[0]) / 2, (hi[2] - lo[2]) / 2
            core = math.hypot(hx, hz)
            side = abs(model.offsets[a][0]) - model.bbox["torso"][1][0]        # pivot outside the torso's side face
            # what the straight hanging arm shares with the torso's side (the upper arm and nothing else)
            hang = max(0.0, max(abs(lo[0]), abs(hi[0])) - side)
            out[(a, b)] = [(_box(model, a, core), _box(model, b), hang),
                           (_box(model, a, JOINT_FREE_SHARE * hi[1]), _box(model, b), 0.0)]
        elif kind in ("elbow", "knee"):
            t = math.tan(math.radians(COMFORT_FLEXION_DEG[kind]) / 2)
            h = max(abs(model.bbox[q][i][k]) for q in (a, b) for i in (0, 1) for k in (0, 2))
            wedge = h * t
            la = model.bbox[a][1][1]
            lb = model.offsets[a][1]                                           # the hinge along the proximal part
            ca, ha = _box(model, a, min(wedge, 0.9 * la))
            lo, hi = model.bbox[b]
            far = max(lb - wedge, 0.1 * lb)                                    # proximal part, up to the wedge
            cb = ((lo[0] + hi[0]) / 2, (lo[1] + far) / 2, (lo[2] + hi[2]) / 2)
            hb = ((hi[0] - lo[0]) / 2, (far - lo[1]) / 2, (hi[2] - lo[2]) / 2)
            out[(a, b)] = [((ca, ha), (cb, hb), 0.0)]
        elif kind == "hip":
            beta = math.radians(COMFORT_FLEXION_DEG["hip"] - 90.0)
            front = model.bbox["torso"][1][2] - model.offsets[a][2]
            h = (model.bbox[a][1][2] - model.bbox[a][0][2]) / 2
            out[(a, b)] = [(_box(model, a, (front + h * math.sin(beta)) / math.cos(beta)), _box(model, b), 0.0)]
        else:
            out[(a, b)] = [(_box(model, a), _box(model, b), 0.0)]
    model.__dict__["_self_rules"] = out
    return out


def _axes(r):
    return ((r[0], r[3], r[6]), (r[1], r[4], r[7]), (r[2], r[5], r[8]))


def box_overlap(ta, ba, tb, bb):
    """(depth m, unit direction for a to leave b) of two oriented boxes; depth <= 0: separate (direction None).
    Separating axis test: 3 + 3 face normals and 9 edge pairs."""
    ca, cb = K.apply(ta, ba[0]), K.apply(tb, bb[0])
    d = (ca[0] - cb[0], ca[1] - cb[1], ca[2] - cb[2])
    ha, hb = ba[1], bb[1]
    ra, rb = math.sqrt(ha[0] ** 2 + ha[1] ** 2 + ha[2] ** 2), math.sqrt(hb[0] ** 2 + hb[1] ** 2 + hb[2] ** 2)
    if d[0] * d[0] + d[1] * d[1] + d[2] * d[2] >= (ra + rb) ** 2:
        return -1.0, None
    A, B = _axes(ta[0]), _axes(tb[0])
    R = [[u[0] * v[0] + u[1] * v[1] + u[2] * v[2] for v in B] for u in A]
    AR = [[abs(v) for v in row] for row in R]
    da = [d[0] * u[0] + d[1] * u[1] + d[2] * u[2] for u in A]
    db = [d[0] * v[0] + d[1] * v[1] + d[2] * v[2] for v in B]
    best, axis = 1e9, None
    for i in range(3):
        o = ha[i] + hb[0] * AR[i][0] + hb[1] * AR[i][1] + hb[2] * AR[i][2] - abs(da[i])
        if o <= 0:
            return o, None
        if o < best:
            best, axis = o, (A[i], da[i])
    for j in range(3):
        o = hb[j] + ha[0] * AR[0][j] + ha[1] * AR[1][j] + ha[2] * AR[2][j] - abs(db[j])
        if o <= 0:
            return o, None
        if o < best:
            best, axis = o, (B[j], db[j])
    for i in range(3):
        i1, i2 = (i + 1) % 3, (i + 2) % 3
        for j in range(3):
            j1, j2 = (j + 1) % 3, (j + 2) % 3
            n2 = 1.0 - R[i][j] * R[i][j]
            if n2 < 1e-6:
                continue
            n = math.sqrt(n2)
            s = da[i2] * R[i1][j] - da[i1] * R[i2][j]
            o = (ha[i1] * AR[i2][j] + ha[i2] * AR[i1][j] + hb[j1] * AR[i][j2] + hb[j2] * AR[i][j1] - abs(s)) / n
            if o <= 0:
                return o, None
            if o < best - 1e-9:
                u, v = A[i], B[j]
                c = ((u[1] * v[2] - u[2] * v[1]) / n, (u[2] * v[0] - u[0] * v[2]) / n, (u[0] * v[1] - u[1] * v[0]) / n)
                best, axis = o, (c, d[0] * c[0] + d[1] * c[1] + d[2] * c[2])
    sg = 1.0 if axis[1] >= 0 else -1.0
    return best, tuple(sg * c for c in axis[0])


def sphere_overlap(centre, radius, tb, bb):
    """(depth, direction for the SPHERE to leave the box)."""
    q = K.apply(K.inverse(tb), centre)
    c, h = bb
    v = [q[i] - c[i] for i in range(3)]
    out = [abs(v[i]) - h[i] for i in range(3)]
    if max(out) > 0:
        near = [min(max(v[i], -h[i]), h[i]) for i in range(3)]
        w = [v[i] - near[i] for i in range(3)]
        n = math.sqrt(sum(x * x for x in w))
        depth, loc = radius - n, tuple(x / n for x in w)
    else:
        i = max(range(3), key=lambda k: out[k])
        depth = radius - out[i]
        loc = tuple((1.0 if v[i] >= 0 else -1.0) if k == i else 0.0 for k in range(3))
    return depth, (K.apply((tb[0], (0.0, 0.0, 0.0)), loc) if depth > 0 else None)


def pair_state(model, world: dict, a: str, b: str) -> tuple:
    """(depth m beyond the joint allowance, direction in which part a leaves part b | None) of one pair."""
    best, way = 0.0, None
    if "head" in (a, b):
        o = b if a == "head" else a
        lo, hi = model.bbox["head"]
        c = K.apply(world["head"], tuple((p + q) / 2 for p, q in zip(lo, hi)))
        d, w = sphere_overlap(c, model.head_radius, world[o], _box(model, o))
        if d > 0:
            best, way = d, (w if a == "head" else tuple(-v for v in w))
        return best, way
    for ba, bb, allow in joint_rules(model)[(a, b)]:
        d, w = box_overlap(world[a], ba, world[b], bb)
        if d - allow > best:
            best, way = d - allow, w
    return best, way


def pair_depth(model, world: dict, a: str, b: str, spacing: float = 0.03) -> float:
    """Penetration (m, 0 when separate) of a pair outside its joint region, in either order of the names.
    (`spacing` is unused since v0.8 R2: the test is exact, no point sampling.)"""
    if (a, b) not in _RULE_KEYS:
        a, b = b, a
    return pair_state(model, world, a, b)[0]


_RULE_KEYS = set(pairs())


def depths(model, world: dict, only=None) -> dict:
    """{(a, b): depth m} of every pair that penetrates (joint regions left out)."""
    out = {}
    for a, b in only or pairs():
        d = pair_state(model, world, a, b)[0]
        if d > 0:
            out[(a, b)] = d
    return out


def clear_rest_abduction(model, *, flexion_deg: float = 15.0, swing_deg: float = 5.0, limit_deg: float = 20.0,
                         tolerance_m: float = TOLERANCE_M) -> float:
    """The smallest sideways angle (deg) at which a hanging arm of this model does not enter the torso beyond the
    tolerance: the resting prior of an arm must not itself be a penetration (and not a spread arm either)."""
    from . import posefit as PF
    x = PF.neutral("standing", model)
    z = 0.0
    while z < limit_deg:
        x[PF.INDEX["left_upper_arm.x"]], x[PF.INDEX["left_upper_arm.z"]] = swing_deg, z
        x[PF.INDEX["left_forearm.x"]] = flexion_deg
        w = model.world_transforms(*PF.to_pose(x, 0.0))
        if max(pair_depth(model, w, p, "torso") for p in ("left_upper_arm", "left_forearm")) <= tolerance_m:
            return z
        z += 0.5
    return limit_deg


def _col(tf, i):
    r = tf[0]
    return [r[k][i] for k in range(3)] if len(r) == 3 else [r[3 * k + i] for k in range(3)]


def _angle(u, v):
    c = sum(a * b for a, b in zip(u, v)) / (math.dist(u, (0, 0, 0)) * math.dist(v, (0, 0, 0)))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def pose_cues(model, world: dict) -> dict:
    """Per-frame arm and heading numbers and the arm cues that apply."""
    lo, hi = model.bbox["torso"]
    inv = K.inverse(world["torso"])
    n = _col(world["torso"], 2)
    out = {"heading_deg": math.degrees(math.atan2(n[0], -n[1])), "cues": []}
    for s in SIDES:
        e = K.apply(inv, K.apply(world[f"{s}_forearm"], (0.0, 0.0, 0.0)))
        up, fo = _col(world[f"{s}_upper_arm"], 1), _col(world[f"{s}_forearm"], 1)
        flex = _angle(up, fo)
        out[s] = {"elbow_in_torso_frame_m": [round(v, 4) for v in e], "flexion_deg": round(flex, 1)}
        if lo[0] < e[0] < hi[0] and e[2] > hi[2] and lo[1] < e[1] < hi[1]:
            out["cues"].append((f"{s}_arm", "elbow_in_front_of_torso", e[2] - hi[2]))
        if _angle(up, (0, 0, -1)) <= 30 and _angle(fo, (0, 0, -1)) <= 55 and flex > RESTING_FLEXION_DEG:
            out["cues"].append((f"{s}_arm", "resting_forearm_flexed", flex))
    return out


def _runs(per: dict) -> list:
    runs = []
    for f in sorted(per):
        if runs and f == runs[-1][1] + 1:
            runs[-1][1] = f
        else:
            runs.append([f, f])
    return [(a, b, max(per[f] for f in range(a, b + 1))) for a, b in runs]


def _touch_declared(contacts, root, a, b, src) -> bool:
    """A declared body contact {type: "self", character, part, other_part, frames}: a touch of these two parts."""
    for c in contacts or ():
        fr = c.get("frames") or [src, src]
        if c.get("type") == "self" and c.get("character") in (None, root) and fr[0] <= src <= fr[1] and \
                {c.get("part"), c.get("other_part")} == {a, b}:
            return True
    return False


def _part_step(model, wa, wb, part) -> float:
    """How far the end of a part moves between two poses, in the torso's frame (m)."""
    tip = (0.0, model.bbox[part][1][1], 0.0)
    qa = K.apply(K.inverse(wa["torso"]), K.apply(wa[part], tip))
    return math.dist(qa, K.apply(K.inverse(wb["torso"]), K.apply(wb[part], tip)))


def check(plan: dict, spec: dict, *, tolerance_m: float = TOLERANCE_M, frame_start: int = 1, frames=None,
          characters=None, fps: float = 24.0, spacing: float = 0.03, contacts=None, sweep: bool = True) -> dict:
    """Report of a validated plan. Frames in the report are SOURCE frames; a run never crosses a shot cut.
    `contacts`: declared body contacts (see _touch_declared). `sweep`: test poses between two frames of a fast part."""
    from .sceneplan import one_shot
    plan = one_shot(plan)                     # (v0.8 R4A) a plan without a shot list was read as 0 frames, without a word
    chars = {c["root"]: c for c in plan["characters"] if not characters or c["root"] in characters}
    models = {r: K.model_for(spec, c) for r, c in chars.items()}
    events, cues, per_frame, count, between, swept = [], [], {}, 0, [], 0
    half = max(1, round(fps / 2))
    for s in plan.get("shots") or []:
        lo, hi = s["frames"]
        for r in [r for r in s.get("characters") or [] if r in chars]:
            hits, flags, head, ways = {}, {}, {}, {}
            m, prev, prev_d = models[r], None, {}
            for f in range(lo, hi + 1):
                src = f - frame_start
                if frames is not None and src not in frames:
                    prev = None
                    continue
                count += 1
                w = K.character_pose(chars[r], f, m)
                now = {}
                for a, b in pairs():
                    d, way = pair_state(m, w, a, b)
                    if d > 0:
                        now[(a, b)] = d
                        cls = ("penetration" if d > tolerance_m else "intended_contact"
                               if _touch_declared(contacts, r, a, b, src) else "numerical_tolerance")
                        hits.setdefault((a, b, cls), {})[src] = d
                        if d >= ways.get((a, b), (0.0,))[0]:
                            loc = K.apply(K.inverse((w["torso"][0], (0.0, 0.0, 0.0))), way)     # in the torso's frame
                            ways[(a, b)] = (d, src, [round(v, 3) for v in loc])
                if sweep and prev is not None:
                    steps = {p: _part_step(m, prev, w, p) for p in PARTS if p != "torso"}
                    fast = {p for p, v in steps.items() if v > min(m.bbox[p][1][0], m.bbox[p][1][2])}
                    if fast:
                        n = 4 if any(steps[p] > 2 * m.bbox[p][1][0] for p in fast) else 2
                        only = [q for q in pairs() if q[0] in fast or q[1] in fast]
                        swept += n - 1
                        for k in range(1, n):
                            ds = depths(m, K.character_pose(chars[r], f - 1 + k / n, m), only)
                            for q, d in ds.items():
                                if d > tolerance_m and max(prev_d.get(q, 0.0), now.get(q, 0.0)) <= tolerance_m:
                                    between.append({"character": r, "shot": s["id"], "part": q[0], "other_part": q[1],
                                                    "between_source_frames": [src - 1, src], "at": round(k / n, 2),
                                                    "depth_m": round(d, 4)})
                prev, prev_d = w, now
                q = pose_cues(m, w)
                for part, name, v in q["cues"]:
                    flags.setdefault((part, name), {})[src] = v
                head[src] = q["heading_deg"]
                per_frame.setdefault(r, {})[str(src)] = {"heading_deg": round(q["heading_deg"], 2),
                                                         **{k: q[k] for k in SIDES}}
            swing = {}
            for f in head:
                g = f + half
                if g in head:
                    d = abs((head[g] - head[f] + 180) % 360 - 180)
                    if d > HEADING_SWING_DEG:
                        for k in range(f, g + 1):
                            swing[k] = max(swing.get(k, 0.0), d)
            if swing:
                flags[("torso", "heading_swing")] = swing
            for (a, b, cls), per in sorted(hits.items()):
                for x, y, mx in _runs(per):
                    e = {"character": r, "shot": s["id"], "part": a, "other_part": b, "class": cls,
                         "joint": JOINT_PAIRS.get((a, b)), "source_frames": [x, y], "frames": y - x + 1,
                         "max_depth_m": round(mx, 4), "worst_frame": max(range(x, y + 1), key=lambda g: per[g])}
                    if ways[(a, b)][1] == e["worst_frame"]:
                        e["separation_direction_torso_frame"] = ways[(a, b)][2]
                    events.append(e)
            for (part, name), per in sorted(flags.items()):
                cues += [{"character": r, "shot": s["id"], "part": part, "cue": name, "source_frames": [x, y],
                          "frames": y - x + 1, "max": round(mx, 3)} for x, y, mx in _runs(per)]
    pen = [e for e in events if e["class"] == "penetration"]
    return {"schema": SCHEMA, "tolerance_m": tolerance_m, "joint_free_share": JOINT_FREE_SHARE,
            "pairs_tested": len(pairs()),
            "note": "our diagnostics with provisional thresholds, not official workbench rules",
            "character_frames": count, "sampled": frames is not None, "penetrations": len(pen),
            "penetration_frames": len({(e["character"], f) for e in pen
                                       for f in range(e["source_frames"][0], e["source_frames"][1] + 1)}),
            "max_penetration_m": max((e["max_depth_m"] for e in pen), default=0.0),
            "events": events, "between_frames": {"poses_tested": swept, "penetrations": between}, "cues": cues,
            "per_frame": per_frame}
