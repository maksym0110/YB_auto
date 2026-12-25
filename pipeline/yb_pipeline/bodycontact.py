"""(v0.8 R3B-D) A hand that rests on the own chest or belly: found from the picture, applied only when it is supported. Stdlib only.

One camera shows where a wrist is IN THE PICTURE, never how far it is in front of the body. So a wrist over the torso can be a hand on the
chest, a hand held in the air, or an arm that passes. What can be measured, per stretch of frames and with the torso as solved:
    palm       the detector marks no hand: the palm is taken HAND beyond the wrist, straight on from the forearm
    place      where the line of sight of the palm meets the front of the torso, in the torso's own axes (a still hand on a moving body
               stays there; a passing arm does not)
    reach      for every height of the wrist over the chest: can an elbow on ITS line of sight join shoulder and wrist with this person's
               upper arm and forearm? Contact (0 +- 2 cm) is weighed against a hand anywhere 5 - 50 cm in front, each by its average
               likelihood, so an explanation that would fit any picture earns nothing for it
States: supported (p >= SUPPORTED), possible (a person must decide: `proposals`), overlap (in front of the body, not on it), passing,
insufficient (chest not seen from the front, wrist unreliable, forearm hidden, distance of the person unresolved).
A supported stretch becomes a residual of the arm fit: L2 has no hand, so the end of the forearm block is the palm (virtual palm). The
forearm stays under the self-collision rules like any other part: the end touches, nothing may sink in."""
from __future__ import annotations

import math

from . import contactscope as CSC
from . import kinematics as K
from . import landmarkmap as LMAP
from . import posefit as PF
from .projection import intrinsics

VERSION = "yb.body-contact/1"
MIN_WEIGHT, MIN_SUM = 0.08, 2.5   # detection weight of wrist and elbow on a frame; their sum over a stretch. A dark hand on dark clothes is
                                # marked weakly on every frame, but on the same place: the stretch is judged, not the frame
FRONT = 0.35                    # the line of sight must meet the chest at least this steeply (cosine)
EDGE_M = 0.03                   # over the outline of the torso block
STILL_M_S, MIN_STILL_S = 0.25, 0.35
GAP_S, STEADY_M = 0.35, 0.06      # frames without the wrist inside a stretch; how far the place may wander (10 - 90 %)
HAND = 0.32                     # palm beyond the wrist as a share of elbow - wrist (0.08 m of 0.25 m)
LENGTH_SD = 0.030               # m, shoulder - elbow and elbow - wrist
CONTACT_SD, FREE = 0.03, (0.08, 0.50)      # m, height of the wrist: hand on the body, hand in the air
SUPPORTED, POSSIBLE = 0.80, 0.45        # known geometry (tests): at 0.80 a hand 15 cm off the chest passes in about 6 % of the cases, 25 cm in 3 %,
                                        # and only about 4 in 10 real contacts do: most contacts end as a question to a person
SCALE_RANGE = (0.8, 1.25)
TOUCH_SD, LEAVE_M_S, LEAVE_S = 0.02, 0.6, 0.3         # m on the body; how fast its height frees itself before and after, and for how long


def _ray(cam, k, u, v):
    """Camera place and unit direction of a pixel's line of sight in the world."""
    r, t = PF.camera_transform(cam)
    d = K.mat3_vec(r, ((u - k["cx"]) / k["fx"], -(v - k["cy"]) / k["fy"], -1.0))
    n = math.sqrt(sum(c * c for c in d))
    return t, tuple(c / n for c in d)


def _local(tf, o, d):
    inv = K.inverse(tf)
    return K.apply(inv, o), K.mat3_vec(inv[0], d)


def reach(shoulder, wrist_ray, elbow_ray, upper, fore, box, half) -> list:
    """[(height over the chest, log likelihood)]: the best elbow on its line of sight for every height of the wrist."""
    (wo, wd), (eo, ed) = wrist_ray, elbow_ray
    near = sum((s - o) * d for s, o, d in zip(shoulder, eo, ed))
    el = []
    for i in range(-22, 23):
        e = [o + (near + 0.02 * i) * d for o, d in zip(eo, ed)]
        if all(lo + 0.02 < c < hi - 0.02 for c, lo, hi in zip(e, *box)) or e[2] < -0.30:
            continue                                             # inside the torso, or further back than a shoulder goes
        el.append((e, ((math.dist(e, shoulder) - upper) / LENGTH_SD) ** 2))
    out = []
    for i in range(-2, 26):
        h = 0.02 * i
        t = (box[1][2] + half + h - wo[2]) / wd[2]
        w = [o + t * d for o, d in zip(wo, wd)]
        c = min((q + ((math.dist(e, w) - fore) / LENGTH_SD) ** 2 for e, q in el), default=99.0)
        out.append((h, -0.5 * min(c, 60.0)))
    return out


def probability(curves: list) -> float:
    """Contact against a hand in the air, from the mean log likelihood of a stretch (its errors are the same on every frame)."""
    n = len(curves)
    mean = [(h, math.exp(sum(c[i][1] for c in curves) / n)) for i, (h, _) in enumerate(curves[0])]
    w = [(math.exp(-0.5 * (h / CONTACT_SD) ** 2), p) for h, p in mean]
    on = sum(a * p for a, p in w) / sum(a for a, _ in w)
    air = [p for h, p in mean if FREE[0] <= h <= FREE[1]]
    air = sum(air) / len(air)
    return on / (on + air + 1e-6)                                # neither explains the arm: nothing is claimed


def detect(cs, inputs: dict, xs: dict, mapping: dict) -> dict:
    """{"intervals": [...], "frames": {side: {frame: weight}}} of one track; xs = poses whose torso is trusted."""
    m, ras, fps = cs.model, cs.ctx["raster"], cs.ctx["fps"]
    lo, hi = m.bbox["torso"]
    half, fore0 = m.bbox["left_forearm"][1][2], m.bbox["left_forearm"][1][1]
    # the longest projections of the shot are a lower bound of the upper arm; an adult's proportion is the other half of the answer
    upper = (math.dist((0, 0, 0), m.offsets["left_forearm"]) * mapping.get("upper_arm_share", 1.0) + LMAP.UPPER_ARM_OF_HEIGHT * LMAP.figure_height(m)) / 2
    fore = fore0 * mapping.get("wrist_share", 1.0)
    heading = (mapping.get("heading") or {}).get("frames") or {}
    out = {"version": VERSION, "intervals": [], "proposals": [], "frames": {"left": {}, "right": {}}, "places": {}}
    for s in ("left", "right"):
        rows = {}
        for f in sorted(xs):
            inp, h = inputs.get(f), heading.get(str(f)) or {}
            if not inp:
                continue
            w, e = inp["used"].get(f"{s}_wrist"), inp["used"].get(f"{s}_elbow")
            if not w or not e or min(w[2], e[2]) < MIN_WEIGHT:
                continue
            x, cam = list(xs[f]), cs.ctx["cameras"][f]
            t = m.world_transforms(*PF.to_pose(x, cs.floor))["torso"]
            if h.get("share", 0.0) >= 0.75:                      # half way to the direction of all cues, where the solve will end up
                x[PF.INDEX["root_yaw"]] += 0.5 * ((h["heading"] - math.degrees(math.atan2(t[0][3], t[0][0])) + 180.0) % 360.0 - 180.0)
                t = m.world_transforms(*PF.to_pose(x, cs.floor))["torso"]
            k, c = intrinsics(cam, ras), h.get("scale", 1.0)
            pr = _local(t, *_ray(cam, k, w[0] + HAND * (w[0] - e[0]), w[1] + HAND * (w[1] - e[1])))
            wr, er = _local(t, *_ray(cam, k, w[0], w[1])), _local(t, *_ray(cam, k, e[0], e[1]))
            if min(-wr[1][2], -pr[1][2]) < FRONT:
                continue
            q = (hi[2] + half - pr[0][2]) / pr[1][2]
            p = [o + q * d for o, d in zip(*pr)]
            if not (lo[0] - EDGE_M <= p[0] <= hi[0] + EDGE_M and lo[1] - EDGE_M <= p[1] <= hi[1] + EDGE_M):
                continue
            rows[f] = (p, wr, er, min(w[2], e[2]), c, (inp.get("arm_visibility") or {}).get(f"{s}_forearm"))
        run = []
        for f in sorted(rows) + [None]:
            if run and (f is None or f - run[-1] > GAP_S * fps + 1):
                _stretch(cs, out, s, run, rows, upper, fore, (lo, hi), half, fps)
                run = []
            if f is not None:
                run.append(f)
    for s in ("left", "right"):                                  # one place per hand: of its longest stretch on the body
        on = [e for e in out["intervals"] if e["side"] == s and "place_m" in e and e["state"] in ("supported", "possible", "overlap")]
        if on:
            e = max(on, key=lambda e: e["frames"][1] - e["frames"][0])
            out["places"][s] = [min(max(v, lo[i] + 0.02), hi[i] - 0.02) for i, v in enumerate(e["place_m"])]
    return _confirmed(cs, out, fps)


def again(cs, doc: dict) -> dict:
    """The decision of an earlier record of the same track, for a refit: found once per track, like the mapping, and never lost. The
    answers of a person are read from the constraints again."""
    fps = cs.ctx["fps"]
    out = {"version": VERSION, "intervals": [{**{k: v for k, v in e.items() if k != "was"}, "state": e.get("was") or e["state"]} for e in doc["intervals"] if e["state"] != "confirmed"], "proposals": list(doc.get("proposals") or []),
           "frames": {"left": {}, "right": {}}, "places": dict(doc.get("places") or {})}
    for e in out["intervals"]:
        if e["state"] == "supported":
            _apply(out, e["side"], *e["frames"], fps)
    return _confirmed(cs, out, fps)


def _confirmed(cs, out: dict, fps: float) -> dict:
    """What a person answered to a proposal; never written by the solver. (v0.8 R4A) Only statements about THIS character in THIS shot count
    (contactscope.py); what cannot be placed goes back to a person and changes no pose."""
    who = cs.sel["character"]
    shot = ((cs.ctx["observations"].get("shot_view") or {}).get("segment") or {}).get("id") or "A"
    frames = [min(cs.rows), max(cs.rows)] if cs.rows else None
    mine, review = CSC.scoped(cs.solver.get("body_contact_confirmed"), character=who, shot=shot, selected=cs.ctx.get("selected") or [who], frames=frames)
    told = []
    for c in mine:
        a, b = c["frames"]
        hit = lambda p: p["side"] == c["side"] and p["frames"][0] <= b and p["frames"][1] >= a
        if c["status"] == "rejected" and CSC.own_torso(c):
            out["intervals"] = [{**p, "state": "rejected", "was": p["state"]} if hit(p) and p["state"] in ("supported", "possible") else p for p in out["intervals"]]
            out["frames"][c["side"]] = {}
            for p in out["intervals"]:
                if p["state"] == "supported" and p["side"] == c["side"]:
                    _apply(out, c["side"], *p["frames"], fps)
            out["proposals"] = [p for p in out["proposals"] if not hit(p)]
        elif c["status"] == "confirmed" and CSC.own_torso(c):
            out["intervals"].append({"side": c["side"], "frames": [a, b], "state": "confirmed", "why": "stated by a person"})
            _apply(out, c["side"], a, b, fps)
            out["proposals"] = [p for p in out["proposals"] if not hit(p)]
        elif c["status"] == "confirmed":
            c["why"] = "the solver has no term for this target (only a hand on the own torso)"
        told.append(c)
    out["statements"], out["needs_review"], out["scope"] = told, review, {"character": who, "shot": shot}
    return out


def contacts(cs, xs: dict) -> list:
    """(v0.8 R4A) Every contact of this character with its five separate facts; `verified` is measured on the solved bodies, whatever was asked."""
    doc, m, on = cs.body_contacts, cs.model, cs.solver.get("body_contact") == "supported"
    own = {"character": doc["scope"]["character"], "shot": doc["scope"]["shot"], "part": "hand", "target": {"character": doc["scope"]["character"], "part": "torso"}}
    worlds, out = {}, []
    rows = [({**own, "side": e["side"], "frames": e["frames"], "source": {"kind": "detector"}, "probability": e.get("probability")}, e["state"] in ("supported", "possible"), False,
             e["state"] == "supported") for e in doc["intervals"] if e["state"] in ("supported", "possible", "rejected")]
    rows += [({k: c[k] for k in ("character", "shot", "part", "side", "target", "frames", "source")}, c["status"] == "proposed", c["status"] == "confirmed",
              c["status"] == "confirmed" and CSC.own_torso(c)) for c in doc["statements"]]
    for row, proposed, confirmed, applied in rows:
        row.update(proposed=proposed, confirmed=confirmed, applied=bool(applied and on))      # an `assumed` one is neither: only contactphase.py carries it out
        if CSC.own_torso(row):
            for f in range(row["frames"][0], row["frames"][1] + 1):
                if f in xs and f not in worlds:
                    worlds[f] = m.world_transforms(*PF.to_pose(xs[f], cs.floor))
            v = CSC.verify(m, worlds, row["side"], row["frames"])
        else:
            v = {"state": "not_checked", "reason": "measured by yb contact evaluate / yb inspect"}
        row["measured"], row["verified"] = v, v["state"] == "verified"
        row["failed"] = v["state"] == "failed" and (row["applied"] or confirmed)
        out.append(row)
    return out


def _apply(out, side, a, b, fps):
    """{frame: sigma of the palm's height}: tight on the body, freer with every frame before and after."""
    per, n = out["frames"][side], int(LEAVE_S * fps)
    for f in range(max(0, a - n), b + n + 1):
        sd = TOUCH_SD + LEAVE_M_S * max(0, a - f, f - b) / fps
        per[f] = min(sd, per.get(f, sd))


def _stretch(cs, out, s, run, rows, upper, fore, box, half, fps):
    win = max(1, round(0.12 * fps))

    def mid(f):
        near = [rows[g][0] for g in run if abs(g - f) <= win]
        return [sorted(q[i] for q in near)[len(near) // 2] for i in (0, 1)]
    place = {f: mid(f) for f in run}
    speed = {}
    for f in run:
        a, b = max(run[0], f - win), min(run[-1], f + win)
        a, b = min(run, key=lambda g: abs(g - a)), min(run, key=lambda g: abs(g - b))
        speed[f] = math.dist(place[a], place[b]) / max(b - a, 1) * fps
    still, parts = [], []
    for f in run + [None]:
        if f is not None and speed[f] <= STILL_M_S:
            still.append(f)
        elif still:
            parts.append(still)
            still = []
    side = cs.model.offsets[f"{s}_upper_arm"]
    if not any((p[-1] - p[0] + 1) / fps >= MIN_STILL_S for p in parts):
        out["intervals"].append({"side": s, "frames": [run[0], run[-1]], "state": "passing", "speed_m_s": round(max(speed.values()), 2)})
        return
    for p in parts:
        if (p[-1] - p[0] + 1) / fps < MIN_STILL_S:
            continue
        xs_, ys = sorted(place[f][0] for f in p), sorted(place[f][1] for f in p)
        e = {"side": s, "frames": [p[0], p[-1]], "region": "chest" if ys[len(ys) // 2] > 0.45 * box[1][1] else "belly",
             "place_m": [round(xs_[len(p) // 2], 3), round(ys[len(p) // 2], 3)],
             "spread_m": round(max(xs_[int(.9 * (len(p) - 1))] - xs_[int(.1 * (len(p) - 1))], ys[int(.9 * (len(p) - 1))] - ys[int(.1 * (len(p) - 1))]), 3)}
        hidden = [f for f in p if (rows[f][5] or {}).get("state") == "hidden" and rows[f][5].get("confidence", 0) >= 0.4]
        scale = sorted(rows[f][4] for f in p)[len(p) // 2]
        if len(hidden) > len(p) / 2:
            e.update(state="insufficient", why="the picture shows the forearm hidden")
        elif sum(rows[f][3] for f in p) < MIN_SUM:
            e.update(state="insufficient", why="the wrist is hardly detected")
        elif e["spread_m"] > STEADY_M:
            e.update(state="passing", why="the hand wanders over the body")
        elif not SCALE_RANGE[0] <= scale <= SCALE_RANGE[1]:
            e.update(state="insufficient", why="the person's distance is unresolved")
        else:
            use = p[::max(1, len(p) // 24)]
            pr = probability([reach(side, rows[f][1], rows[f][2], upper * rows[f][4], fore * rows[f][4], box, half) for f in use])
            e.update(state="supported" if pr >= SUPPORTED else "possible" if pr >= POSSIBLE else "overlap", probability=round(pr, 3))
        out["intervals"].append(e)
        if e["state"] == "possible":
            out["proposals"].append({**e, "question": f"Does the {s} hand rest on the {e['region']} on frames {p[0]}-{p[-1]}?"})
        elif e["state"] == "supported":
            _apply(out, s, p[0], p[-1], fps)


def residual(model, torso, forearm, side: str, place=None, sigma: float = 0.02) -> list:
    """Virtual palm (end of the forearm block) against the front of the torso block: height, and across and along the block the distance
    from the place the lines of sight gave (4 cm; without one: only what lies beyond the edges)."""
    lo, hi = model.bbox["torso"]
    q = K.apply(K.inverse(torso), K.apply(forearm, (0.0, model.bbox[f"{side}_forearm"][1][1], 0.0)))
    over = lambda v, a, b: max(0.0, v - b) - max(0.0, a - v)
    if place:
        return [(q[2] - hi[2] - model.bbox[f"{side}_forearm"][1][2]) / sigma, (q[0] - place[0]) / 0.04, (q[1] - place[1]) / 0.04]
    return [(q[2] - hi[2] - model.bbox[f"{side}_forearm"][1][2]) / sigma, over(q[0], lo[0], hi[0]) / 0.04, over(q[1], lo[1], hi[1]) / 0.04]
