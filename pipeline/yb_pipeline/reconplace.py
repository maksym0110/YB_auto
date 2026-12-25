"""(v0.7 R4-C / R4-D) Shot placement before the fit: the floor height under an assumed camera, and the posture of
characters declared "unknown", both from evidence, with the ambiguities written down.

Why. A draft camera (height, tilt) and a floor at z = 0 are ASSUMED together. When the two do not agree with the
picture, a figure of fixed proportions cannot stand upright on that floor and match its keypoints: the fit crouches
it, pitches the torso or moves it in depth (R3: S01 at 0.59 of the approved camera distance with a torso pitch of
57.6 deg; the real task's backward lean). The same conflict made "unknown" fall to the seated template, whose lower
pelvis happened to absorb it. What the picture cannot give is the vertical datum: the height of the floor relative to
the camera. This stage estimates that ONE number per shot and leaves the camera alone (camera work is R5).

Floor. Only when `floor.z` is `assumed`. A few sample frames of every anchor character are fitted at floor offsets
on a 0.1 m grid, scanned outward per hypothesis until the cost rises and then refined by a half step and a parabola;
the offset with the lowest summed fit cost (observations, priors and contacts) is taken, and the assumed
floor is KEPT unless another offset is better by the solver's `ambiguity_ratio`. Anchors are the characters whose
lower legs are seen; when there is none, the characters with hidden legs are used under the assumption that they
stand, and that assumption is reported. The camera is not changed.

Posture. A declared posture is kept; "unknown" never falls back to seated. Lower legs seen: the picture ratio
(ankle - hip) / (hip - shoulder) is compared with the figure's own standing and seated ratios (`leg_ratio_evidence`);
clearly below their geometric mean is seated, clearly above is upright, inside the band is upright and flagged
ambiguous. Upright becomes walking on stride evidence in the 2D track (`stride_evidence`), else standing. Lower legs
not seen: standing and seated are both fitted on the sample frames; an implausible pose loses, otherwise the data cost
decides and standing is kept unless seated is better by `ambiguity_ratio`. When no other figure fixes the floor the two
cannot be told apart: the result says so and the solver uses the upright one.

Monocular limits stated in the result: camera distance scales with the assumed body height; the floor offset under a
figure with hidden legs follows from the posture assumed for it.
"""
from __future__ import annotations

import math

from . import posefit as PF
from . import poseprior as PP

GRID_STEP_M = 0.1
GRID_MAX_M = 1.0
SAMPLE_FRAMES = 3
WARM_ITERATIONS = 25      # a fit warm-started from the neighbouring offset
CLEAR_RISE = 3.0          # a direction is left as soon as the cost is this many times the lowest one seen
RANK = {"plausible": 0, "questionable": 1, "implausible": 2}
LEGS_SEEN_FRACTION = 0.5
# stride evidence (2D): spread of the signed ankle separation over the track, in box heights
STRIDE_RANGE = 0.12
STRIDE_MIN_FRAMES = 6
TRAVEL = 0.25
SCALE_CHANGE = 1.15
UPRIGHT_FLAG_DEG = 65.0
LEG_RATIO_BAND = 0.12


def _pct(v, q):
    s = sorted(v)
    return s[min(len(s) - 1, int(q * (len(s) - 1) + 0.5))]


def sample_frames(cs, n=SAMPLE_FRAMES) -> list:
    """Up to `n` usable frames (>= 4 usable keypoints) spread over the track."""
    usable = []
    for f in sorted(cs.rows):
        if cs.rows[f]["predicted"]:
            continue
        inp = cs.frame_inputs(f)
        if inp and len(inp["used"]) >= 4:
            usable.append(f)
    if len(usable) <= n:
        return usable
    return sorted({usable[round(i * (len(usable) - 1) / (n - 1))] for i in range(n)})


def legs_evidence(cs) -> dict:
    """How often the lower legs are seen: fraction of observed frames with a visible leg region / ankle."""
    rows = [f for f in sorted(cs.rows) if not cs.rows[f]["predicted"]]
    leg = ank = 0
    for f in rows:
        rel = cs.reliab.get(f)
        if rel:
            regs = rel.get("regions") or {}
            leg += any(not str(regs.get(r, "hidden")).startswith("hidden") for r in ("left_leg", "right_leg"))
            kp = rel.get("keypoints") or {}
            ank += any((kp.get(n) or {}).get("state") == "visible" for n in ("left_ankle", "right_ankle"))
        else:
            k = cs.rows[f].get("keypoints") or {}
            ok = [n for n in ("left_knee", "right_knee", "left_ankle", "right_ankle")
                  if (k.get(n) or {}).get("status") == "detected"]
            leg += bool(ok)
            ank += any(n.endswith("ankle") for n in ok)
    n = max(1, len(rows))
    return {"frames": len(rows), "leg_fraction": round(leg / n, 3), "ankle_fraction": round(ank / n, 3),
            "legs_seen": leg / n >= LEGS_SEEN_FRACTION, "ankles_seen": ank / n >= LEGS_SEEN_FRACTION}


def stride_evidence(cs) -> dict:
    """Walking evidence in the 2D track: the signed horizontal ankle separation (in box heights) swings while the
    figure travels or changes size. Thresholds were set on the synthetic walking / standing scenes."""
    sep, cxs, hs = [], [], []
    for f in sorted(cs.rows):
        row = cs.rows[f]
        if row["predicted"]:
            continue
        box = row["box_px"]
        h = max(box[3] - box[1], 1.0)
        cxs.append((box[0] + box[2]) / 2)
        hs.append(h)
        k = row.get("keypoints") or {}
        rel = (cs.reliab.get(f) or {}).get("keypoints") or {}
        pts = []
        for n in ("left_ankle", "right_ankle"):
            p = k.get(n)
            if p and p.get("status") == "detected" and p.get("px") and \
                    (rel.get(n) or {}).get("state", "visible") == "visible":
                pts.append(p["px"][0])
        if len(pts) == 2:
            sep.append((pts[0] - pts[1]) / h)
    doc = {"ankle_pair_frames": len(sep), "stride_range": None, "sign_changes": 0, "travel": None,
           "scale_change": None, "walking": False}
    if hs:
        k = max(1, len(hs) // 8)
        h0, h1 = sum(hs[:k]) / k, sum(hs[-k:]) / k
        doc["travel"] = round(abs(sum(cxs[-k:]) / k - sum(cxs[:k]) / k) / _pct(hs, 0.5), 3)
        doc["scale_change"] = round(max(h0, h1) / max(min(h0, h1), 1e-6), 3)
    if len(sep) >= STRIDE_MIN_FRAMES:
        doc["stride_range"] = round(_pct(sep, 0.9) - _pct(sep, 0.1), 3)
        doc["sign_changes"] = sum(1 for a, b in zip(sep, sep[1:]) if a * b < 0)
        doc["walking"] = bool(doc["stride_range"] >= STRIDE_RANGE and (
            doc["sign_changes"] >= 1 or doc["travel"] >= TRAVEL or doc["scale_change"] >= SCALE_CHANGE))
    doc["rule"] = (f"walking when both ankles are seen on >= {STRIDE_MIN_FRAMES} frames, the spread (p90 - p10) of "
                   f"their signed horizontal separation is >= {STRIDE_RANGE} box heights, and the separation changes "
                   f"sign, or the figure travels >= {TRAVEL} box heights, or its size changes by >= {SCALE_CHANGE}")
    return doc


def leg_ratio_evidence(cs) -> dict:
    """Upright or seated from the picture alone, for a figure whose legs are seen: the vertical extent hip -> ankle
    over the extent shoulder -> hip (mid-points of the reliable keypoints), median over the track. The figure's own
    proportions give the two reference values (standing rest pose, seated rest pose); the threshold is their
    geometric mean, and a ratio within LEG_RATIO_BAND of it is called undecided. The ratio does not use the camera
    constraints, so a wrong assumed camera cannot bias it; a view from far above compresses both extents alike."""
    m = cs.model
    ref = {}
    for name in ("standing", "seated"):
        x = PF.neutral(name, m)
        lm = m.landmarks_world(m.world_transforms(*PF.to_pose(x, 0.0)))
        z = lambda a: (lm[f"left_{a}"][2] + lm[f"right_{a}"][2]) / 2          # noqa: E731
        ref[name] = (z("hip") - z("ankle")) / max(z("shoulder") - z("hip"), 1e-6)
    thr = math.sqrt(max(ref["standing"], 1e-6) * max(ref["seated"], 1e-6))
    vals = []
    for f in sorted(cs.rows):
        row = cs.rows[f]
        if row["predicted"]:
            continue
        k = row.get("keypoints") or {}
        rel = (cs.reliab.get(f) or {}).get("keypoints") or {}

        def mid(joint):
            v = [k[n]["px"][1] for n in (f"left_{joint}", f"right_{joint}")
                 if (k.get(n) or {}).get("status") == "detected" and k[n].get("px")
                 and (rel.get(n) or {}).get("state", "visible") == "visible"]
            return sum(v) / len(v) if v else None
        sh, hip, ank = mid("shoulder"), mid("hip"), mid("ankle")
        if None not in (sh, hip, ank) and hip - sh > 8.0:
            vals.append((ank - hip) / (hip - sh))
    doc = {"frames": len(vals), "ratio": None, "standing_reference": round(ref["standing"], 3),
           "seated_reference": round(ref["seated"], 3), "threshold": round(thr, 3), "decision": None,
           "rule": "median over the track of (ankle v - hip v) / (hip v - shoulder v), reliable keypoints only; upright "
                   f"above the geometric mean of the figure's standing and seated values, seated below, undecided "
                   f"within {LEG_RATIO_BAND:.0%} of it; needs {STRIDE_MIN_FRAMES} frames (or every frame of a "
                   "shorter track)"}
    if vals and len(vals) >= min(STRIDE_MIN_FRAMES, len([f for f in cs.rows if not cs.rows[f]["predicted"]])):
        r = _pct(vals, 0.5)
        doc["ratio"] = round(r, 3)
        doc["decision"] = ("undecided" if abs(r / thr - 1.0) <= LEG_RATIO_BAND else
                           "upright" if r > thr else "seated")
    return doc


class Probe:
    """One character under one posture hypothesis: fits of its sample frames at a floor offset."""

    def __init__(self, make, posture, frames=None):
        self.cs = make(posture)
        self.posture = posture
        self.frames = frames if frames is not None else sample_frames(self.cs)
        self.inputs = {f: self.cs.frame_inputs(f) for f in self.frames}
        self.floor0 = self.cs.floor
        self.fits: dict = {}
        self.docs: dict = {}

    def at(self, dz: float, warm=None) -> dict:
        key = round(dz, 4)
        if key in self.docs:
            return self.docs[key]
        cs = self.cs
        cs.floor = self.floor0 + dz
        out, cost, data, labels, score = {}, 0.0, 0.0, [], []
        src = self.fits.get(round(warm, 4)) if warm is not None else None
        for f in self.frames:
            inp = self.inputs[f]
            if src and f in src:
                prob = cs.problem(f, inp)
                r = cs._fit(prob, list(src[f]["x"]), max_iter=WARM_ITERATIONS)
            elif out:
                # later sample frames: from the first one's solution, moved by the difference of the rough roots
                prob = cs.problem(f, inp)
                f0 = self.frames[0]
                x0 = list(out[f0]["x"])
                a, b = self._rough_root(f0), self._rough_root(f)
                x0[0], x0[1] = x0[0] + b[0] - a[0], x0[1] + b[1] - a[1]
                free = [0, 1, 2, 3] + [PF.INDEX[f"torso.{c}"] for c in "xyz"]
                r = cs._fit(prob, x0, free=free, max_iter=cs.solver["coarse_iterations"] // 2)
                r = cs._fit(prob, r["x"], max_iter=cs.solver["coarse_iterations"])
                r = cs.limb_flips(prob, r, lift=True)
                r = cs.limb_recovery(f, inp, prob, r)
            else:
                n = len(cs.hypotheses)
                r = cs.initialise(f, inp)
                del cs.hypotheses[n:]
                prob = cs.problem(f, inp)
            out[f] = r
            cost += _cost(prob, r["x"])
            data += prob.data_cost(r["x"])
            lo, hi = cs.frame_bounds(f, r["x"])
            pl = PP.assess(r["x"], cs.model, lo, hi, posture=cs.posture, floor_z=cs.floor,
                           seat_height=cs.seat["height"] if cs.seat else None)
            labels.append(pl["label"])
            score.append(pl["score"])
        self.fits[key] = out
        n = max(1, len(self.frames))
        self.docs[key] = {"cost": cost, "data_cost": data, "label": max(labels, key=RANK.get) if labels else "plausible",
                          "score": sum(score) / n if score else 1.0, "template": cs.template}
        return self.docs[key]

    def _rough_root(self, f):
        cs, inp = self.cs, self.inputs[f]
        bottom = not any(o.startswith("truncated:") and "bottom" in o for o in inp["row"].get("occlusion") or [])
        (rx, ry), _ = PF.initial_root(cs.model, cs.ctx["cameras"][f], cs.ctx["raster"], inp["used"], inp["box"],
                                      floor_z=cs.floor, posture=cs.posture, bottom_visible=bottom)
        return rx, ry

    def pitch(self, dz) -> float | None:
        fits = self.fits.get(round(dz, 4)) or {}
        v = []
        for r in fits.values():
            w = self.cs.model.world_transforms(*PF.to_pose(r["x"], self.floor0 + dz))
            v.append(math.degrees(math.asin(max(-1.0, min(1.0, w["torso"][0][7])))))
        return round(_pct(v, 0.5), 1) if v else None


def _cost(prob, x) -> float:
    return 0.5 * sum(v * v for v in prob.residuals(x))


def floor_search(anchors: dict, ratio: float) -> dict:
    """`anchors` = {character: [Probe, ...]}. Summed over characters: the cheapest hypothesis' fit cost at each
    offset. Returns the chosen offset and the evidence."""
    def total(dz, warm):
        return sum(min(p.at(dz, warm)["cost"] for p in ps) for ps in anchors.values())
    vals = {0.0: total(0.0, None)}
    # each hypothesis is scanned on its own from the assumed floor outwards until its cost has risen twice in a row
    # (or once, to CLEAR_RISE times its lowest): the summed cost need not have one valley, because a second
    # hypothesis (seated) can fit near the assumed floor while the true one (standing) fits far from it
    reach = [0.0, 0.0]
    for ps in anchors.values():
        for p in ps:
            for sign in (1, -1):
                prev, rising, low = 0.0, 0, p.at(0.0)["cost"]
                for k in range(1, int(round(GRID_MAX_M / GRID_STEP_M)) + 1):
                    dz = round(sign * k * GRID_STEP_M, 4)
                    c = p.at(dz, prev)["cost"]
                    rising = rising + 1 if c > p.at(prev)["cost"] else 0
                    low = min(low, c)
                    prev = dz
                    reach[0], reach[1] = min(reach[0], dz), max(reach[1], dz)
                    if rising >= 2 or (rising and c > CLEAR_RISE * low):
                        break
    k0, k1 = int(round(reach[0] / GRID_STEP_M)), int(round(reach[1] / GRID_STEP_M))
    for k in list(range(1, k1 + 1)) + list(range(-1, k0 - 1, -1)):
        dz = round(k * GRID_STEP_M, 4)
        vals[dz] = total(dz, round((k - (1 if k > 0 else -1)) * GRID_STEP_M, 4))
    best = min(vals, key=vals.get)
    refined = None
    if best != 0.0 or min(vals[round(GRID_STEP_M, 4)], vals[round(-GRID_STEP_M, 4)]) < CLEAR_RISE * vals[0.0]:
        # half steps around the best grid point, then the vertex of the parabola through the three lowest
        h = GRID_STEP_M / 2
        for dz in (round(best - h, 4), round(best + h, 4)):
            if dz not in vals:
                vals[dz] = total(dz, best)
        mid = min(vals, key=vals.get)
        a, b = round(mid - h, 4), round(mid + h, 4)
        if a in vals and b in vals:
            den = vals[a] - 2 * vals[mid] + vals[b]
            if den > 1e-12:
                off = max(-h / 2, min(h / 2, 0.5 * h * (vals[a] - vals[b]) / den))
                if abs(off) > 0.005:
                    refined = round(mid + off, 4)
                    vals[refined] = total(refined, mid)
        best = min(vals, key=vals.get)
    keep = vals[best] * ratio >= vals[0.0]
    chosen = 0.0 if keep else best
    within = sorted(d for d, v in vals.items() if v <= vals[best] * ratio)
    return {"offset_m": chosen, "best_offset_m": best, "kept_assumed_floor": keep,
            "cost_at_assumed": round(vals[0.0], 4), "cost_at_best": round(vals[best], 4),
            "cost_ratio": round(vals[0.0] / max(vals[best], 1e-12), 3), "refined_offset_m": refined,
            "interval_m": [within[0], within[-1]],
            "at_grid_edge": abs(best) >= GRID_MAX_M - 1e-9,
            "grid": [[d, round(v, 4)] for d, v in sorted(vals.items())]}


def place(selected: list, characters: dict, tracks: dict, ctx: dict, make_solver, *, floor_status: str,
          progress=None) -> dict:
    """`make_solver(sel, ch, track, ctx, posture)` -> CharacterSolver. Returns
    {"floor_z", "postures": {character: posture or None}, "doc"}; nothing in `ctx` is changed."""
    solver = ctx["solver"]
    ratio = float(solver["ambiguity_ratio"])
    z0 = ctx["floor_z"]
    probes, info = {}, {}
    for sel in selected:
        root = sel["character"]
        ch = characters[root]
        declared = ch["posture"]["value"]

        def make(posture, sel=sel, ch=ch):
            return make_solver(sel, ch, tracks[sel["track_id"]], dict(ctx), posture)
        upright = "standing"
        if declared == "unknown":
            # a figure in mid-stride has one foot off the floor: its upright hypothesis is walking (lowest foot on
            # the floor), decided from the 2D track before any fit
            if stride_evidence(make("standing"))["walking"]:
                upright = "walking"
        first = Probe(make, upright if declared == "unknown" else declared)
        if not first.frames:
            info[root] = {"declared": declared, "skipped": "no frame with >= 4 usable keypoints"}
            continue
        probes[root] = {first.posture: first}
        ratio_doc = leg_ratio_evidence(first.cs) if declared == "unknown" else None
        if ratio_doc and ratio_doc["decision"] == "seated":
            # the picture shows a seated figure: the upright hypothesis is not needed
            first = Probe(make, "seated", first.frames)
            probes[root] = {"seated": first}
        info[root] = {"declared": declared, "make": make, "legs": legs_evidence(first.cs), "upright": upright,
                      "sample_frames": first.frames, "leg_ratio": ratio_doc}
    doc = {"floor": {"declared_z": z0, "status": floor_status, "offset_m": 0.0, "floor_z": z0}, "characters": {},
           "ambiguities": []}
    dz = 0.0
    live = [r for r in probes]
    if live and floor_status == "assumed":
        seen = [r for r in live if info[r]["legs"]["legs_seen"] and info[r]["declared"] != "seated"]
        anchors = seen or live
        aset = {}
        for r in anchors:
            ps = dict(probes[r])
            lr = info[r]["leg_ratio"]
            # (a legs-seen figure's posture comes from the leg ratio, so one hypothesis per anchor is scanned)
            aset[r] = list(ps.values())
        if progress:
            progress(f"placement: floor height from {', '.join(anchors)}")
        fs = floor_search(aset, ratio)
        dz = fs["offset_m"]
        doc["floor"].update(fs, floor_z=round(z0 + dz, 4), anchors=anchors,
                            anchor_kind="lower legs seen" if seen else "legs not seen: a standing figure is assumed",
                            rule="fit cost (observations, priors, contacts) of the anchors' sample frames, summed, on "
                                 f"a {GRID_STEP_M} m grid of floor offsets; the assumed floor is kept unless another "
                                 f"offset is better by ambiguity_ratio {ratio}; the camera is not changed")
        if not seen:
            doc["ambiguities"].append({
                "kind": "floor_height_assumes_standing", "characters": anchors,
                "detail": "no figure shows its lower legs, so the floor height relative to the camera is not "
                          "observed. The offset is the one under which the figures stand upright; if a figure is "
                          "seated or stands on something, the floor is wrong by that height."})
        if fs["at_grid_edge"]:
            doc["ambiguities"].append({"kind": "floor_offset_at_search_limit", "characters": anchors,
                                       "detail": f"the best offset lies at the search limit of {GRID_MAX_M} m; the "
                                                 "assumed camera is probably far from the true one"})
    elif live:
        doc["floor"]["rule"] = f"floor.z is {floor_status}: kept"
    postures = {}
    for sel in selected:
        root = sel["character"]
        if root not in probes:
            postures[root] = None
            doc["characters"][root] = {k: v for k, v in info[root].items() if k != "make"}
            continue
        declared, legs = info[root]["declared"], info[root]["legs"]
        ps = probes[root]
        anchored = floor_status != "assumed" or any(
            info[r]["legs"]["legs_seen"] for r in doc["floor"].get("anchors", []))
        cd = {"declared": declared, "legs": legs, "sample_frames": info[root]["sample_frames"]}
        chosen, ambiguous, why, close = declared, False, "declared posture kept", False
        lr = info[root]["leg_ratio"]
        if lr:
            cd["leg_ratio"] = lr
        if declared == "unknown" and lr and lr["decision"] and legs["legs_seen"]:
            # legs in view: the picture decides, whatever the assumed camera is. Seated needs a ratio clearly below
            # the threshold; an undecided ratio keeps the upright posture and is flagged. Fit costs are not used
            # here: the seated hypothesis has no floor contact, so it fits a wrongly placed figure more cheaply
            # whatever the figure does (measured on S01 and A27: both fell to seated by cost).
            chosen = "seated" if lr["decision"] == "seated" else info[root]["upright"]
            ambiguous = lr["decision"] == "undecided"
            why = ("legs in view: leg extent against torso extent in the picture (leg_ratio); seated only when the "
                   "ratio is clearly below the threshold, otherwise upright (walking on stride evidence in the 2D "
                   "track, else standing); an undecided ratio is flagged")
            if chosen not in ps:
                ps[chosen] = Probe(info[root]["make"], chosen, next(iter(ps.values())).frames)
            d = ps[chosen].at(dz)
            cd["candidates"] = [{"posture": chosen, "data_cost": round(d["data_cost"], 4), "cost": round(d["cost"], 4),
                                 "plausibility": d["label"], "plausibility_score": round(d["score"], 3),
                                 "template": d["template"], "torso_pitch_deg": ps[chosen].pitch(dz)}]
        elif declared == "unknown":
            up = info[root]["upright"]
            if up not in ps:
                ps[up] = Probe(info[root]["make"], up, next(iter(ps.values())).frames)
            if "seated" not in ps:
                ps["seated"] = Probe(info[root]["make"], "seated", ps[up].frames)
            cands = []
            for name in (up, "seated"):
                d = ps[name].at(dz)
                cands.append({"posture": name, "data_cost": round(d["data_cost"], 4), "cost": round(d["cost"], 4),
                              "plausibility": d["label"], "plausibility_score": round(d["score"], 3),
                              "template": d["template"], "torso_pitch_deg": ps[name].pitch(dz)})
            st, se = cands
            # an implausible fit loses to one that is not; otherwise the observation cost decides
            bad = lambda c: c["plausibility"] == "implausible"            # noqa: E731
            if bad(st) != bad(se):
                better, close = bad(st), False
            else:
                better = se["data_cost"] * ratio < st["data_cost"]
                close = max(st["data_cost"], se["data_cost"]) <= ratio * max(min(st["data_cost"], se["data_cost"]), 1e-9)
            chosen = "seated" if better else up
            why = ("legs not in view (or the leg ratio is undecided): an implausible fit loses; otherwise the "
                   "observation cost of the sample frames decides, and the upright posture (walking on stride "
                   f"evidence in the 2D track, otherwise standing) is kept unless seated is better by "
                   f"ambiguity_ratio {ratio}")
            ambiguous = close
            if not legs["legs_seen"] and not anchored:
                ambiguous = True
                why += ("; the legs are not seen and no other figure fixes the floor, so upright and seated cannot "
                        "be told apart: the floor was placed for an upright figure")
            cd["candidates"] = cands
        stride = stride_evidence(ps[next(iter(ps))].cs)
        cd["stride"] = stride
        partial = not legs["legs_seen"]
        # costs too close to call with the legs in view: the solver keeps "unknown" and tries both templates. Legs
        # never in view: the floor was placed for a standing figure, so the solver uses standing (flagged), not a
        # second guess that could contradict the floor.
        undecided = declared == "unknown" and ambiguous and close and not legs["legs_seen"]
        cd.update(selected=chosen, ambiguous=ambiguous, rule=why, partially_visible=partial,
                  solver_posture="unknown" if undecided else chosen)
        if ambiguous:
            doc["ambiguities"].append({
                "kind": "posture_not_decided", "characters": [root],
                "detail": ("standing and seated explain the sample frames about equally; the solver keeps 'unknown'"
                           if undecided else "the legs are never seen and nothing else fixes the floor: standing is "
                                             "an assumption, not an observation")})
        postures[root] = cd["solver_posture"]
        doc["characters"][root] = cd
    doc["ambiguities"].append({
        "kind": "depth_scales_with_height", "characters": [s["character"] for s in selected],
        "detail": "one camera cannot separate body height from distance: every distance and the floor offset scale "
                  "with the height given to the character (height_m); a figure 10 % taller stands 10 % farther away"})
    return {"floor_z": z0 + dz, "postures": postures, "doc": doc}
