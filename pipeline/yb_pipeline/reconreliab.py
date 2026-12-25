"""Observation reliability assessment (v0.6). Pure Python; reads v0.4 observations, never changes them.

Every keypoint of every observed frame of a track gets one evidence STATE:
    visible        detected and consistent with the rest of the track
    occluded       inside the frame but not seen (low-confidence score: another person or the body itself)
    out_of_frame   beyond / at a truncated image edge, or a prediction collapsed at that edge
    unreliable     detected but contradicted by the evidence (collapsed, invalid hip/knee, inconsistent limb
                   length, abrupt jump, left/right swap) or declared unreliable in the constraints
    manual         replaced by a person (constraints corrections_2d)
    unavailable    no coordinates and no reason to place it out of the frame
and a weight factor for the fit (visible 1, left/right-ambiguous visible 0.5, manual by status, everything else 0).
Low-confidence detector output is never treated as ground truth: only `visible` and `manual` points carry weight.

v0.6.1 evidence cues (`cues`, docs/RECONSTRUCTION_SPEC.md §14.3): a detected LIMB point (elbow, wrist, knee, ankle)
is checked against independent cues - weak (score far below the frame's head/shoulder scores), unsupported (its
parent joint is not visible, e.g. a knee with both hips out of frame), off_mask (outside the person's own
segmentation mask), duplicate (on the same pixel as its left/right counterpart), above_shoulders (a knee or ankle
above the shoulder line for a standing, walking or seated person) and flicker (detected only in a 1-2 frame run).
Two or more cues = unreliable; one cue = visible with half weight ("uncertain"). Segment length references are
built from confident detections only.

Body regions (head, torso, left/right arm, left/right leg) get an evidence state per frame:
    visible | partial | hidden:<cause> (cause = out_of_frame | occluded | unreliable | unavailable) | manual
A hidden region's parts are INFERRED by the solver (posture and temporal priors), and are left out of the
box-extent and silhouette terms. Frame flags: lr_ambiguous, lr_swap_suspected, tracking_risk, tracking_jump.
Document: `yb.observation-reliability/1` (docs/RECONSTRUCTION_SPEC.md §11).
"""
from __future__ import annotations

import math

from . import silhouette as SIL
from .observations import COCO_KEYPOINTS

SCHEMA = "yb.observation-reliability/1"
STATES = ("visible", "occluded", "out_of_frame", "unreliable", "manual", "unavailable")
REGIONS = {
    "head": ("nose", "left_eye", "right_eye", "left_ear", "right_ear"),
    "torso": ("left_shoulder", "right_shoulder", "left_hip", "right_hip"),
    "left_arm": ("left_elbow", "left_wrist"),
    "right_arm": ("right_elbow", "right_wrist"),
    "left_leg": ("left_knee", "left_ankle"),
    "right_leg": ("right_knee", "right_ankle"),
}
REGION_PARTS = {"head": ("head",), "torso": ("torso",), "left_arm": ("left_upper_arm", "left_forearm"),
                "right_arm": ("right_upper_arm", "right_forearm"), "left_leg": ("left_thigh", "left_shin"),
                "right_leg": ("right_thigh", "right_shin")}
PART_REGION = {p: r for r, ps in REGION_PARTS.items() for p in ps}
SEGMENTS = (("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"), ("right_shoulder", "right_elbow"),
            ("right_elbow", "right_wrist"), ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
            ("right_hip", "right_knee"), ("right_knee", "right_ankle"), ("left_shoulder", "left_hip"),
            ("right_shoulder", "right_hip"))
DEFAULTS = {
    "edge_margin_fraction": 0.012,      # a point this close to a truncated image edge is at the edge
    "collapsed_keypoints": 3,           # >= this many keypoints on one pixel = a collapsed prediction
    "length_ratio_max": 1.6,            # segment longer than this x its track reference (p75) = inconsistent
    "length_min_frames": 5,             # frames with both ends visible needed for a length reference
    "abrupt_fraction": 0.10,            # spike threshold as a fraction of the box height (and >= abrupt_min_px)
    "abrupt_min_px": 30.0,
    "lr_ambiguous_fraction": 0.25,      # |shoulder dx| below this x the track's median shoulder width
    "lr_ambiguous_weight": 0.5,
    "tracking_jump_iou": 0.35,          # box IoU with the previous frame below this (and a large shift) = jump
    "tracking_risk_weight": 0.5,
    # v0.6.1 evidence cues (off for the v0.6.0 / v0.5 solver profiles)
    "cues": True,
    "weak_score_fraction": 0.35,        # score below this x the median head/shoulder score of the frame = weak
    "duplicate_fraction": 0.03,         # left/right counterpart closer than this x the box height = duplicate
    "mask_tolerance_fraction": 0.02,    # off_mask only if farther than this x the box height from the own mask
    "mask_grid": 4,                     # mask sampling cell (px)
    "flicker_max_run": 2,               # detected runs this short, between undetected frames = flicker
    "cue_demote_count": 2,              # cues needed to call a detected limb point unreliable
    "uncertain_weight": 0.5,            # weight of a detected limb point with one cue
    # v0.7 R10-E (off unless the solver option edge_flicker is on)
    "edge_flicker": False,              # a point just inside a truncated edge that the detector puts AT that edge on
    "edge_flicker_band": 0.035,         # >= edge_flicker_min frames within +-edge_flicker_window, at least one before
    "edge_flicker_window": 4,           # and one after, is out_of_frame; band = fraction of the larger image side
    "edge_flicker_min": 2,
}
LIMB_CHAIN = (("left_elbow", "left_shoulder"), ("right_elbow", "right_shoulder"), ("left_wrist", "left_elbow"),
              ("right_wrist", "right_elbow"), ("left_knee", "left_hip"), ("right_knee", "right_hip"),
              ("left_ankle", "left_knee"), ("right_ankle", "right_knee"))
ANCHORS = ("nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder")
MANUAL_WEIGHT = {"measured": 1.0, "user_confirmed": 1.0, "confirmed": 1.0, "estimated": 0.8, "assumed": 0.5}


def _in(frames, f):
    return frames is None or frames[0] <= f <= frames[1]


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _pct(vals, q):
    s = sorted(vals)
    return s[min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))]


def _truncated(row) -> set:
    out = set()
    for o in row.get("occlusion") or []:
        if o.startswith("truncated:"):
            out |= set(o.split(":", 1)[1].split(","))
    return out


def _near_edges(px, w, h, margin) -> set:
    u, v = px
    out = set()
    if u <= margin:
        out.add("left")
    if v <= margin:
        out.add("top")
    if u >= w - 1 - margin:
        out.add("right")
    if v >= h - 1 - margin:
        out.add("bottom")
    return out


def derive_truncation(track: dict, w: int, h: int, *, box_fraction: float = 0.02, keypoint_px: float = 6.0) -> tuple:
    """(v0.7 R11-D) Which image edges cut the person, from the detection itself. The tracker flags an edge only when
    the person's box reaches within 1 % of it; a box that ends a few pixels earlier on some frames (t001 shot B: box
    bottom 1062-1074 px in a 1080 px picture) leaves the flag on and off from frame to frame, and every rule that
    needs it (joints at a truncated edge, edge flicker, the box extent) switches with it. Here an edge also cuts
    the person when the box comes within `box_fraction` x the image side of it, or when a keypoint with coordinates
    lies within `keypoint_px` of it (the detector clamps a joint beyond the picture onto its last pixels).
    Returns (new track with "truncated:<edges>" in the rows' occlusion lists, {frame: added edges}); the input is
    not changed."""
    added = {}
    rows = []
    for r in track["observations"]:
        if r.get("predicted"):
            rows.append(r)
            continue
        have = _truncated(r)
        box = r.get("box_px") or [0, 0, w, h]
        new = set()
        if box[0] <= box_fraction * w:
            new.add("left")
        if box[1] <= box_fraction * h:
            new.add("top")
        if box[2] >= w - box_fraction * w:
            new.add("right")
        if box[3] >= h - box_fraction * h:
            new.add("bottom")
        for k in (r.get("keypoints") or {}).values():
            if k and k.get("px") is not None and k.get("status") != "unavailable":
                new |= _near_edges(k["px"][:2], w, h, keypoint_px)
        new -= have
        if not new:
            rows.append(r)
            continue
        added[r["frame"]] = sorted(new)
        occl = [o for o in (r.get("occlusion") or []) if not o.startswith("truncated:")]
        occl.append("truncated:" + ",".join(sorted(have | new)))
        rows.append({**r, "occlusion": occl})
    return {**track, "observations": rows}, added


def assess_track(track: dict, observations: dict, *, character: dict | None = None, posture: str | None = None,
                 occluder_boxes: dict | None = None, params: dict | None = None, masks=None) -> dict:
    """Reliability document for one v0.4 track. `character`: the normalised constraints of the character mapped to
    it (unreliable keypoints, 2D corrections); `posture`: its posture (enables the standing knee check);
    `occluder_boxes`: {frame: [[u0, v0, u1, v1], ...]} projected environment occluders (optional);
    `masks(frame, detection_id) -> RLE | None` (optional, v0.6.1 off_mask cue)."""
    prm = dict(DEFAULTS, **(params or {}))
    w, h = observations["source"]["width"], observations["source"]["height"]
    margin = prm["edge_margin_fraction"] * max(w, h)
    ch = character or {}
    rows = [r for r in track["observations"] if not r.get("predicted")]
    det_boxes = {}
    for d in observations.get("detections", []):
        det_boxes.setdefault(d["frame"], []).append((d["id"], d["box_px"]))
    risk_frames = set()
    for ev in observations.get("events", []):
        if ev.get("event") == "switch_risk" and track["track_id"] in (ev.get("track_ids") or [ev.get("track_id")]):
            risk_frames.add(ev.get("frame"))

    def det(r, name):
        k = (r.get("keypoints") or {}).get(name)
        return k if k and k.get("px") is not None and k.get("status") == "detected" else None

    cues_on = bool(prm.get("cues"))

    def anchor(r):
        sc = [k["score"] for n in ANCHORS for k in [det(r, n)] if k and k.get("score") is not None]
        if len(sc) < 2:
            sc = [k["score"] for n in COCO_KEYPOINTS for k in [det(r, n)] if k and k.get("score") is not None]
        return _pct(sc, 0.5) if sc else None
    anchors = {r["frame"]: anchor(r) for r in rows} if cues_on else {}

    def confident(r, n):
        k = det(r, n)
        if not k or not cues_on:
            return k
        a = anchors.get(r["frame"])
        return k if a is None or k.get("score") is None or k["score"] >= prm["weak_score_fraction"] * a else None
    flicker = set()
    if cues_on:
        for n, _ in LIMB_CHAIN:
            run = []
            seq = [(r["frame"], bool(det(r, n))) for r in rows]
            for i, (f, on) in enumerate(seq + [(None, False)]):
                if on:
                    run.append(i)
                    continue
                if run and len(run) <= prm["flicker_max_run"] and run[0] > 0 and i < len(seq) and len(seq) >= 5:
                    flicker |= {(seq[j][0], n) for j in run}
                run = []
    # -- track references: median shoulder width, per-segment p75 lengths (v0.6.1: confident detections only)
    sw = [abs(det(r, "left_shoulder")["px"][0] - det(r, "right_shoulder")["px"][0]) for r in rows
          if det(r, "left_shoulder") and det(r, "right_shoulder")]
    sw_med = _pct(sw, 0.5) if sw else None
    seg_ref = {}
    for a, b in SEGMENTS:
        ls = [math.dist(det(r, a)["px"], det(r, b)["px"]) for r in rows if confident(r, a) and confident(r, b)]
        if len(ls) >= prm["length_min_frames"]:
            seg_ref[(a, b)] = _pct(ls, 0.75)
    by_frame = {r["frame"]: r for r in rows}
    # (v0.7 R10-E) frames on which each keypoint was detected AT a truncated edge, per edge
    edge_hits = {}
    if prm.get("edge_flicker"):
        for r in rows:
            tr = _truncated(r)
            for n, k in (r.get("keypoints") or {}).items():
                if k and k.get("px") is not None and k.get("status") != "unavailable":
                    for e in _near_edges(k["px"], w, h, margin) & tr:
                        edge_hits.setdefault((n, e), set()).add(r["frame"])

    def edge_flicker(f, n, px_, trunc_):
        band = prm["edge_flicker_band"] * max(w, h)
        u, v = px_
        dist = {"left": u, "top": v, "right": w - 1 - u, "bottom": h - 1 - v}
        for e in sorted(trunc_):
            if e in dist and dist[e] <= band:
                win = edge_hits.get((n, e), set())
                wn = prm["edge_flicker_window"]
                before = sum(1 for g in range(f - wn, f) if g in win)
                after = sum(1 for g in range(f + 1, f + wn + 1) if g in win)
                # BETWEEN at-edge frames (a joint that leaves the edge and stays inside is a real motion)
                if before and after and before + after >= prm["edge_flicker_min"]:
                    return e, before + after
        return None

    frames_out = []
    prev_box = None
    for r in rows:
        f = r["frame"]
        box = r["box_px"]
        bh = max(box[3] - box[1], 1.0)
        trunc = _truncated(r)
        kps = r.get("keypoints") or {}
        st = {n: {"state": None, "reasons": []} for n in COCO_KEYPOINTS}

        def setst(n, state, why):
            if st[n]["state"] is None:
                st[n]["state"] = state
            st[n]["reasons"].append(why)
        # 1. manual corrections and declared unreliable points
        for c in ch.get("corrections_2d", []):
            if c["frame"] == f:
                setst(c["keypoint"], "manual" if c["px"] is not None else "unreliable",
                      f"corrections_2d ({c['status']})" if c["px"] is not None else "removed by corrections_2d")
        for c in ch.get("unreliable_keypoints", []):
            if _in(c["frames"], f):
                for n in c["keypoints"]:
                    setst(n, "unreliable", f"declared unreliable: {c['reason']}")
        # 2. collapsed predictions (several joints on one pixel)
        groups = {}
        for n in COCO_KEYPOINTS:
            k = kps.get(n)
            if k and k.get("px") is not None:
                groups.setdefault((round(k["px"][0] * 2) / 2, round(k["px"][1] * 2) / 2), []).append(n)
        for (u, v), names in groups.items():
            if len(names) >= prm["collapsed_keypoints"]:
                at_edge = _near_edges((u, v), w, h, margin) & trunc or (
                    "bottom" in trunc and v >= box[3] - 0.04 * bh)
                for n in names:
                    if at_edge:
                        setst(n, "out_of_frame", f"collapsed prediction ({len(names)} joints) at the truncated edge")
                    else:
                        setst(n, "unreliable", f"collapsed prediction ({len(names)} joints on one pixel)")
        # 2b. (v0.7 R4.1) joints clamped to the border of the detection region: the keypoint head answers inside the
        # person's box only, so joints that lie outside it (cut off by the frame, or by a black bar that the
        # truncation test does not see) come back on its border row or column, with exactly the same coordinate.
        # Two or more joints sharing one coordinate at a box edge are such answers, not observations.
        if prm.get("box_clamp"):
            for axis, lo_e, hi_e, names_e in ((1, box[1], box[3], ("top", "bottom")),
                                              (0, box[0], box[2], ("left", "right"))):
                same = {}
                for n in COCO_KEYPOINTS:
                    k = kps.get(n)
                    if k and k.get("px") is not None:
                        same.setdefault(round(k["px"][axis], 2), []).append(n)
                for v, names in same.items():
                    if len(names) < 2:
                        continue
                    # on the border itself (1 px), not merely near it: the joints of a hanging arm share a column
                    # close to the side of the box without being clamped
                    edge = names_e[1] if v >= hi_e - 1.0 else names_e[0] if v <= lo_e + 1.0 else None
                    if edge:
                        for n in names:
                            setst(n, "out_of_frame", f"clamped to the {edge} border of the detection box "
                                                     f"({len(names)} joints on one {'row' if axis else 'column'})")
        # 3. per point status
        for n in COCO_KEYPOINTS:
            k = kps.get(n)
            if st[n]["state"] is not None:
                continue
            if not k or k.get("px") is None or k.get("status") == "unavailable":
                if trunc:
                    setst(n, "out_of_frame", f"no coordinates; the person is cut off at {','.join(sorted(trunc))}")
                else:
                    setst(n, "unavailable", "no coordinates")
                continue
            near = _near_edges(k["px"], w, h, margin)
            edges = near & trunc
            if edges:
                setst(n, "out_of_frame", f"at the truncated {','.join(sorted(edges))} edge")
                continue
            if near and k["status"] == "low_confidence":
                setst(n, "out_of_frame", f"low confidence at the {','.join(sorted(near))} image edge")
                continue
            if prm.get("edge_flicker") and trunc:
                fl = edge_flicker(f, n, k["px"], trunc)
                if fl:
                    setst(n, "out_of_frame", f"edge flicker: within {prm['edge_flicker_band']} x image of the "
                                             f"truncated {fl[0]} edge, and AT that edge on {fl[1]} frames within "
                                             f"+-{prm['edge_flicker_window']}")
                    continue
            if k["status"] == "low_confidence":
                u, v = k["px"]
                behind = [did for did, b in det_boxes.get(f, []) if did != r.get("detection")
                          and b[0] <= u <= b[2] and b[1] <= v <= b[3]]
                occ = [b for b in (occluder_boxes or {}).get(f, []) if b[0] <= u <= b[2] and b[1] <= v <= b[3]]
                if behind:
                    setst(n, "occluded", "low confidence inside another person's box")
                elif occ:
                    setst(n, "occluded", "low confidence behind a declared environment occluder")
                else:
                    setst(n, "occluded", "low confidence (self-occlusion, blur or unseen)")
                continue
            if occluder_boxes and any(b[0] <= k["px"][0] <= b[2] and b[1] <= k["px"][1] <= b[3]
                                      for b in occluder_boxes.get(f, [])):
                setst(n, "unreliable", "detected inside a declared environment occluder")
                continue
            st[n]["state"] = "visible"
        vis = {n for n in COCO_KEYPOINTS if st[n]["state"] == "visible"}

        def px(n):
            return kps[n]["px"]
        # 4. invalid hips and knees
        sh_v = [px(n)[1] for n in ("left_shoulder", "right_shoulder") if n in vis]
        for side in ("left", "right"):
            hip, knee = f"{side}_hip", f"{side}_knee"
            if hip in vis:
                if sh_v and px(hip)[1] < min(sh_v) + 0.05 * bh:
                    _demote(st, vis, hip, "hip at or above the shoulders")
                elif px(hip)[1] > box[3] + 0.02 * bh:
                    _demote(st, vis, hip, "hip below the person's box")
            if knee in vis and hip in vis:
                if math.dist(px(knee), px(hip)) < 0.04 * bh:
                    _demote(st, vis, knee, "knee collapsed onto the hip")
                elif posture in ("standing", "walking") and px(knee)[1] < px(hip)[1] - 0.15 * bh:
                    _demote(st, vis, knee, "knee above the hip for a standing posture")
        if "left_hip" in vis and "right_hip" in vis and sw_med and \
                abs(px("left_hip")[0] - px("right_hip")[0]) > 1.6 * max(sw_med, 0.05 * bh):
            for n in ("left_hip", "right_hip"):
                _demote(st, vis, n, "hips wider apart than 1.6 x the shoulder width")
        # 5. inconsistent limb lengths (a 2D segment can shorten by foreshortening, never lengthen)
        for (a, b), ref in seg_ref.items():
            if a in vis and b in vis and math.dist(px(a), px(b)) > prm["length_ratio_max"] * ref:
                _demote(st, vis, b, f"{a}-{b} length {math.dist(px(a), px(b)):.0f} px > "
                                    f"{prm['length_ratio_max']} x track reference {ref:.0f} px")
        pr, nx = by_frame.get(f - 1), by_frame.get(f + 1)
        flags = []
        weights = {}
        # 6. left/right ambiguity and swaps
        if "left_shoulder" in vis and "right_shoulder" in vis and sw_med:
            dx = px("left_shoulder")[0] - px("right_shoulder")[0]
            if abs(dx) < prm["lr_ambiguous_fraction"] * sw_med:
                flags.append("lr_ambiguous")
                for n in ("left_shoulder", "right_shoulder", "left_hip", "right_hip"):
                    if n in vis:
                        weights[n] = prm["lr_ambiguous_weight"]
            else:
                signs = []
                for g in (pr, nx):
                    if g and det(g, "left_shoulder") and det(g, "right_shoulder"):
                        d2 = det(g, "left_shoulder")["px"][0] - det(g, "right_shoulder")["px"][0]
                        if abs(d2) >= prm["lr_ambiguous_fraction"] * sw_med:
                            signs.append(math.copysign(1, d2))
                if len(signs) == 2 and signs[0] == signs[1] != math.copysign(1, dx):
                    flags.append("lr_swap_suspected")
                    for n in COCO_KEYPOINTS:
                        if n.startswith(("left_", "right_")) and n in vis:
                            _demote(st, vis, n, "left/right order flipped against both neighbouring frames")
        # 7. abrupt movements (spike against both neighbours, which agree with each other); after the left/right check,
        #    which is the more specific diagnosis of a mirrored set of points
        thr = max(prm["abrupt_min_px"], prm["abrupt_fraction"] * bh)
        if pr and nx:
            for n in list(vis):
                a, b = det(pr, n), det(nx, n)
                if a and b and math.dist(a["px"], b["px"]) < thr:
                    mid = ((a["px"][0] + b["px"][0]) / 2, (a["px"][1] + b["px"][1]) / 2)
                    if math.dist(px(n), mid) > thr:
                        _demote(st, vis, n, f"abrupt jump of {math.dist(px(n), mid):.0f} px against both neighbours")
        # 7b. (v0.6.1) combined evidence cues for limb points, proximal before distal
        if cues_on:
            grid = None
            if masks is not None and r.get("detection"):
                rle = masks(f, r["detection"])
                if rle:
                    grid = SIL.decode_grid(rle, int(prm["mask_grid"]))
            fac = int(prm["mask_grid"])
            tol = max(1, int(math.ceil(prm["mask_tolerance_fraction"] * bh / fac)))

            def in_mask(pt):
                gr, gc = int(pt[1]) // fac, int(pt[0]) // fac
                return any((gr + dr, gc + dc) in grid for dr in range(-tol, tol + 1) for dc in range(-tol, tol + 1))
            anc = anchors.get(f)
            for n, parent in LIMB_CHAIN:
                if n not in vis:
                    continue
                cues = []
                sc = kps[n].get("score")
                if anc is not None and sc is not None and sc < prm["weak_score_fraction"] * anc:
                    cues.append("weak")
                if parent not in vis and st[parent]["state"] != "manual":
                    cues.append("unsupported")
                if grid is not None and not in_mask(px(n)):
                    cues.append("off_mask")
                cp = ("right_" + n[5:]) if n.startswith("left_") else ("left_" + n[6:])
                ck = kps.get(cp)
                if ck and ck.get("px") is not None and math.dist(ck["px"], px(n)) < prm["duplicate_fraction"] * bh:
                    cues.append("duplicate")
                if n.endswith(("knee", "ankle")) and posture in ("standing", "walking", "seated") and sh_v and \
                        px(n)[1] < min(sh_v):
                    cues.append("above_shoulders")
                if (f, n) in flicker:
                    cues.append("flicker")
                if len(cues) >= prm["cue_demote_count"]:
                    _demote(st, vis, n, "evidence cues: " + ", ".join(cues))
                elif cues:
                    st[n]["reasons"].append("uncertain (one evidence cue): " + cues[0])
                    weights[n] = min(weights.get(n, 1.0), prm["uncertain_weight"])
        # 8. tracking
        if f in risk_frames:
            flags.append("tracking_risk")
        if prev_box is not None and prev_box[0] == f - 1:
            pb = prev_box[1]
            shift = math.hypot((pb[0] + pb[2] - box[0] - box[2]) / 2, (pb[1] + pb[3] - box[1] - box[3]) / 2)
            if _iou(pb, box) < prm["tracking_jump_iou"] and shift > 0.3 * max(box[2] - box[0], 1.0):
                flags.append("tracking_jump")
        prev_box = (f, box)
        frame_factor = prm["tracking_risk_weight"] if {"tracking_risk", "tracking_jump"} & set(flags) else 1.0
        kout = {}
        for n in COCO_KEYPOINTS:
            s = st[n]["state"] or "unavailable"
            if s == "visible":
                wf = weights.get(n, 1.0) * frame_factor
            elif s == "manual":
                c = next(c for c in ch.get("corrections_2d", []) if c["frame"] == f and c["keypoint"] == n)
                wf = MANUAL_WEIGHT.get(c["status"], 0.5)
            else:
                wf = 0.0
            kout[n] = {"state": s, "reasons": st[n]["reasons"], "weight_factor": round(wf, 3)}
        regions = {}
        for reg, names in REGIONS.items():
            states = [kout[n]["state"] for n in names]
            if all(s in ("visible", "manual") for s in states):
                regions[reg] = "manual" if "manual" in states and "visible" not in states else "visible"
            elif any(s in ("visible", "manual") for s in states):
                regions[reg] = "partial"
            else:
                for cause in ("out_of_frame", "occluded", "unreliable", "unavailable"):
                    if cause in states:
                        regions[reg] = f"hidden:{cause}"
                        break
        n_sh = sum(kout[n]["state"] in ("visible", "manual") for n in ("left_shoulder", "right_shoulder"))
        n_hip = sum(kout[n]["state"] in ("visible", "manual") for n in ("left_hip", "right_hip"))
        torso_est = ("reliable" if n_sh == 2 and n_hip >= 1 and "lr_ambiguous" not in flags else
                     "shoulders_only" if n_sh == 2 else "unreliable")
        frames_out.append({"frame": f, "keypoints": kout, "regions": regions, "torso_estimate": torso_est,
                           "flags": flags, "box_px": box, "truncated": sorted(trunc)})
    return {"schema": SCHEMA, "track_id": track["track_id"], "params": prm,
            "references": {"median_shoulder_width_px": round(sw_med, 1) if sw_med else None,
                           "segment_p75_px": {f"{a}-{b}": round(v, 1) for (a, b), v in seg_ref.items()}},
            "frames": frames_out, "summary": summarise(frames_out)}


def _demote(st, vis, n, why):
    st[n]["state"] = "unreliable"
    st[n]["reasons"].append(why)
    vis.discard(n)


def summarise(frames: list) -> dict:
    n = len(frames)
    kp, reg, flags, torso = {}, {}, {}, {}
    for fr in frames:
        for name, k in fr["keypoints"].items():
            kp.setdefault(name, {}).setdefault(k["state"], 0)
            kp[name][k["state"]] += 1
        for r, s in fr["regions"].items():
            reg.setdefault(r, {}).setdefault(s, 0)
            reg[r][s] += 1
        for fl in fr["flags"]:
            flags[fl] = flags.get(fl, 0) + 1
        torso[fr["torso_estimate"]] = torso.get(fr["torso_estimate"], 0) + 1
    findings = []
    for r, counts in reg.items():
        hidden = sum(c for s, c in counts.items() if s.startswith("hidden"))
        if n and hidden / n >= 0.5:
            causes = sorted({s.split(":", 1)[1] for s in counts if s.startswith("hidden")})
            findings.append({"region": r, "finding": f"{r} hidden in {hidden}/{n} frames ({', '.join(causes)})",
                             "consequence": f"{r} pose is inferred from posture and temporal priors, not observed"})
    if n and torso.get("reliable", 0) / n < 0.5:
        findings.append({"region": "torso", "finding": f"torso estimate reliable in only {torso.get('reliable', 0)}/{n} "
                                                       f"frames ({torso})",
                         "consequence": "pelvis position and torso lean are weakly determined by the image"})
    for fl, c in flags.items():
        findings.append({"region": None, "finding": f"{fl} on {c} frame(s)", "consequence": "weights reduced there"})
    return {"frames": n, "keypoint_states": kp, "regions": reg, "torso_estimate": torso, "flags": flags,
            "findings": findings}


def hidden_parts(frame_doc: dict | None) -> list:
    """Model parts whose region has no visible evidence on this frame (inferred by the solver)."""
    if not frame_doc:
        return []
    return sorted(p for r, s in frame_doc["regions"].items() if s.startswith("hidden") for p in REGION_PARTS[r])
