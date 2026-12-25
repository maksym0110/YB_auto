"""(v0.8 R3A) What the picture says about each arm, independent of any solved pose: `yb.arm-evidence/1`. Stdlib only; the
picture is measured by armevidence_worker/ in the isolated vision venv (numpy, nothing installed).

Two separate things, never mixed:

1. Visibility (`classify`). The worker looks for a STRIP along the detected arm segment: two edges that most rows support,
   with an even inside. A strip counts as the visible sleeve only together with independent evidence: detected keypoints at
   both ends and the person mask (strip inside it; where it borders the background). Clothing colour identifies nothing by
   itself: it only counts against a strip inside the torso that does not look like the same sleeve on frames where the
   mask separates it from the body. States per segment:
       visible       relation: apart (background on both sides) | beside (background on one side) | in_front (body on both)
       hidden        elbow and wrist not detected for a while although the shoulder is, inside the picture
       out_of_frame  a joint at or beyond the picture's edge
       insufficient  everything else (same-colour clothing, low contrast, no strip, one-sided evidence)
   `visible_share` = strip width / the widest confident strip of this person's segment: a sleeve half behind the vest
   gives about 0.5, and the solver is never asked to show more than the picture does.
2. Hanging arms (`hanging`). From keypoints, the camera's gravity direction and time: both segments point down, are not
   foreshortened much, no declared contact. resting = also still for a sustained time; hanging = moving slowly (walking).
   A hand on the chest or the hip, folded arms, a held object or a reach fail the direction or the length test, not a
   speed test. An unseen wrist gives `uncertain`, never resting. This is a posture prior (gravity), not picture
   evidence of depth, and the solver reports depths decided only by it as such.

(v0.8 R3A.1) `measure` and `rest_states` take their place for solver profile v0.8r3a1; `classify` and `hanging` stay as in R3A.
`measure` keeps apart: the EXPECTED width of the sleeve (from frames where this person's sleeve lies clear of the body, in several
places along it), the OBSERVED visible width (same places; medians of rows and of neighbouring frames), their ratio `visible_at` and
the CONFIDENCE of each place; the model's own visible fraction is the solver's (armvis.py). An apparent width includes the cloth and
is never taken for the arm's thickness. `rest_states` is a state over time: MOVING | ENTERING_REST | RESTING | LEAVING_REST | UNKNOWN,
with every duration in seconds."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from .fsutil import read_json, sha256_file, stamp, utc_now, write_json_new

SCHEMA = "yb.arm-evidence/1"
VERSION = "yb.arm-evidence/1"
WORKER_DIR = Path(__file__).resolve().parent / "armevidence_worker"
SIDES = ("left", "right")
SEGMENTS = {"upper_arm": ("shoulder", "elbow"), "forearm": ("elbow", "wrist")}
UPPER_PER_FOREARM = 0.186 / 0.146           # Drillis & Contini shares of the body height
UPPER_PER_TORSO = 0.186 / 0.288             # shoulder - elbow / shoulder - hip
DEFAULTS = {"border_px": 6.0, "window": 15, "min_score": 0.45, "mask_step": 0.10, "outside_max": 0.35, "inside_min": 0.65,
            "strip_inside_min": 0.60, "smooth": 2, "hidden_run": 5, "min_visible_share": 0.4, "colour_factor": 0.6,
            "side_on": 0.6}       # shoulders closer together than this many upper-arm lengths: the body is seen from the side
HANG = {"segment_deg": [45.0, 28.0], "arm_deg": [35.0, 20.0], "length": [0.50, 0.68], "still_per_s": [0.9, 0.35],
        "slow_per_s": [3.0, 1.5], "min_rest_s": 0.4, "speed_half": 3}


def _ramp(v, bad, good):
    """0 at `bad`, 1 at `good`, linear between."""
    return max(0.0, min(1.0, (v - bad) / (good - bad)))


def _q(v, q):
    v = sorted(v)
    return v[int(q * (len(v) - 1) + 0.5)] if v else None


def code_sha256() -> str:
    h = hashlib.sha256()
    for p in (Path(__file__), WORKER_DIR / "worker.py"):
        h.update(p.name.encode())
        h.update(hashlib.sha256(p.read_bytes()).hexdigest().encode())
    return h.hexdigest()


def usable(row: dict, name: str, width: int, height: int, border: float) -> tuple | None:
    """(u, v) of a detected keypoint inside the picture, else None."""
    k = ((row or {}).get("keypoints") or {}).get(name)
    if not k or not k.get("px") or k.get("status") != "detected":
        return None
    u, v = k["px"][:2]
    return (u, v) if border <= u <= width - border and border <= v <= height - border else None


def units(rows: dict, width: int, height: int, cfg: dict) -> dict:
    """{frame: length (px) of this person's upper arm if it lay in the picture plane}: projection only shortens, so the
    largest nearby segment counts, and not less than the seen torso implies."""
    raw = {}
    for f, r in rows.items():
        p = {f"{s}_{j}": usable(r, f"{s}_{j}", width, height, cfg["border_px"]) for s in SIDES
             for j in ("shoulder", "elbow", "wrist", "hip")}
        v = []
        for s in SIDES:
            a, b, c, h = (p[f"{s}_{j}"] for j in ("shoulder", "elbow", "wrist", "hip"))
            if a and b:
                v.append(math.dist(a, b))
            if b and c:
                v.append(math.dist(b, c) * UPPER_PER_FOREARM)
            if a and h:
                v.append(math.dist(a, h) * UPPER_PER_TORSO)
        if v:
            raw[f] = max(v)
    return {f: _q([raw[g] for g in range(f - cfg["window"], f + cfg["window"] + 1) if g in raw], 0.8)
            for f in rows if any(g in raw for g in range(f - cfg["window"], f + cfg["window"] + 1))}


def _rows(track: dict) -> dict:
    return {r["frame"]: r for r in track["observations"] if not r.get("predicted")}


def build_job(observations: dict, video, ffmpeg: str, folder: Path, *, tracks=None, settings=None) -> dict:
    src, cfg, arms = observations["source"], DEFAULTS, {}
    for t in observations["tracks"]:
        if tracks and t["track_id"] not in tracks:
            continue
        rows = _rows(t)
        un, fr = units(rows, src["width"], src["height"], cfg), {}
        for f, r in rows.items():
            segs = {}
            for s in SIDES:
                for part, (a, b) in SEGMENTS.items():
                    pa, pb = (usable(r, f"{s}_{j}", src["width"], src["height"], cfg["border_px"]) for j in (a, b))
                    if pa and pb and un.get(f):
                        segs[f"{s}_{part}"] = [round(v, 2) for v in (*pa, *pb)]
            if segs:
                fr[str(f)] = {"unit": round(un[f], 2), "segments": segs}
        if fr:
            arms[t["track_id"]] = {"frames": fr}
    fs = [int(f) for d in arms.values() for f in d["frames"]]
    return {"source": {"path": str(video), "ffmpeg": str(ffmpeg), "width": src["width"], "height": src["height"]},
            "first": min(fs, default=0), "last": max(fs, default=-1), "arms": arms, "settings": settings or {},
            "out": str(folder / "strips.json"), "report": str(folder / "worker-report.json")}


def run_worker(job: dict, folder: Path, *, python, runner=None, timeout_s: float = 3600) -> dict:
    from .errors import ToolError
    from .proc import run_tool
    write_json_new(folder / "job.json", job)
    res = run_tool([python, "-I", "-B", WORKER_DIR / "worker.py", folder / "job.json"], timeout=timeout_s, check=False, runner=runner)
    rep = read_json(folder / "worker-report.json") if (folder / "worker-report.json").is_file() else {}
    if res.returncode != 0 or rep.get("status") != "ok":
        raise ToolError(f"arm evidence worker failed: {rep.get('error') or res.stderr[-400:]}", code="arm_evidence_worker_failed")
    return read_json(folder / "strips.json")


def _in_mask(cells, factor, pts) -> float:
    return sum((int(v // factor), int(u // factor)) in cells for u, v in pts) / len(pts)


def classify(observations: dict, strips: dict, job: dict, masks, *, cfg: dict | None = None, factor: int = 8) -> dict:
    """{track: {segment: {frame: evidence}}}; `masks(frame, detection) -> RLE | None`."""
    from .silhouette import decode_grid
    cfg, src = {**DEFAULTS, **(cfg or {})}, observations["source"]
    out = {}
    for t in observations["tracks"]:
        tid = t["track_id"]
        if tid not in job["arms"]:
            continue
        rows, arm, got, cells = _rows(t), job["arms"][tid]["frames"], strips["arms"].get(tid) or {}, {}
        res = {f"{s}_{p}": {} for s in SIDES for p in SEGMENTS}
        for f, r in rows.items():
            rle = masks(f, r["detection"]) if masks and r.get("detection") else None
            cells[f] = decode_grid(rle, factor) if rle is not None else None
            for s in SIDES:
                for part, (a, b) in SEGMENTS.items():
                    key = f"{s}_{part}"
                    seg = ((arm.get(str(f)) or {}).get("segments") or {}).get(key)
                    e = {"state": "insufficient", "confidence": 0.0}
                    if not seg:
                        kp = (r.get("keypoints") or {})
                        for j in (a, b):
                            k = kp.get(f"{s}_{j}") or {}
                            if k.get("px") and not usable({"keypoints": {"q": {**k, "status": "detected"}}}, "q", src["width"],
                                                          src["height"], cfg["border_px"]):
                                e["state"] = "out_of_frame"
                        e["why"] = "a joint is at the picture's edge" if e["state"] == "out_of_frame" else "a joint is not detected"
                    else:
                        st, u = (got.get(str(f)) or {}).get(key), arm[str(f)]["unit"]
                        if not st:
                            e["why"] = "no strip with two edges along the segment"
                        elif not cells[f]:
                            e["why"] = "no person mask"
                        else:
                            e.update(_judge(seg, st, u, cells[f], factor, cfg, part))
                    res[key][f] = e
        _side_on(res, rows, arm, cfg)
        for part in SEGMENTS:
            _shares(res, part, cfg)
        for s in SIDES:
            _hidden(res, rows, s, src, cfg)
        for key, per in res.items():
            _steady(per, cfg)
        out[tid] = res
    return out


def _judge(seg, st, u, cells, factor, cfg, part) -> dict:
    ax, ay, bx, by = seg
    ln = math.dist((ax, ay), (bx, by))
    d = ((bx - ax) / ln, (by - ay) / ln)
    n = (-d[1], d[0])
    s0, s1 = {"upper_arm": (0.25, 0.95), "forearm": (0.08, 0.92)}[part]
    o1a, o1b, o2a, o2b = st["strip"]
    step = cfg["mask_step"] * u

    def line(oa, ob, extra):
        return [(ax + (bx - ax) * (s0 + (s1 - s0) * q) + n[0] * (oa + (ob - oa) * q + extra),
                 ay + (by - ay) * (s0 + (s1 - s0) * q) + n[1] * (oa + (ob - oa) * q + extra)) for q in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)]
    m1, m2 = _in_mask(cells, factor, line(o1a, o1b, -step)), _in_mask(cells, factor, line(o2a, o2b, step))
    m0 = _in_mask(cells, factor, line((o1a + o2a) / 2, (o1b + o2b) / 2, 0.0))
    width = ((o2a - o1a) + (o2b - o1b)) / 2
    e = {"score": st["score"], "support": st["support"], "width_unit": round(width / u, 3), "strip": st["strip"], "inside": st["inside"],
         "contrast": st["contrast"], "in_mask": [round(v, 2) for v in (m1, m0, m2)]}
    if st["score"] < cfg["min_score"]:
        return {**e, "why": "the strip's edges are weak"}
    if m0 < cfg["strip_inside_min"]:
        return {**e, "why": "the strip lies outside the person mask"}
    lo, hi = sorted((m1, m2))
    if hi <= cfg["outside_max"]:
        rel = "apart"
    elif lo <= cfg["outside_max"]:
        rel = "beside"
    elif lo >= cfg["inside_min"]:
        rel = "in_front"
    else:
        return {**e, "why": "the mask does not say what borders the strip"}
    return {**e, "state": "visible", "relation": rel, "confidence": round(_ramp(st["score"], cfg["min_score"] - 0.15, 0.80), 3)}


def _side_on(res, rows, arm, cfg) -> None:
    """Seen from the side, both arms and the body's own outline lie on top of each other: a strip that touches the body may
    belong to the other arm or to the body itself. Only a strip clear of the body on both sides still shows this arm."""
    for f, r in rows.items():
        kp, d = r.get("keypoints") or {}, arm.get(str(f))
        a, b = ((kp.get(f"{s}_shoulder") or {}).get("px") for s in SIDES)
        if not d or not a or not b or math.dist(a, b) >= cfg["side_on"] * d["unit"]:
            continue
        for per in res.values():
            e = per[f]
            if e["state"] == "visible" and e["relation"] != "apart":
                e.update(state="insufficient", confidence=0.0, why="the body is seen from the side: the strip may be the other arm "
                                                                  "or the body's outline")


def _shares(res, part, cfg):
    """Visible share of the width, and the look of the sleeve where the mask separates it from the body."""
    clear = [e for s in SIDES for e in res[f"{s}_{part}"].values() if e["state"] == "visible" and e["relation"] != "in_front"]
    full = _q([e["width_unit"] for e in clear], 0.9) if len(clear) >= 5 else None
    look = [_q([e["inside"][i] for e in clear], 0.5) for i in range(3)] if len(clear) >= 5 else None
    for s in SIDES:
        for e in res[f"{s}_{part}"].values():
            if e["state"] != "visible":
                continue
            e["visible_share"] = round(max(cfg["min_visible_share"], min(1.0, e["width_unit"] / full)) if full else 0.7, 3)
            if e["relation"] == "in_front":
                # a stripe, a seam or an open jacket also gives two edges inside the body: only a strip that looks like this
                # person's sleeve elsewhere is taken for the arm
                same = look is not None and math.dist(e["inside"], look) <= cfg["colour_factor"] * min(e["contrast"])
                if not same:
                    e.update(state="insufficient", confidence=0.0,
                             why="two edges inside the body, not shown to be the sleeve" if look else
                                 "two edges inside the body and no frame that shows the sleeve apart from it")
                else:
                    e["visible_share"] = 1.0


def _hidden(res, rows, side, src, cfg):
    fs = sorted(rows)
    miss = {}
    for f in fs:
        kp = rows[f].get("keypoints") or {}
        a = usable(rows[f], f"{side}_shoulder", src["width"], src["height"], cfg["border_px"])
        gone = [j for j in ("elbow", "wrist") if (kp.get(f"{side}_{j}") or {}).get("status") != "detected"]
        cut = any(str(o).startswith("truncated:") for o in rows[f].get("occlusion") or [])
        miss[f] = bool(a and len(gone) == 2 and not cut)
    for f in fs:
        run = [g for g in range(f - cfg["hidden_run"], f + cfg["hidden_run"] + 1) if miss.get(g)]
        if miss[f] and len(run) > cfg["hidden_run"]:
            for part in SEGMENTS:
                if res[f"{side}_{part}"][f]["state"] == "insufficient":
                    res[f"{side}_{part}"][f] = {"state": "hidden", "confidence": 0.5,
                                                "why": "elbow and wrist undetected for a while, shoulder detected, person not cut off"}


def _steady(per, cfg):
    """One frame says little: the confidence is the median over a few frames, and a lone frame counts for nothing."""
    k = cfg["smooth"]
    raw = {f: (e["state"], e.get("relation"), e["confidence"]) for f, e in per.items()}
    for f, e in per.items():
        if e["state"] not in ("visible", "hidden"):
            continue
        v = [raw[g][2] if raw[g][0] == e["state"] else 0.0 for g in range(f - k, f + k + 1) if g in raw]
        c = _q(v, 0.5) if len(raw) > 1 else e["confidence"]
        e["confidence"] = round(min(e["confidence"], c) if c > 0 else 0.0, 3)
        if c == 0:
            e.update(state="insufficient", why="not supported by the neighbouring frames")


# ---------------------------------------------------------------- (v0.8 R3A.1) how wide the sleeve is, and how much of it shows

WIDTH = {"min_frames": 5, "taper": [1.18, 1.14, 1.10, 1.05, 1.0],       # upper arm: width per place / width at the elbow
         "range": {"upper_arm": (0.17, 0.36), "forearm": (0.11, 0.30)}, "typical": {"upper_arm": 0.26, "forearm": 0.20},
         "smooth_s": 0.10, "track_s": 0.35, "min_support": 0.5, "wide": 1.35, "not_one": 1.6, "low_share": 0.2, "min_score": 0.30}
EXPECTED = {"clear": 1.0, "elbow": 0.85, "beside": 0.7, "typical": 0.4}      # how far each source of the expected width is trusted


def _places(c, u):
    """[(width, support)] of a strip's profile in units; None where one of the two edges was not found."""
    out = []
    for _, a, b, sa, sb in c.get("profile") or []:
        ok = a is not None and b is not None and min(sa, sb) >= WIDTH["min_support"] and b > a
        out.append(((b - a) / u, min(sa, sb)) if ok else None)
    return out


def _expected(per_side: list, part: str, other: list | None, look=None) -> tuple:
    """([width per place, in units], source, frames) for one kind of segment of one person; both arms wear the same sleeve. A source
    that gives no plausible arm (a stripe, a fold, two things taken as one) is passed over for the next, less trusted one."""
    W, (lo, hi) = WIDTH, WIDTH["range"][part]
    fits = lambda v: lo <= sum(v) / len(v) <= hi

    def med(rel, q):
        rows = [_places(c, u) for per in per_side for c, u in per if c["relation"] == rel and c["score"] >= 0.5 and
                (rel == "apart" or look and math.dist(c["inside"], look) <= 0.5 * min(c["contrast"]))]      # sleeve and hair or body as one: no
        cols = [[r[i][0] for r in rows if r[i]] for i in range(len(W["taper"]))]
        v = [_q(c, q) for c in cols] if rows and min(map(len, cols)) >= W["min_frames"] else None
        return (v, len(rows)) if v and fits(v) else None
    side = med("beside", 0.85)

    def full(v):                                            # a sleeve is never narrower than what shows of it in many frames
        k = _q([a / b for a, b in zip(side[0], v)], 0.5) if side else 1.0
        return [w * k for w in v] if k > 1.0 else v
    clear = med("apart", 0.5)
    if clear:
        return full(clear[0]), "clear", clear[1]
    if part == "upper_arm" and other and fits([other[0] * t for t in W["taper"]]):      # cloth and limb go on through the elbow:
        return full([other[0] * t for t in W["taper"]]), "elbow", 0                       # only the taper is assumed
    if side:                                                # never clear of the body: the widest it ever shows
        return side[0], "beside", side[1]
    return [W["typical"][part]] * len(W["taper"]), "typical", 0


def measure(observations: dict, strips: dict, job: dict, masks, *, fps: float, cfg: dict | None = None, factor: int = 8) -> dict:
    """(v0.8 R3A.1) Like `classify`, with the width measured in several places against this person's own sleeve. Extra per
    visible segment: width_at, expected_at (units of the upper arm), visible_at ([share, confidence] per place), expected_from."""
    from .silhouette import decode_grid
    cfg, src, W = {**DEFAULTS, **(cfg or {})}, observations["source"], WIDTH
    old, out = classify(observations, strips, job, masks, cfg=cfg, factor=factor), {}
    lax = {**cfg, "min_score": W["min_score"]}
    for t in observations["tracks"]:
        tid = t["track_id"]
        if tid not in job["arms"]:
            continue
        rows, arm, got = _rows(t), job["arms"][tid]["frames"], strips["arms"].get(tid) or {}
        cand = {k: {} for k in old[tid]}
        for f, r in rows.items():
            rle = masks(f, r["detection"]) if masks and r.get("detection") else None
            cells = decode_grid(rle, factor) if rle is not None else None
            for key, st in (got.get(str(f)) or {}).items():
                if not st or not cells:
                    continue
                u, seg, part = arm[str(f)]["unit"], arm[str(f)]["segments"][key], key.split("_", 1)[1]
                v = [{**c, **e} for c in st.get("candidates") or () if (e := _judge(seg, c, u, cells, factor, lax, part)).get("state") == "visible"]
                if v:
                    cand[key][f] = (v, u)
        exp, look = {}, {}
        for part in ("forearm", "upper_arm"):
            best = [[(max(v, key=lambda c: c["score"]), u) for v, u in cand[f"{s}_{part}"].values()] for s in SIDES]
            sure = [c["inside"] for per in best for c, _ in per if c["relation"] == "apart" and c["score"] >= 0.5] or \
                   [c["inside"] for per in best for c, _ in per if c["relation"] == "beside" and c["score"] >= cfg["min_score"]]
            look[part] = [_q([c[i] for c in sure], 0.5) for i in range(3)] if len(sure) >= 5 else None
            exp[part] = _expected(best, part, exp.get("forearm", (None, "typical"))[0] if exp.get("forearm", (0, "typical"))[1] != "typical" else None, look[part])
        res = {}
        for key, per in old[tid].items():
            part = key.split("_", 1)[1]
            res[key] = _measured(per, cand[key], exp[part], look[part], cfg, fps)
        _side_on(res, rows, arm, cfg)
        for s in SIDES:
            _hidden(res, rows, s, src, cfg)
        for per in res.values():
            _steady(per, {**cfg, "smooth": max(1, round(W["smooth_s"] * fps))})
        out[tid] = res
    return out


def _measured(per, cand, exp, look, cfg, fps) -> dict:
    """One segment over time: the strip of every frame (score, own look, plausible width, near where it was), then its shares."""
    W, (want, src, _) = WIDTH, exp
    mean = sum(want) / len(want)

    def value(c, u, near):
        ok = [p for p in _places(c, u) if p]
        if len(ok) < 2:
            return 0.0
        w = _q([p[0] for p in ok], 0.5)
        v = c["score"] * len(ok) / len(want) / max(1.0, w / (W["wide"] * mean)) ** 2       # sleeve and vest taken as one
        if look:
            v /= 1.0 + (math.dist(c["inside"], look) / max(min(c["contrast"]), 1e-3)) ** 2
        if near:
            v /= 1.0 + sum(((a - b) / (0.12 * u)) ** 2 for a, b in zip(_mid(c), near)) / 2
        return v
    first = {f: max(v, key=lambda c: value(c, u, None)) for f, (v, u) in cand.items()}
    h, pick = max(1, round(W["track_s"] * fps)), {}
    for f, (v, u) in cand.items():
        ns = [_mid(first[g]) for g in range(f - h, f + h + 1) if g in first]
        near = [_q([m[i] for m in ns], 0.5) for i in range(2)] if len(ns) >= 3 else None
        pick[f] = max(v, key=lambda c: value(c, u, near))
    for f, c in pick.items():                               # a seam, a fold or a shadow line splits a sleeve: the strip of the same
        u = cand[f][1]                                      # look that holds this one, if it is no wider than a sleeve, is the sleeve
        for o in sorted(cand[f][0], key=lambda o: -o["score"]):
            a, b = _mid(c), _mid(o)
            if o is not c and (o["relation"] == c["relation"] or c["relation"] != "in_front") and b[0] <= a[0] + 0.04 * u and \
                    b[1] >= a[1] - 0.04 * u and b[1] - b[0] > a[1] - a[0] + 0.03 * u and b[1] - b[0] <= 1.15 * mean * u and \
                    o["score"] >= 0.6 * c["score"] and math.dist(o["inside"], c["inside"]) <= 0.5 * min(o["contrast"]):
                pick[f] = o
                break
    raw = {f: [(min(1.0, p[0] / w), p[1]) if p and p[0] <= W["not_one"] * w else None for p, w in zip(_places(c, cand[f][1]), want)] for f, c in pick.items()}
    k, out = max(1, round(W["smooth_s"] * fps)), {}
    for f, e0 in per.items():
        c = pick.get(f)
        if c is None:
            out[f] = dict(e0) if e0["state"] != "visible" else {"state": "insufficient", "confidence": 0.0, "why": "no strip with two edges in several places"}
            continue
        e = {q: c[q] for q in ("state", "relation", "score", "support", "strip", "inside", "contrast", "in_mask")}
        # a strip with a weak straight fit still counts where most rows show both edges near its line
        rows = sum(p[1] for p in _places(c, cand[f][1]) if p) / len(want)
        e["confidence"] = round(max(_ramp(c["score"], cfg["min_score"] - 0.15, 0.80), 0.8 * _ramp(rows, 0.55, 0.95) * _ramp(c["score"], 0.25, 0.45)), 3)
        at = []
        for i in range(len(want)):
            v = [raw[g][i][0] for g in range(f - k, f + k + 1) if g in raw and raw[g][i] and pick[g]["relation"] == c["relation"]]
            here = raw[f][i][1] if raw[f][i] else 0.5 if len(v) > k else 0.0
            at.append([round(max(W["low_share"], _q(v, 0.5)), 3), round(here * EXPECTED[src], 3)] if v and here else [None, 0.0])
        e.update(width_at=[round(p[0], 3) if p else None for p in _places(c, cand[f][1])], expected_at=[round(w, 3) for w in want], expected_from=src)
        if c["relation"] == "in_front":
            if look is None or math.dist(c["inside"], look) > cfg["colour_factor"] * min(c["contrast"]):
                out[f] = {**e, "state": "insufficient", "confidence": 0.0, "why": "two edges inside the body, not shown to be the sleeve"}
                continue
            at = [[1.0, q] for _, q in at]
        good = [a for a, q in at if a is not None]
        if len(good) < 2:
            out[f] = {**e, "state": "insufficient", "confidence": 0.0, "why": "both edges are found in fewer than two places"}
            continue
        e.update(visible_at=at, visible_share=round(sum(good) / len(good), 3), width_unit=round(_q([w for w in e["width_at"] if w] or [0.0], 0.5), 3))
        out[f] = e
    return out


def _mid(c):
    a, b, d, g = c["strip"]
    return (a + d) / 2, (b + g) / 2


# ---------------------------------------------------------------- hanging arms

def hanging(rows: dict, width: int, height: int, down, fps: float, *, excluded=None, cfg: dict | None = None,
            unit: dict | None = None) -> dict:
    """{side: {frame: {"state", "confidence", ...}}}. `down(frame, (u, v))` = picture direction of gravity there (unit
    vector) or None; `excluded(side, frame)` = reason when a declared contact or correction holds the arm."""
    c = {**HANG, **(cfg or {})}
    b = DEFAULTS["border_px"]
    un = unit or units(rows, width, height, DEFAULTS)
    out = {}
    for s in SIDES:
        p = {f: [usable(rows[f], f"{s}_{j}", width, height, b) for j in ("shoulder", "elbow", "wrist")] for f in rows}

        def speed(f, j):
            h = c["speed_half"]
            v = [((q[j][0] - q[0][0]) / un[g], (q[j][1] - q[0][1]) / un[g], g) for g in range(f - h, f + h + 1)
                 if g in p and un.get(g) and (q := p[g])[0] and q[j]]
            if len(v) < 3:
                return None
            tm, um, vm = (sum(x[i] for x in v) / len(v) for i in (2, 0, 1))
            den = sum((x[2] - tm) ** 2 for x in v)
            return fps * math.hypot(*(sum((x[2] - tm) * (x[i] - m) for x in v) / den for i, m in ((0, um), (1, vm))))
        per = {}
        for f, (a, e, w) in p.items():
            g = down(f, a) if a else None
            why = excluded(s, f) if excluded else None
            if why:
                per[f] = {"state": "no", "confidence": 0.0, "why": why}
                continue
            if not (a and e and g and un.get(f)):
                per[f] = {"state": "uncertain", "confidence": 0.0, "why": "shoulder or elbow not usable"}
                continue
            ang = lambda x, y: math.degrees(math.acos(max(-1.0, min(1.0, ((y[0] - x[0]) * g[0] + (y[1] - x[1]) * g[1])
                                                                   / max(math.dist(x, y), 1e-6)))))
            up = _ramp(ang(a, e), *c["segment_deg"])
            if up == 0.0:
                per[f] = {"state": "no", "confidence": 0.0, "why": "the upper arm does not point down"}
                continue
            if not w:
                per[f] = {"state": "uncertain", "confidence": 0.0, "why": "the wrist is not usable"}
                continue
            fo, arm = _ramp(ang(e, w), *c["segment_deg"]), _ramp(ang(a, w), *c["arm_deg"])
            ratio = (math.dist(a, e) + math.dist(e, w)) / (un[f] * (1 + 1 / UPPER_PER_FOREARM))
            ln, v1, v2 = _ramp(ratio, *c["length"]), speed(f, 1), speed(f, 2)
            geo = min(up, fo, arm, ln)
            if geo == 0.0 or v1 is None or v2 is None:
                per[f] = {"state": "no" if geo == 0.0 else "uncertain", "confidence": 0.0, "length_ratio": round(ratio, 2),
                          "why": ("the arm looks foreshortened: it may reach towards the camera" if ln == 0.0 and min(up, fo, arm) > 0
                                  else "the arm does not hang straight down in the picture") if geo == 0.0 else "too few frames for its speed"}
                continue
            v = max(v1, v2)
            per[f] = {"state": "hanging", "confidence": round(geo * _ramp(v, *c["slow_per_s"]), 3), "still": round(geo * _ramp(v, *c["still_per_s"]), 3),
                      "speed_per_s": round(v, 2), "length_ratio": round(ratio, 2)}
        fs, need = sorted(per), max(2, int(round(c["min_rest_s"] * fps)))
        run = []
        for f in fs + [None]:
            if f is not None and per[f].get("still", 0.0) >= 0.3 and (not run or f - run[-1] <= 2):
                run.append(f)
                continue
            if len(run) >= need:
                for g in run:
                    per[g].update(state="resting", confidence=max(per[g]["confidence"], per[g]["still"]))
            run = [f] if f is not None and per[f].get("still", 0.0) >= 0.3 else []
        for f, e in per.items():
            if e["state"] == "hanging" and e["confidence"] < 0.1:
                e.update(state="no", confidence=0.0, why="the arm moves too fast")
        out[s] = per
    return out


# ---------------------------------------------------------------- (v0.8 R3A.1) resting arms as a state over time

REST = {"enter": 0.45, "stay": 0.20, "min_s": 0.5, "gap_s": 0.08, "ramp_in_s": 0.25, "ramp_out_s": 0.15, "speed_s": 0.125, "keep_length": [0.80, 0.90]}


PHASES = ("MOVING", "ENTERING_REST", "RESTING", "LEAVING_REST", "UNKNOWN")


def rest_states(rows: dict, width: int, height: int, down, fps: float, *, excluded=None, cfg: dict | None = None) -> dict:
    """{side: {frame: {"phase", "state", "confidence", "why"}}}. An arm rests only when the evidence of `hanging` (direction, length,
    speed relative to the shoulder, no contact) holds for `min_s`, without a gap: it starts above `enter`, goes on above `stay`, and
    ends on the first frame that moves, points elsewhere or gets shorter than the arm was in the same rest (a reach along the view).
    The strength rises over `ramp_in_s` and has fallen to nothing when the movement starts. Where the clip begins or ends inside a
    rest there is no ramp. state: "resting" (still) or "hanging" (swings slowly, as in walking); both None outside a rest."""
    r = {**REST, **(cfg or {})}
    n = lambda s: max(1, int(round(r[s] * fps)))
    base = hanging(rows, width, height, down, fps, excluded=excluded, cfg={"speed_half": max(2, n("speed_s"))})
    out = {}
    for side, per in base.items():
        fs = sorted(per)
        val = {f: max(per[f]["confidence"], per[f].get("still", 0.0)) for f in fs}

        def known(f):
            return per[f]["state"] != "uncertain"
        runs, cur = [], []
        for f in fs:
            if cur and f - cur[-1] - 1 <= (n("gap_s") if val[f] >= r["stay"] else -1) and val[f] >= r["stay"]:
                cur.append(f)
            elif val[f] >= r["stay"]:
                runs.append(cur)
                cur = [f]
            elif known(f):                                  # reliable: not hanging, or moving. An unseen frame only makes a gap
                runs.append(cur)
                cur = []
        runs = [c for c in [*runs, cur] if c]
        res = {f: {"phase": "UNKNOWN" if not known(f) else "MOVING", "state": None, "confidence": 0.0,
                   "why": per[f].get("why") or ("moving" if known(f) else "not seen")} for f in fs}
        for run in runs:
            lens = sorted(per[f].get("length_ratio", 0.0) for f in run)
            full = lens[int(0.8 * (len(lens) - 1))]
            keep = {f: _ramp(per[f].get("length_ratio", 0.0) / max(full, 1e-6), *r["keep_length"]) for f in run}
            parts, cur = [], []
            for f in run:
                if keep[f] > 0.0:
                    cur.append(f)
                elif cur:
                    parts.append(cur)
                    cur = []
            for part in [*parts, cur]:
                while part and val[part[0]] < r["enter"]:       # the start needs clear evidence
                    part = part[1:]
                if len(part) < n("min_s"):
                    continue
                a, b = part[0], part[-1]
                for f in part:
                    up = 1.0 if a == fs[0] else min(1.0, (f - a + 1) / (n("ramp_in_s") + 1))
                    dn = 1.0 if b == fs[-1] else min(1.0, (b - f) / n("ramp_out_s"))
                    still = _q([per[g].get("still", 0.0) for g in part if abs(g - f) <= n("speed_s")], 0.5) >= 0.3
                    k = min(up, dn)
                    res[f] = {"phase": "RESTING" if k >= 1.0 else "ENTERING_REST" if up <= dn else "LEAVING_REST",
                              "state": "resting" if still else "hanging", "confidence": round(k * keep[f] * val[f], 3), "rest": [a, b]}
        out[side] = res
    return out


# ---------------------------------------------------------------- stored record

def summary(doc_tracks: dict) -> dict:
    out = {}
    for t, segs in doc_tracks.items():
        for key, per in segs.items():
            c = {}
            for e in per.values():
                k = e["state"] + (":" + e["relation"] if e.get("relation") and e["state"] == "visible" else "")
                c[k] = c.get(k, 0) + 1
            out.setdefault(t, {})[key] = c
    return out


def _fps(observations) -> float:
    r = observations["source"]["fps"]
    return r["num"] / r["den"]


def document(observations: dict, obs_dir: Path, job: dict, strips: dict, masks) -> dict:
    tr = classify(observations, strips, job, masks)
    text = lambda d: {t: {k: {str(f): e for f, e in per.items()} for k, per in segs.items()} for t, segs in d.items()}
    m = measure(observations, strips, job, masks, fps=_fps(observations))      # (v0.8 R3A.1)
    return {"schema": SCHEMA, "version": VERSION, "config": DEFAULTS, "summary": summary(tr), "tracks": text(tr),
            "measured": {"config": WIDTH, "summary": summary(m), "tracks": text(m)}}


def make_record(observations_path: Path, video: Path, *, python, ffmpeg: str, out_root: Path, tracks=None, runner=None) -> dict:
    """Run the worker and write <out_root>/arm-<stamp>/arm-evidence.json (+ job, strips, report), read-only."""
    from .fsutil import make_read_only
    from .reconstruct import MaskStore
    observations = read_json(observations_path)
    folder = out_root / f"arm-{stamp()}"
    folder.mkdir(parents=True, exist_ok=False)
    job = build_job(observations, video, ffmpeg, folder, tracks=tracks)
    strips = run_worker(job, folder, python=python, runner=runner)
    doc = {**document(observations, observations_path.parent, job, strips, MaskStore(observations_path.parent)),
           "created_at": utc_now(), "inputs": {"observations": {"path": str(observations_path), "sha256": sha256_file(observations_path)},
                                               "source": {"path": str(video), "sha256": observations["source"].get("sha256")},
                                               "code_sha256": code_sha256()},
           "note": "derived evidence about the picture, made without any solved pose; the raw observations are unchanged"}
    write_json_new(folder / "arm-evidence.json", doc)
    for f in folder.iterdir():
        make_read_only(f)
    return {"folder": folder, "document": doc}


def fresh(doc: dict, observations_sha256: str) -> bool:
    i = doc.get("inputs") or {}
    return (i.get("observations") or {}).get("sha256") == observations_sha256 and i.get("code_sha256") == code_sha256()


def find(task_dir: Path, observations_sha256: str) -> Path | None:
    """The newest fresh evidence record of a task for these observations."""
    root = Path(task_dir) / "vision" / "armevidence"
    for p in sorted(root.glob("arm-*/arm-evidence.json"), reverse=True) if root.is_dir() else ():
        try:
            if fresh(json.loads(p.read_text(encoding="utf-8")), observations_sha256):
                return p
        except (OSError, ValueError):
            continue
    return None
