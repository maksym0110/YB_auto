"""(v0.8 R4A) Who a statement about a contact is about. Stdlib only.

An answer such as "the right hand rests on the chest on frames 1-33" (`solver.body_contact_confirmed`) counted for every character of a shot
until v0.8 R3B. Now one statement names one contact completely:

    {"character": "P04_root", "shot": "B", "part": "hand", "side": "right", "target": {"character": "P04_root", "part": "torso"},
     "frames": [1, 33], "source": {"kind": "person", "by": "..."}, "status": "confirmed", "note": "..."}

    target     {"character", "part"} (own or another body) or {"object", "surface"?} (an object of the environment)
    frames     source frames, first and last
    status     proposed | confirmed | rejected; only a statement whose source is a person can confirm or reject
               (v0.8 R4B) assumed: an experiment carries it out (contactphase.py) and everything made with it says that nobody has confirmed it

The old form {"side", "frames"} names nobody. In a shot with one selected person it can only mean that person and is kept; in a shot with
more people it is never applied and goes back to a person (`needs_review`). What happens to a contact is five separate facts, never one:
proposed, confirmed, applied (a term of the solve), verified (measured on the solved bodies) and failed (applied or confirmed, but the bodies do
not touch). Nothing here reads a picture and nothing here confirms."""
from __future__ import annotations

SIDES, STATUS, SOURCES = ("left", "right"), ("proposed", "confirmed", "rejected", "assumed"), ("person", "detector", "import", "experiment")
REQUIRED = ("character", "shot", "part", "side", "target", "frames", "source", "status")
LEGACY = {"side", "frames", "note"}
HEIGHT_M, EDGE_M, SHARE = 0.03, 0.02, 0.8    # verified: palm within 3 cm of the surface and 2 cm of its outline on 80 % of the frames


def _frames(v) -> bool:
    return isinstance(v, list) and len(v) == 2 and all(isinstance(q, int) and not isinstance(q, bool) for q in v) and 0 <= v[0] <= v[1]


def is_legacy(entry: dict) -> bool:
    return "character" not in entry


def problem(e) -> str | None:
    """What is wrong with the form of one statement; None: nothing."""
    text = lambda v: isinstance(v, str) and bool(v)
    if not isinstance(e, dict):
        return "must be an object"
    if e.get("side") not in SIDES:
        return "side must be left or right"
    if not _frames(e.get("frames")):
        return "frames must be [first, last] source frames"
    if is_legacy(e):
        return None if set(e) <= LEGACY else f"names no character; needs {', '.join(REQUIRED)}"
    missing = [k for k in REQUIRED if k not in e]
    if missing or not set(e) <= {*REQUIRED, "note"}:
        return f"needs {', '.join(REQUIRED)}" + (f"; missing {', '.join(missing)}" if missing else "; unknown " + ", ".join(sorted(set(e) - {*REQUIRED, 'note'})))
    if not (text(e["character"]) and text(e["shot"]) and text(e["part"])):
        return "character, shot and part must be names"
    t, s = e["target"], e["source"]
    if not (isinstance(t, dict) and (set(t) == {"character", "part"} or {"object"} <= set(t) <= {"object", "surface"}) and all(text(v) for v in t.values())):
        return 'target must be {"character", "part"} or {"object", "surface"?}'
    if not (isinstance(s, dict) and s.get("kind") in SOURCES and set(s) <= {"kind", "by", "date", "record"}):
        return f"source.kind must be one of {SOURCES}"
    if e["status"] not in STATUS:
        return f"status must be one of {STATUS}"
    if e["status"] in ("confirmed", "rejected") and s["kind"] != "person":
        return "only a person confirms or rejects a contact (source.kind)"
    return None


def scoped(entries, *, character: str, shot: str, selected, frames=None) -> tuple:
    """(statements about this character in this shot, statements that must go back to a person). Every other statement is somebody else's."""
    mine, review = [], []
    inside = lambda e: not frames or (e["frames"][0] <= frames[1] and e["frames"][1] >= frames[0])
    for e in entries or []:
        if is_legacy(e):
            if not inside(e):
                continue
            if len(set(selected)) == 1:
                mine.append({**e, "character": character, "shot": shot, "part": "hand", "target": {"character": character, "part": "torso"}, "status": "confirmed",
                             "source": {"kind": "person"}, "scope": "old form; the only person of this shot"})
            else:
                review.append({**e, "shot": shot, "why": f"names no character, and shot {shot} has {len(set(selected))} people"})
        elif e["character"] == character:
            if e["shot"] != shot or not inside(e):
                review.append({**e, "why": f"{character} is solved in shot {shot}" + (f", source frames {frames[0]}-{frames[1]}" if frames else "")})
            else:
                mine.append(dict(e))
    return mine, review


def own_torso(e: dict) -> bool:
    return e.get("part") == "hand" and e["target"] == {"character": e["character"], "part": "torso"}


def palm(model, world: dict, side: str) -> tuple:
    """(height over the front of the own torso, distance beyond its outline) of the end of the forearm block, in m: L2 has no hand."""
    from . import kinematics as K
    lo, hi = model.bbox["torso"]
    fa = f"{side}_forearm"
    q = K.apply(K.inverse(world["torso"]), K.apply(world[fa], (0.0, model.bbox[fa][1][1], 0.0)))
    out = max(max(0.0, q[i] - hi[i], lo[i] - q[i]) for i in (0, 1))
    return q[2] - hi[2] - model.bbox[fa][1][2], out


def verify(model, worlds: dict, side: str, frames) -> dict:
    """The contact measured on solved bodies: {frame: world transforms}."""
    got = {f: palm(model, worlds[f], side) for f in range(frames[0], frames[1] + 1) if f in worlds}
    if not got:
        return {"state": "not_checked", "reason": "no solved body on these frames"}
    ok = [f for f, (h, o) in got.items() if abs(h) <= HEIGHT_M and o <= EDGE_M]
    h = sorted(abs(v[0]) + v[1] for v in got.values())
    worst = max(got, key=lambda f: abs(got[f][0]) + got[f][1])
    return {"state": "verified" if len(ok) >= SHARE * len(got) else "failed", "frames": len(got), "touching_frames": len(ok), "median_gap_m": round(h[len(h) // 2], 4),
            "max_gap_m": round(h[-1], 4), "worst_frame": worst, "limits": {"height_m": HEIGHT_M, "edge_m": EDGE_M, "share": SHARE}}
