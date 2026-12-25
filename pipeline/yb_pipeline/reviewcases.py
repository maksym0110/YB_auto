"""(v0.8 R1) Reviewer regression cases (`yb.reviewer-cases/1`): defects people found in packages the official QC had
passed. Every case holds short pose windows of the returned and the corrected version, so it needs no task folder.
`run` applies today's checks: an expected check must fire on BEFORE at the reported frame and stay silent on AFTER."""
from __future__ import annotations

from . import selfcollision as SC

SCHEMA = "yb.reviewer-cases/1"


def fired(plan: dict, spec: dict, src: int, *, tolerance_m: float, frame_start: int, fps: float) -> list:
    """[{check, part, other_part, value}] of the self-collision and cue checks that cover source frame `src`."""
    rep = SC.check(plan, spec, tolerance_m=tolerance_m, frame_start=frame_start, fps=fps)

    def on(e):
        return e["source_frames"][0] <= src <= e["source_frames"][1]
    return ([{"check": "self_penetration", "part": e["part"], "other_part": e["other_part"], "value": e["max_depth_m"]}
             for e in rep["events"] if e["class"] == "penetration" and on(e)]
            + [{"check": e["cue"], "part": e["part"], "other_part": None, "value": e["max"]}
               for e in rep["cues"] if on(e)])


def _has(found, want) -> bool:
    return any(all(f.get(k) == v for k, v in want.items()) for f in found)


def run(doc: dict, spec: dict) -> list:
    out = []
    for c in doc["cases"]:
        kw = dict(tolerance_m=doc["tolerance_m"], frame_start=doc["frame_start"], fps=doc["fps"])
        b, a = (fired(c[k]["plan"], spec, c["source_frame"], **kw) for k in ("before", "after"))
        missed = [e for e in c["expect"] if not _has(b, e)]
        still = [e for e in c["expect"] if _has(a, e)]
        out.append({"id": c["id"], "expected": len(c["expect"]), "missed_on_before": missed, "still_on_after": still,
                    "before": b, "after": a, "gaps": c["gaps"],
                    "status": "not_detectable_yet" if not c["expect"] else "fail" if missed or still else
                    "partly_detected" if c["gaps"] else "detected"})
    return out
