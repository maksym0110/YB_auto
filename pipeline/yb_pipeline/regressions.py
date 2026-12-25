"""The register of known regressions (v0.8 R4C): pipeline/benchmarks/regressions.json, `yb.regressions/1`

Four different questions, answered separately; none follows from another:
  NO_NEW_REGRESSIONS                 nothing that this version made worse is still open
  ALL_KNOWN_REGRESSIONS_RESOLVED     no entry of any version is still open
  REFERENCE_ACCEPTANCE_TARGETS_MET   every measured target of the references is met
  REFERENCE_POSES_UNCHANGED          the poses are the same as before; says nothing about whether they are good

`py -3 -m yb_pipeline.regressions [FILE]` prints them. Reads only; no solver, release rule or selection reads this file."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from .errors import ValidationError

SCHEMA = "yb.regressions/1"
FILE = Path(__file__).resolve().parents[1] / "benchmarks" / "regressions.json"
STATUS = ("open", "improved", "resolved")          # improved = better than before and still a defect: counts as open
SEVERITY = ("low", "medium", "high")
FIELDS = ("id", "defect", "introduced", "benchmark", "verification", "severity", "status", "evidence")


def validate(doc: dict) -> dict:
    if doc.get("schema") != SCHEMA:
        raise ValidationError(f"regressions: schema must be {SCHEMA}")
    seen = set()
    for e in doc["regressions"]:
        gone = [k for k in FIELDS if not e.get(k)]
        if gone:
            raise ValidationError(f"regressions: {e.get('id', '?')} has no {', '.join(gone)}")
        if e["status"] not in STATUS or e["severity"] not in SEVERITY:
            raise ValidationError(f"regressions: {e['id']}: unknown status or severity")
        if e["status"] == "resolved" and not (e.get("resolved_in") and e["evidence"].get("before") is not None and e["evidence"].get("after") is not None):
            raise ValidationError(f"regressions: {e['id']} is called resolved without the version and the values before and after")
        if e["id"] in seen:
            raise ValidationError(f"regressions: {e['id']} twice")
        seen.add(e["id"])
    for t in doc["targets"]:
        if t.get("value") is None or ("at_most" in t) == ("at_least" in t):
            raise ValidationError(f"regressions: the target {t.get('id', '?')} needs a measured value and one limit")
    return doc


def met(t: dict) -> bool:
    return t["value"] <= t["at_most"] if "at_most" in t else t["value"] >= t["at_least"]


def status(doc: dict) -> dict:
    """The four fields with their reasons. `poses` = {case: True | False} compared with the version before; missing cases make the field None (not checked)."""
    v, still = doc["version"], [e for e in doc["regressions"] if e["status"] != "resolved"]
    new, missed, poses = [e["id"] for e in still if e["introduced"] == v], [t["id"] for t in doc["targets"] if not met(t)], doc.get("poses_unchanged") or {}
    return {"version": v, "NO_NEW_REGRESSIONS": not new, "ALL_KNOWN_REGRESSIONS_RESOLVED": not still, "REFERENCE_ACCEPTANCE_TARGETS_MET": bool(doc["targets"]) and not missed,
            "REFERENCE_POSES_UNCHANGED": all(poses.values()) if poses else None, "why": {"new": new, "open": [e["id"] for e in still], "targets_missed": missed, "poses_changed": sorted(k for k, s in poses.items() if not s)}}


def load(path=None) -> dict:
    return validate(json.loads(Path(path or FILE).read_text(encoding="utf-8")))


if __name__ == "__main__":
    print(json.dumps(status(load(*sys.argv[1:2])), indent=1))
