"""Task ID detection from the ZIP name, a wrapper folder and meta/meta.json. All evidence must agree."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from .errors import ValidationError
from .ziputil import ZipReport, read_member

PACKAGE_DIRS = ("target", "white_model", "comparison", "meta", "model_3d")


@dataclass
class TaskIdentity:
    task_id: str
    is_repair: bool
    evidence: dict[str, str] = field(default_factory=dict)
    ignored: dict[str, str] = field(default_factory=dict)


def split_repair(text: str) -> tuple[str, bool]:
    """'P1_t001-1-repair.zip' -> ('p1_t001-1', True)"""
    base = re.sub(r"\.zip$", "", text.strip(), flags=re.I).lower()
    if base.endswith("-repair"):
        return base[: -len("-repair")], True
    return base, False


def wrapper_dir(report: ZipReport) -> str | None:
    tops = report.top_level
    if len(tops) == 1 and tops[0] not in PACKAGE_DIRS and any(len(m.parts) > 1 for m in report.members):
        return tops[0]
    return None


def detect_task_id(zip_path: Path, report: ZipReport, *, pattern: str, explicit: str | None = None) -> TaskIdentity:
    rx = re.compile(pattern)
    evidence: dict[str, str] = {}
    name_id, repair = split_repair(Path(zip_path).name)
    evidence["zip_name"] = name_id
    wrapper = wrapper_dir(report)
    if wrapper:
        evidence["wrapper_dir"], wrapper_repair = split_repair(wrapper)
        repair = repair or wrapper_repair
    meta = next((m for m in report.files if m.parts[-2:] == ("meta", "meta.json")
                 and len(m.parts) == (3 if wrapper else 2)), None)
    if meta is not None:
        try:
            data = json.loads(read_member(zip_path, report, meta).decode("utf-8-sig"))
            if isinstance(data, dict) and isinstance(data.get("id"), str) and data["id"].strip():
                evidence["meta_id"] = split_repair(data["id"])[0]
        except (ValueError, UnicodeDecodeError, ValidationError):
            evidence["meta_id_unreadable"] = meta.name

    valid = {k: v for k, v in evidence.items() if not k.endswith("_unreadable") and rx.fullmatch(v)}
    ignored = {k: v for k, v in evidence.items() if k not in valid}
    if explicit is not None:
        explicit = explicit.strip()
        if not rx.fullmatch(explicit):
            raise ValidationError(f"Task ID {explicit!r} does not match the pattern {pattern}")
        conflicts = {k: v for k, v in valid.items() if v != explicit}
        if conflicts:
            raise ValidationError(f"Task ID {explicit!r} conflicts with what the ZIP says: {conflicts}")
        return TaskIdentity(explicit, repair, evidence, ignored)
    values = sorted(set(valid.values()))
    if not values:
        raise ValidationError(f"No valid task ID found (pattern {pattern}); evidence: {evidence}. "
                              f"Pass --task-id.")
    if len(values) > 1:
        raise ValidationError(f"The ZIP gives conflicting task IDs: {valid}")
    return TaskIdentity(values[0], repair, evidence, ignored)
