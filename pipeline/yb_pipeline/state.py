"""Persistent task state (one JSON file per task) and the single-active-task store.

Layout under tasks_dir:
    .pipeline.lock                 held while a command runs (released automatically if the process dies)
    active/active_task.json        {"task_id": "<id>" | null}
    active/<task_id>/task_state.json
    active/.staging/, active/.failed/   init work areas (kept, never deleted)
"""
from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path

from .errors import ActiveTaskExistsError, LockError, NoActiveTaskError, StateError
from .fsutil import read_json, utc_now, write_json_atomic, write_json_new

SCHEMA_VERSION = 5          # 2 (v0.2): render, actor_mapping, official_qc, readiness; 3 (v0.3): build; 4 (v0.4): vision; 5 (v0.5): reconstruction. Older files are upgraded on load
STATE_FILE = "task_state.json"
POINTER_FILE = "active_task.json"
LOCK_FILE = ".pipeline.lock"
STAGES = ("initialized", "analyzed", "frames_extracted", "built", "animated", "reviewed", "rendered",
          "packed", "qc_checked", "completed")
QC_STATUSES = ("not_run", "passed", "failed", "incomplete", "stale")
REVIEW_STATUSES = ("not_reviewed", "approved", "changes_requested", "stale")
LIFECYCLES = ("active", "archived")
MAX_ERRORS = 200
REQUIRED = {
    "schema_version": int, "pipeline_version": str, "task_id": str, "is_repair": bool, "lifecycle": str,
    "stage": str, "created_at": str, "updated_at": str, "task_id_evidence": dict, "source_zip": dict,
    "source_video": dict, "frame_runs": list, "qc": dict, "review": dict, "errors": list, "history": list,
}
NULLABLE = ("video", "audio", "container", "analysis", "working_blend", "output_package", "archived",
            "render", "actor_mapping", "official_qc", "readiness", "build", "vision", "reconstruction")
V2_FIELDS = ("render", "actor_mapping", "official_qc", "readiness")
V3_FIELDS = ("build",)
V4_FIELDS = ("vision",)
V5_FIELDS = ("reconstruction",)
# Freshness of the v0.2 artefact records. `stale` = an input changed after the record was made.
ARTEFACT_STATUSES = ("valid", "stale", "failed")
MAPPING_STATUSES = ("proposed", "confirmed", "stale")
READINESS_STATUSES = ("ready", "not_ready", "stale")


def new_state(*, task_id: str, is_repair: bool, task_id_evidence: dict, source_zip: dict,
              source_video: dict, pipeline_version: str) -> dict:
    now = utc_now()
    return {
        "schema_version": SCHEMA_VERSION, "pipeline_version": pipeline_version,
        "task_id": task_id, "is_repair": is_repair, "lifecycle": "active", "stage": "initialized",
        "created_at": now, "updated_at": now, "task_id_evidence": task_id_evidence,
        "source_zip": source_zip, "source_video": source_video,
        "video": None, "audio": None, "container": None, "analysis": None,
        "working_blend": None, "frame_runs": [], "output_package": None,
        "qc": {"status": "not_run", "checked_at": None, "score": None, "report": None},
        "review": {"status": "not_reviewed", "reviewer": None, "decided_at": None, "notes": None},
        "archived": None, "errors": [], "history": [],
        "render": None, "actor_mapping": None, "official_qc": None, "readiness": None, "build": None,
        "vision": None, "reconstruction": None,
    }


def upgrade_state(state) -> dict:
    """Bring an older state file up to SCHEMA_VERSION in memory (saved on the next write). Schema 1 had no v0.2
    records; they start empty, which means: nothing rendered, mapped, checked or ready. Schema 2 had no build
    record: a scene registered before v0.3 was imported, not built. Schema 3 had no video observations. Schema 4 had
    no reconstruction record."""
    if isinstance(state, dict) and state.get("schema_version") == 1:
        for key in V2_FIELDS:
            state.setdefault(key, None)
        state["schema_version"] = 2
    if isinstance(state, dict) and state.get("schema_version") == 2:
        for key in V3_FIELDS:
            state.setdefault(key, None)
        state["schema_version"] = 3
    if isinstance(state, dict) and state.get("schema_version") == 3:
        for key in V4_FIELDS:
            state.setdefault(key, None)
        state["schema_version"] = 4
    if isinstance(state, dict) and state.get("schema_version") == 4:
        for key in V5_FIELDS:
            state.setdefault(key, None)
        state["schema_version"] = 5
    return state


def validate_state(state) -> None:
    if not isinstance(state, dict):
        raise StateError("Task state is not a JSON object")
    for key, kind in REQUIRED.items():
        if key not in state:
            raise StateError(f"Task state is missing {key!r}")
        if not isinstance(state[key], kind) or (kind is int and isinstance(state[key], bool)):
            raise StateError(f"Task state field {key!r} has the wrong type")
    for key in NULLABLE:
        if key not in state:
            raise StateError(f"Task state is missing {key!r}")
    if state["schema_version"] != SCHEMA_VERSION:
        raise StateError(f"Unsupported task state schema {state['schema_version']}")
    checks = (("stage", state["stage"], STAGES), ("lifecycle", state["lifecycle"], LIFECYCLES),
              ("qc.status", state["qc"].get("status"), QC_STATUSES),
              ("review.status", state["review"].get("status"), REVIEW_STATUSES))
    for name, value, allowed in checks:
        if value not in allowed:
            raise StateError(f"Task state {name} = {value!r} is not one of {allowed}")
    if state["review"]["status"] == "approved" and not state["review"].get("reviewer"):
        raise StateError("Task state says approved but names no reviewer")
    for key, allowed in (("render", ARTEFACT_STATUSES), ("build", ARTEFACT_STATUSES), ("vision", ARTEFACT_STATUSES),
                         ("reconstruction", ARTEFACT_STATUSES),
                         ("output_package", ARTEFACT_STATUSES + (None,)),
                         ("actor_mapping", MAPPING_STATUSES), ("readiness", READINESS_STATUSES)):
        record = state.get(key)
        if record is None:
            continue
        if not isinstance(record, dict) or record.get("status") not in allowed:
            raise StateError(f"Task state {key}.status = {(record or {}).get('status')!r} is not one of {allowed}")
    mapping = state.get("actor_mapping")
    if mapping and mapping["status"] == "confirmed" and not mapping.get("confirmed_by"):
        raise StateError("Task state says the actor mapping is confirmed but names nobody who confirmed it")
    readiness = state.get("readiness")
    if readiness and readiness["status"] == "ready" and readiness.get("blockers"):
        raise StateError("Task state says ready but lists readiness blockers")
    if state["qc"]["status"] == "passed":
        if not (readiness and readiness["status"] == "ready"):
            raise StateError("qc.status may be 'passed' only together with readiness 'ready' (R0.3)")


def stage_index(stage: str) -> int:
    return STAGES.index(stage)


def advance_stage(state: dict, stage: str) -> None:
    """Move forward only; re-running an earlier step never moves the task back."""
    if stage_index(stage) > stage_index(state["stage"]):
        state["stage"] = stage


def add_history(state: dict, event: str, **detail) -> None:
    state["history"].append({"ts": utc_now(), "event": event, **({"detail": detail} if detail else {})})


def record_error(state: dict, command: str, code: str, message: str, detail: dict | None = None) -> None:
    entry = {"ts": utc_now(), "command": command, "code": code, "message": message}
    if detail:
        entry["detail"] = detail
    state["errors"] = (state["errors"] + [entry])[-MAX_ERRORS:]


def incomplete_reasons(state: dict, task_dir: Path) -> list[str]:
    """Why a task is not complete. Complete = stage completed, QC passed, reviewer approval, package present."""
    reasons = []
    if state["stage"] != "completed":
        reasons.append(f"stage is '{state['stage']}', not 'completed'")
    if state["qc"]["status"] != "passed":
        reasons.append(f"QC status is '{state['qc']['status']}', not 'passed'")
    if state["review"]["status"] != "approved":
        reasons.append(f"review status is '{state['review']['status']}', no reviewer approval recorded")
    package = state.get("output_package")
    if not package:
        reasons.append("no output package recorded")
    elif not (Path(task_dir) / package.get("path", "")).is_file():
        reasons.append(f"output package {package.get('path')} is missing")
    return reasons


class TaskStore:
    def __init__(self, tasks_dir: Path):
        self.tasks_dir = Path(tasks_dir)
        self.active_dir = self.tasks_dir / "active"
        self.pointer = self.active_dir / POINTER_FILE
        self.lock_path = self.tasks_dir / LOCK_FILE

    def ensure_layout(self) -> None:
        self.active_dir.mkdir(parents=True, exist_ok=True)
        if not self.pointer.exists():
            write_json_new(self.pointer, {"task_id": None, "since": None})

    @contextmanager
    def lock(self):
        """Exclusive lock for one command. The OS releases it if the process ends."""
        self.tasks_dir.mkdir(parents=True, exist_ok=True)
        fh = open(self.lock_path, "a+b")
        locked = False
        try:
            try:
                if os.name == "nt":
                    import msvcrt
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
            except OSError:
                raise LockError(f"Another pipeline command is running (lock {self.lock_path})") from None
            yield
        finally:
            if locked:
                if os.name == "nt":
                    import msvcrt
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            fh.close()

    def task_dir(self, task_id: str) -> Path:
        return self.active_dir / task_id

    def state_path(self, task_id: str) -> Path:
        return self.task_dir(task_id) / STATE_FILE

    def active_task_id(self) -> str | None:
        if not self.pointer.is_file():
            return None
        data = read_json(self.pointer)
        task_id = data.get("task_id") if isinstance(data, dict) else None
        if task_id and not self.state_path(task_id).is_file():
            raise StateError(f"{self.pointer} names task {task_id!r}, but {self.state_path(task_id)} does not exist")
        return task_id

    def require_active(self) -> str:
        task_id = self.active_task_id()
        if not task_id:
            raise NoActiveTaskError("No active task. Start one with: yb init <task.zip>")
        return task_id

    def task_folders(self) -> list[Path]:
        if not self.active_dir.is_dir():
            return []
        return sorted(p for p in self.active_dir.iterdir() if p.is_dir() and not p.name.startswith("."))

    def load(self, task_id: str) -> dict:
        path = self.state_path(task_id)
        if not path.is_file():
            raise StateError(f"No task state at {path}")
        try:
            state = read_json(path)
        except ValueError as exc:
            raise StateError(f"{path} is not valid JSON: {exc}") from None
        upgrade_state(state)
        validate_state(state)
        if state["task_id"] != task_id:
            raise StateError(f"{path} belongs to task {state['task_id']!r}")
        return state

    def save(self, state: dict) -> None:
        state["updated_at"] = utc_now()
        validate_state(state)
        write_json_atomic(self.state_path(state["task_id"]), state)

    def set_active(self, task_id: str) -> None:
        current = self.active_task_id()
        if current and current != task_id:
            raise ActiveTaskExistsError(f"Task {current} is already active")
        write_json_atomic(self.pointer, {"task_id": task_id, "since": utc_now()})

    def clear_active(self) -> None:
        write_json_atomic(self.pointer, {"task_id": None, "since": utc_now()})
