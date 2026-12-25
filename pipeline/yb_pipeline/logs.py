"""Structured logging: one JSON object per line (JSONL), appended to the pipeline log and the task's log."""
from __future__ import annotations

import json
from pathlib import Path

from .fsutil import utc_now

LEVELS = ("debug", "info", "warning", "error")


class EventLog:
    def __init__(self, path: Path):
        self.path = Path(path)

    def emit(self, level: str, event: str, message: str = "", *, task_id: str | None = None,
             command: str | None = None, extra_paths: tuple[Path, ...] = (), **data) -> dict:
        if level not in LEVELS:
            raise ValueError(level)
        record = {"ts": utc_now(), "level": level, "event": event}
        if command:
            record["command"] = command
        if task_id:
            record["task_id"] = task_id
        if message:
            record["message"] = message
        if data:
            record["data"] = data
        line = json.dumps(record, ensure_ascii=False, default=str) + "\n"
        for path in (self.path, *extra_paths):
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8", newline="\n") as fh:
                fh.write(line)
        return record


def read_events(path: Path) -> list[dict]:
    path = Path(path)
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
