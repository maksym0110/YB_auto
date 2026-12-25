"""Running external programs: argument lists only (never a shell), no console window, bounded time."""
from __future__ import annotations

import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from .errors import ToolError, ToolNotFoundError

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


@dataclass
class ToolRun:
    argv: list[str]
    returncode: int
    stdout: str
    stderr: str
    duration_s: float


def tail(text: str, limit: int = 2000) -> str:
    text = text or ""
    return text if len(text) <= limit else "…" + text[-limit:]


def run_tool(argv, *, timeout: float, cwd: Path | None = None, env: dict | None = None,
             check: bool = True, runner=None) -> ToolRun:
    """Run argv; raise ToolError on timeout or (with check) a non-zero exit. `runner` replaces subprocess.run in tests."""
    argv = [str(a) for a in argv]
    name = Path(argv[0]).name
    run = runner or subprocess.run
    started = time.monotonic()
    try:
        done = run(argv, stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8",
                   errors="replace", timeout=timeout, cwd=cwd, env=env, creationflags=NO_WINDOW)
    except FileNotFoundError as exc:
        raise ToolNotFoundError(f"Cannot start {argv[0]}: {exc}") from None
    except subprocess.TimeoutExpired:
        raise ToolError(f"{name} did not finish within {timeout:g} s", code="tool_timeout",
                        detail={"argv": argv}) from None
    result = ToolRun(argv, done.returncode, done.stdout or "", done.stderr or "", time.monotonic() - started)
    if check and result.returncode != 0:
        raise ToolError(f"{name} exited with code {result.returncode}: {tail(result.stderr or result.stdout, 600).strip()}",
                        detail={"argv": argv, "stderr_tail": tail(result.stderr)})
    return result
