"""Blender command-line adapter: background runs with a script, version checks, protected-file guard.

A .blend outside `writable_root` is treated as protected: its SHA-256 is taken before the run and compared
afterwards, and a new `<name>.blend1` backup beside it also counts as a modification. This detects, it cannot
prevent; stages that edit a scene must work on a copy inside the task folder.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .errors import ToolError, ValidationError
from .fsutil import is_inside, sha256_file
from .proc import run_tool, tail

VERSION_RE = re.compile(r"^Blender (\d+\.\d+\.\d+)", re.M)


@dataclass
class BlenderResult:
    argv: list[str]
    returncode: int
    duration_s: float
    stdout_tail: str
    log_path: str | None


def series(version: str) -> str:
    return ".".join(version.split(".")[:2])


class BlenderAdapter:
    def __init__(self, executable: Path, *, timeout_s: float = 1800, factory_startup: bool = True,
                 disable_autoexec: bool = True, expected_version: str | None = None, runner=None):
        self.executable = Path(executable)
        self.timeout_s = timeout_s
        self.factory_startup = factory_startup
        self.disable_autoexec = disable_autoexec
        self.expected_version = expected_version
        self._runner = runner

    def version(self) -> str:
        run = run_tool([self.executable, "--version"], timeout=120, runner=self._runner)
        m = VERSION_RE.search(run.stdout)
        if not m:
            raise ToolError(f"Could not read the Blender version from {self.executable}")
        return m.group(1)

    def check_version(self) -> dict:
        actual = self.version()
        expected = self.expected_version
        return {"actual": actual, "expected": expected,
                "exact_match": expected is None or actual == expected,
                "series_match": expected is None or series(actual) == series(expected)}

    def build_command(self, script: Path, *, blend: Path | None = None, script_args=()) -> list[str]:
        argv = [str(self.executable), "--background"]
        if self.factory_startup:
            argv.append("--factory-startup")
        if self.disable_autoexec:
            argv.append("--disable-autoexec")
        argv += ["--python-exit-code", "1"]
        if blend is not None:
            argv.append(str(blend))
        argv += ["--python", str(script), "--", *map(str, script_args)]
        return argv

    def run_script(self, script: Path, *, blend: Path | None = None, script_args=(), log_path: Path | None = None,
                   timeout: float | None = None, writable_root: Path | None = None, cwd: Path | None = None
                   ) -> BlenderResult:
        script = Path(script)
        if not script.is_file():
            raise ValidationError(f"Blender script not found: {script}")
        guard = None
        if blend is not None:
            blend = Path(blend)
            if not blend.is_file():
                raise ValidationError(f".blend not found: {blend}")
            if writable_root is None or not is_inside(writable_root, blend):
                backup = blend.with_name(blend.name + "1")
                guard = (sha256_file(blend), backup.exists())
        argv = self.build_command(script, blend=blend, script_args=script_args)
        run = run_tool(argv, timeout=timeout or self.timeout_s, check=False, cwd=cwd, runner=self._runner)
        if log_path is not None:
            log_path = Path(log_path)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(log_path, "x", encoding="utf-8", newline="\n") as fh:
                fh.write("argv: " + " ".join(argv) + f"\nexit: {run.returncode}\nduration_s: {run.duration_s:.2f}\n")
                fh.write("\n--- stdout ---\n" + run.stdout + "\n--- stderr ---\n" + run.stderr)
        if guard is not None:
            backup = blend.with_name(blend.name + "1")
            if sha256_file(blend) != guard[0] or (backup.exists() and not guard[1]):
                raise ToolError(f"Blender modified the protected file {blend}", code="protected_file_modified",
                                detail={"argv": argv})
        if run.returncode != 0:
            raise ToolError(f"Blender exited with code {run.returncode}: {tail(run.stderr or run.stdout, 600).strip()}",
                            detail={"argv": argv, "log": str(log_path) if log_path else None})
        return BlenderResult(argv, run.returncode, run.duration_s, tail(run.stdout), str(log_path) if log_path else None)
