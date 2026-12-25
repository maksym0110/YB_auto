"""Error types. Each carries a stable `code` (logged and stored in task state) and a process exit code.

Exit codes: 0 ok, 1 pipeline/validation/state error, 2 command-line usage (argparse),
3 command not implemented in this version, 4 external tool failed, 5 confirmation required.
"""
from __future__ import annotations


class PipelineError(Exception):
    exit_code = 1
    code = "pipeline_error"

    def __init__(self, message: str, *, code: str | None = None, detail: dict | None = None):
        super().__init__(message)
        if code:
            self.code = code
        self.detail = detail or {}


class ConfigError(PipelineError):
    code = "config_error"


class ValidationError(PipelineError):
    code = "validation_error"


class UnsafeArchiveError(ValidationError):
    code = "unsafe_archive"


class StateError(PipelineError):
    code = "state_error"


class NoActiveTaskError(StateError):
    code = "no_active_task"


class ActiveTaskExistsError(StateError):
    code = "active_task_exists"


class LockError(StateError):
    code = "locked"


class ToolError(PipelineError):
    exit_code = 4
    code = "tool_error"


class ToolNotFoundError(ToolError):
    code = "tool_not_found"


class ConfirmationRequired(PipelineError):
    exit_code = 5
    code = "confirmation_required"


class NotImplementedInVersion(PipelineError):
    exit_code = 3
    code = "not_implemented"
