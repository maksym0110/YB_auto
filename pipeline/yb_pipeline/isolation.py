"""(v0.8 R3A) Workspace isolation: an experiment cannot write into the production task, its logs, packages or upload folder.

A configuration states its role in `[isolation] role`: "production" (default), "benchmark" or "validation" (v1.0: a whole
test run of the workflow in its own folders: as isolated as "benchmark", with packing, official QC and release into
those folders, and without experimental solver profiles). The PROTECTED folders are
the write folders of the production configuration (pipeline.toml) and its upload folder. All comparisons use resolved
paths, so a junction or a `..` cannot hide where a folder really is. Nothing here writes a file, and every check runs
before the pipeline object exists, so a refused command leaves no trace in the production task state or log.

    enforce(cfg)            a benchmark configuration must not touch a protected folder; with YB_ISOLATION=required
                            (set in every experiment script) any other configuration is refused
    enforce_arguments(...)  no output path inside a protected folder; no input from a marked benchmark folder
                            (MARKER file in it or above it) together with the production configuration; no command that
                            hands work to production (release, upload, reviews) from a benchmark configuration
    enforce_profile(...)    experimental solver profiles do not run in the production workspace
    describe(cfg)           what `yb isolation` prints
"""
from __future__ import annotations

import os
from pathlib import Path

from .config import DEFAULT_CONFIG, Config, load_config
from .errors import PipelineError

ENV = "YB_ISOLATION"
REQUIRED = "required"
MARKER = "YB_BENCHMARK_WORKSPACE"
OUTPUTS = ("out", "work", "output", "dest")                  # argparse names of paths a command writes to
HANDOVER = ("release", "align-review", "pack", "qc")         # commands of the production route
ISOLATED = ("benchmark", "validation")                       # roles that must not touch a production folder


class IsolationError(PipelineError):
    exit_code = 6
    code = "isolation_error"


def _r(p) -> Path:
    return Path(os.path.realpath(p))


def write_roots(cfg: Config) -> dict[str, Path]:
    p = cfg.paths
    out = {"tasks_dir": p.tasks_dir, "log_dir": p.log_dir, "staging_dir": p.staging_dir, "output_dir": p.output_dir,
           "archive_dir": p.archive_dir, "kit_pycache": cfg.kit_pycache_prefix()}
    return {k: _r(v) for k, v in out.items() if v}


def production_config() -> Config | None:
    return load_config(DEFAULT_CONFIG) if DEFAULT_CONFIG.is_file() else None


def protected_roots(production: Config | None = None) -> dict[str, Path]:
    prod = production or production_config()
    if prod is None:
        return {}
    out = write_roots(prod)
    if prod.paths.workspace:
        out["upload"] = _r(prod.paths.workspace / "upload")
    return out


def _touch(a: Path, b: Path) -> bool:
    return a == b or a.is_relative_to(b) or b.is_relative_to(a)


def conflicts(cfg: Config, production: Config | None = None) -> list[dict]:
    """Write folders of `cfg` that are, contain or lie inside a protected folder."""
    prot = protected_roots(production)
    return [{"folder": k, "path": str(v), "protected": q, "protected_path": str(w)}
            for k, v in write_roots(cfg).items() for q, w in prot.items() if _touch(v, w)]


def is_production(cfg: Config, production: Config | None = None) -> bool:
    return bool(conflicts(cfg, production))


def required() -> bool:
    return os.environ.get(ENV, "").strip().lower() == REQUIRED


def marked(path) -> Path | None:
    """The marked benchmark folder `path` lies in, or None."""
    p = _r(path)
    return next((q for q in (p, *p.parents) if (q / MARKER).is_file()), None)


def enforce(cfg: Config, production: Config | None = None) -> None:
    benchmark = cfg.isolation.role in ISOLATED
    if not benchmark and not required():
        return
    where = cfg.source or "the configuration"
    if not benchmark:
        raise IsolationError(f"{ENV}={REQUIRED}, but {where} is not a benchmark configuration ([isolation] role = "
                             f"\"benchmark\" or \"validation\"). Nothing was run or logged. Pass --config with an isolated workspace.")
    bad = conflicts(cfg, production)
    if bad:
        b = bad[0]
        raise IsolationError(f"The benchmark configuration {where} would write to the production workspace: "
                             f"{b['folder']} = {b['path']} ({b['protected']}: {b['protected_path']}). Nothing was run.",
                             detail={"conflicts": bad})


def _paths(value):
    """Path-like values of one argument: also LABEL=PATH and comma-separated lists of paths."""
    for v in value if isinstance(value, (list, tuple)) else [value]:
        if isinstance(v, Path):
            yield v
        elif isinstance(v, str) and v:
            for s in {v, v.split("=", 1)[-1], *v.split(",")}:
                if "/" in s or "\\" in s:
                    yield Path(s)


def enforce_arguments(cfg: Config, ns, production: Config | None = None) -> None:
    benchmark = cfg.isolation.role in ISOLATED
    args = {k: v for k, v in vars(ns).items() if k != "config" and v is not None and not isinstance(v, (bool, int, float))}
    if benchmark:
        if getattr(ns, "command", None) in HANDOVER and cfg.isolation.role != "validation":
            raise IsolationError(f"`yb {ns.command}` belongs to the production route and does not run in a benchmark workspace")
        prot = protected_roots(production)
        for k in OUTPUTS:
            for p in _paths(args.get(k)) if args.get(k) else ():
                for name, root in prot.items():
                    if _r(p) == root or _r(p).is_relative_to(root):
                        raise IsolationError(f"--{k} {p} lies in the production workspace ({name}: {root}). Nothing was run.")
    elif any(isinstance(v, (str, Path, list, tuple)) for v in args.values()) and is_production(cfg, production):
        for k, v in args.items():
            for p in _paths(v):
                try:
                    m = marked(p)
                except (OSError, ValueError):
                    continue
                if m:
                    raise IsolationError(f"{k}: {p} belongs to the benchmark workspace {m}, but the command would run "
                                         f"with the production configuration {cfg.source}. Nothing was run or logged. "
                                         f"Pass --config with the benchmark configuration.")


def enforce_profile(cfg: Config, profile: str | None, production: Config | None = None) -> None:
    from .reconschema import EXPERIMENTAL_PROFILES
    if profile in EXPERIMENTAL_PROFILES and (cfg.isolation.role == "validation" or cfg.isolation.role != "benchmark" and is_production(cfg, production)):
        raise IsolationError(f"Solver profile {profile} is experimental and does not run in the production workspace; "
                             f"use a benchmark configuration ([isolation] role = \"benchmark\")")


def describe(cfg: Config, production: Config | None = None) -> dict:
    bad = conflicts(cfg, production)
    return {"config": str(cfg.source), "role": cfg.isolation.role, "isolation_required": required(),
            "write_folders": {k: str(v) for k, v in write_roots(cfg).items()},
            "protected_folders": {k: str(v) for k, v in protected_roots(production).items()},
            "conflicts": bad, "isolated": cfg.isolation.role in ISOLATED and not bad}
