"""Filesystem helpers. Nothing here deletes or overwrites a file the pipeline did not create.

- New files are opened with mode "x" (fails if the file exists).
- Moves use os.rename, which on Windows refuses an existing destination.
- Only the pipeline's own state/pointer files are replaced, atomically.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import time
import shutil
import stat
from pathlib import Path

from .errors import PipelineError

CHUNK = 1 << 20


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def stamp() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_fingerprint(path: Path) -> dict:
    st = Path(path).stat()
    return {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": sha256_file(path)}


def dump_json(data) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2, default=str) + "\n"


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json_new(path: Path, data) -> Path:
    """Write JSON to a file that must not exist yet."""
    path = Path(path)
    with open(path, "x", encoding="utf-8", newline="\n") as fh:
        fh.write(dump_json(data))
    return path


def write_json_atomic(path: Path, data) -> Path:
    """Replace one of the pipeline's own JSON files (state, pointer) atomically."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "x", encoding="utf-8", newline="\n") as fh:
        fh.write(dump_json(data))
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return path


def copy_new(src: Path, dst: Path) -> str:
    """Copy to a destination that must not exist; return the SHA-256 of the bytes written."""
    digest = hashlib.sha256()
    with open(src, "rb") as fin, open(dst, "xb") as fout:
        for chunk in iter(lambda: fin.read(CHUNK), b""):
            digest.update(chunk)
            fout.write(chunk)
    shutil.copystat(src, dst)
    return digest.hexdigest()


def copy_tree_verified(src: Path, dst: Path) -> dict[str, str]:
    """(v0.7 R14) Copy a folder tree to a destination that must not exist, file by file (never overwriting), then
    hash every file at the source and the destination again; any difference raises OSError. Returns
    {relative posix path: sha256}."""
    src, dst = Path(src), Path(dst)
    if dst.exists():
        raise FileExistsError(f"Destination exists: {dst}")
    out = {}
    for f in sorted(p for p in src.rglob("*") if p.is_file()):
        rel = f.relative_to(src)
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        written = copy_new(f, target)
        out[rel.as_posix()] = written
    for rel, digest in out.items():
        if sha256_file(src / rel) != digest or sha256_file(dst / rel) != digest:
            raise OSError(f"copy verification failed for {rel}")
    for d in sorted(p for p in src.rglob("*") if p.is_dir()):
        (dst / d.relative_to(src)).mkdir(parents=True, exist_ok=True)
    return out


def make_read_only(path: Path) -> None:
    os.chmod(path, stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)


def is_inside(base: Path, path: Path) -> bool:
    return Path(path).resolve().is_relative_to(Path(base).resolve())


def unique_child(parent: Path, name: str) -> Path:
    """parent/name, or parent/name-2, -3 … if taken. The returned path does not exist."""
    candidate = Path(parent) / name
    n = 2
    while candidate.exists():
        candidate = Path(parent) / f"{name}-{n}"
        n += 1
    return candidate


MOVE_RETRIES = 8                 # ~10 s in total


def move_new(src: Path, dst: Path) -> Path:
    """Move a file or folder to a destination that must not exist. Same drive only (no copy+delete)."""
    src, dst = Path(src), Path(dst)
    if dst.exists():
        raise PipelineError(f"Refusing to overwrite {dst}", code="destination_exists")
    dst.parent.mkdir(parents=True, exist_ok=True)
    delay = 0.25
    for attempt in range(MOVE_RETRIES + 1):
        try:
            os.rename(src, dst)
            return dst
        except PermissionError as exc:
            # Windows: a freshly written file can be held briefly by another process (e.g. the antivirus scan);
            # wait and retry a few times instead of failing (bounded; nothing is forced or excluded)
            if attempt == MOVE_RETRIES or dst.exists():
                raise PipelineError(f"Could not move {src} to {dst}: {exc} (after {attempt + 1} attempts; a file "
                                    f"inside may be open in another program)", code="move_failed") from exc
            time.sleep(delay)
            delay = min(delay * 2, 2.0)
        except OSError as exc:
            raise PipelineError(
                f"Could not move {src} to {dst}: {exc}. Source and destination must be on the same drive.",
                code="move_failed") from exc
    return dst


def tree_manifest(root: Path, exclude: tuple[str, ...] = ()) -> dict[str, dict]:
    """Relative POSIX path -> {size, sha256} for every file under root."""
    root = Path(root)
    result = {}
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = path.relative_to(root).as_posix()
        if rel in exclude:
            continue
        result[rel] = {"size": path.stat().st_size, "sha256": sha256_file(path)}
    return result


def compare_manifest(root: Path, expected: dict[str, dict], exclude: tuple[str, ...] = ()) -> list[str]:
    """Differences between a folder and a manifest made by tree_manifest(); empty when identical."""
    actual = tree_manifest(root, exclude)
    problems = [f"missing: {rel}" for rel in sorted(set(expected) - set(actual))]
    problems += [f"unexpected: {rel}" for rel in sorted(set(actual) - set(expected))]
    problems += [f"changed: {rel}" for rel in sorted(set(actual) & set(expected)) if actual[rel] != expected[rel]]
    return problems
