"""Source video discovery inside an extracted task ZIP (same precedence as the packing kit's run.py)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .config import TaskConfig
from .errors import ValidationError
from .taskid import PACKAGE_DIRS

WHITE_MODEL_NAMES = {"blendervid.mp4", "white_model.mp4", "白模.mp4", "白模视频.mp4"}


@dataclass
class SourceVideo:
    path: Path
    relative: str          # relative to the extraction root, POSIX form
    rule: str
    candidates: list[str] = field(default_factory=list)


def package_root(extract_root: Path) -> Path:
    """The extraction root, or its single sub-folder when the ZIP wraps the package in one."""
    extract_root = Path(extract_root)
    if any((extract_root / d).is_dir() for d in PACKAGE_DIRS):
        return extract_root
    subdirs = [p for p in extract_root.iterdir() if p.is_dir()]
    if len(subdirs) == 1 and any((subdirs[0] / d).is_dir() for d in PACKAGE_DIRS):
        return subdirs[0]
    return extract_root


def find_source_video(extract_root: Path, cfg: TaskConfig) -> SourceVideo:
    extract_root = Path(extract_root)
    root = package_root(extract_root)
    exts = {e.lower() for e in cfg.video_extensions}
    videos = sorted(p for p in root.rglob("*")
                    if p.is_file() and p.suffix.lower() in exts and not p.name.startswith("."))
    rel = lambda p: p.relative_to(extract_root).as_posix()  # noqa: E731
    candidates = [rel(p) for p in videos]
    if not videos:
        raise ValidationError("The task ZIP contains no video file")

    def found(path: Path, rule: str) -> SourceVideo:
        return SourceVideo(path, rel(path), rule, candidates)

    preferred = root / cfg.source_dir / cfg.source_names[0]
    if preferred.is_file():
        return found(preferred, f"{cfg.source_dir}/{cfg.source_names[0]}")
    names = {n.lower() for n in cfg.source_names}
    named = [p for p in videos if p.name.lower() in names]
    if len(named) == 1:
        return found(named[0], "known source file name")
    in_dir = [p for p in videos if p.parent.name.lower() == cfg.source_dir.lower()]
    if len(in_dir) == 1:
        return found(in_dir[0], f"only video in {cfg.source_dir}/")
    excluded = {d.lower() for d in cfg.excluded_dirs}

    def is_output(p: Path) -> bool:
        parts = {part.lower() for part in p.relative_to(root).parts[:-1]}
        return bool(parts & excluded) or "comparison" in p.name.lower() or p.name.lower() in WHITE_MODEL_NAMES

    remaining = [p for p in videos if not is_output(p)]
    if len(remaining) == 1:
        return found(remaining[0], "only video outside output folders")
    raise ValidationError(f"Cannot tell which video is the source; candidates: {candidates}")
