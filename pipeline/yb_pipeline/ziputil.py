"""Task ZIP validation and safe extraction.

Member names are checked before anything is written: no absolute paths, no '..', no backslashes or drive
colons, no Windows device names or names ending in a dot/space, no case-insensitive duplicates, no file that
is also a folder, no symlinks, no encryption, bounded entry count and unpacked size, no extreme compression
ratios, and every CRC is verified. Extraction writes only new files under a new folder.
"""
from __future__ import annotations

import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .errors import PipelineError, UnsafeArchiveError, ValidationError
from .fsutil import CHUNK, sha256_file

RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
FORBIDDEN_CHARS = set('<>"|?*')
S_IFMT, S_IFLNK = 0o170000, 0o120000
RATIO_MIN_BYTES = 1 << 20


@dataclass
class ZipMember:
    name: str
    parts: tuple[str, ...]
    is_dir: bool
    size: int
    compressed: int
    crc: int


@dataclass
class ZipReport:
    path: str
    sha256: str
    size: int
    members: list[ZipMember] = field(default_factory=list)
    total_bytes: int = 0

    @property
    def files(self) -> list[ZipMember]:
        return [m for m in self.members if not m.is_dir]

    @property
    def top_level(self) -> list[str]:
        return sorted({m.parts[0] for m in self.members})

    def to_dict(self) -> dict:
        return {"path": self.path, "sha256": self.sha256, "size": self.size, "total_bytes": self.total_bytes,
                "file_count": len(self.files), "dir_count": len(self.members) - len(self.files),
                "top_level": self.top_level, "members": [asdict(m) for m in self.members]}


def member_parts(name: str) -> tuple[str, ...]:
    """Validate one member name and return its path parts."""
    if not name:
        raise UnsafeArchiveError("ZIP entry with an empty name")
    if "\x00" in name or "\\" in name or ":" in name:
        raise UnsafeArchiveError(f"ZIP entry name contains a NUL, backslash or colon: {name!r}")
    if name.startswith("/"):
        raise UnsafeArchiveError(f"ZIP entry has an absolute path: {name!r}")
    stripped = name[:-1] if name.endswith("/") else name
    parts = tuple(stripped.split("/"))
    for part in parts:
        if part in ("", ".", ".."):
            raise UnsafeArchiveError(f"ZIP entry has an empty, '.' or '..' path part: {name!r}")
        if part != part.rstrip(" ."):
            raise UnsafeArchiveError(f"ZIP entry has a part ending in a dot or space: {name!r}")
        if part.split(".")[0].upper() in RESERVED:
            raise UnsafeArchiveError(f"ZIP entry uses a reserved Windows name: {name!r}")
        if any(ord(c) < 32 for c in part) or FORBIDDEN_CHARS & set(part):
            raise UnsafeArchiveError(f"ZIP entry contains characters Windows does not allow: {name!r}")
    return parts


def inspect_zip(path: Path, *, max_entries: int, max_total_bytes: int, max_ratio: float) -> ZipReport:
    path = Path(path)
    if not path.is_file():
        raise ValidationError(f"Not a file: {path}")
    if not zipfile.is_zipfile(path):
        raise ValidationError(f"Not a ZIP file: {path}")
    report = ZipReport(path=str(path), sha256=sha256_file(path), size=path.stat().st_size)
    try:
        with zipfile.ZipFile(path) as zf:
            infos = zf.infolist()
            if len(infos) > max_entries:
                raise UnsafeArchiveError(f"ZIP has {len(infos)} entries; the limit is {max_entries}")
            seen: dict[str, str] = {}
            for info in infos:
                parts = member_parts(info.filename)
                if (info.external_attr >> 16) & S_IFMT == S_IFLNK:
                    raise UnsafeArchiveError(f"ZIP entry is a symbolic link: {info.filename!r}")
                if info.flag_bits & 0x1:
                    raise UnsafeArchiveError(f"ZIP entry is encrypted: {info.filename!r}")
                key = "/".join(parts).casefold()
                if key in seen:
                    raise UnsafeArchiveError(f"ZIP entries collide on a case-insensitive file system: "
                                             f"{seen[key]!r} and {info.filename!r}")
                seen[key] = info.filename
                is_dir = info.is_dir()
                if not is_dir:
                    report.total_bytes += info.file_size
                    if (info.file_size > RATIO_MIN_BYTES and info.compress_size
                            and info.file_size / info.compress_size > max_ratio):
                        raise UnsafeArchiveError(
                            f"ZIP entry {info.filename!r} expands {info.file_size / info.compress_size:.0f}x; "
                            f"the limit is {max_ratio:g}x")
                report.members.append(ZipMember(info.filename, parts, is_dir, info.file_size,
                                                info.compress_size, info.CRC))
            file_keys = {"/".join(m.parts).casefold() for m in report.members if not m.is_dir}
            for m in report.members:
                for i in range(1, len(m.parts)):
                    if "/".join(m.parts[:i]).casefold() in file_keys:
                        raise UnsafeArchiveError(f"ZIP uses {'/'.join(m.parts[:i])!r} both as a file and a folder")
            if report.total_bytes > max_total_bytes:
                raise UnsafeArchiveError(f"ZIP unpacks to {report.total_bytes} bytes; the limit is {max_total_bytes}")
            bad = zf.testzip()
            if bad is not None:
                raise ValidationError(f"ZIP entry is damaged (CRC mismatch): {bad!r}")
    except zipfile.BadZipFile as exc:
        raise ValidationError(f"ZIP cannot be read: {exc}") from None
    return report


def read_member(path: Path, report: ZipReport, member: ZipMember, limit: int = 1 << 20) -> bytes:
    """Read one small member (validated by inspect_zip) into memory."""
    if member.size > limit:
        raise ValidationError(f"{member.name} is larger than {limit} bytes")
    with zipfile.ZipFile(path) as zf:
        return zf.read(member.name)


def safe_extract(path: Path, report: ZipReport, dest: Path) -> list[Path]:
    """Extract a ZIP that passed inspect_zip into a new folder. Returns the files written."""
    dest = Path(dest)
    if dest.exists():
        raise PipelineError(f"Refusing to extract into existing folder {dest}", code="destination_exists")
    dest.mkdir(parents=True)
    root = dest.resolve()
    written: list[Path] = []
    try:
        with zipfile.ZipFile(path) as zf:
            infos = {i.filename: i for i in zf.infolist()}
            for m in report.members:
                target = root.joinpath(*m.parts)
                if not target.resolve().is_relative_to(root):
                    raise UnsafeArchiveError(f"ZIP entry resolves outside the target folder: {m.name!r}")
                if m.is_dir:
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                remaining = m.size
                with zf.open(infos[m.name]) as src, open(target, "xb") as out:
                    for chunk in iter(lambda: src.read(CHUNK), b""):
                        remaining -= len(chunk)
                        if remaining < 0:
                            raise UnsafeArchiveError(f"ZIP entry {m.name!r} is larger than its header says")
                        out.write(chunk)
                written.append(target)
    except zipfile.BadZipFile as exc:
        raise ValidationError(f"ZIP extraction failed: {exc}") from None
    return written
