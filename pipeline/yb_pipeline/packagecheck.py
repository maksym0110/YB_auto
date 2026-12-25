"""Independent structural check of a submission ZIP (the upload form: five folders at the ZIP root).

Checks what the workbench and the official QC need, and that the package carries exactly the pipeline's own inputs:
the task's source video, the working .blend, the approved reconstruct.py and the confirmed actor links.
"""
from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path, PurePosixPath

ROOT_FOLDERS = ("comparison", "meta", "model_3d", "target", "white_model")


def required_files(task_id: str) -> tuple[str, ...]:
    return ("target/original.mp4", "white_model/blendervid.mp4", "comparison/comparison.mp4",
            f"model_3d/{task_id}.blend", "model_3d/reconstruction/scene.json",
            "model_3d/reconstruction/reconstruct.py", "model_3d/reconstruction/README.md",
            "meta/meta.json", "meta/README.md")


def _member_sha(zf: zipfile.ZipFile, name: str) -> str:
    digest = hashlib.sha256()
    with zf.open(name) as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_package(path: Path, *, task_id: str, source_sha256: str | None = None, blend_sha256: str | None = None,
                  reconstruct_sha256: str | None = None, actor_links: dict | None = None) -> dict:
    """Returns {"ok": bool, "problems": [...], "members": {...}, "meta": {...}}. Never raises for content problems."""
    problems: list[str] = []
    members: dict[str, dict] = {}
    meta = None
    try:
        with zipfile.ZipFile(path) as zf:
            bad = zf.testzip()
            if bad:
                problems.append(f"CRC error in {bad}")
            names = set()
            for info in zf.infolist():
                n = info.filename
                p = PurePosixPath(n)
                if ("\\" in n or ":" in n or p.is_absolute() or ".." in p.parts or not p.parts
                        or (info.external_attr >> 16) & 0o170000 == 0o120000):
                    problems.append(f"unsafe member path {n!r}")
                    continue
                key = n.rstrip("/").casefold()
                if key in names:
                    problems.append(f"duplicate member {n!r}")
                names.add(key)
                if not info.is_dir():
                    members[n] = {"size": info.file_size}
            tops = sorted({PurePosixPath(n).parts[0] for n in members})
            if tops != sorted(ROOT_FOLDERS):
                problems.append(f"root folders are {tops}, expected exactly {list(ROOT_FOLDERS)} at the ZIP root")
            for rel in required_files(task_id):
                if rel not in members:
                    problems.append(f"missing {rel}")
                elif members[rel]["size"] == 0:
                    problems.append(f"empty {rel}")
            blends = [n for n in members if n.startswith("model_3d/") and n.lower().endswith(".blend")]
            if blends != [f"model_3d/{task_id}.blend"]:
                problems.append(f".blend files in model_3d: {blends}")
            scripts = sorted(n for n in members if n.lower().endswith(".py"))
            if scripts != ["model_3d/reconstruction/reconstruct.py"]:
                problems.append(f"script files {scripts}: exactly one reconstruct.py is allowed (R6.2)")
            videos = sorted(n for n in members if PurePosixPath(n).suffix.lower() in (".mp4", ".mov", ".mkv", ".avi", ".m4v"))
            if videos != ["comparison/comparison.mp4", "target/original.mp4", "white_model/blendervid.mp4"]:
                problems.append(f"unexpected video files: {videos}")
            for rel in list(members):
                members[rel]["sha256"] = _member_sha(zf, rel)
            if "meta/meta.json" in members:
                try:
                    meta = json.loads(zf.read("meta/meta.json").decode("utf-8-sig"))
                except (ValueError, UnicodeError) as exc:
                    problems.append(f"meta/meta.json does not parse: {exc}")
    except (OSError, zipfile.BadZipFile) as exc:
        return {"ok": False, "problems": [f"not a readable ZIP: {exc}"], "members": {}, "meta": None}

    def expect(rel, want, label):
        if want and (members.get(rel) or {}).get("sha256") != want:
            problems.append(f"{rel} is not the {label} (SHA-256 differs)")

    expect("target/original.mp4", source_sha256, "task's source video")
    expect(f"model_3d/{task_id}.blend", blend_sha256, "working .blend")
    expect("model_3d/reconstruction/reconstruct.py", reconstruct_sha256, "approved reconstruct.py")
    if isinstance(meta, dict):
        if meta.get("id") != task_id:
            problems.append(f"meta.json id is {meta.get('id')!r}, expected {task_id!r}")
        if actor_links is not None and meta.get("actor_links") != actor_links:
            problems.append("meta.json actor_links differ from the confirmed actor mapping")
        for key in ("actors", "people", "persons"):
            if meta.get(key):
                problems.append(f"meta.json also declares {key!r}; only actor_links is expected")
    elif "meta/meta.json" in members:
        problems.append("meta/meta.json is not a JSON object")
    return {"ok": not problems, "problems": problems, "members": members, "meta": meta}
