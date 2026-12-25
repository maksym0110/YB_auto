"""Actor mapping: which person in the source footage each scene character is (schema `yb.actor-mapping/1`).

- Characters are discovered with the kit's own code: the pack skill's exporter (blender_ops.py `export`) writes
  scene.json from a staging copy of the working .blend, and the QC's own `qc.scenedoc.characters()` reads it. So
  "character" means exactly what the official `actor_links` rule (vendor qc/package.py) checks.
- A mapping is only ever entered by a person: `yb actors set` records it as `proposed`; `yb actors confirm` records
  who confirmed it and when. Nothing here derives a person from object names or scene metadata.
- Serialised for the kit as `{"<character root>": "<person>"}`, the form make_package.py writes into meta.json.
"""
from __future__ import annotations

import hashlib
import json
import re

from .errors import ValidationError
from .fsutil import utc_now

MAPPING_SCHEMA = "yb.actor-mapping/1"
CHARACTERS_SCHEMA = "yb.characters/1"
MAX_PERSON = 200
CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")

# Run by the kit's interpreter with the kit environment: read scene.json with the QC's own scenedoc module.
DISCOVER_CODE = (
    "import json, sys\n"
    "sys.dont_write_bytecode = True\n"
    "sys.path.insert(0, sys.argv[1])\n"
    "from qc import scenedoc\n"
    "doc = scenedoc.load(__import__('pathlib').Path(sys.argv[2]))\n"
    "chars = scenedoc.characters(doc)\n"
    # (v0.7 R4) the scene name is in the raw scene.json only; the kit's normalised document has no `scene` entry
    "try:\n"
    "    raw = json.loads(__import__('pathlib').Path(sys.argv[2]).read_text(encoding='utf-8-sig'))\n"
    "    name = (raw.get('scene') or {}).get('name') if isinstance(raw, dict) else None\n"
    "except (OSError, ValueError):\n"
    "    name = None\n"
    "print(json.dumps({'scene': name if isinstance(name, str) else None, 'characters': {\n"
    "    r: {'kind': i.get('kind'), 'rig': i.get('rig'), 'parts': sorted((i.get('parts') or {}).keys()),\n"
    "        'meshes': len(i.get('meshes') or [])} for r, i in chars.items()}}, ensure_ascii=False))\n")

# Run inside Blender: execute the kit's blender_ops.py with bytecode caching redirected away from the kit
# (Blender's Python ignores PYTHONDONTWRITEBYTECODE / PYTHONPYCACHEPREFIX unless --python-use-system-env).
KIT_EXPORT_WRAPPER = (
    "import runpy, sys\n"
    "args = sys.argv[sys.argv.index('--') + 1:]\n"
    "sys.dont_write_bytecode = True\n"
    "sys.pycache_prefix = args[1]\n"
    "sys.argv = [args[0], '--', *args[2:]]\n"
    "runpy.run_path(args[0], run_name='__main__')\n")


def canonical(links: dict) -> str:
    return json.dumps(dict(sorted(links.items())), ensure_ascii=False, separators=(",", ":"))


def mapping_sha256(links: dict) -> str:
    return hashlib.sha256(canonical(links).encode("utf-8")).hexdigest()


def normalise_person(text) -> str:
    return " ".join(str(text).split()) if text is not None else ""


def validate_links(links, characters: dict | None = None) -> list[str]:
    """Problems with a mapping {character: person}; empty = complete and valid. With `characters` (discovered
    roots) the keys must be exactly those roots. Mirrors and tightens the official actor_links rule."""
    if not isinstance(links, dict) or not links:
        return ["the mapping is empty"]
    problems, seen = [], {}
    for character, person in links.items():
        if not isinstance(character, str) or not character.strip():
            problems.append("a character name is empty")
            continue
        p = normalise_person(person)
        if not p:
            problems.append(f"{character}: no person given")
        elif len(p) > MAX_PERSON or CONTROL_RE.search(p):
            problems.append(f"{character}: person text too long or has control characters")
        else:
            key = p.casefold()
            if key in seen:
                problems.append(f"person {p!r} is mapped to both {seen[key]} and {character}")
            seen[key] = character
    if characters is not None:
        unknown = sorted(set(links) - set(characters))
        missing = sorted(set(characters) - set(links))
        if unknown:
            problems.append(f"not characters of the current scene: {', '.join(unknown)}")
        if missing:
            problems.append(f"characters without a person: {', '.join(missing)}")
    return problems


def parse_assignments(items: list[str]) -> dict:
    """`CHARACTER=PERSON` strings from the command line."""
    links = {}
    for item in items:
        character, sep, person = item.partition("=")
        character = character.strip()
        if not sep or not character:
            raise ValidationError(f"Use CHARACTER=PERSON, not {item!r}")
        if character in links:
            raise ValidationError(f"{character} is given twice")
        links[character] = normalise_person(person)
    return links


def new_mapping(task_id: str, links: dict, characters_record: dict, *, entered_by: str | None) -> dict:
    links = {k: normalise_person(v) for k, v in links.items()}
    return {"schema": MAPPING_SCHEMA, "task_id": task_id, "created_at": utc_now(), "status": "proposed",
            "entered_by": entered_by, "links": links, "sha256": mapping_sha256(links),
            "characters_source": {k: characters_record.get(k) for k in
                                  ("blend_sha256", "scene_json_sha256", "scene", "characters", "method")},
            "confirmed_by": None, "confirmed_at": None}


def kit_actor_links(mapping: dict) -> dict:
    """The exact value written to meta.json `actor_links` (make_package.py's format)."""
    if not mapping or mapping.get("status") != "confirmed":
        raise ValidationError("The actor mapping is not confirmed (yb actors confirm)")
    return dict(mapping["links"])
