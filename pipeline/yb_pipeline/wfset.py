"""(v1.0 MVP) The set of one task of `yb run`: where it is kept, and the one way to change it (the page and `yb set` both use it). Stdlib only.

`workflow/set/set.json` holds the inventory in force; every version stays in `workflow/set/versions/`. As long as only the program has written it, the stage
`set` proposes again when the poses or the cameras changed. From the first change by a person on it is theirs: it is placed again through the new
cameras (picks in the picture stay valid) and never replaced."""
from __future__ import annotations

from pathlib import Path

from . import envpropose as EP
from .errors import LockError, StateError
from .fsutil import read_json, utc_now, write_json_atomic, write_json_new
from .sceneplan import validate_plan

SCHEMA = "yb.workflow-set/1"


def path(w) -> Path:
    return w.work / "set" / "set.json"


def load(w) -> dict | None:
    return read_json(path(w)) if path(w).is_file() else None


def store(w, inventory: dict, *, by: str | None, what: str, suggestions=None, base=None) -> dict:
    """The next version. by = None: the program."""
    old = load(w) or {"revision": 0, "log": [], "suggestions": [], "by_person": False, "base": None}
    doc = {"schema": SCHEMA, "revision": old["revision"] + 1, "by_person": old["by_person"] or bool(by), "base": base or old["base"], "inventory": inventory,
           "suggestions": old["suggestions"] if suggestions is None else suggestions, "log": old["log"] + [{"at": utc_now(), "by": by or "program", "what": what}]}
    folder = path(w).parent
    (folder / "versions").mkdir(parents=True, exist_ok=True)
    write_json_new(folder / "versions" / f"set-{doc['revision']:04d}.json", doc)
    write_json_atomic(path(w), doc)
    return doc


def base_plan(w) -> dict:
    """The plan with the poses, before any set."""
    p = w.out("poses").get("plan")
    if not p or not w.abs(p).is_file():
        raise StateError("The poses of this task are not solved yet; run: yb run --resume", code="too_early")
    return read_json(w.abs(p))


def vplan(w) -> dict:
    return validate_plan(base_plan(w), spec=read_json(w.cfg.base_model_spec()))


def says(inventory: dict, plan: dict, oid: str) -> str:
    """Size and distance of one object in words: what a person sees at once when a pick went wrong."""
    import math

    from . import envinventory as EI
    r = next(o for o in EI.place(inventory, plan)["objects"] if o["id"] == oid)
    cam = EP.room(plan, r["shot"])["camera"]
    size = " x ".join(f"{r['params'][k]:.2f}" for k in ("width", "depth", "height", "rail_height", "diameter", "cup_diameter") if isinstance(r["params"].get(k), (int, float)))
    far = math.hypot(r["origin"][0] - cam[0], r["origin"][1] - cam[1])
    return f"{r['label'] or r['macro']}, {size} m, {far:.1f} m from the camera" + (" - very far away: is the picked point right?" if far > 15 and r["macro"] not in ("floor", "wall") else "")


def change(w, op: dict, by: str) -> dict:
    """One operation of a person (envpropose.change). The next `yb run --resume` builds the scene with it."""
    if not isinstance(by, str) or not by.strip():
        from .errors import ValidationError
        raise ValidationError("A change of the set needs your name (the field at the top of the page, or --by NAME)", code="name_required")
    if w.running():
        raise LockError("The workflow is running; change the set when it has stopped")
    doc = load(w)
    if doc is None:
        raise StateError("There is no set yet; run: yb run --resume", code="too_early")
    plan = vplan(w)
    new = EP.change(doc["inventory"], op, plan, by=by.strip())
    what = {"add": f"added {op.get('macro')}", "update": f"changed {op.get('id')}", "remove": f"removed {op.get('id')}", "confirm": f"confirmed {op.get('ids')}", "template": f"template {op.get('name')} in shot {op.get('shot')}",
            "import": "imported an inventory"}[op["op"]]
    if op["op"] in ("add", "update"):
        what += f" ({says(new, plan, new['objects'][-1]['id'] if op['op'] == 'add' else op['id'])})"
    out = store(w, new, by=by.strip(), what=what)
    w.log(f"set: {what} by {by.strip()} (version {out['revision']})")
    return out
