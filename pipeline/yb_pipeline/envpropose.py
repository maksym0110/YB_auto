"""(v1.0 MVP) The set of a task: first proposal, changes by a person, templates, outlines for the page. Stdlib only.

Everything ends in ONE inventory (`yb.environment-inventory/1`, envinventory.py) that is placed through the plan's own cameras; nothing here knows Blender.

    propose(...)     floor and back wall of every shot, and the furniture the installed detector sees. Every object is `estimated`, says what it was
                     read from and what is assumed. What cannot be placed well, or would stand in a person, is NOT put in: it is a suggestion.
    change(...)      one operation of a person: add | update | remove | confirm | template | import. Returns a new inventory; the old one is unchanged.
    outlines(...)    the edges of every object in the picture of a source frame, for the editor.

An object is confirmed only by the operation `confirm`, which needs a name."""
from __future__ import annotations

import copy
import math
from pathlib import Path

from . import envinventory as EI
from . import envmacros as M
from . import envplace as E
from . import projection as P
from .errors import PipelineError, ValidationError
from .fsutil import read_json
from .kinematics import apply, euler_xyz, rotation
from .sceneplan import one_shot, validate_plan

TEMPLATES = Path(__file__).resolve().parents[1] / "specs" / "set-templates"
GREY = lambda v: {"color": [v, v, v], "roughness": 0.8}
MATERIALS = {"yb_env_wall": GREY(0.3712), "yb_env_furniture": GREY(0.552), "yb_env_detail": GREY(0.4233), "yb_env_shadow": GREY(0.1878), "yb_env_light": GREY(0.7157)}
SHADES = {"shadow": "yb_env_shadow", "light": "yb_env_light", "detail": "yb_env_detail"}
# COCO class -> (macro, fixed parameters, parameter that is the height, stands on the floor, allowed width in m)
THINGS = {
    "chair": ("chair_back", {}, "rail_height", True, (0.3, 1.0)), "couch": ("upholstered_back", {"depth": 0.85}, "height", True, (0.8, 3.5)), "bench": ("box", {"depth": 0.4}, "height", True, (0.6, 2.5)),
    "bed": ("box", {"depth": 2.0}, "height", True, (0.8, 2.4)), "dining table": ("table", {"depth": 0.8}, "height", True, (0.5, 3.0)), "refrigerator": ("box", {"depth": 0.65}, "height", True, (0.45, 1.2)),
    "oven": ("stove", {"depth": 0.62}, "height", True, (0.45, 1.2)), "toilet": ("box", {"depth": 0.65}, "height", True, (0.3, 0.6)), "suitcase": ("box", {"depth": 0.25}, "height", True, (0.25, 0.8)),
    "potted plant": ("plant", {}, None, True, (0.15, 1.8)), "tv": ("box", {"depth": 0.08}, "height", False, (0.3, 2.2)), "microwave": ("box", {"depth": 0.35}, "height", False, (0.35, 0.7)),
    "laptop": ("box", {"depth": 0.25}, "height", False, (0.2, 0.5)), "clock": ("box", {"depth": 0.04}, "height", False, (0.08, 0.8)), "bottle": ("bottle", {}, "height", False, (0.03, 0.2)),
    "wine glass": ("goblet", {}, "height", False, (0.04, 0.15)), "cup": ("jar", {"lid": False}, "height", False, (0.04, 0.2)), "vase": ("jar", {"lid": False}, "height", False, (0.05, 0.5)),
    "bowl": ("bowl", {}, "height", False, (0.06, 0.5))}
WIDTH = {"bottle": "diameter", "jar": "diameter", "bowl": "diameter", "goblet": "cup_diameter", "plant": "foliage_width"}
STREET = ("car", "truck", "bus", "motorcycle", "traffic light", "stop sign", "fire hydrant", "parking meter", "airplane", "train", "boat")    # seen on several pictures: the shot is outdoors
SEEN_ONLY = STREET + ("bicycle", "dog", "cat", "horse", "sink", "umbrella")          # worth telling a person about; there is no kind of furniture for them
HEIGHT = (0.03, 2.6)
FAR_M = 9.0
MIN_SCORE = 0.6
PER_SHOT = 8


def _name(macro: str) -> str:
    return "".join(w.capitalize() for w in macro.split("_"))


def fresh_id(inv: dict, shot: str, macro: str) -> str:
    ids = {o["id"] for o in inv["objects"]}
    n = 1
    while f"{shot}_{_name(macro)}{n}" in ids:
        n += 1
    return f"{shot}_{_name(macro)}{n}"


# ---------------------------------------------------------------- the room of a shot: where the people are and where the camera looks

def room(vplan: dict, shot_id: str) -> dict:
    """{floor, frames (Blender), person [x, y], yaw_deg (a front that faces the camera), depth of the people} of a normalised plan."""
    view = one_shot(vplan)
    s = next((q for q in view["shots"] if q["id"] == shot_id), None)
    if s is None:
        raise ValidationError(f"the plan has no shot {shot_id!r}")
    a, b = s["frames"]
    mid = (a + b) // 2
    cam = P.plan_camera(vplan, mid)
    fw = apply(rotation(euler_xyz(cam.rotation_deg)), (0.0, 0.0, -1.0))
    n = math.hypot(fw[0], fw[1]) or 1.0
    h = (fw[0] / n, fw[1] / n)
    spots, floor = [], []
    for ch in vplan["characters"]:
        if ch["root"] not in (s.get("characters") or []):
            continue
        for k in ch["root_keys"]:
            if a <= k["frame"] <= b:
                spots.append(k["location"])
                floor.append(k["location"][2])
    if not spots:
        spots, floor = [[cam.location[0] + 3 * h[0], cam.location[1] + 3 * h[1], 0.0]], [0.0]
    away = [(p[0] - cam.location[0]) * h[0] + (p[1] - cam.location[1]) * h[1] for p in spots]
    k = away.index(sorted(away)[len(away) // 2])
    return {"frames": [a, b], "mid": mid, "camera": cam.location, "heading": h, "yaw_deg": round(math.degrees(math.atan2(-h[0], h[1])), 3), "floor": round(min(floor), 4),
            "person": [spots[k][0], spots[k][1]], "near": min(away), "far": max(away)}


def _spot(r: dict, away: float, right: float = 0.0) -> list:
    """A place `away` metres from the camera along its view, `right` metres to its right, on the floor."""
    h = r["heading"]
    return [round(r["camera"][0] + h[0] * away + h[1] * right, 4), round(r["camera"][1] + h[1] * away - h[0] * right, 4), r["floor"]]


# ---------------------------------------------------------------- first proposal

def empty_inventory(vplan: dict, name: str) -> dict:
    return {"schema": EI.INVENTORY_SCHEMA, "name": name, "description": "Set of the task. `estimated` = proposed by the program or set by hand and not confirmed; `user_confirmed` = confirmed by a named person.",
            "constants": {}, "materials": copy.deepcopy(MATERIALS), "material": "yb_env_furniture", "shade_materials": dict(SHADES),
            "shots": {s["id"]: {"group": f"{s['id']}_Env", "label": f"set of shot {s['id']}", "evidence": f"set of shot {s['id']}"} for s in one_shot(vplan)["shots"]}, "objects": []}


def outdoors(detections: dict | None, frames: list) -> list:
    """What says that a shot is outdoors: street things on at least half of its pictures ([] = nothing says so)."""
    if not detections:
        return []
    on = {}
    for f in frames:
        for t in (detections["frames"].get(str(f)) or {}).get("things", []):
            if t["label"] in STREET and t["score"] >= 0.8:
                on.setdefault(t["label"], set()).add(f)
    return sorted(k for k, v in on.items() if len(v) * 2 >= len(frames))


def base_objects(vplan: dict, shot: str, street: list = ()) -> list:
    r = room(vplan, shot)
    back = r["far"] + 1.8
    if street:
        return [{"id": f"{shot}_Floor", "macro": "floor", "shot": shot, "label": "ground", "status": "estimated", "evidence": f"outdoors: the detector sees {', '.join(street)}; the ground the people were fitted on", "params": {"width": 30.0, "depth": round(back + 20.0, 3)},
                 "place": {"mode": "world", "location": _spot(r, -1.0), "yaw_deg": r["yaw_deg"]}, "assumptions": ["that the ground is level, and its size"], "material": "yb_env_shadow"}]
    return [{"id": f"{shot}_Floor", "macro": "floor", "shot": shot, "label": "floor", "status": "estimated", "evidence": "the floor the people were fitted on", "params": {"width": 10.0, "depth": round(back + 1.0, 3)},
             "place": {"mode": "world", "location": _spot(r, -1.0), "yaw_deg": r["yaw_deg"]}, "assumptions": ["size of the room"], "material": "yb_env_shadow"},
            {"id": f"{shot}_BackWall", "macro": "wall", "shot": shot, "label": "back wall", "status": "estimated", "evidence": "a room is assumed; the wall was not measured", "params": {"width": 10.0, "height": 3.0},
             "place": {"mode": "world", "location": _spot(r, back), "yaw_deg": r["yaw_deg"]}, "assumptions": ["that there is a wall, and its distance: 1.8 m behind the people"], "material": "yb_env_wall"}]


def merge_boxes(detections: dict, frames: list, follow=None) -> list:
    """The things of one shot. Boxes of one class are the same thing when they overlap (on one picture: when one lies in the other); follow(box, size, from, to)
    moves a box to where it is on another picture, because the camera turns."""
    follow = follow or (lambda box, size, a, b: box)
    out = []
    for f in frames:
        d = detections["frames"].get(str(f))
        for t in sorted((d or {}).get("things", []), key=lambda t: -t["score"]):
            if t["label"] not in THINGS and t["label"] not in SEEN_ONLY or t["score"] < MIN_SCORE:
                continue
            old = next((o for o in out if o["label"] == t["label"] and _same(follow(o["last"], d["size"], o["frames"][-1], f), t["box"], o["frames"][-1] == f)), None)
            if old is None:
                out.append({"label": t["label"], "score": t["score"], "box": t["box"], "frame": f, "frames": [f], "size": list(d["size"]), "last": t["box"]})
            elif old["frames"][-1] != f:
                old["frames"].append(f)
                old["last"] = t["box"]
                if t["score"] > old["score"]:
                    old.update(score=t["score"], box=t["box"], frame=f)
    keep = []
    for t in sorted(out, key=lambda t: (-len(t["frames"]), -t["score"])):
        t.pop("last")
        if len(frames) >= 3 and len(t["frames"]) < 2:
            continue                                                            # seen once in several pictures: too weak
        if any(t["frame"] in q["frames"] and iou(t["box"], follow(q["box"], q["size"], q["frame"], t["frame"])) > 0.7 for q in keep):
            continue                                                            # the same thing under two names
        keep.append(t)
    return keep[:PER_SHOT]


def _same(a, b, one_picture: bool) -> bool:
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if one_picture:
        return w > 0 and h > 0 and w * h > 0.7 * min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return iou(a, b) > 0.2


def follower(vplan: dict, start: int, depth: dict):
    """follow() of merge_boxes for a plan: through its cameras, for things as far away as depth[source frame] says."""
    raster = P.plan_raster(vplan)

    def follow(box, size, a, b):
        if a == b:
            return box
        sx, sy = raster.width / size[0], raster.height / size[1]
        u, v = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        o, d = P.ray(P.plan_camera(vplan, a + start), raster, u * sx, v * sy)
        q = P.project(P.plan_camera(vplan, b + start), raster, [[o[i] + depth[a] * d[i] for i in range(3)]])[0]
        if q is None:
            return box
        du, dv = q[0] / sx - u, q[1] / sy - v
        return [box[0] + du, box[1] + dv, box[2] + du, box[3] + dv]
    return follow


def _hidden(t: dict, detections: dict) -> bool:
    """A standing thing without a visible lower edge that covers, or is covered by, a person."""
    if t["label"] not in THINGS or not THINGS[t["label"]][3] or t["box"][3] < t["size"][1] * 0.994:
        return False
    x1, y1, x2, y2 = t["box"]
    for p in detections["frames"][str(t["frame"])]["things"]:
        if p["label"] == "person" and p["score"] >= 0.7:
            q = p["box"]
            w, h = min(x2, q[2]) - max(x1, q[0]), min(y2, q[3]) - max(y1, q[1])
            if w > 0 and h > 0 and w * h > 0.15 * (x2 - x1) * (y2 - y1):
                return True
    return False


def iou(a, b) -> float:
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    i = max(0.0, w) * max(0.0, h)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i or 1.0)


def thing(vplan: dict, inv: dict, shot: str, t: dict, start: int) -> tuple:
    """(object, None) or (object | None, why it is only a suggestion)."""
    macro, fixed, high, stands, wide = THINGS[t["label"]]
    r = room(vplan, shot)
    raster = P.plan_raster(vplan)
    sx, sy = raster.width / t["size"][0], raster.height / t["size"][1]
    x1, y1, x2, y2 = t["box"][0] * sx, t["box"][1] * sy, t["box"][2] * sx, t["box"][3] * sy
    f, mid = t["frame"] + start, (x1 + x2) / 2
    cut = y2 > raster.height - 6
    seen = f"detector: {t['label']} {t['score']:.2f} on source frame(s) {', '.join(map(str, sorted(t['frames'])))}"
    base = {"id": fresh_id(inv, shot, macro), "macro": macro, "shot": shot, "label": t["label"], "status": "estimated", "evidence": seen}
    tries = []
    deep = {"mode": "point", "plane": {"view_depth": round(r["far"] + 0.7, 3)}, "picks": [{"frame": f, "at": [round(mid, 1), round(y2, 1)]}], "yaw_deg": r["yaw_deg"], **({"base_z": r["floor"]} if stands else {})}
    if stands and not cut:
        if macro == "plant":
            tries.append(({"mode": "point", "plane": {"z": r["floor"]}, "picks": deep["picks"], "yaw_deg": r["yaw_deg"]}, "its lower edge stands on the floor"))
        else:
            tries.append(({"mode": "edge", "z": r["floor"], "base_z": r["floor"], "yaw_deg": r["yaw_deg"], "picks": [{"frame": f, "left": [round(x1, 1), round(y2, 1)], "right": [round(x2, 1), round(y2, 1)]}]}, "its lower edge stands on the floor"))
    tries.append((deep, "distance not known: placed 0.7 m behind the people"))
    why = "no place fits its size"
    for place, assumed in tries:
        o = {**base, "params": dict(fixed), "place": {k: v for k, v in place.items() if not (place["mode"] == "edge" and k == "yaw_deg")}, "assumptions": [assumed, "size read from the picture at that distance"]}
        if macro == "plant":
            o["params"] = {"pot_diameter": 0.28, "pot_height": 0.28}
            o["size_px"] = {"foliage_width": round(x2 - x1, 1)}
            o["height_to"] = {"param": "foliage_height", "at": [round(mid, 1), round(y1, 1)], "minus": 0.28}
        else:
            if place["mode"] == "point":
                o["size_px"] = {WIDTH.get(macro, "width"): round(x2 - x1, 1)}
            o["height_to"] = {"param": high, "at": [round(mid, 1), round(y1, 1)]}
        try:
            rec = EI.place({**inv, "objects": [o]}, vplan)["objects"][0]
        except PipelineError as e:
            why = str(e)
            continue
        p = rec["params"]
        w, h = p.get(WIDTH.get(macro, "width")), p.get(high or "foliage_height")
        far = math.hypot(rec["origin"][0] - r["camera"][0], rec["origin"][1] - r["camera"][1])
        if not (wide[0] <= w <= wide[1] and HEIGHT[0] <= h <= HEIGHT[1] and 0.4 <= far <= FAR_M):
            why = f"read as {w:.2f} m wide and {h:.2f} m high, {far:.1f} m away: not believable for a {t['label']}"
            continue
        return o, None
    return None, why


def propose(vplan: dict, spec: dict, detections: dict | None, name: str, *, frames_of=None) -> dict:
    """{inventory, suggestions: [{label, shot, why, object?}]}. frames_of(shot id) -> the source frames whose pictures the detector saw."""
    start = one_shot(vplan)["scene"].get("frame_start", 1)
    inv, hints = empty_inventory(vplan, name), []
    for s in one_shot(vplan)["shots"]:
        seen = frames_of(s["id"]) if detections else []
        inv["objects"] += base_objects(vplan, s["id"], outdoors(detections, seen))
        far = room(vplan, s["id"])["far"] + 0.7
        for t in merge_boxes(detections, seen, follower(vplan, start, dict.fromkeys(seen, far))) if detections else []:
            if t["label"] not in THINGS:
                hints.append({"shot": s["id"], "label": t["label"], "frame": t["frame"], "box": t["box"], "size": t["size"], "why": "there is no ready shape for it; build it from boxes, or use the template `street`"})
                continue
            o, why = (None, "it overlaps a person and its foot is not in the picture: in front or behind is not known") if _hidden(t, detections) else thing(vplan, inv, s["id"], t, start)
            if o is None:
                hints.append({"shot": s["id"], "label": t["label"], "frame": t["frame"], "box": t["box"], "size": t["size"], "why": why})
                continue
            hit = in_person(vplan, spec, inv, o)
            if hit:
                hints.append({"shot": s["id"], "label": t["label"], "frame": t["frame"], "box": t["box"], "size": t["size"], "why": f"it would stand {100 * hit[1]:.0f} cm inside {hit[0]}: its distance is wrong", "object": o})
                continue
            inv["objects"].append(o)
    EI.validate_inventory(inv)
    return {"inventory": inv, "suggestions": hints}


def in_person(vplan: dict, spec: dict, inv: dict, o: dict) -> tuple | None:
    """(character, depth in m) when a body part of the shot goes more than 3 cm into the object on one of about nine frames."""
    from . import kinematics as K
    from . import selfcollision as SC
    env = EI.place({**inv, "objects": [o]}, vplan)
    items = {e["name"]: e for e in _whole(env)}
    solids = [_solid(e, items) for e in items.values() if e["type"] != "empty"]
    s = next(q for q in one_shot(vplan)["shots"] if q["id"] == o["shot"])
    a, b = s["frames"]
    worst = None
    for ch in vplan["characters"]:
        if ch["root"] not in (s.get("characters") or []):
            continue
        model = K.model_for(spec, ch)
        for f in sorted({a + round(i * (b - a) / 8) for i in range(9)}):
            for part, tf in K.character_pose(ch, f, model).items():
                centre, half = SC._box(model, part)
                for to, box in solids:
                    d = (SC.sphere_overlap(apply(tf, centre), model.head_radius, to, box) if part == "head" else SC.box_overlap(tf, (centre, half), to, box))[0]
                    if d > 0.03 and (worst is None or d > worst[1]):
                        worst = (ch["root"], d)
    return worst


def _solid(e, by_name):
    """(transform, (centre, half sizes)) of an item; round things as their box."""
    if e["type"] in ("box", "tapered_box"):
        half = [v / 2 for v in e["size"]]
    elif e["type"] == "plane":
        half = [e["size"][0] / 2, e["size"][1] / 2, 0.001]
    elif e["type"] == "cylinder":
        half = [e["radius"], e["radius"], e["height"] / 2]
    else:
        half = [v / 2 for v in e["size"]] if e.get("size") else [e["radius"]] * 3
    return E.world_transform(e, by_name), ((0.0, 0.0, 0.0), tuple(half))


# ---------------------------------------------------------------- changes by a person

def templates() -> dict:
    return {p.stem: read_json(p) for p in sorted(TEMPLATES.glob("*.json"))} if TEMPLATES.is_dir() else {}


def _object(inv, oid):
    o = next((o for o in inv["objects"] if o["id"] == oid), None)
    if o is None:
        raise ValidationError(f"no object {oid!r} in the set", code="invalid_set")
    return o


def _users(inv, oid) -> list:
    """Objects that are placed relative to this one."""
    said = lambda o: str(o["place"].get("yaw_of")) == oid or str((o["place"].get("plane") or {}).get("front_of")) == oid
    return [o["id"] for o in inv["objects"] if said(o)]


def _numbers(d, where) -> dict:
    if not isinstance(d, dict) or not all(isinstance(v, (int, float, bool, list, str)) or v is None for v in d.values()):
        raise ValidationError(f"{where}: parameters must be numbers", code="invalid_set")
    return d


def change(inv: dict, op: dict, vplan: dict, *, by: str | None = None) -> dict:
    """A new inventory after one operation; it is placed once as a test, so a set that cannot be placed is never stored.

    {"op": "add", "shot", "macro", "label"?, "params"?, "frame" (source), "left"/"right" or "at" (pixels of the source picture), "height" (metres above the floor the picked
              edge or point lies at) | "on": object id (on its top) | "distance" (metres from the camera)}
    {"op": "update", "id", "params"?, "label"?, "move"? [right, away, up] in metres seen from the camera, "turn"? degrees}
    {"op": "remove", "id"}   {"op": "confirm", "ids": [...] | "all"}   {"op": "template", "name", "shot"}   {"op": "import", "inventory": {...}}"""
    new, kind = copy.deepcopy(inv), op.get("op")
    start = one_shot(vplan)["scene"].get("frame_start", 1)
    env = EI.place(inv, vplan) if inv["objects"] else {"objects": []}
    at = {r["id"]: r for r in env["objects"]}
    who = (by or "").strip()
    if kind == "add":
        shot, macro = op.get("shot"), op.get("macro")
        if shot not in new["shots"] or macro not in M.MACROS:
            raise ValidationError(f"add: shot must be one of {sorted(new['shots'])} and macro one of {M.macro_names()}", code="invalid_set")
        r, frame = room(vplan, shot), op.get("frame")
        if type(frame) is not int or not r["frames"][0] <= frame + start <= r["frames"][1]:
            raise ValidationError(f"add: source frame {frame} is not in shot {shot} ({r['frames'][0] - start}-{r['frames'][1] - start})", code="invalid_set")
        f = frame + start
        z, assumed = None, []
        if op.get("on"):
            z = _top(_object(new, op["on"]), env, op["on"])
            assumed.append(f"stands on {op['on']}")
        elif op.get("distance") is None:
            z = r["floor"] + float(op.get("height") or 0.0)
            assumed.append("stands on the floor" if not op.get("height") else f"the picked edge is {float(op['height']):g} m above the floor")
        else:
            assumed.append(f"{float(op['distance']):g} m from the camera")
        base = {"base_z": z if op.get("on") else r["floor"]} if op.get("base", "floor") == "floor" and z is not None else {}
        if op.get("left") and op.get("right"):
            place = {"mode": "edge", "picks": [{"frame": f, "left": list(op["left"]), "right": list(op["right"])}], **({"z": z} if z is not None else {"plane": {"view_depth": float(op["distance"])}}), **base}
        elif op.get("at"):
            place = {"mode": "point", "picks": [{"frame": f, "at": list(op["at"])}], "plane": {"z": z} if z is not None else {"view_depth": float(op["distance"])}, "yaw_deg": r["yaw_deg"] + float(op.get("turn") or 0.0), **base}
        else:
            raise ValidationError("add: pick a point (`at`) or both ends of the front edge (`left`, `right`)", code="invalid_set")
        o = {"id": fresh_id(new, shot, macro), "macro": macro, "shot": shot, "label": str(op.get("label") or macro.replace("_", " "))[:80], "status": "estimated",
             "evidence": f"placed by {who or 'a person'} in the picture of source frame {frame}", "params": _numbers(op.get("params") or {}, "add"), "place": place, "assumptions": assumed}
        need = [k for k in M.MACROS[macro][2] if k not in o["params"] and not (k == "width" and place["mode"] == "edge")]
        if need:
            raise ValidationError(f"{macro} also needs: {', '.join(need)} (metres)", code="missing_size", )
        new["objects"].append(o)
    elif kind == "update":
        o, rec = _object(new, op.get("id")), at[op["id"]]
        if op.get("label"):
            o["label"] = str(op["label"])[:80]
        if op.get("params"):
            for k in _numbers(op["params"], "update"):
                (o.get("size_px") or {}).pop(k, None)
                if (o.get("height_to") or {}).get("param") == k:
                    o.pop("height_to")
                o["local"] = [q for q in o.get("local") or [] if q["param"] != k]
            o["params"] = {**(o.get("params") or {}), **op["params"]}
            for k in ("size_px", "local"):
                if k in o and not o[k]:
                    o.pop(k)
        if op.get("move") or op.get("turn"):
            r = room(vplan, o["shot"])
            dx, dy, dz = (float(v) for v in (op.get("move") or (0, 0, 0)))
            h, p = r["heading"], rec["origin"]
            sized = {k: v for k, v in rec["params"].items() if v is not None}
            o["params"] = {**sized, **(op.get("params") or {})}
            for k in ("size_px", "height_to", "local"):
                o.pop(k, None)
            o["place"] = {"mode": "world", "location": [round(p[0] + h[1] * dx + h[0] * dy, 4), round(p[1] - h[0] * dx + h[1] * dy, 4), round(p[2] + dz, 4)], "yaw_deg": round(rec["yaw_deg"] + float(op.get("turn") or 0.0), 3)}
        o["status"] = "estimated"
        o["evidence"] = (o["evidence"].split(" | changed by")[0] + f" | changed by {who or 'a person'}")[:400]
    elif kind == "remove":
        o = _object(new, op.get("id"))
        used = _users(new, o["id"])
        if used:
            raise ValidationError(f"{o['id']} cannot be removed: {', '.join(used)} stand relative to it. Remove or move those first.", code="in_use")
        new["objects"].remove(o)
        if not new["objects"]:
            raise ValidationError("the set would be empty; keep at least the floor", code="invalid_set")
    elif kind == "confirm":
        if not who:
            raise ValidationError("confirming needs a name", code="name_required")
        for oid in [o["id"] for o in new["objects"]] if op.get("ids") == "all" else op.get("ids") or []:
            o = _object(new, oid)
            o["status"] = "user_confirmed"
            o["evidence"] = (o["evidence"].split(" | confirmed by")[0] + f" | confirmed by {who}")[:400]
    elif kind == "template":
        t = templates().get(op.get("name"))
        if t is None or op.get("shot") not in new["shots"]:
            raise ValidationError(f"template: name must be one of {sorted(templates())} and shot one of {sorted(new['shots'])}", code="invalid_set")
        r = room(vplan, op["shot"])
        for q in t["objects"]:
            x, y, z = q["at"]
            loc = _spot(r, r["far"] + y, x)                                      # behind everybody, wherever they walk
            new["objects"].append({"id": fresh_id(new, op["shot"], q["macro"]), "macro": q["macro"], "shot": op["shot"], "label": q.get("label", q["macro"]), "status": "estimated", "evidence": f"template {op['name']}, added by {who or 'a person'}; not read from the picture",
                                   "params": copy.deepcopy(q["params"]), "place": {"mode": "world", "location": [loc[0], loc[1], round(loc[2] + z, 4)], "yaw_deg": round(r["yaw_deg"] + q.get("turn", 0.0), 3)}, "assumptions": ["size and place are those of the template"]})
    elif kind == "import":
        new = copy.deepcopy(op.get("inventory"))
        EI.validate_inventory(new)
        missing = sorted(set(new["shots"]) - {s["id"] for s in one_shot(vplan)["shots"]})
        if missing:
            raise ValidationError(f"the inventory is for shots {missing}, which this task does not have", code="invalid_set")
    else:
        raise ValidationError("op must be add, update, remove, confirm, template or import", code="invalid_set")
    EI.validate_inventory(new)
    try:
        EI.place(new, vplan)
    except ValidationError as e:
        if "does not meet the plane" in str(e):
            raise ValidationError("At that height there is nothing at the picked place of the picture: seen from this camera it lies on the other side of the horizon. Pick another place, or give the distance from the camera instead.", code="no_such_place") from None
        raise
    except (KeyError, TypeError, ZeroDivisionError) as e:
        raise ValidationError(f"this set cannot be placed: {e}", code="invalid_set") from None
    return new


def _top(o: dict, env: dict, oid: str) -> float:
    """Height of the top of a placed object."""
    items = _whole(env)
    z = [p[2] for e in items if e["name"].split(M.PART_SEP)[0] == oid and e["type"] != "empty" for q in E.world_edges(e, items) for p in q]
    if not z:
        raise ValidationError(f"{oid} has no top", code="invalid_set")
    return round(max(z), 4)


def _whole(env: dict) -> list:
    """The items of a placed inventory with every place written out."""
    return [{"location": [0.0, 0.0, 0.0], "rotation_deg": [0.0, 0.0, 0.0], **e} for e in env["items"]]


# ---------------------------------------------------------------- merge and outlines

def merged(raw: dict, inv: dict, spec: dict) -> dict:
    """The plan with this set in it, checked the way the builder checks it."""
    vplan = validate_plan(raw, spec=spec)
    new = EI.merge(EI.place(inv, vplan), raw, vplan)
    rep = EI.check(validate_plan(new, spec=spec))
    if not rep["ok"]:
        raise ValidationError("the set does not fit the scene: " + "; ".join(rep["problems"][:5]), code="invalid_environment")
    return new


def outlines(vplan: dict, inv: dict, frame: int) -> dict:
    """{object id: {label, status, macro, params, lines: [[u0, v0, u1, v1], ...]}} of the shot of a SOURCE frame."""
    start = one_shot(vplan)["scene"].get("frame_start", 1)
    f = frame + start
    shot = next((s for s in one_shot(vplan)["shots"] if s["frames"][0] <= f <= s["frames"][1]), None)
    if shot is None:
        raise ValidationError(f"no shot has source frame {frame}")
    env = EI.place(inv, vplan)
    raster = P.plan_raster(vplan)
    lines = E.project_edges({**vplan, "environment": _whole(env)}, f)
    out = {}
    lim = 4 * max(raster.width, raster.height)
    for r in env["objects"]:
        if r["shot"] != shot["id"]:
            continue
        o = next(q for q in inv["objects"] if q["id"] == r["id"])
        seg = [[round(v, 1) for p in ab for v in p] for n in r["parts"] for ab in lines.get(n, [])]
        out[r["id"]] = {"label": r["label"], "status": r["status"], "macro": r["macro"], "evidence": o["evidence"], "assumptions": o.get("assumptions") or [], "params": {k: v for k, v in r["params"].items() if isinstance(v, (int, float)) and not isinstance(v, bool)},
                        "origin": r["origin"], "yaw_deg": r["yaw_deg"], "lines": [q for q in seg if all(abs(v) < lim for v in q)]}
    return {"shot": shot["id"], "frame": frame, "size": [raster.width, raster.height], "objects": out}
