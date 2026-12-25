"""(v0.7 R9) Environment inventory: macro objects placed through a scene plan's camera, merged into a plan, checked.

An inventory (`yb.environment-inventory/1`, JSON) lists the objects of one task's environment:

    {"schema": "yb.environment-inventory/1", "name": "...",
     "constants": {"COOKTOP": {"value": 0.91, "note": "assumed cooktop height"}, ...},
     "materials": {"yb_env_wall": {"color": [..linear rgb..], "roughness": 0.8}, ...},   # neutral, added on merge
     "material": "yb_env_background",                     # default material of every part
     "shade_materials": {"shadow": "...", "light": "...", "detail": "..."},                # optional tonal mapping
     "shots": {"B": {"group": "B_Env", "label": "kitchen"}, ...},
     "objects": [{"id": "B_Stove", "macro": "stove", "shot": "B", "label": "...", "status": "estimated",
                  "evidence": "...", "tags": [...], "params": {...}, "size_px": {...}, "height_to": {...},
                  "place": {...}, "assumptions": ["..."]}, ...]}

Any number in `params`, `place` or `constants` may be written "$NAME" and is taken from `constants` (a CLI `--set
NAME=VALUE` overrides one, e.g. a contact-height hypothesis). Placement modes (picks in Blender frames, pixels in the
plan's raster, top-left origin):

- {"mode": "world", "location": [x, y, z], "yaw_deg": a}
- {"mode": "edge", "picks": [{"frame": F, "left": [u, v], "right": [u, v]}, ...], "z": h, "base_z": z0,
   "extend": "away" | "toward"}  - a horizontal front edge at height h; several frames are averaged (balances the
   drift of a rotation-only camera); the object's origin is the edge midpoint at base_z; `width` defaults to the
   edge length.
- {"mode": "point", "picks": [{"frame": F, "at": [u, v]}, ...], "plane": PLANE, "base_z": z0 (optional),
   "yaw_deg": a | "yaw_of": "<id>", "offset": [dx, dy, dz] (in the yawed frame)}
  PLANE = {"z": h} | {"front_of": "<id>", "offset": d} (vertical, parallel to that object's front, d along its +y)
          | {"view_depth": D} (facing the camera at view-axis depth D) | {"y": c} | {"x": c}
  An edge may lie on a vertical plane instead ("plane": PLANE without "z"; origin z = the edge's height), take the
  direction of an earlier object ("yaw_of"), be widened past hidden ends ("margin": [left_m, right_m]) and, with an
  explicit `width`, start from one picked end ("anchor": "left" | "right").
- `size_px`: {"param": px} sets a length from a pixel extent at the origin's view depth (first pick frame);
  `height_to`: {"param": name, "frame": F, "at": [u, v], "minus": m, "y": d} sets a height from a top pick on the
  vertical plane that faces the camera through the origin (moved d along the object's +y, e.g. to a rounded top's
  centre); `local`: [{"param": name, "axis": "x" | "z", "frame": F,
  "at": [[u, v], ...], "y": d, "scale": k, "add": c, "single": bool, "sort": bool}] reads positions on the object's
  own front plane (moved d along its +y) in its local frame (e.g. knob x positions, shelf board heights).

`place()` returns an environment document (`yb.environment/1`) with the plan items, the resolved geometry of every
object and the hash of the plan cameras it was placed through; `merge()` refuses a plan whose cameras differ.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math

from . import envmacros as M
from . import envplace as E
from . import projection as P
from .errors import ValidationError
from .kinematics import apply, euler_xyz, rotation

INVENTORY_SCHEMA = "yb.environment-inventory/1"
ENV_SCHEMA = "yb.environment/1"
ENV_STATUS = ("observed", "estimated", "user_confirmed")
NEUTRAL_CHROMA = 0.12          # max-min of a linear RGB colour above which a material counts as coloured (a warning)


def _err(msg, code="invalid_inventory"):
    raise ValidationError(msg, code=code)


# --------------------------------------------------------------------------------------------------- inventory
def validate_inventory(inv: dict) -> dict:
    if not isinstance(inv, dict) or inv.get("schema") != INVENTORY_SCHEMA:
        _err(f"not an environment inventory (schema must be {INVENTORY_SCHEMA!r})")
    allowed = {"schema", "name", "description", "constants", "materials", "material", "shade_materials", "shots",
               "objects", "notes"}
    extra = sorted(set(inv) - allowed)
    if extra:
        _err(f"unknown inventory keys {extra}")
    if not isinstance(inv.get("shots"), dict) or not inv["shots"]:
        _err("inventory.shots must name at least one shot {id: {group, label}}")
    groups = set()
    for sid, s in inv["shots"].items():
        if not isinstance(s, dict) or not isinstance(s.get("group"), str):
            _err(f"shots.{sid} needs a group name")
        if s["group"] in groups:
            _err(f"group {s['group']} used by two shots")
        groups.add(s["group"])
    consts = inv.get("constants") or {}
    for k, c in consts.items():
        if not isinstance(c, dict) or not isinstance(c.get("value"), (int, float)) or isinstance(c.get("value"), bool) \
                or not math.isfinite(c["value"]):
            _err(f"constants.{k} must be {{value: number, note: text}}")
    objs = inv.get("objects")
    if not isinstance(objs, list) or not objs:
        _err("inventory.objects must be a non-empty list")
    ids = set(groups)
    for i, o in enumerate(objs):
        w = f"objects[{i}]"
        if not isinstance(o, dict):
            _err(f"{w} must be an object")
        extra = sorted(set(o) - {"id", "macro", "shot", "label", "kind", "status", "evidence", "tags", "params",
                                 "size_px", "height_to", "local", "place", "assumptions", "material", "part_materials",
                                 "note"})
        if extra:
            _err(f"{w}: unknown keys {extra}")
        for k in ("id", "macro", "shot", "evidence", "place"):
            if k not in o:
                _err(f"{w}: missing {k}")
        if o["id"] in ids:
            _err(f"{w}: duplicate id {o['id']!r}")
        ids.add(o["id"])
        if M.PART_SEP in o["id"]:
            _err(f"{w}: an id may not contain {M.PART_SEP!r}")
        if o["macro"] not in M.MACROS:
            _err(f"{w}: unknown macro {o['macro']!r}; known: {M.macro_names()}")
        if o["shot"] not in inv["shots"]:
            _err(f"{w}: unknown shot {o['shot']!r}")
        if o.get("status", "estimated") not in ENV_STATUS:
            _err(f"{w}.status must be one of {ENV_STATUS}")
    return inv


def _sub(v, consts, where):
    """Replace "$NAME" strings by constants (recursively)."""
    if isinstance(v, str) and v.startswith("$"):
        k = v[1:]
        if k not in consts:
            _err(f"{where}: unknown constant {v}")
        return consts[k]
    if isinstance(v, list):
        return [_sub(x, consts, where) for x in v]
    if isinstance(v, dict):
        return {k: _sub(x, consts, f"{where}.{k}") for k, x in v.items()}
    return v


def camera_signature(vplan: dict) -> str:
    """SHA-256 of the cameras a normalised plan renders through (shots' cameras, else the single camera)."""
    cams = [s["camera"] for s in vplan.get("shots") or []] or [vplan.get("camera")]
    return hashlib.sha256(json.dumps(cams, sort_keys=True, ensure_ascii=True).encode()).hexdigest()


# --------------------------------------------------------------------------------------------------- placement
class _Cams:
    def __init__(self, vplan):
        self.plan = vplan
        self.raster = P.plan_raster(vplan)
        self._c = {}

    def cam(self, frame):
        if frame not in self._c:
            self._c[frame] = P.plan_camera(self.plan, frame)
        return self._c[frame]

    def f(self, frame):
        k = P.intrinsics(self.cam(frame), self.raster)
        return k["fx"]

    def fwd(self, frame):
        c = self.cam(frame)
        return apply(rotation(euler_xyz(c.rotation_deg)), (0.0, 0.0, -1.0))

    def view_depth(self, frame, point):
        c, fw = self.cam(frame), self.fwd(frame)
        return sum((point[i] - c.location[i]) * fw[i] for i in range(3))

    def bp(self, frame, u, v, plane, where):
        p = E.backproject(self.cam(frame), self.raster, float(u), float(v), plane)
        if p is None:
            _err(f"{where}: pick ({u}, {v}) on frame {frame} does not meet the plane {plane} in front of the camera",
                 code="placement")
        return p


def _front_plane(placed: dict, ref: str, offset: float, where: str) -> dict:
    if ref not in placed:
        _err(f"{where}: front_of {ref!r} must be placed earlier in the inventory", code="placement")
    loc, yaw = placed[ref]["origin"], placed[ref]["yaw_deg"]
    a = math.radians(yaw)
    by = (-math.sin(a), math.cos(a), 0.0)          # the object's +y in the world
    return {"point": [loc[0] + by[0] * offset, loc[1] + by[1] * offset, loc[2]], "normal": list(by)}


def _plane(cams: _Cams, spec: dict, frame: int, placed: dict, where: str) -> dict:
    if "front_of" in spec:
        return _front_plane(placed, spec["front_of"], float(spec.get("offset", 0.0)), where)
    if "view_depth" in spec:
        c, fw = cams.cam(frame), cams.fwd(frame)
        d = float(spec["view_depth"])
        return {"point": [c.location[i] + fw[i] * d for i in range(3)], "normal": [fw[0], fw[1], 0.0]}
    return {k: float(v) for k, v in spec.items() if k in ("z", "y", "x")} or _err(f"{where}: bad plane {spec}")


def _mean(points):
    n = len(points)
    return [sum(p[i] for p in points) / n for i in range(3)]


def _place_one(o: dict, cams: _Cams, placed: dict, consts: dict) -> dict:
    where = o["id"]
    pl = _sub(o["place"], consts, f"{where}.place")
    params = _sub(copy.deepcopy(o.get("params") or {}), consts, f"{where}.params")
    mode = pl.get("mode")
    picks_used = []
    if mode == "world":
        origin = [float(x) for x in pl["location"]]
        yaw = float(pl.get("yaw_deg", 0.0))
        frame0 = None
    elif mode == "edge":
        ls, rs = [], []
        for pk in pl["picks"]:
            plane = {"z": float(pl["z"])} if "z" in pl else _plane(cams, pl["plane"], pk["frame"], placed, where)
            ls.append(cams.bp(pk["frame"], *pk["left"], plane, where))
            rs.append(cams.bp(pk["frame"], *pk["right"], plane, where))
            picks_used.append(pk)
        left, right = _mean(ls), _mean(rs)
        if pl.get("extend", "away") == "toward":
            left, right = right, left
        yaw = math.degrees(math.atan2(right[1] - left[1], right[0] - left[0]))
        if "yaw_of" in pl:                          # keep the picked end(s) but take the direction of another object
            if pl["yaw_of"] not in placed:
                _err(f"{where}: yaw_of {pl['yaw_of']!r} must be placed earlier", code="placement")
            yaw = placed[pl["yaw_of"]]["yaw_deg"]
        a = math.radians(yaw)
        ex = (math.cos(a), math.sin(a))
        if "margin" in pl:                         # widen beyond the picked points (ends hidden or off-frame)
            ml, mr = (float(x) for x in pl["margin"])
            left = [left[0] - ex[0] * ml, left[1] - ex[1] * ml, left[2]]
            right = [right[0] + ex[0] * mr, right[1] + ex[1] * mr, right[2]]
        edge_len = abs((right[0] - left[0]) * ex[0] + (right[1] - left[1]) * ex[1])
        if params.get("width", "edge") == "edge":
            params["width"] = round(edge_len, 4)
        wdt = float(params["width"])
        anchor = pl.get("anchor", "mid")             # which picked end the object starts from when width is given
        if anchor == "left":
            mid = [left[i] + ex[i] * wdt / 2 for i in range(2)]
        elif anchor == "right":
            mid = [right[i] - ex[i] * wdt / 2 for i in range(2)]
        else:
            mid = [(left[i] + right[i]) / 2 for i in range(2)]
        base = float(pl["base_z"]) if "base_z" in pl else (left[2] + right[2]) / 2
        origin = [mid[0], mid[1], base]
        frame0 = pl["picks"][0]["frame"]
    elif mode == "point":
        pts = []
        for pk in pl["picks"]:
            plane = _plane(cams, pl["plane"], pk["frame"], placed, where)
            pts.append(cams.bp(pk["frame"], *pk["at"], plane, where))
            picks_used.append(pk)
        origin = _mean(pts)
        if "base_z" in pl:
            origin[2] = float(pl["base_z"])
        if "yaw_of" in pl:
            if pl["yaw_of"] not in placed:
                _err(f"{where}: yaw_of {pl['yaw_of']!r} must be placed earlier", code="placement")
            yaw = placed[pl["yaw_of"]]["yaw_deg"]
        else:
            yaw = float(pl.get("yaw_deg", 0.0))
        if "offset" in pl:
            a = math.radians(yaw)
            dx, dy, dz = (float(x) for x in pl["offset"])
            origin = [origin[0] + dx * math.cos(a) - dy * math.sin(a), origin[1] + dx * math.sin(a) + dy * math.cos(a),
                      origin[2] + dz]
        frame0 = pl["picks"][0]["frame"]
    else:
        _err(f"{where}: place.mode must be world, edge or point", code="placement")
    scale = None
    if o.get("size_px") or o.get("height_to"):
        if frame0 is None:
            _err(f"{where}: size_px / height_to need a pick frame (not mode world)", code="placement")
        scale = cams.view_depth(frame0, origin) / cams.f(frame0)          # metres per pixel at the origin
        for k, px in (_sub(o.get("size_px") or {}, consts, where)).items():
            params[k] = round(float(px) * scale, 4)
        ht = o.get("height_to")
        if ht:
            ht = _sub(ht, consts, where)
            fr = ht.get("frame", frame0)
            fw = cams.fwd(fr)
            a_ = math.radians(yaw)                  # optional: measure on the plane moved y along the object's +y
            dy = float(ht.get("y", 0.0))
            at = [origin[0] - math.sin(a_) * dy, origin[1] + math.cos(a_) * dy, origin[2]]
            top = cams.bp(fr, *ht["at"], {"point": at, "normal": [fw[0], fw[1], 0.0]}, where)
            params[ht["param"]] = round(top[2] - origin[2] - float(ht.get("minus", 0.0)), 4)
    for lp in _sub(o.get("local") or [], consts, where):  # parameters from picks on the object's own front plane
        fr = lp.get("frame", frame0)
        if fr is None:
            _err(f"{where}: local needs a frame", code="placement")
        a = math.radians(yaw)
        by = (-math.sin(a), math.cos(a), 0.0)
        dy = float(lp.get("y", 0.0))
        plane = {"point": [origin[0] + by[0] * dy, origin[1] + by[1] * dy, origin[2]], "normal": list(by)}
        vals = []
        for u, v in lp["at"]:
            q = cams.bp(fr, u, v, plane, where)
            dx, dyy = q[0] - origin[0], q[1] - origin[1]
            vals.append(round(dx * math.cos(a) + dyy * math.sin(a), 4) if lp["axis"] == "x" else round(q[2] - origin[2], 4))
        k = float(lp.get("scale", 1.0))
        vals = [round(x * k + float(lp.get("add", 0.0)), 4) for x in vals]
        params[lp["param"]] = vals[0] if lp.get("single") else (sorted(vals) if lp.get("sort") else vals)
    return {"origin": [round(x, 5) for x in origin], "yaw_deg": round(yaw, 4), "params": params,
            "m_per_px": None if scale is None else round(scale, 6), "picks": picks_used}


def place(inv: dict, vplan: dict, *, overrides: dict | None = None) -> dict:
    """Place every inventory object through the cameras of a NORMALISED plan; returns a `yb.environment/1` doc."""
    validate_inventory(inv)
    consts = {k: float(c["value"]) for k, c in (inv.get("constants") or {}).items()}
    for k, v in (overrides or {}).items():
        if k not in consts:
            _err(f"--set {k}: no such constant (known: {sorted(consts)})", code="invalid_args")
        consts[k] = float(v)
    plan_shots = {s["id"]: s for s in vplan.get("shots") or []}
    if plan_shots:
        missing = sorted(set(inv["shots"]) - set(plan_shots))
        if missing:
            _err(f"the plan has no shots {missing}", code="placement")
    cams = _Cams(vplan)
    material = inv.get("material", "yb_white")
    shade_mats = inv.get("shade_materials") or {}
    items, records, placed = [], [], {}
    for sid, s in inv["shots"].items():
        items.append({"name": s["group"], "type": "empty", "kind": "group", "label": s.get("label"),
                      "status": "estimated", "evidence": s.get("evidence") or f"environment group of shot {sid}"})
    for o in inv["objects"]:
        r = _place_one(o, cams, placed, consts)
        placed[o["id"]] = {"origin": r["origin"], "yaw_deg": r["yaw_deg"]}
        try:
            new = M.expand({**o, "params": r["params"]}, location=r["origin"], yaw_deg=r["yaw_deg"],
                           parent=inv["shots"][o["shot"]]["group"], shade_materials=shade_mats,
                           material=o.get("material", material), status=o.get("status", "estimated"),
                           evidence=o["evidence"], tags=o.get("tags"), kind=o.get("kind"), label=o.get("label"))
        except M.MacroError as e:
            _err(f"{o['id']}: {e}", code="placement")
        items.extend(new)
        records.append({"id": o["id"], "macro": o["macro"], "shot": o["shot"], "label": o.get("label"),
                        "status": o.get("status", "estimated"), "tags": o.get("tags") or [],
                        "origin": r["origin"], "yaw_deg": r["yaw_deg"],
                        "params": M.resolve_params(o["macro"], r["params"]), "m_per_px": r["m_per_px"],
                        "picks": r["picks"], "assumptions": o.get("assumptions") or [],
                        "parts": [e["name"] for e in new[1:]]})
    return {"schema": ENV_SCHEMA, "inventory_name": inv.get("name"), "constants": consts,
            "overrides": {k: float(v) for k, v in sorted((overrides or {}).items())},
            "camera_signature": camera_signature(vplan), "materials": inv.get("materials") or {},
            "shots": {sid: s["group"] for sid, s in inv["shots"].items()}, "items": items, "objects": records}


# --------------------------------------------------------------------------------------------------- merge
def merge(env: dict, plan: dict, vplan: dict, *, allow_camera_mismatch: bool = False) -> dict:
    """A copy of the RAW plan with the environment added: materials, items, each shot listing its group."""
    if env.get("schema") != ENV_SCHEMA:
        _err(f"not an environment document (schema must be {ENV_SCHEMA!r})")
    if env["camera_signature"] != camera_signature(vplan) and not allow_camera_mismatch:
        _err("the environment was placed through other cameras than this plan's (camera signature differs); place "
             "it again through this plan, or pass --allow-camera-mismatch", code="camera_mismatch")
    new = copy.deepcopy(plan)
    names = {e.get("name") for e in new.get("environment") or []}
    clash = sorted(names & {e["name"] for e in env["items"]})
    if clash:
        _err(f"the plan already has environment objects {clash[:5]}", code="exists")
    mats = new.setdefault("materials", {})
    for k, m in (env.get("materials") or {}).items():
        if k in mats and mats[k] != m:
            _err(f"material {k} is defined differently in the plan", code="exists")
        mats[k] = m
    new["environment"] = list(new.get("environment") or []) + copy.deepcopy(env["items"])
    if new.get("shots"):
        for s in new["shots"]:
            g = env["shots"].get(s["id"])
            if g and g not in (s.get("environment") or []):
                s["environment"] = list(s.get("environment") or []) + [g]
    first = int((new.get("scene") or {}).get("frame_start", 1))
    over = env.get("overrides") or {}
    consts = ", ".join([f"{k}={v:g} (set)" for k, v in sorted(over.items())] +
                       [f"{k}={v:g}" for k, v in sorted((env.get("constants") or {}).items()) if k not in over])
    ann = list(new.get("annotations") or [])
    ann.append({"frame": first, "label": f"environment: {env.get('inventory_name') or 'inventory'}"[:200],
                "note": f"{len(env['objects'])} objects, all estimated unless stated; camera "
                        f"{env['camera_signature'][:12]}"[:200]})
    if consts:
        ann.append({"frame": first, "label": "environment: assumed constants", "note": consts[:200]})
    new["annotations"] = ann
    return new


# --------------------------------------------------------------------------------------------------- check
def _descendants(env_items):
    kids = {}
    for e in env_items:
        if e.get("parent"):
            kids.setdefault(e["parent"], []).append(e["name"])
    def sub(n):
        out, todo = [], list(kids.get(n, []))
        while todo:
            c = todo.pop()
            out.append(c)
            todo.extend(kids.get(c, []))
        return sorted(out)
    return sub


def _corners(item, by_name):
    t = item["type"]
    if t == "empty":
        return []
    if t in ("box", "tapered_box"):
        sx, sy, sz = (x / 2 for x in item["size"])
    elif t == "plane":
        sx, sy, sz = item["size"][0] / 2, item["size"][1] / 2, 0.0
    elif t == "cylinder":
        sx = sy = item["radius"]
        sz = item["height"] / 2
    else:  # sphere
        sx, sy, sz = ((x / 2 for x in item["size"]) if item.get("size") else (item["radius"],) * 3)
    tf = E.world_transform(item, by_name)
    return [apply(tf, (a * sx, b * sy, c * sz)) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]


def check(vplan: dict) -> dict:
    """Checks of a NORMALISED plan's environment beyond the schema: shot association, coloured materials, sizes,
    camera containment and view coverage per shot. Returns {ok, problems, warnings, objects, shots}."""
    problems, warnings = [], []
    env = vplan.get("environment") or []
    by = {e["name"]: e for e in env}
    sub = _descendants(env)
    shots = vplan.get("shots") or []
    owner = {}
    for s in shots:
        for g in s.get("environment") or []:
            for n in [g] + sub(g):
                if n in owner and owner[n] != s["id"]:
                    problems.append(f"{n}: listed under shots {owner[n]} and {s['id']} (one object, one shot)")
                owner[n] = s["id"]
    if shots:
        loose = [e["name"] for e in env if e["name"] not in owner and not e.get("parent")]
        if loose:
            warnings.append(f"{len(loose)} top-level environment objects belong to no shot and are visible in every "
                            f"shot: {loose[:5]}")
    mats = vplan.get("materials") or {}
    coloured = sorted({e["material"] for e in env if e.get("material")
                       and (max(mats[e["material"]]["color"]) - min(mats[e["material"]]["color"])) > NEUTRAL_CHROMA})
    if coloured:
        warnings.append(f"environment materials with colour (not gray-white): {coloured}")
    for e in env:
        dims = e.get("size") or ([e["radius"] * 2, e["radius"] * 2, e.get("height", e["radius"] * 2)]
                                 if e.get("radius") else [])
        if dims and (max(dims) > 20 or min(dims) < 0.002):
            warnings.append(f"{e['name']}: unusual size {dims} m")
        if "provisional" in (e.get("tags") or []) and e.get("status") == "user_confirmed":
            problems.append(f"{e['name']}: tagged provisional but marked user_confirmed")
    per_shot = {}
    raster = P.plan_raster(vplan)
    for s in shots or [{"id": None, "frames": [vplan["scene"]["frame_start"], vplan["scene"]["frame_end"]]}]:
        f0, f1 = s["frames"]
        frames = sorted({f0, (f0 + f1) // 2, f1})
        names = [n for n, sid in owner.items() if sid == s["id"]] if s["id"] is not None else list(by)
        seen, outside, behind = 0, [], []
        for n in names:
            e = by[n]
            cs = _corners(e, by)
            if not cs:
                continue
            vis_any = False
            for fr in frames:
                cam = P.plan_camera(vplan, fr)
                lo = [min(c[i] for c in cs) for i in range(3)]
                hi = [max(c[i] for c in cs) for i in range(3)]
                if all(lo[i] - 1e-6 <= cam.location[i] <= hi[i] + 1e-6 for i in range(3)) and e["type"] != "plane":
                    problems.append(f"{n}: the shot {s['id']} camera on frame {fr} is inside its bounds")
                pts = P.project(cam, raster, cs)
                ok = [p for p in pts if p is not None]
                if ok and len(ok) < len(pts):
                    vis_any = True                    # straddles the camera plane: treat as possibly in view
                elif ok and min(p[0] for p in ok) <= raster.width and max(p[0] for p in ok) >= 0 \
                        and min(p[1] for p in ok) <= raster.height and max(p[1] for p in ok) >= 0:
                    vis_any = True                    # the projected bounds overlap the picture
            if vis_any:
                seen += 1
            elif e.get("kind") not in ("floor", "wall", "ceiling"):
                outside.append(n)
        if outside:
            warnings.append(f"shot {s['id']}: {len(outside)} objects never project into the picture on frames "
                            f"{frames}: {outside[:6]}")
        per_shot[str(s["id"])] = {"objects": len(names), "in_view": seen, "never_in_view": outside, "frames": frames}
    verts = 0
    for e in env:
        if e["type"] in ("cylinder",):
            verts += 2 * e["segments"]
        elif e["type"] == "sphere":
            verts += e["segments"] * e["rings"]
        elif e["type"] != "empty":
            verts += 8
    if verts > 200000:
        warnings.append(f"about {verts} environment vertices: heavy for the exporter")
    return {"ok": not problems, "problems": problems, "warnings": warnings, "objects": len(env),
            "mesh_objects": sum(e["type"] != "empty" for e in env), "approx_vertices": verts, "shots": per_shot}


def kit_compare(vplan: dict, facts: dict, export_objects: dict | None = None, custom: dict | None = None) -> dict:
    """The kit's reading of a built scene against the plan's environment: every environment object exported, the
    descendants of a shot group visible exactly when the group is, evidence properties kept."""
    problems = []
    env = vplan.get("environment") or []
    sub = _descendants(env)
    vis = {v["object"]: v for v in vplan.get("visibility") or [] if v["kind"] == "environment"}
    got = facts.get("objects") or {}
    for g, v in vis.items():
        want = [list(x) for x in v["frames"]]
        for n in [g] + sub(g):
            if got.get(n) != want:
                problems.append(f"{n}: the kit reads visible frames {got.get(n)}, the plan says {want}")
    if custom is not None:                    # scene.json extensions/objects/<name>/custom: the evidence travels
        for e in env:
            c = (custom.get(e["name"]) or {}).get("custom") or {}
            if e.get("status") and c.get("yb_status") != e["status"]:
                problems.append(f"{e['name']}: exported yb_status {c.get('yb_status')!r}, plan {e['status']!r}")
            if e.get("tags") and c.get("yb_tags") != ",".join(e["tags"]):
                problems.append(f"{e['name']}: exported yb_tags {c.get('yb_tags')!r}, plan {e['tags']}")
    if export_objects is not None:            # names -> exported object (type, parent)
        missing = sorted({e["name"] for e in env} - set(export_objects))
        if missing:
            problems.append(f"{len(missing)} environment objects missing from the kit's export: {missing[:5]}")
        for e in env:
            o = export_objects.get(e["name"])
            if o is None:
                continue
            want_type = "EMPTY" if e["type"] == "empty" else "MESH"
            if o.get("type") != want_type:
                problems.append(f"{e['name']}: exported as {o.get('type')}, expected {want_type}")
            if (o.get("parent") or None) != (e.get("parent") or None):
                problems.append(f"{e['name']}: exported parent {o.get('parent')!r}, plan parent {e.get('parent')!r}")
    return {"ok": not problems, "problems": problems, "checked_groups": sorted(vis),
            "checked_objects": sum(1 + len(sub(g)) for g in vis)}
