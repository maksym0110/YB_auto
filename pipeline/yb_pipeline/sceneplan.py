"""Structured scene plan (schema `yb.scene-plan/1`): validation and normalisation. Pure Python, no Blender.

A plan is data only. Nothing in it is ever evaluated: no expressions, no drivers, no script names, no paths. Every
object is checked against a closed set of keys, numbers must be finite and bounded, names are restricted to a safe
ASCII set, and frames must lie in the source clip's range. `validate_plan()` returns the normalised plan (defaults
filled in); its canonical JSON is what the builder receives and what `plan_sha256()` hashes.
Schema documentation: docs/PIPELINE_v0.3_SCHEMAS.md.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from fractions import Fraction

from .basemodel import KIND_SKINNED, MAX_HEIGHT_M, MIN_HEIGHT_M, PARTS, QC_ALIAS, reference_height, template_kind
from .errors import ValidationError
from .shots import blender_frame

PLAN_SCHEMA = "yb.scene-plan/1"
NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.\-]{0,59}$")
ROOT_RE = re.compile(r"^P(\d{2})_root$")
SHOT_RE = re.compile(r"^[A-Z]{1,3}$")
TASK_RE = re.compile(r"^[a-z0-9]+(?:_[a-z0-9]+)*-\d+$")
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
MAX_COORD = 10_000.0
MAX_SIZE = 1_000.0
MAX_ANGLE = 36_000.0
MAX_TEXT = 200
MAX_KEYS = 100_000
ENGINES = ("template", "BLENDER_WORKBENCH", "BLENDER_EEVEE", "CYCLES")
ENV_TYPES = ("box", "plane", "cylinder", "sphere", "tapered_box", "empty")   # sphere, tapered_box: v0.7 R8
ENV_STATUS = ("observed", "estimated", "user_confirmed")                    # (v0.7 R8) evidence status of an object
MAX_EVIDENCE = 600
TAG_RE = re.compile(r"^[a-z][a-z0-9_\-]{0,31}$")                            # (v0.7 R9) environment object tags
MAX_TAGS = 8
ENV_KINDS = ("floor", "wall", "ceiling", "object", "furniture", "group")
LIGHT_TYPES = ("SUN", "POINT", "AREA", "SPOT")
SENSOR_FITS = ("AUTO", "HORIZONTAL", "VERTICAL")
CHAR_INTERP = ("LINEAR", "CONSTANT", "SMOOTH")      # evaluated by the builder, baked on every frame
OBJ_INTERP = ("LINEAR", "CONSTANT", "BEZIER")       # Blender keyframe interpolation
# Gray-white materials always available; a plan may redefine them. Linear RGB.
BUILTIN_MATERIALS = {"yb_white": {"color": [0.8, 0.8, 0.8], "roughness": 0.6},
                     "yb_light_grey": {"color": [0.6, 0.6, 0.6], "roughness": 0.6},
                     "yb_grey": {"color": [0.4, 0.4, 0.4], "roughness": 0.6}}


class _Ctx:
    def __init__(self):
        self.problems: list[str] = []

    def err(self, where, msg):
        self.problems.append(f"{where}: {msg}")


def _keys(ctx, where, obj, required=(), optional=()):
    if not isinstance(obj, dict):
        ctx.err(where, "must be an object")
        return False
    unknown = sorted(set(obj) - set(required) - set(optional))
    if unknown:
        ctx.err(where, f"unknown keys {unknown}")
    for k in required:
        if k not in obj:
            ctx.err(where, f"missing {k!r}")
    return True


def _num(ctx, where, v, lo, hi, *, integer=False):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or (integer and not isinstance(v, int)):
        ctx.err(where, f"must be {'an integer' if integer else 'a number'}, got {v!r}")
        return None
    if not math.isfinite(v):
        ctx.err(where, "must be finite")
        return None
    if not lo <= v <= hi:
        ctx.err(where, f"{v} outside [{lo}, {hi}]")
        return None
    return v if integer else float(v)


def _vec(ctx, where, v, n, lo, hi):
    if not isinstance(v, list) or len(v) != n:
        ctx.err(where, f"must be a list of {n} numbers")
        return None
    out = [_num(ctx, f"{where}[{i}]", x, lo, hi) for i, x in enumerate(v)]
    return None if any(x is None for x in out) else out


def _text(ctx, where, v, *, required=False, limit=MAX_TEXT):
    if v is None and not required:
        return None
    if not isinstance(v, str) or not v.strip() or len(v) > limit or CONTROL_RE.search(v):
        ctx.err(where, f"must be text of 1-{limit} characters without control characters")
        return None
    return v


def _name(ctx, where, v):
    if not isinstance(v, str) or not NAME_RE.match(v):
        ctx.err(where, f"name {v!r} must match {NAME_RE.pattern}")
        return None
    return v


def parse_fps(v) -> Fraction | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, int) and v > 0:
        return Fraction(v)
    if isinstance(v, str) and re.fullmatch(r"\d{1,6}/\d{1,6}", v):
        n, d = v.split("/")
        if int(n) > 0 and int(d) > 0:
            return Fraction(int(n), int(d))
    return None


def blender_fps(fps: Fraction) -> tuple[int, str] | None:
    """(render.fps, render.fps_base as exact decimal text) with fps / fps_base == fps exactly, or None."""
    fps_int = math.ceil(fps)
    if not 1 <= fps_int <= 1000:
        return None
    base = Fraction(fps_int) / fps
    scaled = base * 10 ** 6
    if scaled.denominator != 1:
        return None
    text = f"{base.numerator / base.denominator:.6f}".rstrip("0").rstrip(".")
    return (fps_int, text) if Fraction(text) == base else None


def _keyframes(ctx, where, keys, fields, frame_range, *, min_keys=0):
    """keys: list of {frame, ...}; fields: {name: (kind, required)} kind in vec3/angle3/lens/look."""
    out = []
    if keys is None:
        keys = []
    if not isinstance(keys, list):
        ctx.err(where, "must be a list of keyframes")
        return out
    if len(keys) < min_keys:
        ctx.err(where, f"needs at least {min_keys} keyframe(s)")
    if len(keys) > MAX_KEYS:
        ctx.err(where, "too many keyframes")
        return out
    last = None
    for i, k in enumerate(keys):
        w = f"{where}[{i}]"
        if not _keys(ctx, w, k, ("frame",), tuple(fields)):
            continue
        frame = _num(ctx, f"{w}.frame", k.get("frame"), frame_range[0], frame_range[1], integer=True)
        if frame is not None and last is not None and frame <= last:
            ctx.err(w, f"frame {frame} is not after the previous keyframe ({last}); frames must increase")
        last = frame if frame is not None else last
        entry = {"frame": frame}
        for f, (kind, required) in fields.items():
            if f not in k:
                if required:
                    ctx.err(w, f"missing {f!r}")
                continue
            entry[f] = _value(ctx, f"{w}.{f}", k[f], kind)
        if not any(f in k for f in fields):
            ctx.err(w, f"sets none of {sorted(fields)}")
        out.append(entry)
    return out


def _value(ctx, where, v, kind):
    if kind == "vec3":
        return _vec(ctx, where, v, 3, -MAX_COORD, MAX_COORD)
    if kind == "angle3":
        return _vec(ctx, where, v, 3, -MAX_ANGLE, MAX_ANGLE)
    if kind == "lens":
        return _num(ctx, where, v, 1.0, 2000.0)
    raise AssertionError(kind)


VIEW_TRANSFORMS = ("Standard", "Filmic", "AgX", "Khronos PBR Neutral", "Raw")


def _render(ctx, where, r) -> dict:
    """(v0.7 R7) Render settings of an appearance profile: colour management, world and Eevee. Every key optional;
    only the keys given are set by the builder."""
    out = {}
    if not _keys(ctx, where, r, (), ("view_transform", "look", "exposure", "gamma", "world", "eevee")):
        return out
    if "view_transform" in r:
        if r["view_transform"] not in VIEW_TRANSFORMS:
            ctx.err(f"{where}.view_transform", f"must be one of {VIEW_TRANSFORMS}")
        out["view_transform"] = r["view_transform"]
    if "look" in r:
        out["look"] = _text(ctx, f"{where}.look", r["look"], required=True)
    if "exposure" in r:
        out["exposure"] = _num(ctx, f"{where}.exposure", r["exposure"], -10.0, 10.0)
    if "gamma" in r:
        out["gamma"] = _num(ctx, f"{where}.gamma", r["gamma"], 0.1, 5.0)
    if "world" in r:
        wd = r["world"]
        if _keys(ctx, f"{where}.world", wd, ("color", "strength")):
            out["world"] = {"color": _vec(ctx, f"{where}.world.color", wd.get("color"), 3, 0.0, 1.0),
                            "strength": _num(ctx, f"{where}.world.strength", wd.get("strength"), 0.0, 100.0)}
    if "eevee" in r:
        ev = r["eevee"]
        if _keys(ctx, f"{where}.eevee", ev, (), ("taa_render_samples", "use_shadows", "use_raytracing",
                                                  "shadow_ray_count")):
            o = {}
            if "taa_render_samples" in ev:
                o["taa_render_samples"] = _num(ctx, f"{where}.eevee.taa_render_samples", ev["taa_render_samples"],
                                               1, 4096, integer=True)
            if "shadow_ray_count" in ev:
                o["shadow_ray_count"] = _num(ctx, f"{where}.eevee.shadow_ray_count", ev["shadow_ray_count"], 1, 16,
                                             integer=True)
            for k in ("use_shadows", "use_raytracing"):
                if k in ev:
                    if not isinstance(ev[k], bool):
                        ctx.err(f"{where}.eevee.{k}", "must be true or false")
                    o[k] = ev[k]
            out["eevee"] = o
    return out


def validate_plan(plan, *, spec: dict | None = None, task: dict | None = None) -> dict:
    """Validate and normalise. `spec`: base-model spec (template actors, standing height). `task`: active task state
    (task_id, source_video.sha256, video). Raises ValidationError listing every problem."""
    ctx = _Ctx()
    # (v0.7 R3) a plan has either one `camera` (one shot, as before) or `shots`, each with its own camera
    multi = isinstance(plan, dict) and "shots" in plan
    top_required = ("schema", "task_id", "source", "characters") + (() if multi else ("camera",))
    top_optional = ("scene", "template", "materials", "environment", "lights", "annotations", "description") \
        + (("shots",) if multi else ())
    if multi and "camera" in plan:
        plan = {k: v for k, v in plan.items() if k != "camera"}
        ctx.err("plan", "give either 'camera' (one shot) or 'shots' (a camera per shot), not both")
    if not _keys(ctx, "plan", plan, top_required, top_optional):
        raise ValidationError("Invalid scene plan: " + "; ".join(ctx.problems), code="invalid_plan")
    if plan.get("schema") != PLAN_SCHEMA:
        ctx.err("schema", f"must be {PLAN_SCHEMA!r}")
    out = {"schema": PLAN_SCHEMA}
    task_id = plan.get("task_id")
    if not isinstance(task_id, str) or not TASK_RE.match(task_id):
        ctx.err("task_id", f"{task_id!r} is not a task ID")
    out["task_id"] = task_id
    out["description"] = _text(ctx, "description", plan.get("description"))

    # -- source and timing
    src = plan.get("source")
    fps = None
    frame_count = 0
    if _keys(ctx, "source", src, ("sha256", "fps", "frame_count", "width", "height"), ("pixel_aspect",)):
        if not isinstance(src.get("sha256"), str) or not SHA_RE.match(src["sha256"]):
            ctx.err("source.sha256", "must be a lowercase SHA-256")
        fps = parse_fps(src.get("fps"))
        if fps is None:
            ctx.err("source.fps", f"{src.get('fps')!r} must be a positive integer or 'N/D'")
        elif blender_fps(fps) is None:
            ctx.err("source.fps", f"{fps} cannot be represented exactly as Blender fps / fps_base")
        frame_count = _num(ctx, "source.frame_count", src.get("frame_count"), 1, 1_000_000, integer=True) or 0
        w = _num(ctx, "source.width", src.get("width"), 2, 16384, integer=True)
        h = _num(ctx, "source.height", src.get("height"), 2, 16384, integer=True)
        pa = _vec(ctx, "source.pixel_aspect", src.get("pixel_aspect", [1, 1]), 2, 0.01, 100)
        out["source"] = {"sha256": src.get("sha256"), "fps": f"{fps.numerator}/{fps.denominator}" if fps else None,
                         "frame_count": frame_count, "width": w, "height": h, "pixel_aspect": pa}
        if fps is not None and blender_fps(fps):
            out["source"]["blender_fps"], out["source"]["blender_fps_base"] = blender_fps(fps)

    sc = plan.get("scene", {})
    out["scene"] = {"name": "YB_Scene", "frame_start": 1, "engine": "template"}
    if _keys(ctx, "scene", sc, (), ("name", "frame_start", "engine", "render")):
        if "name" in sc:
            out["scene"]["name"] = _name(ctx, "scene.name", sc["name"])
        if "frame_start" in sc:
            start = _num(ctx, "scene.frame_start", sc["frame_start"], 0, 100_000, integer=True)
            out["scene"]["frame_start"] = 1 if start is None else start       # 0 is a valid first frame
        if "engine" in sc:
            if sc["engine"] not in ENGINES:
                ctx.err("scene.engine", f"must be one of {ENGINES}")
            out["scene"]["engine"] = sc["engine"]
        if "render" in sc:                                   # (v0.7 R7) only when given
            out["scene"]["render"] = _render(ctx, "scene.render", sc["render"])
    start = out["scene"]["frame_start"]
    end = start + max(frame_count, 1) - 1
    out["scene"]["frame_end"] = end
    rng = (start, end)

    # -- template and materials
    tpl = plan.get("template", {})
    out["template"] = {"actor": "actor01"}
    if _keys(ctx, "template", tpl, (), ("actor",)) and "actor" in tpl:
        out["template"]["actor"] = tpl["actor"]
    template_actors = sorted((spec or {}).get("actors") or {})
    if spec is not None and out["template"]["actor"] not in template_actors:
        ctx.err("template.actor", f"{out['template']['actor']!r} is not a template actor {template_actors}")

    materials = {k: dict(v) for k, v in BUILTIN_MATERIALS.items()}
    mats = plan.get("materials", {})
    if not isinstance(mats, dict):
        ctx.err("materials", "must be an object {name: {color, roughness}}")
        mats = {}
    for name, m in sorted(mats.items()):
        w = f"materials.{name}"
        if _name(ctx, w, name) and _keys(ctx, w, m, ("color",), ("roughness", "metallic", "specular")):
            materials[name] = {"color": _vec(ctx, f"{w}.color", m.get("color"), 3, 0.0, 1.0),
                               "roughness": _num(ctx, f"{w}.roughness", m.get("roughness", 0.6), 0.0, 1.0)}
            for k in ("metallic", "specular"):               # (v0.7 R7) only when given: older plans are unchanged
                if k in m:
                    materials[name][k] = _num(ctx, f"{w}.{k}", m[k], 0.0, 1.0)
    out["materials"] = materials

    used_names: set[str] = set()

    def claim(where, name):
        if name is None:
            return
        if name in used_names:
            ctx.err(where, f"name {name!r} is used twice")
        used_names.add(name)

    # -- characters
    chars = plan.get("characters")
    out["characters"] = []
    if not isinstance(chars, list) or not chars:
        ctx.err("characters", "must be a non-empty list (every character needs a root identifier)")
        chars = []
    for i, c in enumerate(chars):
        w = f"characters[{i}]"
        if not _keys(ctx, w, c, ("root", "root_keys"),
                     ("label", "template_actor", "material", "markers", "interpolation", "part_keys",
                      "height_m", "marker_material")):
            continue
        root = c.get("root")
        m = ROOT_RE.match(root) if isinstance(root, str) else None
        if not m or m.group(1) == "00":
            ctx.err(f"{w}.root", f"{root!r} must be a character root identifier P01_root ... P99_root")
            root = None
        prefix = root[:-5] if root else None
        claim(f"{w}.root", root)
        if prefix:
            for p in PARTS:
                claim(f"{w}.root", f"{prefix}_{QC_ALIAS[p]}")
        actor = c.get("template_actor", out["template"]["actor"])
        if spec is not None and actor not in template_actors:
            ctx.err(f"{w}.template_actor", f"{actor!r} is not a template actor {template_actors}")
        mat = c.get("material")
        if mat is not None and mat not in materials:
            ctx.err(f"{w}.material", f"unknown material {mat!r}")
        markers = c.get("markers", True)
        if not isinstance(markers, bool):
            ctx.err(f"{w}.markers", "must be true or false")
        # v0.7, only with a base model of settable size (schema /2): the figure's height and its band colour
        extra = {}
        if "height_m" in c:
            extra["height_m"] = _num(ctx, f"{w}.height_m", c["height_m"], MIN_HEIGHT_M, MAX_HEIGHT_M)
            if spec is not None and reference_height(spec) is None:
                ctx.err(f"{w}.height_m", "the base model has a fixed size; height_m needs a model of settable height")
        if "marker_material" in c:
            if c["marker_material"] not in materials:
                ctx.err(f"{w}.marker_material", f"unknown material {c['marker_material']!r}")
            if spec is not None and template_kind(spec) != KIND_SKINNED:
                ctx.err(f"{w}.marker_material", "this base model's markers are separate objects with their own material")
            extra["marker_material"] = c["marker_material"]
        interp = c.get("interpolation", "LINEAR")
        if interp not in CHAR_INTERP:
            ctx.err(f"{w}.interpolation", f"must be one of {CHAR_INTERP}")
        root_keys = _keyframes(ctx, f"{w}.root_keys", c.get("root_keys"),
                               {"location": ("vec3", False), "rotation_deg": ("angle3", False)}, rng, min_keys=1)
        part_keys = {}
        pk = c.get("part_keys", {})
        if not isinstance(pk, dict):
            ctx.err(f"{w}.part_keys", "must be an object {part: [keyframes]}")
            pk = {}
        for part, keys in sorted(pk.items()):
            if part not in PARTS:
                ctx.err(f"{w}.part_keys", f"unsupported body part {part!r}; supported: {list(PARTS)}")
                continue
            fields = {"rotation_deg": ("angle3", False)}
            if part == "torso":
                fields["location"] = ("vec3", False)
            part_keys[part] = _keyframes(ctx, f"{w}.part_keys.{part}", keys, fields, rng, min_keys=1)
        out["characters"].append({"root": root, "prefix": prefix, "label": _text(ctx, f"{w}.label", c.get("label")),
                                  "template_actor": actor, "material": mat, "markers": markers,
                                  "interpolation": interp, "root_keys": root_keys, "part_keys": part_keys, **extra})

    # -- environment
    env = plan.get("environment", [])
    out["environment"] = []
    if not isinstance(env, list):
        ctx.err("environment", "must be a list")
        env = []
    for i, e in enumerate(env):
        w = f"environment[{i}]"
        if not _keys(ctx, w, e, ("name", "type"), ("kind", "size", "radius", "height", "segments", "location",
                                                  "rotation_deg", "material", "parent", "keys", "interpolation",
                                                  "label", "rings", "top_scale", "status", "evidence", "tags")):
            continue
        name = _name(ctx, f"{w}.name", e.get("name"))
        claim(f"{w}.name", name)
        t = e.get("type")
        if t not in ENV_TYPES:
            ctx.err(f"{w}.type", f"unsupported object type {t!r}; supported: {list(ENV_TYPES)}")
        item = {"name": name, "type": t, "kind": e.get("kind", "group" if t == "empty" else "object"),
                "label": _text(ctx, f"{w}.label", e.get("label")),
                "location": _vec(ctx, f"{w}.location", e.get("location", [0, 0, 0]), 3, -MAX_COORD, MAX_COORD),
                "rotation_deg": _vec(ctx, f"{w}.rotation_deg", e.get("rotation_deg", [0, 0, 0]), 3, -MAX_ANGLE, MAX_ANGLE),
                "material": None, "parent": e.get("parent"),
                "interpolation": e.get("interpolation", "LINEAR")}
        if item["kind"] not in ENV_KINDS:
            ctx.err(f"{w}.kind", f"must be one of {ENV_KINDS}")
        if item["interpolation"] not in OBJ_INTERP:
            ctx.err(f"{w}.interpolation", f"must be one of {OBJ_INTERP}")
        if t == "box":
            item["size"] = _vec(ctx, f"{w}.size", e.get("size"), 3, 1e-4, MAX_SIZE)
        elif t == "plane":
            item["size"] = _vec(ctx, f"{w}.size", e.get("size"), 2, 1e-4, MAX_SIZE)
        elif t == "cylinder":
            item["radius"] = _num(ctx, f"{w}.radius", e.get("radius"), 1e-4, MAX_SIZE)
            item["height"] = _num(ctx, f"{w}.height", e.get("height"), 1e-4, MAX_SIZE)
            item["segments"] = _num(ctx, f"{w}.segments", e.get("segments", 24), 3, 256, integer=True)
        elif t == "sphere":                                  # (v0.7 R8) a UV sphere, or an ellipsoid given by `size`
            if ("radius" in e) == ("size" in e):
                ctx.err(w, "a sphere needs exactly one of radius (sphere) or size (ellipsoid diameters x, y, z)")
            elif "radius" in e:
                item["radius"] = _num(ctx, f"{w}.radius", e.get("radius"), 1e-4, MAX_SIZE)
            else:
                item["size"] = _vec(ctx, f"{w}.size", e.get("size"), 3, 1e-4, MAX_SIZE)
            item["segments"] = _num(ctx, f"{w}.segments", e.get("segments", 24), 3, 256, integer=True)
            item["rings"] = _num(ctx, f"{w}.rings", e.get("rings", 12), 2, 128, integer=True)
        elif t == "tapered_box":                             # (v0.7 R8) bottom face `size`, top face scaled about the axis
            item["size"] = _vec(ctx, f"{w}.size", e.get("size"), 3, 1e-4, MAX_SIZE)
            item["top_scale"] = _vec(ctx, f"{w}.top_scale", e.get("top_scale"), 2, 0.0, 10.0)
        for k, allowed in (("size", ("box", "plane", "sphere", "tapered_box")), ("radius", ("cylinder", "sphere")),
                           ("height", ("cylinder",)), ("segments", ("cylinder", "sphere")), ("rings", ("sphere",)),
                           ("top_scale", ("tapered_box",))):
            if k in e and t not in allowed:
                ctx.err(f"{w}.{k}", f"not valid for type {t!r}")
        if "status" in e:                                    # (v0.7 R8) only when given: older plans are unchanged
            if e["status"] not in ENV_STATUS:
                ctx.err(f"{w}.status", f"must be one of {ENV_STATUS}")
            item["status"] = e["status"]
        if "evidence" in e:
            item["evidence"] = _text(ctx, f"{w}.evidence", e["evidence"], required=True, limit=MAX_EVIDENCE)
        if "tags" in e:                                      # (v0.7 R9) e.g. ["interactive", "provisional"]
            tags = e["tags"]
            if (not isinstance(tags, list) or len(tags) > MAX_TAGS
                    or not all(isinstance(x, str) and TAG_RE.match(x) for x in tags) or len(set(tags)) != len(tags)):
                ctx.err(f"{w}.tags", f"must be a list of at most {MAX_TAGS} distinct tags matching {TAG_RE.pattern}")
            else:
                item["tags"] = list(tags)
        if t != "empty":
            mat = e.get("material", "yb_white")
            if mat not in materials:
                ctx.err(f"{w}.material", f"unknown material {mat!r}")
            item["material"] = mat
        elif "material" in e:
            ctx.err(f"{w}.material", "an empty has no material")
        item["keys"] = _keyframes(ctx, f"{w}.keys", e.get("keys"),
                                  {"location": ("vec3", False), "rotation_deg": ("angle3", False)}, rng)
        out["environment"].append(item)
    env_names = {e["name"]: e for e in out["environment"]}
    for e in out["environment"]:
        p = e["parent"]
        if p is None:
            continue
        if p not in env_names:
            ctx.err(f"environment.{e['name']}.parent", f"unknown environment object {p!r}")
            continue
        seen, cur = {e["name"]}, p
        while cur is not None:
            if cur in seen:
                ctx.err(f"environment.{e['name']}.parent", "parenting cycle")
                break
            seen.add(cur)
            cur = env_names.get(cur, {}).get("parent")

    # -- camera, or shots with a camera each
    if multi:
        out["camera"] = None
        out["shots"], out["visibility"] = _shots(ctx, plan.get("shots"), out, start, frame_count, claim)
    else:
        out["camera"] = _camera(ctx, "camera", plan.get("camera"), rng, claim)

    # -- lights
    lights = plan.get("lights", [])
    out["lights"] = []
    if not isinstance(lights, list):
        ctx.err("lights", "must be a list")
        lights = []
    for i, li in enumerate(lights):
        w = f"lights[{i}]"
        if not _keys(ctx, w, li, ("name", "type"), ("energy", "color", "location", "rotation_deg", "angle_deg",
                                                       "use_shadow")):
            continue
        name = _name(ctx, f"{w}.name", li.get("name"))
        claim(f"{w}.name", name)
        if li.get("type") not in LIGHT_TYPES:
            ctx.err(f"{w}.type", f"unsupported light type {li.get('type')!r}; supported: {list(LIGHT_TYPES)}")
        out["lights"].append({"name": name, "type": li.get("type"),
                              "energy": _num(ctx, f"{w}.energy", li.get("energy", 3.0), 0.0, 1e6),
                              "color": _vec(ctx, f"{w}.color", li.get("color", [1, 1, 1]), 3, 0.0, 1.0),
                              "location": _vec(ctx, f"{w}.location", li.get("location", [0, 0, 5]), 3, -MAX_COORD, MAX_COORD),
                              "rotation_deg": _vec(ctx, f"{w}.rotation_deg", li.get("rotation_deg", [0, 0, 0]), 3,
                                                   -MAX_ANGLE, MAX_ANGLE)})
        if "angle_deg" in li:                                # (v0.7 R7) sun disc size: shadow softness
            out["lights"][-1]["angle_deg"] = _num(ctx, f"{w}.angle_deg", li["angle_deg"], 0.0, 180.0)
        if "use_shadow" in li:
            if not isinstance(li["use_shadow"], bool):
                ctx.err(f"{w}.use_shadow", "must be true or false")
            out["lights"][-1]["use_shadow"] = li["use_shadow"]

    # -- annotations (kept in the plan and the build manifest; never sent to Blender)
    ann = plan.get("annotations", [])
    out["annotations"] = []
    if not isinstance(ann, list):
        ctx.err("annotations", "must be a list")
        ann = []
    for i, a in enumerate(ann):
        w = f"annotations[{i}]"
        if not _keys(ctx, w, a, ("frame", "label"), ("note", "points")):
            continue
        pts = {}
        raw_pts = a.get("points", {})
        if not isinstance(raw_pts, dict):
            ctx.err(f"{w}.points", "must be an object {name: [x, y]} in normalised image coordinates")
            raw_pts = {}
        for pn, pv in sorted(raw_pts.items()):
            if _name(ctx, f"{w}.points", pn):
                pts[pn] = _vec(ctx, f"{w}.points.{pn}", pv, 2, 0.0, 1.0)
        out["annotations"].append({"frame": _num(ctx, f"{w}.frame", a.get("frame"), rng[0], rng[1], integer=True),
                                   "label": _text(ctx, f"{w}.label", a.get("label"), required=True),
                                   "note": _text(ctx, f"{w}.note", a.get("note")), "points": pts})

    # -- task correspondence
    if task is not None:
        _check_task(ctx, out, task)
    if ctx.problems:
        raise ValidationError(f"Invalid scene plan ({len(ctx.problems)} problem(s)): " + "; ".join(ctx.problems[:40]),
                              code="invalid_plan", detail={"problems": ctx.problems})
    return out


def _camera(ctx, where, cam, rng, claim):
    """A camera object (the plan's one camera, or a shot's): normalised, or None when it is not an object."""
    if not _keys(ctx, where, cam, ("name", "lens", "location"),
                 ("rotation_deg", "look_at", "sensor_width", "sensor_fit", "clip_start", "clip_end", "shift_x",
                  "shift_y", "keys", "interpolation")):
        return None
    name = _name(ctx, f"{where}.name", cam.get("name"))
    claim(f"{where}.name", name)
    if ("rotation_deg" in cam) == ("look_at" in cam):
        ctx.err(where, "give exactly one of rotation_deg or look_at")
    c = {"name": name, "lens": _num(ctx, f"{where}.lens", cam.get("lens"), 1.0, 2000.0),
         "sensor_width": _num(ctx, f"{where}.sensor_width", cam.get("sensor_width", 36.0), 1.0, 200.0),
         "sensor_fit": cam.get("sensor_fit", "AUTO"),
         "clip_start": _num(ctx, f"{where}.clip_start", cam.get("clip_start", 0.1), 1e-4, 1000.0),
         "clip_end": _num(ctx, f"{where}.clip_end", cam.get("clip_end", 1000.0), 0.01, 1e6),
         "shift_x": _num(ctx, f"{where}.shift_x", cam.get("shift_x", 0.0), -10.0, 10.0),
         "shift_y": _num(ctx, f"{where}.shift_y", cam.get("shift_y", 0.0), -10.0, 10.0),
         "location": _vec(ctx, f"{where}.location", cam.get("location"), 3, -MAX_COORD, MAX_COORD),
         "rotation_deg": _vec(ctx, f"{where}.rotation_deg", cam["rotation_deg"], 3, -MAX_ANGLE, MAX_ANGLE)
         if "rotation_deg" in cam else None,
         "look_at": _vec(ctx, f"{where}.look_at", cam["look_at"], 3, -MAX_COORD, MAX_COORD) if "look_at" in cam else None,
         "interpolation": cam.get("interpolation", "LINEAR")}
    if c["sensor_fit"] not in SENSOR_FITS:
        ctx.err(f"{where}.sensor_fit", f"must be one of {SENSOR_FITS}")
    if c["interpolation"] not in OBJ_INTERP:
        ctx.err(f"{where}.interpolation", f"must be one of {OBJ_INTERP}")
    if c["clip_start"] is not None and c["clip_end"] is not None and c["clip_end"] <= c["clip_start"]:
        ctx.err(where, "clip_end must be greater than clip_start")
    c["keys"] = _keyframes(ctx, f"{where}.keys", cam.get("keys"),
                           {"location": ("vec3", False), "rotation_deg": ("angle3", False),
                            "look_at": ("vec3", False), "lens": ("lens", False)}, rng)
    for i, k in enumerate(c["keys"]):
        if "rotation_deg" in k and "look_at" in k:
            ctx.err(f"{where}.keys[{i}]", "give at most one of rotation_deg or look_at")
        if c["look_at"] is not None and "rotation_deg" in k or c["rotation_deg"] is not None and "look_at" in k:
            ctx.err(f"{where}.keys[{i}]", "use the same orientation mode (rotation_deg or look_at) as the camera")
    return c


def _shots(ctx, shots, out, start, frame_count, claim):
    """(v0.7 R3) Shot definitions -> (normalised shots, visibility). A shot = a run of source frames with its own
    camera, characters and environment objects. Rules: the shots cover every source frame exactly once, in order;
    a character belongs to exactly one shot and all its keys lie inside it (no pose is carried across a cut); an
    environment object may be listed in several shots, and one listed in none is visible throughout.
    Blender frames come from `shots.blender_frame` only (scene frame_start + source frame)."""
    res, vis = [], []
    if not isinstance(shots, list) or not shots:
        ctx.err("shots", "must be a non-empty list of shot definitions")
        return res, vis
    roots = {c["root"]: c for c in out["characters"] if c.get("root")}
    env = {e["name"] for e in out["environment"] if e.get("name")}
    owner, env_frames, ids, expect = {}, {}, set(), 0
    for i, s in enumerate(shots):
        w = f"shots[{i}]"
        if not _keys(ctx, w, s, ("id", "source_frames", "camera"), ("characters", "environment", "label")):
            continue
        sid = s.get("id")
        if not isinstance(sid, str) or not SHOT_RE.match(sid):
            ctx.err(f"{w}.id", f"{sid!r} must be a segment identifier (A, B, ...)")
        elif sid in ids:
            ctx.err(f"{w}.id", f"shot {sid!r} is defined twice")
        ids.add(sid)
        sf = s.get("source_frames")
        if not (isinstance(sf, list) and len(sf) == 2 and all(type(v) is int for v in sf)
                and 0 <= sf[0] <= sf[1] < frame_count):
            ctx.err(f"{w}.source_frames", f"{sf!r} must be [first, last] source frames inside 0..{frame_count - 1}")
            continue
        if sf[0] != expect:
            ctx.err(f"{w}.source_frames", f"starts at source frame {sf[0]}, expected {expect}: the shots must cover "
                                          "every source frame exactly once, in order")
        expect = sf[1] + 1
        rng = (blender_frame(sf[0], start), blender_frame(sf[1], start))
        cam = _camera(ctx, f"{w}.camera", s.get("camera"), rng, claim)
        names = {}
        for field, known, what in (("characters", roots, "character root"), ("environment", env, "environment object")):
            raw = s.get(field, [])
            names[field] = []
            if not isinstance(raw, list) or any(not isinstance(x, str) for x in raw):
                ctx.err(f"{w}.{field}", "must be a list of names")
                continue
            for x in raw:
                if x not in known:
                    ctx.err(f"{w}.{field}", f"{x!r} is not a {what} of this plan")
                elif x in names[field]:
                    ctx.err(f"{w}.{field}", f"{x!r} is listed twice")
                else:
                    names[field].append(x)
        for r in names["characters"]:
            if r in owner:
                ctx.err(f"{w}.characters", f"{r} is already in shot {owner[r]}: a character belongs to one shot "
                                           "(the same person in another shot is another root)")
                continue
            owner[r] = sid
            c = roots[r]
            used = [k["frame"] for k in c["root_keys"]] + [k["frame"] for ks in c["part_keys"].values() for k in ks]
            bad = sorted({f for f in used if f is not None and not rng[0] <= f <= rng[1]})
            if bad:
                ctx.err(f"{w}.characters", f"{r} has keys on frames {bad[:6]} outside the shot (frames {rng[0]}.."
                                           f"{rng[1]}): a pose is never carried across a cut")
            vis.append({"object": r, "kind": "character", "frames": [list(rng)]})
        for e in names["environment"]:
            env_frames.setdefault(e, []).append(list(rng))
        res.append({"id": sid, "label": _text(ctx, f"{w}.label", s.get("label")), "source_frames": list(sf),
                    "frames": list(rng), "camera": cam, "characters": names["characters"],
                    "environment": names["environment"]})
    if expect != frame_count:
        ctx.err("shots", f"cover source frames 0..{expect - 1}, the clip has {frame_count}")
    for r in sorted(set(roots) - set(owner)):
        ctx.err("shots", f"character {r} is in no shot")
    # (v0.7 R8) a group listed in a shot carries its whole subtree (the builder keys every descendant); a member of
    # a listed group must not be listed as well, or two keyings would fight over its visibility
    parent_of = {e["name"]: e.get("parent") for e in out["environment"] if e.get("name")}
    for e in env_frames:
        cur = parent_of.get(e)
        while cur is not None:
            if cur in env_frames:
                ctx.err("shots", f"environment object {e!r} is listed in a shot and so is its group {cur!r}; list "
                                 "only the group")
                break
            cur = parent_of.get(cur)
    for e, runs in env_frames.items():
        merged = []
        for a, b in sorted(runs):
            if merged and a <= merged[-1][1] + 1:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        vis.append({"object": e, "kind": "environment", "frames": merged})
    return res, sorted(vis, key=lambda v: v["object"])


def _check_task(ctx, plan, task):
    s, v = plan.get("source") or {}, task.get("video") or {}
    if plan.get("task_id") != task.get("task_id"):
        ctx.err("task_id", f"plan is for {plan.get('task_id')!r}, the active task is {task.get('task_id')!r}")
    if s.get("sha256") != (task.get("source_video") or {}).get("sha256"):
        ctx.err("source.sha256", "differs from the active task's source video")
    if not v:
        ctx.err("source", "the active task has not been analysed (yb analyze)")
        return
    for key, want in (("fps", v.get("fps_fraction")), ("frame_count", v.get("frame_count")),
                      ("width", v.get("width")), ("height", v.get("height"))):
        if s.get(key) != want:
            ctx.err(f"source.{key}", f"{s.get(key)!r} differs from the analysed source ({want!r})")
    if v.get("sar_is_square") is False and (s.get("pixel_aspect") or [1, 1]) == [1.0, 1.0]:
        ctx.err("source.pixel_aspect", f"source pixels are not square (SAR {v.get('sample_aspect_ratio')})")


def canonical(plan: dict) -> str:
    return json.dumps(plan, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def plan_sha256(plan: dict) -> str:
    return hashlib.sha256(canonical(plan).encode("utf-8")).hexdigest()


def load_plan(path) -> dict:
    from pathlib import Path
    p = Path(path)
    if p.stat().st_size > 32 * 1024 * 1024:
        raise ValidationError("Scene plan larger than 32 MiB", code="invalid_plan")
    try:
        return json.loads(p.read_text(encoding="utf-8-sig"), parse_constant=_reject_constant)
    except ValueError as exc:
        raise ValidationError(f"Scene plan is not valid JSON: {exc}", code="invalid_plan") from None


def _reject_constant(name):
    raise ValueError(f"non-finite number {name} is not allowed")


def one_shot(plan: dict) -> dict:
    """A plan without a shot list as a plan with one shot: every check walks over shots."""
    if plan.get("shots"):
        return plan
    sc = plan["scene"]
    lo, hi = sc.get("frame_start", 1), sc.get("frame_end") or sc.get("frame_start", 1) + plan["source"]["frame_count"] - 1
    names = {e.get("parent") for e in plan.get("environment") or []}
    return {**plan, "shots": [{"id": "A", "frames": [lo, hi], "source_frames": [0, hi - lo], "camera": plan["camera"], "characters": [c["root"] for c in plan["characters"]],
                               "environment": [e["name"] for e in plan.get("environment") or [] if not e.get("parent") or e["name"] in names]}]}
