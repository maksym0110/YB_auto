"""(v0.7 R7) Character appearance: role colours, white bands, flat materials and the render profile.

An appearance profile (`yb.appearance-profile/1`, `pipeline/specs/appearance-profile-v1.json`) names every colour and
render setting with its evidence. `apply_profile` turns a scene plan into a new plan that uses it:

- every character gets the material of its role (protagonist, second, third, ...) and white bands;
- the materials are flat (roughness, metallic and specular of the profile);
- the scene gets the profile's engine, colour management, world and Eevee settings, and one sun replaces the plan's
  lights.

Roles: a role given by the user wins. Otherwise characters are ranked by the number of frames in which they are
visible (from the plan's shots), ties by root name, and take the roles in the profile's order. That ranking is a
provisional assumption and is written into the plan's annotations as such. There are as many distinct role colours as
the profile names; a plan with more characters is refused rather than given an invented colour.

Standard library only. Nothing here touches the model file or its band geometry.
"""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path

from .errors import ValidationError

PROFILE_SCHEMA = "yb.appearance-profile/1"
HEX_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")
ROLE_RE = re.compile(r"^[a-z][a-z0-9_]{0,30}$")
SUN_NAME = "YB_Sun"
MARKER_MATERIAL = "yb_marker_white"
ROLE_PREFIX = "yb_role_"
ENV_PREFIX = "yb_env_"


def srgb_to_linear(hex_colour: str) -> list[float]:
    """#RRGGBB (sRGB) -> linear RGB as Blender stores material colours (IEC 61966-2-1), 6 decimals."""
    if not isinstance(hex_colour, str) or not HEX_RE.match(hex_colour):
        raise ValidationError(f"colour {hex_colour!r} must be #RRGGBB", code="invalid_profile")
    out = []
    for i in (1, 3, 5):
        c = int(hex_colour[i:i + 2], 16) / 255.0
        out.append(round(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4, 6))
    return out


def validate_profile(p) -> list[str]:
    problems: list[str] = []

    def need(obj, key, where):
        if not isinstance(obj, dict) or key not in obj:
            problems.append(f"{where}.{key} is missing")
            return None
        return obj[key]

    if not isinstance(p, dict):
        return ["the profile must be a JSON object"]
    if p.get("schema") != PROFILE_SCHEMA:
        problems.append(f"schema must be {PROFILE_SCHEMA!r}")
    roles = need(p, "roles", "profile") or {}
    order = need(roles, "order", "roles") or []
    cols = need(roles, "colors_srgb", "roles") or {}
    if not isinstance(order, list) or not order or len(set(order)) != len(order) or \
            not all(isinstance(r, str) and ROLE_RE.match(r) for r in order):
        problems.append("roles.order must be a non-empty list of distinct role names")
        order = []
    for r in order:
        if not isinstance(cols, dict) or not HEX_RE.match(str(cols.get(r, ""))):
            problems.append(f"roles.colors_srgb.{r} must be #RRGGBB")
    hexes = [str(cols.get(r, "")).upper() for r in order]
    if len(set(hexes)) != len(hexes):
        problems.append("every role needs its own colour")
    marker = need(p, "marker", "profile") or {}
    if not HEX_RE.match(str(marker.get("color_srgb", ""))):
        problems.append("marker.color_srgb must be #RRGGBB")
    env = p.get("environment_colors_srgb", {})
    for k, v in (env.items() if isinstance(env, dict) else []):
        if k != "evidence" and (not ROLE_RE.match(k) or not HEX_RE.match(str(v))):
            problems.append(f"environment_colors_srgb.{k} must be #RRGGBB")
    mat = need(p, "material", "profile") or {}
    for k in ("roughness", "metallic", "specular"):
        v = mat.get(k)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0.0 <= v <= 1.0:
            problems.append(f"material.{k} must be a number in [0, 1]")
    r = need(p, "render", "profile") or {}
    world = r.get("world", {})
    if not HEX_RE.match(str(world.get("color_srgb", ""))) or not isinstance(world.get("strength"), (int, float)):
        problems.append("render.world needs color_srgb and strength")
    sun = r.get("sun", {})
    if not HEX_RE.match(str(sun.get("color_srgb", ""))) or not isinstance(sun.get("energy"), (int, float)) or \
            not isinstance(sun.get("rotation_deg"), list) or len(sun.get("rotation_deg")) != 3:
        problems.append("render.sun needs color_srgb, energy and rotation_deg [x, y, z]")
    if not isinstance(r.get("engine"), str):
        problems.append("render.engine must be a Blender engine name")
    return problems


def load_profile(path: Path) -> dict:
    try:
        p = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ValidationError(f"cannot read the appearance profile {path}: {e}", code="invalid_profile") from e
    problems = validate_profile(p)
    if problems:
        raise ValidationError(f"invalid appearance profile {path}: " + "; ".join(problems), code="invalid_profile")
    return p


def presence(plan: dict) -> dict[str, int]:
    """Frames in which each character is visible: the plan's shots, or the whole clip for a one-shot plan."""
    roots = [c["root"] for c in plan.get("characters", [])]
    shots = plan.get("shots")
    if not shots:
        n = int((plan.get("source") or {}).get("frame_count", 0))
        return {r: n for r in roots}
    out = {r: 0 for r in roots}
    for s in shots:
        a, b = s["source_frames"]
        for r in s.get("characters", []):
            if r in out:
                out[r] += b - a + 1
    return out


def assign_roles(plan: dict, profile: dict, roles: dict | None = None, same: dict | None = None) -> tuple[dict, dict]:
    """{root: role}, {root: 'user' | 'ranked by visible frames (provisional)'}. same (v1.0) = {root: root}: this character is the same person as
    that one, in another shot; it gets that one's colour."""
    order = profile["roles"]["order"]
    if same:
        every = {c["root"] for c in plan.get("characters", [])}
        bad = {k: v for k, v in same.items() if k not in every or v not in every or v in same or k in (roles or {})}
        if bad:
            raise ValidationError(f"same person: {bad} does not fit the characters {sorted(every)}", code="invalid_roles")
        out, source = assign_roles({**plan, "characters": [c for c in plan["characters"] if c["root"] not in same]}, profile, roles)
        return {**out, **{k: out[v] for k, v in same.items()}}, {**source, **{k: source[v] for k, v in same.items()}}
    roots = [c["root"] for c in plan.get("characters", [])]
    roles = dict(roles or {})
    for root, role in roles.items():
        if root not in roots:
            raise ValidationError(f"role for {root!r}: no such character in the plan {roots}", code="invalid_roles")
        if role not in order:
            raise ValidationError(f"role {role!r} for {root} is not in the profile {order}", code="invalid_roles")
    used = list(roles.values())
    if len(set(used)) != len(used):
        raise ValidationError(f"two characters were given the same role: {roles}", code="invalid_roles")
    if len(roots) > len(order):
        raise ValidationError(f"{len(roots)} characters but the profile has {len(order)} role colours; "
                              "add a confirmed colour to the profile instead of inventing one", code="invalid_roles")
    seen = presence(plan)
    free = [r for r in order if r not in used]
    rest = sorted((r for r in roots if r not in roles), key=lambda r: (-seen.get(r, 0), r))
    out, source = {}, {}
    for r in roots:
        if r in roles:
            out[r], source[r] = roles[r], "user"
    for r, role in zip(rest, free):
        out[r], source[r] = role, "ranked by visible frames (provisional)"
    return out, source


def apply_profile(plan: dict, profile: dict, roles: dict | None = None, *, profile_name: str | None = None, same: dict | None = None) -> dict:
    """A new plan (the input is not changed) that uses the profile's appearance. See the module docstring."""
    problems = validate_profile(profile)
    if problems:
        raise ValidationError("invalid appearance profile: " + "; ".join(problems), code="invalid_profile")
    new = copy.deepcopy(plan)
    assigned, source = assign_roles(new, profile, roles, same)
    m = profile["material"]
    flat = {"roughness": float(m["roughness"]), "metallic": float(m["metallic"]), "specular": float(m["specular"])}
    mats = dict(new.get("materials") or {})
    for role in profile["roles"]["order"]:
        mats[ROLE_PREFIX + role] = {"color": srgb_to_linear(profile["roles"]["colors_srgb"][role]), **flat}
    mats[MARKER_MATERIAL] = {"color": srgb_to_linear(profile["marker"]["color_srgb"]), **flat}
    for k, v in (profile.get("environment_colors_srgb") or {}).items():
        if k != "evidence":
            mats[ENV_PREFIX + k] = {"color": srgb_to_linear(v), **flat}
    new["materials"] = mats
    for c in new.get("characters", []):
        c["material"] = ROLE_PREFIX + assigned[c["root"]]
        if c.get("markers", True):
            c["marker_material"] = MARKER_MATERIAL
    r = profile["render"]
    scene = dict(new.get("scene") or {})
    scene["engine"] = r["engine"]
    render = {k: r[k] for k in ("view_transform", "look", "exposure", "gamma") if k in r}
    render["world"] = {"color": srgb_to_linear(r["world"]["color_srgb"]), "strength": float(r["world"]["strength"])}
    render["eevee"] = {k: r[k] for k in ("taa_render_samples", "use_shadows", "use_raytracing", "shadow_ray_count")
                       if k in r}
    scene["render"] = render
    new["scene"] = scene
    sun = r["sun"]
    replaced = [li.get("name") for li in new.get("lights", [])]
    light = {"name": SUN_NAME, "type": "SUN", "energy": float(sun["energy"]), "color": srgb_to_linear(sun["color_srgb"]),
             "rotation_deg": [float(x) for x in sun["rotation_deg"]]}
    if "angle_deg" in sun:
        light["angle_deg"] = float(sun["angle_deg"])
    if "use_shadow" in sun:
        light["use_shadow"] = bool(sun["use_shadow"])
    new["lights"] = [light]
    first = int((new.get("scene") or {}).get("frame_start", 1))
    name = profile_name or profile.get("name", "appearance profile")
    ann = list(new.get("annotations") or [])
    ann.append({"frame": first, "label": f"appearance: {name}"[:200],
                "note": (f"roles {', '.join(f'{k}={v}' for k, v in sorted(assigned.items()))}; "
                         f"lights replaced: {', '.join(n for n in replaced if n) or 'none'}")[:200]})
    provisional = sorted(k for k, v in source.items() if v != "user")
    if provisional:
        ann.append({"frame": first, "label": "appearance: provisional role ranking",
                    "note": ("by visible frames, ties by root; to be confirmed: " + ", ".join(provisional))[:200]})
    new["annotations"] = ann
    return new


def summary(plan: dict) -> dict:
    """Roles and colours a plan uses (for reports and the CLI)."""
    mats = plan.get("materials") or {}
    out = {}
    for c in plan.get("characters", []):
        mat = c.get("material")
        out[c["root"]] = {"material": mat, "color": (mats.get(mat) or {}).get("color"),
                          "marker_material": c.get("marker_material")}
    return out
