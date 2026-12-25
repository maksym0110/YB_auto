"""Checks of a built scene against its plan and the base-model spec. Pure Python, no Blender.

Input is the read-only inspection (`blender_scripts/inspect_model.py`, schema `yb.blend-inspection/1`) of the
generated .blend, with world matrices sampled on a few frames. Nothing here trusts the builder's own report: every
fact is re-read from the saved file by a separate Blender process.

Checked:
- scene timing and format equal the plan (fps / fps_base exactly, frame range, resolution 100 %, pixel aspect);
- the scene camera is the plan's camera;
- characters found with the official QC's rules are exactly the plan's roots, each with all 10 parts under the
  expected generated names, unit scale and the template's mesh (local bounding box) -> proportions preserved;
- every joint sits exactly at the template's measured attachment point in its parent part, on every sampled frame;
- root world positions on the sampled frames equal the plan's keyframes interpolated the same way;
- every body part is keyed on every frame of the clip (baked, LINEAR);
- environment objects exist with the plan's type, and nothing the kit's exporter refuses is present
  (constraints, drivers, NLA strips, shape keys, linked libraries, image textures, instancing);
- (v0.7 R3, plans with `shots`) one camera per shot, a timeline marker bound to it on the shot's first frame and no
  other camera-bound marker, the active camera on every sampled frame, and visibility: every object of a shot is
  hidden (render and viewport) on exactly the sampled frames outside its shot, keyed CONSTANT. A character is
  compared with the plan only on frames where it is visible (Blender does not evaluate hidden objects).
"""
from __future__ import annotations

import math
from fractions import Fraction

from .basemodel import PARENT, PARTS, QC_ALIAS, character_scale, to_object_bbox, to_object_vector

JOINT_TOL = 1e-4       # m
BBOX_TOL = 1e-5        # m
ROOT_TOL = 1e-4        # m
SCALE_TOL = 1e-6
CHAR_INTERP = ("LINEAR", "CONSTANT", "SMOOTH")


def sample_channel(points, frame, mode, default):
    """Same interpolation as blender_scripts/build_scene.py sample(): points = [(frame, [x, y, z]), ...]."""
    if not points:
        return list(default)
    if frame <= points[0][0]:
        return list(points[0][1])
    if frame >= points[-1][0]:
        return list(points[-1][1])
    for (fa, va), (fb, vb) in zip(points, points[1:]):
        if fa <= frame <= fb:
            if mode == "CONSTANT":
                return list(va if frame < fb else vb)
            u = (frame - fa) / (fb - fa)
            if mode == "SMOOTH":
                u = u * u * (3.0 - 2.0 * u)
            return [a + (b - a) * u for a, b in zip(va, vb)]
    return list(points[-1][1])


def channel(keys, field):
    return [(k["frame"], k[field]) for k in keys if k.get(field) is not None]


def verify_frames(start: int, end: int, count: int) -> list[int]:
    """`count` frames spread evenly over [start, end], always including both ends."""
    if end <= start or count <= 1:
        return sorted({start, end})
    return sorted({round(start + (end - start) * i / (count - 1)) for i in range(count)})


def plan_verify_frames(plan: dict, count: int) -> list[int]:
    """verify_frames over the clip, plus (plans with shots) the first and last frame of every shot, so each cut is
    checked on both sides."""
    sc = plan["scene"]
    out = set(verify_frames(sc["frame_start"], sc["frame_end"], count))
    for s in plan.get("shots") or []:
        out.update(s["frames"])
    return sorted(out)


def plan_cameras(plan: dict) -> list[dict]:
    return [s["camera"] for s in plan["shots"]] if plan.get("shots") else [plan["camera"]]


def visible_on(plan: dict, name: str, frame: int) -> bool:
    """Is the object (character root or environment object) visible on this Blender frame, by the plan?"""
    for v in plan.get("visibility") or []:
        if v["object"] == name:
            return any(a <= frame <= b for a, b in v["frames"])
    return True


def _rot(m):
    return [[m[r][c] for c in range(3)] for r in range(3)]


def _offset_in_parent(parent_world, child_world):
    """Child pivot expressed in the parent's local frame: R_parent^T (t_child - t_parent) (rigid, unit scale)."""
    d = [child_world[i][3] - parent_world[i][3] for i in range(3)]
    r = _rot(parent_world)
    return [sum(r[k][i] * d[k] for k in range(3)) for i in range(3)]


def _dist(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def check_built_scene(inspection: dict, plan: dict, spec: dict) -> dict:
    problems: list[str] = []
    checks: dict = {}
    objects = {o["name"]: o for o in inspection.get("objects") or []}
    rd = inspection.get("render") or {}
    src, sc = plan["source"], plan["scene"]

    # -- timing / format
    try:
        fps_ok = Fraction(rd["fps"]) / Fraction(str(rd["fps_base"])) == Fraction(src["fps"])
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        fps_ok = False
    fmt = {"fps": fps_ok,
           "frame_range": [rd.get("frame_start"), rd.get("frame_end")] == [sc["frame_start"], sc["frame_end"]],
           "frame_step": rd.get("frame_step") == 1,
           "resolution": rd.get("resolution") == [src["width"], src["height"], 100],
           "pixel_aspect": [float(x) for x in rd.get("pixel_aspect") or []] == [float(x) for x in src["pixel_aspect"]],
           "scene_name": inspection.get("scene") == sc["name"],
           "single_scene": len(inspection.get("scenes") or []) == 1,
           "camera": rd.get("camera") == plan_cameras(plan)[0]["name"]}
    checks["format"] = fmt
    problems += [f"format: {k} does not match the plan" for k, ok in fmt.items() if not ok]

    # -- exporter-refused content (mirror of the kit scene_codec.audit essentials; the kit's own audit also runs)
    refused = []
    for o in objects.values():
        if not o.get("in_scene", True):
            continue
        if o.get("constraints"):
            refused.append(f"{o['name']}: constraints")
        anim = o.get("animation") or {}
        if anim.get("drivers"):
            refused.append(f"{o['name']}: drivers")
        if anim.get("nla_tracks"):
            refused.append(f"{o['name']}: NLA tracks")
        if (o.get("mesh") or {}).get("shape_keys"):
            refused.append(f"{o['name']}: shape keys")
        if o.get("instance_type") not in (None, "NONE"):
            refused.append(f"{o['name']}: instancing {o.get('instance_type')}")
    if inspection.get("libraries"):
        refused.append(f"linked libraries {inspection['libraries']}")
    if inspection.get("images"):
        refused.append(f"images {[i.get('name') for i in inspection['images']]}")
    checks["exporter_refused_content"] = refused
    problems += refused

    # -- characters
    chars = inspection.get("characters") or {}
    want_roots = sorted(c["root"] for c in plan["characters"])
    checks["characters_found"] = sorted(chars)
    if sorted(chars) != want_roots:
        problems.append(f"characters found by the QC rules {sorted(chars)} differ from the plan {want_roots}")
    samples = inspection.get("frame_samples") or {}
    checks["frames_sampled"] = sorted(int(f) for f in samples)
    joint_dev = 0.0
    root_dev = 0.0
    per_char = {}
    frame_count = sc["frame_end"] - sc["frame_start"] + 1
    for ch in plan["characters"]:
        root, prefix = ch["root"], ch["prefix"]
        actor = spec["actors"][ch["template_actor"]]
        k = character_scale(spec, ch.get("height_m"))      # 1.0 unless the plan gives this character a height
        info = chars.get(root) or {}
        names = {p: f"{prefix}_{QC_ALIAS[p]}" for p in PARTS}
        c_problems = []
        if info.get("kind") != "parts" or len(info.get("parts") or {}) != 10:
            c_problems.append(f"not recognised as a 10-part character ({info.get('kind')}, "
                              f"{len(info.get('parts') or {})} parts)")
        for p, name in names.items():
            o = objects.get(name)
            if o is None:
                c_problems.append(f"part {name} missing")
                continue
            if o.get("parent") != root:
                c_problems.append(f"{name} is not parented to {root}")
            if o.get("type") != "MESH":
                c_problems.append(f"{name} is not a mesh")
                continue
            if any(abs(s - 1.0) > SCALE_TOL for s in o.get("scale") or [0, 0, 0]):
                c_problems.append(f"{name} scale {o.get('scale')} is not 1")
            got = (o.get("mesh") or {}).get("local_bbox") or {}
            want = to_object_bbox(spec, actor["parts"][p]["local_bbox"])     # the spec is in the canonical frame
            if k != 1.0:
                want = {c: [x * k for x in want[c]] for c in ("min", "max")}
            if not got or any(abs(a - b) > BBOX_TOL for c in ("min", "max") for a, b in zip(got[c], want[c])):
                c_problems.append(f"{name} geometry differs from the template part (bbox {got} vs {want})")
            if (o.get("mesh") or {}).get("vertices") != actor["parts"][p]["vertices"]:
                c_problems.append(f"{name} vertex count differs from the template part")
            keyed = {(fc["path"], fc["keys"]) for fc in ((o.get("animation") or {}).get("fcurves") or [])}
            if ("location", frame_count) not in keyed or ("rotation_quaternion", frame_count) not in keyed:
                c_problems.append(f"{name} is not keyed on all {frame_count} frames")
        # joints and root motion on the sampled frames
        root_loc = channel(ch["root_keys"], "location")
        for f, objs in sorted(samples.items(), key=lambda x: int(x[0])):
            if not visible_on(plan, root, int(f)):
                continue                    # hidden outside its shot: not evaluated by Blender, not compared
            for child, parent in PARENT.items():
                pc, pp = objs.get(names[child]), objs.get(names[parent])
                if not pc or not pp:
                    c_problems.append(f"frame {f}: {names[child]} or {names[parent]} not sampled")
                    continue
                got = _offset_in_parent(pp["matrix_world"], pc["matrix_world"])
                want = to_object_vector(spec, actor["joints"][child]["offset_in_parent"])
                dev = _dist(got, [x * k for x in want] if k != 1.0 else want)
                joint_dev = max(joint_dev, dev)
                if dev > JOINT_TOL:
                    c_problems.append(f"frame {f}: joint {child} is {dev:.6f} m off its attachment point")
            if root in objs:
                want = sample_channel(root_loc, int(f), ch["interpolation"], (0.0, 0.0, 0.0))
                dev = _dist(objs[root]["world_location"], want)
                root_dev = max(root_dev, dev)
                if dev > ROOT_TOL:
                    c_problems.append(f"frame {f}: root at {objs[root]['world_location']}, plan says {want}")
            else:
                c_problems.append(f"frame {f}: root {root} not sampled")
        per_char[root] = {"parts": names, "problems": c_problems}
        problems += [f"{root}: {x}" for x in c_problems]
    checks["characters"] = per_char
    checks["max_joint_deviation_m"] = round(joint_dev, 9)
    checks["max_root_deviation_m"] = round(root_dev, 9)

    # -- environment
    kinds = {"box": "MESH", "plane": "MESH", "cylinder": "MESH", "sphere": "MESH", "tapered_box": "MESH",   # R8
             "empty": "EMPTY"}
    env_problems = []
    for e in plan["environment"]:
        o = objects.get(e["name"])
        if o is None:
            env_problems.append(f"environment object {e['name']} missing")
        elif o.get("type") != kinds[e["type"]]:
            env_problems.append(f"{e['name']} is {o.get('type')}, expected {kinds[e['type']]}")
        elif (o.get("parent") or None) != (e["parent"] or None):
            env_problems.append(f"{e['name']} parent {o.get('parent')} != {e['parent']}")
    checks["environment"] = {"expected": len(plan["environment"]), "problems": env_problems}
    problems += env_problems

    # -- camera(s) on keyed frames that were sampled
    cam_problems = []
    for cam in plan_cameras(plan):
        tag = f" ({cam['name']})" if plan.get("shots") else ""       # one camera: the messages are as before R3
        co = objects.get(cam["name"])
        if not co or co.get("type") != "CAMERA":
            cam_problems.append(f"camera {cam['name']} missing")
            continue
        if abs((co.get("camera") or {}).get("lens", 0) - cam["lens"]) > 1e-4 and not cam["keys"]:
            cam_problems.append("camera lens differs from the plan" + tag)
        keyed_loc = {k["frame"]: k["location"] for k in cam["keys"] if k.get("location") is not None}
        for f, objs in samples.items():
            if int(f) in keyed_loc and cam["name"] in objs:
                if _dist(objs[cam["name"]]["world_location"], keyed_loc[int(f)]) > ROOT_TOL:
                    cam_problems.append(f"frame {f}: camera not at its keyed location" + tag)
    checks["camera"] = {"problems": cam_problems}
    problems += cam_problems

    # -- (v0.7 R3) shots: camera-bound markers, active camera and visibility on the sampled frames
    if plan.get("shots"):
        shot_problems = _check_shots(inspection, plan, objects, chars)
        checks["shots"] = {"shots": [[s["id"], s["frames"], s["camera"]["name"]] for s in plan["shots"]],
                           "markers": inspection.get("markers"), "frame_state": inspection.get("frame_state"),
                           "problems": shot_problems}
        problems += shot_problems
    elif any(m.get("camera") for m in inspection.get("markers") or []):
        problems.append("the scene has camera-bound timeline markers, the plan has one camera")
    return {"ok": not problems, "problems": problems, "checks": checks}


def _check_shots(inspection: dict, plan: dict, objects: dict, chars: dict) -> list[str]:
    p = []
    want = sorted((s["frames"][0], s["camera"]["name"]) for s in plan["shots"])
    got = sorted((m["frame"], m["camera"]) for m in inspection.get("markers") or [] if m.get("camera"))
    if got != want:
        p.append(f"camera-bound markers {got} differ from the plan's shots {want}")
    state = inspection.get("frame_state") or {}
    if not state:
        p.append("the inspection carries no per-frame camera / visibility state")
    members = {}                                   # plan object -> scene objects that must share its visibility
    for v in plan.get("visibility") or []:
        if v["kind"] == "character":
            members[v["object"]] = [v["object"]] + sorted((chars.get(v["object"]) or {}).get("meshes") or [])
        else:
            # (v0.7 R8) a listed group carries its whole subtree: the builder keys every member the same way
            kids = {}
            for e in plan.get("environment") or []:
                if e.get("parent"):
                    kids.setdefault(e["parent"], []).append(e["name"])
            sub, todo = [], [v["object"]]
            while todo:
                cur = todo.pop()
                sub.append(cur)
                todo.extend(kids.get(cur, []))
            members[v["object"]] = [v["object"]] + sorted(sub[1:])
    for f, st in sorted(state.items(), key=lambda x: int(x[0])):
        shot = plan["shots"][0]
        for s in plan["shots"]:
            if s["frames"][0] <= int(f):
                shot = s
        if st.get("camera") != shot["camera"]["name"]:
            p.append(f"frame {f}: active camera {st.get('camera')}, shot {shot['id']} uses {shot['camera']['name']}")
        hidden = set(st.get("hidden") or [])
        for name, objs in members.items():
            want_hidden = not visible_on(plan, name, int(f))
            wrong = [o for o in objs if (o in hidden) != want_hidden]
            if wrong:
                p.append(f"frame {f}: {wrong[:4]} should be {'hidden' if want_hidden else 'visible'} "
                         f"({name}, frames {next(v['frames'] for v in plan['visibility'] if v['object'] == name)})")
        listed = {o for objs in members.values() for o in objs}
        stray = sorted(o for o in hidden if o not in listed)
        if stray:
            p.append(f"frame {f}: objects hidden without a shot {stray[:6]}")
    for name, objs in members.items():
        for o in objs:
            curves = {fc["path"]: fc for fc in ((objects.get(o) or {}).get("animation") or {}).get("fcurves") or []}
            for path in ("hide_render", "hide_viewport"):
                fc = curves.get(path)
                if not fc:
                    p.append(f"{o}: no {path} keys")
                elif fc.get("interpolation") != ["CONSTANT"]:
                    p.append(f"{o}: {path} keys are {fc.get('interpolation')}, not CONSTANT")
    return p
