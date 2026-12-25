"""Read-only deep inspection of a .blend (base character model or built scene). Never saves.

Run by BlenderAdapter: blender --background --factory-startup --disable-autoexec <file.blend>
    --python inspect_model.py -- --out JSON [--scene NAME] [--frames 1,10,20]

Writes (exclusive create) yb.blend-inspection/1: collections, every object (type, parent chain, collections,
local/world matrices, location/rotation/scale, dimensions, mesh statistics and bounding boxes, materials and
colours, custom properties, constraints, modifiers, drivers, animation fcurves), materials, cameras, lights,
libraries/images/texts, the character roots the official QC recognises (same rules as the vendored
qc.scenedoc.characters()), and optional world-space samples of the character parts on given frames.
"""
import json
import math
import re
import sys
from pathlib import Path

import bpy

SCHEMA = "yb.blend-inspection/1"
ROOT_PATTERNS = (re.compile(r"^人物_"), re.compile(r"^Char_\d+_Root\d*$"),
                 re.compile(r"^P\d+_整体位置$"), re.compile(r"^P\d+_root$"))
PART_ALIASES = {  # mirror of vendor/qc/scenedoc.py PART_ALIASES (order matters)
    "躯干": ("躯干", "Body", "Torso"), "头": ("头", "Head"),
    "左大臂": ("左大臂", "Arm_L_1", "UpperArm_L"), "左小臂": ("左小臂", "Arm_L_2", "LowerArm_L", "Forearm_L"),
    "右大臂": ("右大臂", "Arm_R_1", "UpperArm_R"), "右小臂": ("右小臂", "Arm_R_2", "LowerArm_R", "Forearm_R"),
    "左大腿": ("左大腿", "Leg_L_1", "Thigh_L"), "左小腿": ("左小腿", "Leg_L_2", "Shin_L", "Calf_L"),
    "右大腿": ("右大腿", "Leg_R_1", "Thigh_R"), "右小腿": ("右小腿", "Leg_R_2", "Shin_R", "Calf_R"),
}


def args():
    a = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {"--out": None, "--scene": None, "--frames": ""}
    for i in range(0, len(a) - 1, 2):
        if a[i] in out:
            out[a[i]] = a[i + 1]
    if not out["--out"]:
        raise SystemExit("--out is required")
    return out


def r(x, n=6):
    x = float(x)
    if not math.isfinite(x):
        return None
    return round(x, n) + 0.0


def vec(v):
    return [r(x) for x in v]


def mat(m):
    return [[r(x) for x in row] for row in m]


def jsonable(value):
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value if not isinstance(value, float) else r(value)
    if hasattr(value, "to_dict"):
        return jsonable(value.to_dict())
    if hasattr(value, "to_list"):
        return jsonable(value.to_list())
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    try:
        return [jsonable(v) for v in value]
    except TypeError:
        return repr(value)


def props(idb):
    return {k: jsonable(idb[k]) for k in idb.keys() if not k.startswith("_")}


def part_of(name):
    for part, aliases in PART_ALIASES.items():
        if any(name.endswith(a) for a in aliases):
            return part
    return None


def colour_of(mat_):
    info = {"name": mat_.name, "diffuse_color": vec(mat_.diffuse_color), "use_nodes": bool(mat_.use_nodes),
            "users": mat_.users, "props": props(mat_), "base_color": None, "emission": None, "nodes": []}
    if mat_.use_nodes and mat_.node_tree:
        for nd in mat_.node_tree.nodes:
            info["nodes"].append(nd.bl_idname)
            if nd.bl_idname == "ShaderNodeBsdfPrincipled":
                info["base_color"] = vec(nd.inputs["Base Color"].default_value)
                info["principled"] = {k: r(nd.inputs[n].default_value) for k, n in            # (v0.7 R7)
                                      (("roughness", "Roughness"), ("metallic", "Metallic"),
                                       ("specular", "Specular IOR Level")) if n in nd.inputs}
            if nd.bl_idname == "ShaderNodeEmission":
                info["emission"] = vec(nd.inputs["Color"].default_value)
    return info


def mesh_info(o):
    me = o.data
    xs = [v.co for v in me.vertices]
    box = None
    if xs:
        box = {"min": vec([min(c[i] for c in xs) for i in range(3)]), "max": vec([max(c[i] for c in xs) for i in range(3)])}
    return {"mesh": me.name, "vertices": len(me.vertices), "edges": len(me.edges), "polygons": len(me.polygons),
            "local_bbox": box, "uv_layers": [u.name for u in me.uv_layers], "shape_keys": bool(me.shape_keys),
            "materials": [m.name if m else None for m in me.materials], "users": me.users}


def fcurves(idb):
    ad = idb.animation_data
    if not ad:
        return None
    out = {"action": ad.action.name if ad.action else None, "nla_tracks": [t.name for t in ad.nla_tracks],
           "drivers": [{"path": d.data_path, "index": d.array_index, "type": d.driver.type,
                        "expression": d.driver.expression} for d in ad.drivers], "fcurves": []}
    curves = []
    if ad.action:
        try:
            from bpy_extras import anim_utils
            slot = getattr(ad, "action_slot", None)
            bag = anim_utils.action_get_channelbag_for_slot(ad.action, slot) if slot else None
            curves = list(bag.fcurves) if bag else []
        except Exception:  # noqa: BLE001 - older API
            curves = list(getattr(ad.action, "fcurves", []))
    for fc in curves:
        kps = fc.keyframe_points
        out["fcurves"].append({"path": fc.data_path, "index": fc.array_index, "keys": len(kps),
                               "first": r(kps[0].co[0]) if len(kps) else None,
                               "last": r(kps[-1].co[0]) if len(kps) else None,
                               "interpolation": sorted({k.interpolation for k in kps})})
    return out


def obj_info(o, scene):
    chain, p = [], o.parent
    while p:
        chain.append(p.name)
        p = p.parent
    info = {"name": o.name, "type": o.type, "data": o.data.name if o.data else None, "parent": o.parent.name if o.parent else None,
            "parent_type": o.parent_type, "parent_bone": o.parent_bone or None, "ancestors": chain,
            "children": sorted(c.name for c in o.children), "collections": [c.name for c in o.users_collection],
            "in_scene": o.name in scene.objects, "hide_render": o.hide_render, "hide_viewport": o.hide_viewport,
            "location": vec(o.location), "rotation_mode": o.rotation_mode, "rotation_euler": vec(o.rotation_euler),
            "rotation_quaternion": vec(o.rotation_quaternion), "scale": vec(o.scale), "dimensions": vec(o.dimensions),
            "matrix_basis": mat(o.matrix_basis), "matrix_parent_inverse": mat(o.matrix_parent_inverse),
            "matrix_world": mat(o.matrix_world), "world_location": vec(o.matrix_world.translation),
            "empty_display_type": o.empty_display_type if o.type == "EMPTY" else None,
            "empty_display_size": r(o.empty_display_size) if o.type == "EMPTY" else None,
            "instance_type": o.instance_type,
            "props": props(o), "constraints": [{"name": c.name, "type": c.type} for c in o.constraints],
            "modifiers": [{"name": m.name, "type": m.type} for m in o.modifiers],
            "material_slots": [{"material": s.material.name if s.material else None, "link": s.link} for s in o.material_slots],
            "animation": fcurves(o), "part": part_of(o.name)}
    if o.type == "MESH":
        info["mesh"] = mesh_info(o)
    if o.type == "CAMERA":
        c = o.data
        info["camera"] = {"type": c.type, "lens": r(c.lens), "sensor_width": r(c.sensor_width),
                          "sensor_height": r(c.sensor_height), "sensor_fit": c.sensor_fit, "shift_x": r(c.shift_x),
                          "shift_y": r(c.shift_y), "clip_start": r(c.clip_start), "clip_end": r(c.clip_end),
                          "animation": fcurves(c)}
    if o.type == "LIGHT":
        info["light"] = {"type": o.data.type, "energy": r(o.data.energy), "color": vec(o.data.color),
                         "use_shadow": bool(o.data.use_shadow)}
        if hasattr(o.data, "angle"):                                                    # (v0.7 R7) sun disc
            info["light"]["angle_deg"] = r(math.degrees(o.data.angle))
    return info


def appearance(scene):
    """(v0.7 R7) What decides how the scene looks when rendered: colour management, world, Eevee."""
    vs, w = scene.view_settings, scene.world
    world = None
    if w is not None:
        world = {"name": w.name, "color": vec(w.color)}
        if w.use_nodes and w.node_tree:
            bg = next((n for n in w.node_tree.nodes if n.bl_idname == "ShaderNodeBackground"), None)
            if bg is not None:
                world["background"] = vec(bg.inputs["Color"].default_value)
                world["strength"] = r(bg.inputs["Strength"].default_value)
    ev = {k: getattr(scene.eevee, k) for k in ("taa_render_samples", "use_shadows", "use_raytracing",
                                               "shadow_ray_count") if hasattr(scene.eevee, k)}
    return {"view_transform": vs.view_transform, "look": vs.look, "exposure": r(vs.exposure), "gamma": r(vs.gamma),
            "display_device": scene.display_settings.display_device, "world": world, "eevee": ev}


def characters(objs):
    """Same rules as vendor/qc/scenedoc.characters() for parts characters (no armatures here)."""
    found = {}
    for name, o in objs.items():
        if o.type == "ARMATURE":
            root = o.parent.name if o.parent else name
            found[root] = {"kind": "bones", "rig": name, "parts": {}}
    for name, o in objs.items():
        if o.type != "EMPTY" or name in found or not any(p.match(name) for p in ROOT_PATTERNS):
            continue
        parts, meshes = {}, []
        for ch in o.children_recursive:
            if ch.type != "MESH":
                continue
            meshes.append(ch.name)
            part = part_of(ch.name)
            if part and part not in parts:
                parts[part] = ch.name
        if parts:
            found[name] = {"kind": "parts", "rig": None, "parts": parts, "meshes": sorted(meshes)}
        elif meshes:
            found[name] = {"kind": "whole", "rig": None, "parts": {}, "meshes": sorted(meshes)}
    for root in list(found):
        p = objs[root].parent if root in objs else None
        while p:
            if p.name in found:
                found.pop(root, None)
                break
            p = p.parent
    return found


def main():
    a = args()
    scene = bpy.data.scenes.get(a["--scene"]) if a["--scene"] else bpy.context.scene
    if scene is None:
        raise SystemExit(f"scene not found: {a['--scene']}")
    if bpy.context.window:
        bpy.context.window.scene = scene
    objs = {o.name: o for o in scene.objects}
    rd = scene.render
    out = {
        "schema": SCHEMA, "blender_version": bpy.app.version_string, "file": bpy.data.filepath,
        "file_version": list(bpy.data.version),
        "scenes": [s.name for s in bpy.data.scenes], "scene": scene.name,
        "render": {"engine": rd.engine, "resolution": [rd.resolution_x, rd.resolution_y, rd.resolution_percentage],
                   "pixel_aspect": [r(rd.pixel_aspect_x), r(rd.pixel_aspect_y)], "fps": rd.fps, "fps_base": r(rd.fps_base),
                   "frame_start": scene.frame_start, "frame_end": scene.frame_end, "frame_step": scene.frame_step,
                   "camera": scene.camera.name if scene.camera else None,
                   "view_transform": scene.view_settings.view_transform, "film_transparent": rd.film_transparent},
        "scene_props": props(scene),
        "collections": [{"name": c.name, "objects": sorted(o.name for o in c.objects),
                         "children": [ch.name for ch in c.children], "props": props(c)} for c in bpy.data.collections],
        "scene_collection_children": [c.name for c in scene.collection.children],
        "objects": [obj_info(o, scene) for o in sorted(bpy.data.objects, key=lambda x: x.name)],
        "materials": [colour_of(m) for m in sorted(bpy.data.materials, key=lambda x: x.name)],
        "libraries": [lib.filepath for lib in bpy.data.libraries],
        "images": [{"name": i.name, "filepath": i.filepath, "packed": bool(i.packed_file)} for i in bpy.data.images],
        "texts": [t.name for t in bpy.data.texts],
        "worlds": [w.name for w in bpy.data.worlds],
        "appearance": appearance(scene),
        "characters": characters(objs),
        "counts": {t: sum(o.type == t for o in scene.objects) for t in sorted({o.type for o in scene.objects})},
        "markers": [{"name": m.name, "frame": m.frame, "camera": m.camera.name if m.camera else None}
                    for m in sorted(scene.timeline_markers, key=lambda m: (m.frame, m.name))],
    }
    frames = [int(f) for f in a["--frames"].split(",") if f.strip()]
    if frames:
        samples, state = {}, {}
        for f in frames:
            scene.frame_set(f)
            bpy.context.view_layer.update()
            names = [n for ch in out["characters"].values() for n in ch.get("meshes", [])]
            names += list(out["characters"]) + ([scene.camera.name] if scene.camera else [])
            samples[str(f)] = {name: {"world_location": vec(objs[name].matrix_world.translation),
                                      "matrix_world": mat(objs[name].matrix_world)} for name in names}
            # (v0.7 R3) the active camera on this frame (camera-bound markers) and what is hidden on it
            state[str(f)] = {"camera": scene.camera.name if scene.camera else None,
                             "hidden": sorted(o.name for o in scene.objects if o.hide_render or o.hide_viewport)}
        out["frame_samples"] = samples
        out["frame_state"] = state
    with open(a["--out"], "x", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, allow_nan=False)


main()
