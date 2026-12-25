"""Measure the base character model (read-only; never saves). Output: raw measurements for basemodel.py.

blender --background --factory-startup --disable-autoexec character-base.blend --python model_spec.py -- --out JSON

For every template actor (objects carrying the custom property `puppet_body`, grouped by `WB13_ACTOR`):
- each part: object name, mesh statistics, local bounding box (= pivot position relative to the geometry),
  material, custom properties, constraints, modifiers, front-marker children;
- each joint: the child part's pivot expressed in the parent part's local frame, sampled on every keyed frame of the
  template's own animation (median and maximum deviation), plus the child's orientation relative to the parent.
"""
import json
import math
import statistics
import sys

import bpy

PARENT = {"head": "torso", "left_upper_arm": "torso", "right_upper_arm": "torso", "left_thigh": "torso",
          "right_thigh": "torso", "left_forearm": "left_upper_arm", "right_forearm": "right_upper_arm",
          "left_shin": "left_thigh", "right_shin": "right_thigh"}


def r(x):
    return round(float(x), 6) + 0.0


def keyed_frames(objs):
    frames = set()
    for o in objs:
        ad = o.animation_data
        if not (ad and ad.action):
            continue
        try:
            from bpy_extras import anim_utils
            bag = anim_utils.action_get_channelbag_for_slot(ad.action, ad.action_slot)
            curves = list(bag.fcurves) if bag else []
        except Exception:  # noqa: BLE001
            curves = list(getattr(ad.action, "fcurves", []))
        for fc in curves:
            frames.update(int(round(k.co[0])) for k in fc.keyframe_points)
    return sorted(frames)


def main():
    a = sys.argv[sys.argv.index("--") + 1:]
    out = a[a.index("--out") + 1]
    scene = bpy.context.scene
    actors = {}
    for o in bpy.data.objects:
        body = o.get("puppet_body")
        if isinstance(body, str) and o.type == "MESH":
            actors.setdefault(str(o.get("WB13_ACTOR", "?")), {})[body] = o
    result = {"blender_version": bpy.app.version_string, "scene": scene.name, "actors": {}}
    for actor, parts in sorted(actors.items()):
        info = {"parts": {}, "joints": {}, "frames_sampled": 0}
        for body, o in sorted(parts.items()):
            me = o.data
            co = [v.co for v in me.vertices]
            bbox = {"min": [r(min(c[i] for c in co)) for i in range(3)], "max": [r(max(c[i] for c in co)) for i in range(3)]}
            markers = []
            for ch in sorted(o.children, key=lambda x: x.name):
                kind = "head_front" if ch.get("HCM_HEAD_FRONT_MARKER") else "chest_front" if ch.get("HCM_CHEST_FRONT_MARKER") else None
                cco = [v.co for v in ch.data.vertices] if ch.type == "MESH" else []
                markers.append({"object": ch.name, "type": ch.type, "kind": kind,
                                "material": ch.material_slots[0].material.name if ch.material_slots and ch.material_slots[0].material else None,
                                "matrix_parent_inverse_identity": all(abs(ch.matrix_parent_inverse[i][j] - (i == j)) < 1e-9 for i in range(4) for j in range(4)),
                                "location": [r(x) for x in ch.location], "vertices": len(cco),
                                "local_bbox": {"min": [r(min(c[i] for c in cco)) for i in range(3)],
                                               "max": [r(max(c[i] for c in cco)) for i in range(3)]} if cco else None,
                                "props": {k: (ch[k] if isinstance(ch[k], (str, int, float, bool)) else repr(ch[k])) for k in ch.keys()}})
            info["parts"][body] = {
                "object": o.name, "mesh": me.name, "vertices": len(me.vertices), "polygons": len(me.polygons),
                "local_bbox": bbox, "dimensions": [r(x) for x in o.dimensions], "scale": [r(x) for x in o.scale],
                "rotation_mode": o.rotation_mode, "parent": o.parent.name if o.parent else None,
                "material": o.material_slots[0].material.name if o.material_slots and o.material_slots[0].material else None,
                "material_slots": len(o.material_slots), "uv_layers": [u.name for u in me.uv_layers],
                "constraints": [{"name": c.name, "type": c.type,
                                 "target": getattr(getattr(c, "target", None), "name", None)} for c in o.constraints],
                "modifiers": [m.type for m in o.modifiers],
                "props": {k: (o[k] if isinstance(o[k], (str, int, float, bool)) else list(o[k]) if hasattr(o[k], "__len__") else repr(o[k]))
                          for k in o.keys()},
                "markers": markers}
        frames = keyed_frames(parts.values()) or [scene.frame_current]
        samples = {child: [] for child in PARENT if child in parts and PARENT[child] in parts}
        rots = {child: [] for child in samples}
        for f in frames:
            scene.frame_set(f)
            for child in samples:
                p, c = parts[PARENT[child]], parts[child]
                inv = p.matrix_world.inverted()
                samples[child].append(inv @ c.matrix_world.translation)
                rots[child].append((p.matrix_world.to_quaternion().inverted() @ c.matrix_world.to_quaternion()))
        info["frames_sampled"] = len(frames)
        info["frame_range"] = [frames[0], frames[-1]]
        for child, pts in samples.items():
            med = [statistics.median(v[i] for v in pts) for i in range(3)]
            dev = max(math.dist(v, med) for v in pts)
            info["joints"][child] = {"parent": PARENT[child], "offset_in_parent": [r(x) for x in med],
                                     "max_deviation": r(dev), "samples": len(pts)}
        result["actors"][actor] = info
    with open(out, "x", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=1)


main()
