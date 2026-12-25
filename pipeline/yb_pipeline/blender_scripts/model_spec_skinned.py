"""Measure an armature-skinned block figure (基础L2.blend) for the rigid-part builder. Read-only; never saves.

blender --background --factory-startup --disable-autoexec MODEL.blend --python model_spec_skinned.py -- --out JSON

The model is ten meshes, each bound by an Armature modifier to exactly one deform bone, plus a control rig. The
builder does not use the rig: it builds ten rigid part objects from the meshes. This script measures what that needs,
all in the model's rest pose (raw mesh coordinates and rest bone positions; nothing is evaluated or posed):

- which mesh belongs to which body part (through the one bone it is weighted to);
- a canonical local frame for every part, the same convention as the old rigid template (docs/BASE_MODEL_SPEC.md):
  origin at the proximal joint (head: the centre of the head mesh), local +Y along the segment, local +Z = front,
  torso local +X = the character's left. `bake_matrix` takes model coordinates into that frame;
- the part's bounding box in its canonical frame, and each joint as the child's origin in the parent's frame;
- (v0.7 R4) every vertex of the part in its canonical frame (`local_vertices`), from which `basemodel` takes the
  points of the part's convex outline (`hull_vertices` of the spec);
- the marker faces (second material slot) of the head and the torso.

The figure faces -Y in the model, +Z is up, +X is its left. Embedded text blocks are listed, never run.
"""
import json
import sys

import bpy
from mathutils import Matrix, Vector

BONE_PART = {"Spine": "torso", "Head": "head",
             "UpperArm.L": "left_upper_arm", "LowerArm.L": "left_forearm",
             "UpperArm.R": "right_upper_arm", "LowerArm.R": "right_forearm",
             "UpperLeg.L": "left_thigh", "LowerLeg.L": "left_shin",
             "UpperLeg.R": "right_thigh", "LowerLeg.R": "right_shin"}
PARENT = {"head": "torso", "left_upper_arm": "torso", "right_upper_arm": "torso", "left_thigh": "torso",
          "right_thigh": "torso", "left_forearm": "left_upper_arm", "right_forearm": "right_upper_arm",
          "left_shin": "left_thigh", "right_shin": "right_thigh"}
CHILD = {"left_upper_arm": "left_forearm", "right_upper_arm": "right_forearm",
         "left_thigh": "left_shin", "right_thigh": "right_shin"}
FRONT, UP, LEFT = Vector((0.0, -1.0, 0.0)), Vector((0.0, 0.0, 1.0)), Vector((1.0, 0.0, 0.0))
MARKER_KIND = {"head": "head_front", "torso": "chest_front"}


def r(x):
    return round(float(x), 6) + 0.0


def vec(v):
    return [r(x) for x in v]


def frame_matrix(origin, x, y, z):
    """Model -> canonical: rows are the canonical axes, then the origin is removed."""
    rot = Matrix((x, y, z)).to_4x4()
    return rot @ Matrix.Translation(-origin)


def main():
    a = sys.argv[sys.argv.index("--") + 1:]
    out = a[a.index("--out") + 1]
    result = {"blender_version": bpy.app.version_string, "scene": bpy.context.scene.name, "kind": "armature_skinned",
              "file_version": list(bpy.data.version), "problems": [], "actors": {},
              "texts": [{"name": t.name, "is_module": bool(t.use_module), "lines": len(t.lines)} for t in bpy.data.texts],
              "armatures": sorted(o.name for o in bpy.data.objects if o.type == "ARMATURE")}
    problems = result["problems"]

    # each skinned mesh and the single bone that carries it
    found = {}
    for o in sorted(bpy.data.objects, key=lambda x: x.name):
        mods = [m for m in o.modifiers if m.type == "ARMATURE" and m.object] if o.type == "MESH" else []
        if not mods or not o.vertex_groups:
            continue
        weights, loose = {}, 0
        for v in o.data.vertices:
            gs = [(o.vertex_groups[g.group].name, g.weight) for g in v.groups if g.weight > 1e-6]
            if len(gs) != 1 or abs(gs[0][1] - 1.0) > 1e-4:
                loose += 1
            for name, w in gs:
                weights[name] = weights.get(name, 0.0) + w
        if len(weights) != 1 or loose:
            problems.append(f"{o.name}: not bound to exactly one bone with weight 1 ({sorted(weights)}, {loose} vertices)")
            continue
        bone = next(iter(weights))
        part = BONE_PART.get(bone)
        if part is None:
            continue
        if part in found:
            problems.append(f"{part}: two meshes on bone {bone} ({found[part][0].name}, {o.name})")
            continue
        if len(mods) != 1 or len(o.modifiers) != 1:
            problems.append(f"{o.name}: modifiers {[m.type for m in o.modifiers]} (expected one ARMATURE)")
        found[part] = (o, bone, mods[0].object)
    missing = [p for p in BONE_PART.values() if p not in found]
    if missing:
        problems.append(f"parts without a mesh: {missing}")
        with open(out, "x", encoding="utf-8") as fh:
            json.dump(result, fh, ensure_ascii=False, indent=1)
        return
    rigs = {rig.name for _, _, rig in found.values()}
    if len(rigs) != 1:
        problems.append(f"parts are bound to several armatures: {sorted(rigs)}")
    rig = found["torso"][2]
    result["rig"] = rig.name
    rest = {}
    for part, (o, bone, _) in found.items():
        b = rig.data.bones.get(bone)
        if b is None:
            problems.append(f"bone {bone} is not in {rig.name}")
            continue
        rest[part] = (rig.matrix_world @ b.head_local, rig.matrix_world @ b.tail_local)
    world = {part: [o.matrix_world @ v.co for v in o.data.vertices] for part, (o, _, _) in found.items()}

    # canonical frames
    frames = {}
    spine = (rest["torso"][1] - rest["torso"][0]).normalized()
    if spine.angle(UP) > 0.02:
        problems.append(f"the spine bone is not vertical at rest (direction {vec(spine)})")
    frames["torso"] = frame_matrix(rest["torso"][0], LEFT, UP, FRONT)
    hv = world["head"]
    centre = Vector([(min(c[i] for c in hv) + max(c[i] for c in hv)) / 2.0 for i in range(3)])
    frames["head"] = frame_matrix(centre, LEFT, UP, FRONT)
    axes = {}
    for part in BONE_PART.values():
        if part in ("torso", "head"):
            continue
        head, tail = rest[part]
        y = ((rest[CHILD[part]][0] - head) if part in CHILD else (tail - head)).normalized()
        z = (FRONT - FRONT.dot(y) * y).normalized()
        x = y.cross(z)
        frames[part] = frame_matrix(head, x, y, z)
        axes[part] = (x, y, z)

    parts, joints = {}, {}
    for part, (o, bone, _) in found.items():
        me = o.data
        m = frames[part]
        local = [m @ c for c in world[part]]
        box = {"min": [r(min(c[i] for c in local)) for i in range(3)], "max": [r(max(c[i] for c in local)) for i in range(3)]}
        slots = [s.material.name if s.material else None for s in o.material_slots]
        marker = None
        if part in MARKER_KIND and len(slots) > 1 and slots[1] != slots[0]:
            idx = [p for p in me.polygons if p.material_index == 1]
            if idx:
                pts = [local[v] for p in idx for v in p.vertices]
                rot3 = m.to_3x3() @ o.matrix_world.to_3x3()
                normal = sum(((rot3 @ p.normal) * p.area for p in idx), Vector()).normalized()
                marker = {"kind": MARKER_KIND[part], "material_slot": 1, "material": slots[1], "faces": len(idx),
                          "area": r(sum(p.area for p in idx)), "normal": vec(normal),
                          "local_bbox": {"min": [r(min(c[i] for c in pts)) for i in range(3)],
                                         "max": [r(max(c[i] for c in pts)) for i in range(3)]}}
                if normal.z < 0.9:
                    problems.append(f"{part}: the marker faces do not point to the front (normal {vec(normal)})")
        used = sorted({p.material_index for p in me.polygons})
        if any(i >= max(len(slots), 1) for i in used) or len(slots) > 2:
            problems.append(f"{o.name}: unexpected material slots {slots} (indices used {used})")
        parts[part] = {
            "object": o.name, "mesh": me.name, "bone": bone, "vertices": len(me.vertices), "polygons": len(me.polygons),
            "local_bbox": box, "local_vertices": [vec(c) for c in local],
            "bake_matrix": [[r(x) for x in row] for row in m],
            "rest_head": vec(rest[part][0]), "rest_tail": vec(rest[part][1]),
            "object_parent": o.parent.name if o.parent else None, "object_scale": vec(o.scale),
            "material_slots": slots, "marker_faces": marker, "uv_layers": [u.name for u in me.uv_layers],
            "shape_keys": bool(me.shape_keys), "props": sorted(o.keys())}
    for child, parent in PARENT.items():
        origin = frames[child].inverted() @ Vector((0.0, 0.0, 0.0))
        joints[child] = {"parent": parent, "offset_in_parent": vec(frames[parent] @ origin)}
    allv = [c for cs in world.values() for c in cs]
    result["modelled_rest"] = {"lowest_z": r(min(c.z for c in allv)), "highest_z": r(max(c.z for c in allv)),
                               "note": "the model's own rest pose (arms in an A-pose), not the canonical rest pose"}
    # how far the modelled limbs are from the canonical rest pose (straight, hanging): information only
    down = -UP
    result["modelled_rest"]["limb_angle_from_hanging_deg"] = {
        part: r(axes[part][1].angle(down) * 57.29577951308232) for part in sorted(axes)}
    result["actors"]["actor01"] = {"parts": parts, "joints": joints}
    with open(out, "x", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=1)


main()
