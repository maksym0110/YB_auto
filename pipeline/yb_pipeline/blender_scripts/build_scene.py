"""Build a working scene from a validated scene plan (yb.scene-plan/1) and the base-model spec.

blender --background --factory-startup --disable-autoexec <template copy.blend> --python build_scene.py --
        --plan PLAN.json --spec SPEC.json --out OUT.blend --report REPORT.json

The plan has already been validated and normalised by yb_pipeline.sceneplan; this script reads it as data only
(json.loads; no eval/exec, no drivers, no script fields) and re-checks the few facts it depends on.
The template file opened by Blender is a staging copy; it is never saved. The result is saved to OUT (must not exist).

Construction (docs/BASE_MODEL_SPEC.md):
- every plan character = a copy of the template actor's 10 parts (mesh data copied, geometry untouched) parented to a
  new EMPTY root named P<NN>_root; parts named P<NN>_<QC suffix> so the official QC recognises them;
- pose = forward kinematics from the spec's measured joints: torso at the root-space hip location, children at their
  joint offset in the parent part's frame; rest pose = torso up, limbs hanging; plan rotations are XYZ Euler degrees
  in the part's rest frame; the pose is evaluated and keyed on every frame (LINEAR), so joints never separate;
- template animation, constraints and custom properties are removed; front markers are copied when requested;
- environment primitives are generated with from_pydata (no operators); camera and lights from the plan.

Armature-skinned model (spec schema /2, 基础L2.blend), since v0.7: the ten parts are new objects made from copies of
the model's meshes, moved into the part's canonical frame by the spec's `bake_matrix` and scaled to the character's
height (reference height, or the plan's `height_m`); objects keep scale 1. The eye and chest bands are faces of the
head and torso (second material slot): they get the marker colour, or the body colour when `markers` is false. The
model's armatures, control shapes, helper empties and embedded text blocks are not part of the result.
"""
import json
import math
import sys
import time
from pathlib import Path

import bpy
from mathutils import Euler, Matrix, Quaternion, Vector

BUILDER_VERSION = "yb.build_scene/1"
PARTS = ("torso", "head", "left_upper_arm", "left_forearm", "right_upper_arm", "right_forearm",
         "left_thigh", "left_shin", "right_thigh", "right_shin")
PARENT = {"head": "torso", "left_upper_arm": "torso", "right_upper_arm": "torso", "left_thigh": "torso",
          "right_thigh": "torso", "left_forearm": "left_upper_arm", "right_forearm": "right_upper_arm",
          "left_shin": "left_thigh", "right_shin": "right_thigh"}
QC_ALIAS = {"torso": "Torso", "head": "Head", "left_upper_arm": "UpperArm_L", "left_forearm": "Forearm_L",
            "right_upper_arm": "UpperArm_R", "right_forearm": "Forearm_R", "left_thigh": "Thigh_L",
            "left_shin": "Shin_L", "right_thigh": "Thigh_R", "right_shin": "Shin_R"}
MARKER_NAMES = {"head_front": "HeadFrontMarker", "chest_front": "ChestFrontMarker"}
REST_TORSO = Matrix.Rotation(math.radians(90.0), 4, "X")          # local +Y -> up, local +Z -> -Y (front)
REST_LIMB_ON_TORSO = Matrix.Rotation(math.radians(180.0), 4, "Z")  # hanging down, same front
INTERP_BLENDER = {"LINEAR": "LINEAR", "CONSTANT": "CONSTANT", "BEZIER": "BEZIER"}


def args():
    a = sys.argv[sys.argv.index("--") + 1:]
    want = {}
    for i in range(0, len(a) - 1, 2):
        want[a[i]] = a[i + 1]
    for k in ("--plan", "--spec", "--out", "--report"):
        if k not in want:
            raise SystemExit(f"{k} is required")
    return want


# ---------------------------------------------------------------- interpolation (deterministic, pure python)

def channel(keys, field):
    return [(k["frame"], k[field]) for k in keys if field in k and k[field] is not None]


def sample(points, frame, mode, default):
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


def rot(deg):
    return Euler([math.radians(x) for x in deg], "XYZ").to_matrix().to_4x4()


# ---------------------------------------------------------------- materials

def make_material(name, spec):
    m = bpy.data.materials.new(name)
    r, g, b = spec["color"]
    m.diffuse_color = (r, g, b, 1.0)
    m.roughness = spec.get("roughness", 0.6)
    try:
        m.use_nodes = True
    except AttributeError:
        pass
    if m.node_tree:
        bsdf = next((n for n in m.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
        if bsdf:
            bsdf.inputs["Base Color"].default_value = (r, g, b, 1.0)
            bsdf.inputs["Roughness"].default_value = spec.get("roughness", 0.6)
            if "metallic" in spec:                   # (v0.7 R7) appearance profile; absent in older plans
                bsdf.inputs["Metallic"].default_value = spec["metallic"]
            if "specular" in spec and "Specular IOR Level" in bsdf.inputs:
                bsdf.inputs["Specular IOR Level"].default_value = spec["specular"]
    if "metallic" in spec:
        m.metallic = spec["metallic"]
    m["yb_material"] = True
    return m


# ---------------------------------------------------------------- geometry

def mesh_box(name, size):
    sx, sy, sz = (s / 2.0 for s in size)
    v = [(-sx, -sy, -sz), (sx, -sy, -sz), (sx, sy, -sz), (-sx, sy, -sz),
         (-sx, -sy, sz), (sx, -sy, sz), (sx, sy, sz), (-sx, sy, sz)]
    f = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    me = bpy.data.meshes.new(name)
    me.from_pydata(v, [], f)
    me.update()
    return me


def mesh_plane(name, size):
    sx, sy = size[0] / 2.0, size[1] / 2.0
    me = bpy.data.meshes.new(name)
    me.from_pydata([(-sx, -sy, 0), (sx, -sy, 0), (sx, sy, 0), (-sx, sy, 0)], [], [(0, 1, 2, 3)])
    me.update()
    return me


def mesh_cylinder(name, radius, height, seg):
    v, f = [], []
    for z in (-height / 2.0, height / 2.0):
        for i in range(seg):
            a = 2.0 * math.pi * i / seg
            v.append((radius * math.cos(a), radius * math.sin(a), z))
    for i in range(seg):
        j = (i + 1) % seg
        f.append((i, j, seg + j, seg + i))
    f.append(tuple(reversed(range(seg))))
    f.append(tuple(range(seg, 2 * seg)))
    me = bpy.data.meshes.new(name)
    me.from_pydata(v, [], f)
    me.update()
    return me


def mesh_sphere(name, size, seg, rings):
    """(v0.7 R8) UV sphere / ellipsoid with diameters `size`, centred on the origin; plain mesh (no modifier)."""
    rx, ry, rz = (s / 2.0 for s in size)
    v = [(0.0, 0.0, -rz)]
    for j in range(1, rings):
        t = math.pi * j / rings - math.pi / 2.0
        for i in range(seg):
            a = 2.0 * math.pi * i / seg
            v.append((rx * math.cos(t) * math.cos(a), ry * math.cos(t) * math.sin(a), rz * math.sin(t)))
    v.append((0.0, 0.0, rz))
    top = len(v) - 1
    f = []
    for i in range(seg):                                   # bottom cap
        f.append((0, 1 + (i + 1) % seg, 1 + i))
    for j in range(rings - 2):
        a0, a1 = 1 + j * seg, 1 + (j + 1) * seg
        for i in range(seg):
            k = (i + 1) % seg
            f.append((a0 + i, a0 + k, a1 + k, a1 + i))
    last = 1 + (rings - 2) * seg
    for i in range(seg):                                   # top cap
        f.append((last + i, last + (i + 1) % seg, top))
    me = bpy.data.meshes.new(name)
    me.from_pydata(v, [], f)
    me.update()
    return me


def mesh_tapered_box(name, size, top_scale):
    """(v0.7 R8) Box whose top face is the bottom face scaled by top_scale (x, y) about the vertical axis; origin at
    the centre of the bounding box. A top scale of 0 gives a pyramid apex (degenerate face kept as a point)."""
    bx, by, h = size[0] / 2.0, size[1] / 2.0, size[2] / 2.0
    tx, ty = bx * top_scale[0], by * top_scale[1]
    v = [(-bx, -by, -h), (bx, -by, -h), (bx, by, -h), (-bx, by, -h),
         (-tx, -ty, h), (tx, -ty, h), (tx, ty, h), (-tx, ty, h)]
    f = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    me = bpy.data.meshes.new(name)
    me.from_pydata(v, [], f)
    me.validate()
    me.update()
    return me


def set_interpolation(obj, mode, paths=None):
    """Set the interpolation of the object's keys; `paths` limits it to those data paths (visibility keys)."""
    ad = obj.animation_data if obj else None
    if not (ad and ad.action):
        return
    try:
        from bpy_extras import anim_utils
        bag = anim_utils.action_get_channelbag_for_slot(ad.action, ad.action_slot)
        curves = list(bag.fcurves) if bag else []
    except Exception:  # noqa: BLE001
        curves = list(getattr(ad.action, "fcurves", []))
    for fc in curves:
        if paths is not None and fc.data_path not in paths:
            continue
        for kp in fc.keyframe_points:
            kp.interpolation = mode


def save(path):
    last = None
    for attempt in range(5):       # Windows: a scanner may briefly hold the file Blender renames ("@" save)
        try:
            bpy.ops.wm.save_as_mainfile(filepath=path, compress=True, relative_remap=False)
            return attempt + 1
        except RuntimeError as exc:
            last = exc
            if "@" not in str(exc):
                raise
            time.sleep(2.0 * (attempt + 1))
    raise last


# ---------------------------------------------------------------- build

def main():
    a = args()
    plan = json.loads(Path(a["--plan"]).read_text(encoding="utf-8"))
    spec = json.loads(Path(a["--spec"]).read_text(encoding="utf-8"))
    out = Path(a["--out"])
    if out.exists():
        raise SystemExit(f"output exists: {out}")
    if plan.get("schema") != "yb.scene-plan/1" or spec.get("schema") not in ("yb.base-model-spec/1", "yb.base-model-spec/2"):
        raise SystemExit("unexpected plan or spec schema")
    skinned = (spec.get("structure") or {}).get("template_kind") == "armature_skinned"
    if skinned != (spec["schema"] == "yb.base-model-spec/2"):
        raise SystemExit("spec schema and template kind disagree")
    report = {"builder": BUILDER_VERSION, "blender_version": bpy.app.version_string, "removed": {},
              "characters": {}, "environment": [], "warnings": []}
    if len(bpy.data.scenes) != 1:
        raise SystemExit(f"template must have exactly one scene, has {len(bpy.data.scenes)}")
    scene = bpy.data.scenes[0]
    original_objects = list(bpy.data.objects)
    original_collections = list(bpy.data.collections)

    # template parts by actor
    template = {}
    for o in original_objects:
        body = o.get("puppet_body")
        if isinstance(body, str) and o.type == "MESH":
            template.setdefault(str(o.get("WB13_ACTOR")), {})[body] = o
    if skinned:      # the ten source meshes, by the object names the spec was measured from (same for every actor)
        for actor, a_spec in spec["actors"].items():
            for p in PARTS:
                o = bpy.data.objects.get(a_spec["parts"][p]["object"])
                if o is None or o.type != "MESH" or len(o.data.vertices) != a_spec["parts"][p]["vertices"]:
                    raise SystemExit(f"model mesh {a_spec['parts'][p]['object']!r} for {p} not found or changed")
                template.setdefault(actor, {})[p] = o
        report["removed"]["texts"] = sorted(t.name for t in bpy.data.texts)
        report["removed"]["armatures"] = sorted(o.name for o in original_objects if o.type == "ARMATURE")
        if spec["structure"].get("object_frame") != "z_along_bone":
            raise SystemExit("unsupported object frame in the spec")
        # built part objects keep Z along the segment (what the official QC reads as the bone direction):
        # object (x, y, z) = canonical (x, -z, y). PART_FRAME takes object-local coordinates into the canonical frame.
        part_frame = Matrix.Rotation(math.radians(-90.0), 4, "X")
        ref_scale = float(spec["height"]["reference_scale"])
        ref_height = float(spec["height"]["reference_height_m"])
        defaults = spec.get("defaults") or {}
    report["removed"]["template_constraints"] = sorted(
        f"{o.name}:{c.type}" for parts in template.values() for o in parts.values() for c in o.constraints)
    report["removed"]["scene_custom_properties"] = sorted(scene.keys())
    report["removed"]["template_objects"] = len(original_objects)

    # scene settings
    src, sc_plan = plan["source"], plan["scene"]
    scene.name = sc_plan["name"]
    for k in list(scene.keys()):
        del scene[k]
    rd = scene.render
    scene.frame_start, scene.frame_end, scene.frame_step = sc_plan["frame_start"], sc_plan["frame_end"], 1
    rd.fps, rd.fps_base = int(src["blender_fps"]), float(src["blender_fps_base"])
    rd.resolution_x, rd.resolution_y, rd.resolution_percentage = src["width"], src["height"], 100
    rd.pixel_aspect_x, rd.pixel_aspect_y = src["pixel_aspect"]
    if sc_plan["engine"] != "template":
        rd.engine = sc_plan["engine"]
    if skinned:
        # The model file is a character asset, not a scene template: its scene is set to movie output, an absolute
        # output folder and the AgX view. Use what the old template and the reference sample use instead.
        ims = rd.image_settings
        before = {"file_format": ims.file_format, "filepath": rd.filepath,
                  "view_transform": scene.view_settings.view_transform, "look": scene.view_settings.look}
        if hasattr(ims, "media_type"):
            ims.media_type = "IMAGE"
        ims.file_format = "PNG"
        rd.filepath = "//"
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.look = "None"
        report["scene_settings"] = {"replaced": before, "file_format": "PNG", "filepath": "//",
                                    "view_transform": "Standard", "look": "None", "engine": rd.engine,
                                    "world": scene.world.name if scene.world else None}
    render_profile = sc_plan.get("render")
    if render_profile:                       # (v0.7 R7) appearance profile: only the keys the plan gives
        vs = scene.view_settings
        for k in ("view_transform", "look", "exposure", "gamma"):
            if k in render_profile:
                setattr(vs, k, render_profile[k])
        ev = render_profile.get("eevee") or {}
        for k, v in ev.items():
            if hasattr(scene.eevee, k):
                setattr(scene.eevee, k, v)
        if "world" in render_profile:
            wd = render_profile["world"]
            world = bpy.data.worlds.new("YB_World")
            world.use_nodes = True
            bg = next((n for n in world.node_tree.nodes if n.bl_idname == "ShaderNodeBackground"), None)
            if bg is None:
                bg = world.node_tree.nodes.new("ShaderNodeBackground")
                out_n = next(n for n in world.node_tree.nodes if n.bl_idname == "ShaderNodeOutputWorld")
                world.node_tree.links.new(bg.outputs["Background"], out_n.inputs["Surface"])
            bg.inputs["Color"].default_value = (*wd["color"], 1.0)
            bg.inputs["Strength"].default_value = wd["strength"]
            world.color = wd["color"]
            scene.world = world
        report["render_profile"] = {"applied": sorted(render_profile), "view_transform": scene.view_settings.view_transform,
                                    "world": scene.world.name if scene.world else None}
    scene["yb_builder"] = BUILDER_VERSION
    scene["yb_task_id"] = plan["task_id"]

    # collections
    cols = {}
    for name in ("YB_Characters", "YB_Environment", "YB_Camera", "YB_Lights"):
        c = bpy.data.collections.new(name)
        scene.collection.children.link(c)
        cols[name] = c

    # materials
    mats = {}

    def material(name):
        if name not in mats:
            mats[name] = make_material(name, plan["materials"][name])
        return mats[name]

    frames = list(range(sc_plan["frame_start"], sc_plan["frame_end"] + 1))

    # characters
    for ch in plan["characters"]:
        actor = ch["template_actor"]
        parts_src = template.get(actor)
        if not parts_src or any(p not in parts_src for p in PARTS):
            raise SystemExit(f"template actor {actor} not found or incomplete")
        joints = spec["actors"][actor]["joints"]
        standing = spec["actors"][actor]["standing_torso_height"]
        ch_scale = 1.0
        if ch.get("height_m") is not None:
            if not skinned:
                raise SystemExit("height_m needs a base model of settable height")
            ch_scale = float(ch["height_m"]) / ref_height
        if ch_scale != 1.0:
            standing = standing * ch_scale
            joints = {c: {**j, "offset_in_parent": [x * ch_scale for x in j["offset_in_parent"]]} for c, j in joints.items()}
        prefix = ch["prefix"]
        root = bpy.data.objects.new(ch["root"], None)
        root.empty_display_type, root.empty_display_size = "PLAIN_AXES", 0.3
        root.rotation_mode = "XYZ"
        root["yb_character"] = ch["root"]
        if ch.get("label"):
            root["source_label"] = ch["label"]
        cols["YB_Characters"].objects.link(root)
        mat = material(ch["material"]) if ch.get("material") else None
        objs = {}
        markers = []
        marker_faces = {}
        if skinned:
            if mat is None:          # the model's materials are plain grey: use the default colour of the actor
                name = f"yb_character_{actor}"
                if name not in mats:
                    mats[name] = make_material(name, {"color": defaults["character_colors"][actor],
                                                      "roughness": defaults.get("roughness", 1.0)})
                mat = mats[name]
            if not ch["markers"]:
                marker_mat = mat
            elif ch.get("marker_material"):
                marker_mat = material(ch["marker_material"])
            else:
                if "yb_marker" not in mats:
                    mats["yb_marker"] = make_material("yb_marker", {"color": defaults["marker_color"],
                                                                    "roughness": defaults.get("roughness", 1.0)})
                marker_mat = mats["yb_marker"]
        for p in PARTS:
            s = parts_src[p]
            if skinned:
                p_spec = spec["actors"][actor]["parts"][p]
                me = s.data.copy()
                me.transform(part_frame.inverted() @ Matrix.Scale(ref_scale * ch_scale, 4)
                             @ Matrix(p_spec["bake_matrix"]) @ s.matrix_world)
                me.update()
                o = bpy.data.objects.new(f"{prefix}_{QC_ALIAS[p]}", me)   # a new object: no modifiers, no vertex groups
                for i in range(len(me.materials)):                        # in place: clear() would reset face indices
                    me.materials[i] = marker_mat if i == 1 else mat
                if not me.materials:
                    me.materials.append(mat)
                if p_spec.get("marker_faces"):
                    n = sum(1 for poly in me.polygons if poly.material_index == 1)
                    if n != p_spec["marker_faces"]["faces"]:
                        raise SystemExit(f"{p}: {n} marker faces, the spec says {p_spec['marker_faces']['faces']}")
                    marker_faces[p] = n
            else:
                o = s.copy()
                o.data = s.data.copy()
                o.animation_data_clear()
                o.constraints.clear()
                for k in list(o.keys()):
                    del o[k]
            o.name = f"{prefix}_{QC_ALIAS[p]}"
            o.data.name = o.name
            o.parent = root
            o.matrix_parent_inverse.identity()
            o.rotation_mode = "QUATERNION"
            o.scale = (1.0, 1.0, 1.0)
            o.hide_render = o.hide_viewport = False
            o["puppet_body"] = p
            o["yb_character"] = ch["root"]
            if mat is not None and not skinned:
                for i in range(len(o.data.materials)):
                    o.data.materials[i] = mat
                for slot in o.material_slots:
                    slot.material = mat
            cols["YB_Characters"].objects.link(o)
            objs[p] = o
            if ch["markers"] and not skinned:
                for mk in sorted(s.children, key=lambda x: x.name):
                    kind = "head_front" if mk.get("HCM_HEAD_FRONT_MARKER") else "chest_front" if mk.get("HCM_CHEST_FRONT_MARKER") else None
                    if kind is None or mk.type != "MESH":
                        continue
                    m = mk.copy()
                    m.data = mk.data.copy()
                    m.animation_data_clear()
                    m.constraints.clear()
                    keep = {k: mk[k] for k in mk.keys() if k in ("HCM_HEAD_FRONT_MARKER", "HCM_CHEST_FRONT_MARKER", "meaning")}
                    for k in list(m.keys()):
                        del m[k]
                    for k, v in keep.items():
                        m[k] = v
                    m.name = f"{prefix}_{MARKER_NAMES[kind]}"
                    m.data.name = m.name
                    m.parent = o
                    m.matrix_parent_inverse = mk.matrix_parent_inverse.copy()
                    m.hide_render = m.hide_viewport = False
                    m["yb_character"] = ch["root"]
                    cols["YB_Characters"].objects.link(m)
                    markers.append(m.name)
        # animation: root + FK pose baked on every frame
        root_loc = channel(ch["root_keys"], "location")
        root_rot = channel(ch["root_keys"], "rotation_deg")
        part_rot = {p: channel(ch["part_keys"].get(p, []), "rotation_deg") for p in PARTS}
        torso_loc = channel(ch["part_keys"].get("torso", []), "location")
        mode = ch["interpolation"]
        prev_q = {}
        for f in frames:
            root.location = sample(root_loc, f, mode, (0.0, 0.0, 0.0))
            root.rotation_euler = [math.radians(x) for x in sample(root_rot, f, mode, (0.0, 0.0, 0.0))]
            root.keyframe_insert("location", frame=f)
            root.keyframe_insert("rotation_euler", frame=f)
            m = {}
            for p in PARTS:
                r_ = rot(sample(part_rot[p], f, mode, (0.0, 0.0, 0.0)))
                if p == "torso":
                    loc = Matrix.Translation(Vector(sample(torso_loc, f, mode, (0.0, 0.0, standing))))
                    m[p] = loc @ REST_TORSO @ r_
                else:
                    parent = PARENT[p]
                    off = Matrix.Translation(Vector(joints[p]["offset_in_parent"]))
                    rest = REST_LIMB_ON_TORSO if parent == "torso" and p != "head" else Matrix.Identity(4)
                    m[p] = m[parent] @ off @ rest @ r_
                o = objs[p]
                mo = m[p] @ part_frame if skinned else m[p]      # same world geometry, other local axes
                q = mo.to_quaternion()
                if p in prev_q:
                    q.make_compatible(prev_q[p])
                prev_q[p] = q
                o.location = mo.to_translation()
                o.rotation_quaternion = q
                o.keyframe_insert("location", frame=f)
                o.keyframe_insert("rotation_quaternion", frame=f)
        for o in [root, *objs.values()]:
            set_interpolation(o, "LINEAR")
        report["characters"][ch["root"]] = {"template_actor": actor, "parts": {p: objs[p].name for p in PARTS},
                                            "markers": markers, "material": mat.name if mat else
                                            objs["torso"].material_slots[0].material.name}
        if skinned:
            report["characters"][ch["root"]].update({
                "height_m": round(ref_height * ch_scale, 6), "scale": round(ch_scale, 9), "marker_faces": marker_faces,
                "marker_material": marker_mat.name if ch["markers"] else None})

    # environment
    created = {}
    for e in plan["environment"]:
        if e["type"] == "box":
            data = mesh_box(e["name"], e["size"])
        elif e["type"] == "plane":
            data = mesh_plane(e["name"], e["size"])
        elif e["type"] == "cylinder":
            data = mesh_cylinder(e["name"], e["radius"], e["height"], e["segments"])
        elif e["type"] == "sphere":                      # (v0.7 R8)
            data = mesh_sphere(e["name"], e.get("size") or [2.0 * e["radius"]] * 3, e["segments"], e["rings"])
        elif e["type"] == "tapered_box":                 # (v0.7 R8)
            data = mesh_tapered_box(e["name"], e["size"], e["top_scale"])
        elif e["type"] == "empty":
            data = None
        else:
            raise SystemExit(f"unsupported environment type {e['type']}")
        o = bpy.data.objects.new(e["name"], data)
        if data is not None:
            data.materials.append(material(e["material"]))
        o.rotation_mode = "XYZ"
        o.location = e["location"]
        o.rotation_euler = [math.radians(x) for x in e["rotation_deg"]]
        o["scene_spec_kind"] = e["kind"]
        o["yb_environment"] = True
        if e.get("label"):
            o["source_label"] = e["label"]
        if e.get("status"):                              # (v0.7 R8) evidence record travels with the object
            o["yb_status"] = e["status"]
        if e.get("evidence"):
            o["yb_evidence"] = e["evidence"]
        if e.get("tags"):                                # (v0.7 R9) e.g. "interactive,provisional"
            o["yb_tags"] = ",".join(e["tags"])
        cols["YB_Environment"].objects.link(o)
        created[e["name"]] = o
    for e in plan["environment"]:
        if e["parent"]:
            o = created[e["name"]]
            o.parent = created[e["parent"]]
            o.matrix_parent_inverse.identity()
    for e in plan["environment"]:
        o = created[e["name"]]
        for k in e["keys"]:
            o.location = k.get("location", e["location"])
            o.rotation_euler = [math.radians(x) for x in k.get("rotation_deg", e["rotation_deg"])]
            if "location" in k:
                o.keyframe_insert("location", frame=k["frame"])
            if "rotation_deg" in k:
                o.keyframe_insert("rotation_euler", frame=k["frame"])
        if e["keys"]:
            set_interpolation(o, INTERP_BLENDER[e["interpolation"]])
        o.location, o.rotation_euler = e["location"], [math.radians(x) for x in e["rotation_deg"]]
        report["environment"].append({"name": o.name, "type": e["type"], "kind": e["kind"], "keys": len(e["keys"])})

    # camera(s): the plan's one camera, or (v0.7 R3) one camera per shot bound to a timeline marker at the shot's
    # first Blender frame. Blender then switches the active camera on that frame, and the official QC reads the
    # same markers as the cut. A camera's keys lie inside its own shot (validated), so nothing crosses a cut.
    def orient(loc, k):
        if k.get("look_at") is not None:
            d = Vector(k["look_at"]) - Vector(loc)
            if d.length < 1e-9:
                raise SystemExit("camera look_at equals its location")
            return d.to_track_quat("-Z", "Y").to_euler("XYZ")
        return Euler([math.radians(x) for x in k["rotation_deg"]], "XYZ")

    def make_camera(c):
        cd = bpy.data.cameras.new(c["name"])
        cd.lens, cd.sensor_width, cd.sensor_fit = c["lens"], c["sensor_width"], c["sensor_fit"]
        cd.clip_start, cd.clip_end, cd.shift_x, cd.shift_y = c["clip_start"], c["clip_end"], c["shift_x"], c["shift_y"]
        cam = bpy.data.objects.new(c["name"], cd)
        cam.rotation_mode = "XYZ"
        cols["YB_Camera"].objects.link(cam)
        base = {"location": c["location"], "look_at": c["look_at"], "rotation_deg": c["rotation_deg"],
                "lens": c["lens"]}
        cam.location = c["location"]
        cam.rotation_euler = orient(c["location"], base)
        prev = cam.rotation_euler.copy()
        state = dict(base)
        for k in c["keys"]:
            for f in ("location", "lens"):
                if f in k:
                    state[f] = k[f]
            if "look_at" in k:
                state["look_at"] = k["look_at"]
            if "rotation_deg" in k:
                state["rotation_deg"] = k["rotation_deg"]
            cam.location = state["location"]
            e = orient(state["location"], state)
            e.make_compatible(prev)
            prev = e.copy()
            cam.rotation_euler = e
            cam.keyframe_insert("location", frame=k["frame"])
            cam.keyframe_insert("rotation_euler", frame=k["frame"])
            if "lens" in k:
                cd.lens = k["lens"]
                cd.keyframe_insert("lens", frame=k["frame"])
        if c["keys"]:
            set_interpolation(cam, INTERP_BLENDER[c["interpolation"]])
            if cd.animation_data:
                set_interpolation(cd, INTERP_BLENDER[c["interpolation"]])
        return cam

    shots = plan.get("shots") or []
    if shots:
        report["shots"] = []
        for i, sh in enumerate(shots):
            cam = make_camera(sh["camera"])
            mk = scene.timeline_markers.new(f"shot_{sh['id']}", frame=sh["frames"][0])
            mk.camera = cam
            if i == 0:
                scene.camera = cam
            report["shots"].append({"id": sh["id"], "source_frames": sh["source_frames"], "frames": sh["frames"],
                                    "camera": cam.name, "marker": mk.name, "marker_frame": mk.frame})
        # visibility: an object of a shot is hidden (render and viewport) outside its frames. Keys only where the
        # state changes, CONSTANT, the same for the root and every part of a character.
        report["visibility"] = {}
        f0, f1 = sc_plan["frame_start"], sc_plan["frame_end"]
        for v in plan.get("visibility") or []:
            if v["kind"] == "character":
                root = bpy.data.objects[v["object"]]
                targets = [root] + sorted(root.children_recursive, key=lambda o: o.name)
            else:                                     # (v0.7 R8) a group carries its subtree (validated: no member
                top = created[v["object"]]            # of a listed group is listed itself)
                targets = [top] + sorted(top.children_recursive, key=lambda o: o.name)
            changes = {f0: True}                      # frame -> hidden from that frame on
            for a_, b_ in v["frames"]:
                changes[a_] = False
                if b_ + 1 <= f1:
                    changes.setdefault(b_ + 1, True)
            keys = sorted(changes.items())
            for o in targets:
                for f, hidden in keys:
                    o.hide_render = o.hide_viewport = hidden
                    o.keyframe_insert("hide_render", frame=f)
                    o.keyframe_insert("hide_viewport", frame=f)
                set_interpolation(o, "CONSTANT", paths=("hide_render", "hide_viewport"))
                o.hide_render = o.hide_viewport = keys[0][1]
            report["visibility"][v["object"]] = {"kind": v["kind"], "frames": v["frames"],
                                                 "objects": [o.name for o in targets],
                                                 "keys": [[f, bool(h)] for f, h in keys]}
    else:
        scene.camera = make_camera(plan["camera"])

    # lights
    for li in plan["lights"]:
        ld = bpy.data.lights.new(li["name"], li["type"])
        ld.energy = li["energy"]
        ld.color = li["color"]
        lo = bpy.data.objects.new(li["name"], ld)
        lo.location = li["location"]
        lo.rotation_euler = [math.radians(x) for x in li["rotation_deg"]]
        if "angle_deg" in li and hasattr(ld, "angle"):     # (v0.7 R7) sun disc size
            ld.angle = math.radians(li["angle_deg"])
        if "use_shadow" in li:
            ld.use_shadow = li["use_shadow"]
        cols["YB_Lights"].objects.link(lo)

    # remove the template content (originals are no longer needed; geometry was copied)
    for o in original_objects:
        bpy.data.objects.remove(o, do_unlink=True)
    for col in original_collections:
        bpy.data.collections.remove(col)
    if skinned:                      # embedded scripts and notes of the model do not belong in a built scene;
        for t in list(bpy.data.texts):   # its image slots (render result, viewer) are not used by any built material
            bpy.data.texts.remove(t)
        report["removed"]["images"] = sorted(im.name for im in bpy.data.images)
        for im in list(bpy.data.images):
            bpy.data.images.remove(im)
    bpy.data.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    leftovers = sorted(o.name for o in scene.objects if o.name not in {x.name for x in cols["YB_Characters"].objects}
                       | {x.name for c_ in cols.values() for x in c_.objects})
    if leftovers:
        report["warnings"].append(f"objects outside YB collections: {leftovers}")
    scene.frame_set(sc_plan["frame_start"])
    report["save_attempts"] = save(str(out))
    report["objects"] = sorted(o.name for o in scene.objects)
    with open(a["--report"], "x", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1)


main()
