"""(v0.6) Diagnostic renders of a reconstruction candidate, run inside Blender on a STAGING scene built from the
candidate's plan (never a working or submitted scene; the file is not saved).

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 SCENE.blend --python render_diag.py --
            --out DIR --frames 1,5,9 --roots P01_root,P02_root [--percent 50] [--info info.json]
            [--shaded-frames 1,9] [--markers markers.json] [--shaded-materials]

For every requested Blender frame it writes two Workbench images:
  shaded-####.png   studio-lit solid white model (what the reconstruction looks like from the scene camera)
  ids-####.png      flat, unlit, no anti-aliasing: every character in its own exact colour, environment objects grey,
                    background black. Occlusion between characters and by environment objects is resolved by the
                    renderer, so the per-character colour region is the VISIBLE rendered silhouette.
The colour of each root is written to --info. Measurements are made by the panel worker, not here.

(v0.7 R1) Three options for the benchmark, all off by default:
  --shaded-frames   write the shaded image only for these Blender frames (the ID image is written for all);
  --shaded-materials  the shaded image shows the scene's own materials (body colour, band faces, plan materials)
                    instead of one white;
  --markers FILE    JSON {object name: "eye" | "chest"}: also write markers-####.png, flat and unlit, in which the
                    faces of that object's SECOND material slot have the marker colour of their kind and everything
                    else is black. Occlusion is resolved by the renderer, so a coloured pixel is a visible band
                    pixel. The staging scene's materials are replaced for this; the file is never saved.
"""
import argparse
import json
import sys
from pathlib import Path

import bpy

# (v0.7 R4) The ID image is written through the Standard view transform (sRGB), so the object colour is given as the
# linear value of an exact 8-bit grey: every environment pixel is then ENV_GREY_8BIT, the value the info file
# reports. (Before, linear 0.5 was reported as 128 while the pixels were 187 and 188, on the rounding edge.)
ENV_GREY_8BIT = 188
ENV_GREY = (((ENV_GREY_8BIT / 255.0 + 0.055) / 1.055) ** 2.4,) * 3
MARKER_COLOURS = {"eye": (1.0, 1.0, 0.0), "chest": (0.0, 1.0, 1.0)}     # 0/1 channels survive the view transform


def id_colour(i):
    # exact 8-bit values survive the Standard view transform; spaced so they are distinguishable at a glance
    table = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 1.0, 0.0), (1.0, 0.0, 1.0), (0.0, 1.0, 1.0)]
    return table[i % len(table)]


def top(o):
    while o.parent is not None:
        o = o.parent
    return o


def set_materials(o, mats):
    for slot, m in zip(o.material_slots, mats):
        slot.material = m


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--frames", required=True)
    p.add_argument("--roots", required=True)
    p.add_argument("--percent", type=int, default=100)
    p.add_argument("--info", required=True)
    p.add_argument("--shaded-frames")
    p.add_argument("--markers")
    p.add_argument("--shaded-materials", action="store_true")
    a = p.parse_args(sys.argv[sys.argv.index("--") + 1:])
    scene = bpy.context.scene
    if scene.camera is None:
        raise SystemExit("the scene has no camera")
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    roots = [r for r in a.roots.split(",") if r]
    frames = [int(f) for f in a.frames.split(",") if f]
    shaded_frames = None if a.shaded_frames is None else {int(f) for f in a.shaded_frames.split(",") if f}
    marker_kinds = json.loads(Path(a.markers).read_text(encoding="utf-8")) if a.markers else None
    colours = {r: id_colour(i) for i, r in enumerate(roots)}
    members = {}
    for o in scene.objects:
        if o.type != "MESH":
            continue
        t = top(o).name
        members[o.name] = t if t in colours else None
    r = scene.render
    r.engine = "BLENDER_WORKBENCH"
    r.resolution_percentage = max(1, min(100, a.percent))
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGB"
    r.film_transparent = False
    r.use_stamp = False
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    try:
        r.dither_intensity = 0.0
    except AttributeError:
        pass
    world = scene.world
    sh = scene.display.shading
    info = {"blender_version": bpy.app.version_string, "frames": frames, "percent": r.resolution_percentage,
            "size": [round(r.resolution_x * r.resolution_percentage / 100),
                     round(r.resolution_y * r.resolution_percentage / 100)],
            "colours": {k: [round(c * 255) for c in v] for k, v in colours.items()},
            "environment_grey": [ENV_GREY_8BIT] * 3,
            "members": members, "written": [], "cameras": {}, "hidden_roots": {}}
    original = {}       # object name -> its own slot materials, put back for a shaded image with materials
    flat_slots = {}     # object name -> the flat marker-image materials
    if marker_kinds is not None:
        # Flat display materials for the marker image. The ID image never reads materials (object colour); the shaded
        # image reads them only with --shaded-materials, and then the scene's own materials are put back for it.
        missing = sorted(n for n in marker_kinds if n not in scene.objects)
        if missing:
            raise SystemExit(f"marker objects not in the scene: {missing}")
        flat = {}
        for kind, c in {"black": (0.0, 0.0, 0.0), **MARKER_COLOURS}.items():
            m = bpy.data.materials.new(f"yb_bench_{kind}")
            m.diffuse_color = (c[0], c[1], c[2], 1.0)
            flat[kind] = m
        marked = {}
        for o in scene.objects:
            if o.type != "MESH":
                continue
            kind = marker_kinds.get(o.name)
            if not o.material_slots:
                o.data.materials.append(None)
            original[o.name] = [slot.material for slot in o.material_slots]
            flat_slots[o.name] = [flat[kind] if (kind and i == 1) else flat["black"]
                                  for i in range(len(o.material_slots))]
            set_materials(o, flat_slots[o.name])
            if kind:
                marked[o.name] = {"kind": kind, "slots": len(o.material_slots),
                                  "faces": sum(1 for poly in o.data.polygons if poly.material_index == 1)}
        info["markers"] = {"colours": {k: [round(c * 255) for c in v] for k, v in MARKER_COLOURS.items()},
                           "objects": marked}
    for f in frames:
        scene.frame_set(f)
        # (v0.7 R3) the camera Blender renders this frame with (camera-bound markers switch it) and the characters
        # that are hidden on it (shot visibility): both are facts of the scene, recorded for the measurements
        info["cameras"][str(f)] = scene.camera.name if scene.camera else None
        info["hidden_roots"][str(f)] = sorted({members[o.name] for o in scene.objects
                                               if o.type == "MESH" and members.get(o.name) and o.hide_render})
        sh.show_cavity = False
        sh.show_object_outline = False
        sh.show_shadows = False
        if shaded_frames is None or f in shaded_frames:
            scene.display.render_aa = "8"
            sh.light = "STUDIO"
            if a.shaded_materials:
                # the figure as built: body colour and band faces, the set in its plan materials
                sh.color_type = "MATERIAL"
                for name, mats in original.items():
                    set_materials(scene.objects[name], mats)
            else:
                sh.color_type = "SINGLE"
                sh.single_color = (0.92, 0.92, 0.92)
            if world is not None:
                world.color = (0.05, 0.05, 0.05)
            r.filepath = str(out / f"shaded-{f:04d}.png")
            bpy.ops.render.render(write_still=True)
            info["written"].append(r.filepath)
            if a.shaded_materials:
                for name, mats in flat_slots.items():
                    set_materials(scene.objects[name], mats)
        # ids
        scene.display.render_aa = "OFF"
        sh.light = "FLAT"
        sh.color_type = "OBJECT"
        if world is not None:
            world.color = (0.0, 0.0, 0.0)
        for o in scene.objects:
            if o.type == "MESH":
                root = members.get(o.name)
                c = colours[root] if root else ENV_GREY
                o.color = (c[0], c[1], c[2], 1.0)
        r.filepath = str(out / f"ids-{f:04d}.png")
        bpy.ops.render.render(write_still=True)
        info["written"].append(r.filepath)
        if marker_kinds is not None:
            sh.color_type = "MATERIAL"
            r.filepath = str(out / f"markers-{f:04d}.png")
            bpy.ops.render.render(write_still=True)
            info["written"].append(r.filepath)
    with open(a.info, "x", encoding="utf-8") as fh:
        json.dump(info, fh, ensure_ascii=False, indent=1)


main()
