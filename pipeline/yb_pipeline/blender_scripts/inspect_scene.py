"""Read-only scene inspection, run inside Blender (never saves the .blend).

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 FILE.blend --python inspect_scene.py --
            --out info.json [--scene NAME]

Writes one JSON file (exclusive create): Blender version, every scene, and for the selected scene the settings the
white-model render depends on, plus external file references and whether they resolve.
"""
import argparse
import json
import os
import sys

import bpy


def ext_refs():
    refs = []
    groups = (("image", [i for i in bpy.data.images if i.source in {"FILE", "SEQUENCE", "MOVIE", "TILED"}]),
              ("library", bpy.data.libraries), ("sound", bpy.data.sounds), ("movieclip", bpy.data.movieclips),
              ("font", [f for f in bpy.data.fonts if f.filepath != "<builtin>"]), ("cachefile", bpy.data.cache_files),
              ("volume", bpy.data.volumes))
    for kind, items in groups:
        for it in items:
            path = getattr(it, "filepath", "") or ""
            packed = bool(getattr(it, "packed_file", None))
            absolute = bpy.path.abspath(path) if path else ""
            refs.append({"kind": kind, "name": it.name, "path": path, "packed": packed,
                         "exists": bool(absolute) and os.path.exists(absolute)})
    return refs


def scene_info(scene):
    r = scene.render
    cam = scene.camera
    return {
        "name": scene.name,
        "engine": r.engine,
        "resolution_x": r.resolution_x, "resolution_y": r.resolution_y,
        "resolution_percentage": r.resolution_percentage,
        "output_size": [round(r.resolution_x * r.resolution_percentage / 100),
                        round(r.resolution_y * r.resolution_percentage / 100)],
        "pixel_aspect": [r.pixel_aspect_x, r.pixel_aspect_y],
        "fps": r.fps, "fps_base": r.fps_base,
        "frame_start": scene.frame_start, "frame_end": scene.frame_end, "frame_step": scene.frame_step,
        "frames": scene.frame_end - scene.frame_start + 1,
        "camera": cam.name if cam else None,
        "camera_type": cam.type if cam else None,
        "use_stamp": r.use_stamp,
        "film_transparent": r.film_transparent,
        "view_transform": scene.view_settings.view_transform,
        "objects": len(scene.objects),
        "object_types": {t: sum(1 for o in scene.objects if o.type == t) for t in sorted({o.type for o in scene.objects})},
        "root_objects": sorted(o.name for o in scene.objects if o.parent is None),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--scene")
    a = p.parse_args(sys.argv[sys.argv.index("--") + 1:])
    if a.scene and a.scene not in bpy.data.scenes:
        raise SystemExit(f"scene not found: {a.scene}")
    selected = bpy.data.scenes[a.scene] if a.scene else (bpy.data.scenes[0] if len(bpy.data.scenes) == 1 else None)
    refs = ext_refs()
    data = {
        "blender_version": bpy.app.version_string,
        "file_version": list(bpy.data.version),
        "filepath": bpy.data.filepath,
        "scenes": [s.name for s in bpy.data.scenes],
        "selected_scene": selected.name if selected else None,
        "scene": scene_info(selected) if selected else None,
        "texts": [t.name for t in bpy.data.texts],
        "external_refs": refs,
        "missing_refs": [r for r in refs if r["path"] and not r["exists"] and not r["packed"]],
    }
    with open(a.out, "x", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=1)


main()
