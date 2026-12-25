"""White-model frame render, run inside Blender on a staging COPY of the working .blend (never saves it).

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 COPY.blend --python render_frames.py --
            --out FRAMES_DIR --info info.json [--scene NAME] [--threads N]

Mirrors the packing kit's own render (white-model-reference-pack/scripts/blender_ops.py `render`): the scene's own
render settings, PNG frames named frame-####.png over the scene's frame range. The only setting changed is the output
path/format (and the thread count when given). Before rendering it writes the settings it is about to use to
--info (exclusive create), so the provenance manifest records what was actually rendered.
"""
import argparse
import json
import sys
from pathlib import Path

import bpy


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--info", required=True)
    p.add_argument("--scene")
    p.add_argument("--threads", type=int, default=0)
    a = p.parse_args(sys.argv[sys.argv.index("--") + 1:])
    if a.scene:
        if a.scene not in bpy.data.scenes:
            raise SystemExit(f"scene not found: {a.scene}")
        scene = bpy.data.scenes[a.scene]
    elif len(bpy.data.scenes) == 1:
        scene = bpy.data.scenes[0]
    else:
        raise SystemExit("the .blend has several scenes; configure [render] scene")
    if scene.camera is None:
        raise SystemExit("the scene has no camera")
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    r = scene.render
    if a.threads > 0:
        r.threads_mode = "FIXED"
        r.threads = a.threads
    r.image_settings.file_format = "PNG"
    r.filepath = str(out / "frame-")
    info = {"blender_version": bpy.app.version_string, "scene": scene.name, "engine": r.engine,
            "resolution": [r.resolution_x, r.resolution_y, r.resolution_percentage],
            "output_size": [round(r.resolution_x * r.resolution_percentage / 100),
                            round(r.resolution_y * r.resolution_percentage / 100)],
            "pixel_aspect": [r.pixel_aspect_x, r.pixel_aspect_y], "fps": r.fps, "fps_base": r.fps_base,
            "frame_start": scene.frame_start, "frame_end": scene.frame_end, "frame_step": scene.frame_step,
            "camera": scene.camera.name, "threads_mode": r.threads_mode, "threads": r.threads,
            "color_mode": r.image_settings.color_mode, "color_depth": r.image_settings.color_depth,
            "view_transform": scene.view_settings.view_transform, "film_transparent": r.film_transparent,
            "use_stamp": r.use_stamp, "filepath": r.filepath}
    with open(a.info, "x", encoding="utf-8") as fh:
        json.dump(info, fh, ensure_ascii=False, indent=1)
    bpy.ops.render.render(animation=True, scene=scene.name)


main()
