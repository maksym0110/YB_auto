"""(v0.8 R4B) Selected frames of a SAVED scene as Blender has them: transforms, cameras, what the camera sees (body part and depth per grid point)
and, for the frames of --render, the final picture with the scene's own render settings. Run by yb_pipeline.rendercheck; the scene is never saved.

    blender -b --factory-startup --disable-autoexec --python-exit-code 1 SCENE.blend --python render_check.py --
            --out DIR --frames 1,2,40 [--render 1,40] [--cell 16] [--percent 50]

Writes DIR/scene.json and DIR/final_####.png."""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector


def corners(o):
    return [list(o.matrix_world @ Vector(c)) for c in o.bound_box]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--frames", required=True)
    p.add_argument("--render", default="")
    p.add_argument("--cell", type=int, default=16)
    p.add_argument("--percent", type=int, default=50)
    a = p.parse_args(sys.argv[sys.argv.index("--") + 1:])
    sc, out = bpy.context.scene, Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    frames, pictures = [int(f) for f in a.frames.split(",") if f], {int(f) for f in a.render.split(",") if f}
    parts = {o.name: (o["yb_character"], o["puppet_body"]) for o in sc.objects if o.type == "MESH" and o.get("puppet_body") and o.get("yb_character")}
    keep = {o.name: o.hide_viewport for o in sc.objects}
    W, H = sc.render.resolution_x, sc.render.resolution_y
    rep = {"blender": bpy.app.version_string, "file": bpy.data.filepath, "size": [W, H], "fps": [sc.render.fps, sc.render.fps_base], "range": [sc.frame_start, sc.frame_end], "engine": sc.render.engine,
           "objects": sorted(o.name for o in sc.objects), "cell": a.cell, "names": sorted(set(o.name for o in sc.objects)), "frames": [], "seconds": {"data": 0.0, "rays": 0.0, "pictures": 0.0}}
    number = {n: i for i, n in enumerate(rep["names"])}
    for f in frames:
        t = time.perf_counter()
        sc.frame_set(f)
        cam = sc.camera                                             # markers have switched it
        row = {"frame": f, "camera": None, "parts": {}, "hidden": []}
        if cam is None:
            rep["frames"].append(row)
            continue
        row["camera"] = {"name": cam.name, "location": list(cam.matrix_world.translation), "rotation": [list(r) for r in cam.matrix_world.to_3x3()], "lens": cam.data.lens, "sensor_width": cam.data.sensor_width,
                         "sensor_fit": cam.data.sensor_fit, "type": cam.data.type, "shift": [cam.data.shift_x, cam.data.shift_y], "clip": [cam.data.clip_start, cam.data.clip_end]}
        for n, (who, part) in parts.items():
            o = sc.objects[n]
            row["parts"].setdefault(who, {})[part] = {"corners": corners(o), "hide_render": bool(o.hide_render), "scale": [round(v, 5) for v in o.matrix_world.to_scale()]}
        row["hidden"] = sorted(o.name for o in sc.objects if o.type == "MESH" and o.hide_render)
        rep["seconds"]["data"] += time.perf_counter() - t
        t = time.perf_counter()
        for o in sc.objects:                                         # rays meet what the viewport shows: make that what the render shows
            if o.hide_viewport != o.hide_render:
                o.hide_viewport = o.hide_render
        dg = bpy.context.evaluated_depsgraph_get()
        frame = [Vector(v) for v in cam.data.view_frame(scene=sc)]   # upper right, lower right, lower left, upper left, in front of the camera
        m, origin = cam.matrix_world, cam.matrix_world.translation
        x0, x1, y0, y1 = frame[2].x, frame[0].x, frame[2].y, frame[0].y
        fwd = -(m.to_3x3().col[2])
        ids, depth = [], []
        for v in range(a.cell // 2, H, a.cell):
            for u in range(a.cell // 2, W, a.cell):
                q = m @ Vector((x0 + (x1 - x0) * u / W, y1 - (y1 - y0) * v / H, frame[0].z))
                d = (q - origin).normalized()
                hit, loc, _, _, o, _ = sc.ray_cast(dg, origin + d * cam.data.clip_start, d, distance=cam.data.clip_end)
                ids.append(number[o.original.name if o.original else o.name] if hit else -1)
                depth.append(round((loc - origin).dot(fwd), 3) if hit else None)
        row["ids"], row["depth"] = ids, depth
        for n, h in keep.items():
            if n in sc.objects and sc.objects[n].hide_viewport != h:
                sc.objects[n].hide_viewport = h
        rep["seconds"]["rays"] += time.perf_counter() - t
        if f in pictures:
            t = time.perf_counter()
            old = sc.render.filepath, sc.render.resolution_percentage, sc.render.image_settings.file_format
            sc.render.resolution_percentage, sc.render.image_settings.file_format = a.percent, "PNG"
            sc.render.filepath = str(out / f"final_{f:04d}.png")
            bpy.ops.render.render(write_still=True)
            sc.render.filepath, sc.render.resolution_percentage, sc.render.image_settings.file_format = old
            img = bpy.data.images.load(str(out / f"final_{f:04d}.png"))
            w, h = img.size
            img.colorspace_settings.name = "Non-Color"                  # the bytes of the file
            px = np.empty(w * h * 4, np.float32)
            img.pixels.foreach_get(px)
            px = px.reshape(h, w, 4)
            row["rgb"] = [[int(round(255 * float(q))) for q in px[h - 1 - min(h - 1, v * h // H), min(w - 1, u * w // W), :3]] for v in range(a.cell // 2, H, a.cell) for u in range(a.cell // 2, W, a.cell)]
            bpy.data.images.remove(img)
            rep["seconds"]["pictures"] += time.perf_counter() - t
        rep["frames"].append(row)
    rep["parts"] = {n: list(v) for n, v in parts.items()}
    rep["seconds"] = {k: round(v, 2) for k, v in rep["seconds"].items()}
    (out / "scene.json").write_text(json.dumps(rep), encoding="utf-8")
    print("RENDER_CHECK_OK", len(rep["frames"]), math.floor(sum(rep["seconds"].values())))


main()
