"""Render small camera-facing discs at known world points (v0.7 R5-A projection audit). Read-only on inputs.

    blender -b --factory-startup --disable-autoexec --python render_markers.py -- --cases CASES.json --out DIR

CASES.json: [{"id", "location", "rotation_deg", "lens", "sensor_width", "sensor_height", "sensor_fit", "shift_x",
              "shift_y", "width", "height", "pixel_aspect", "points": [[x, y, z], ...], "radius_px": r}]
For each case a new scene with one camera and one disc per point (radius chosen so that it is about `radius_px`
pixels on screen, facing the camera, emissive white on black, Workbench flat, no colour management) is rendered to
DIR/<id>_<k>.png, one image per point (so discs never overlap), plus DIR/<id>.json with Blender's own
world_to_camera_view of each point and the disc's rendered centroid (source pixel convention). Nothing is saved to a .blend file.
"""
import json
import math
import sys
from pathlib import Path

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Euler, Vector


def args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    return {argv[i]: argv[i + 1] for i in range(0, len(argv) - 1, 2)}


def _centroid(path, w, h, u0, v0, half=12):
    """Intensity-weighted centroid of the rendered disc near (u0, v0), in the pipeline's source convention (pixel i
    spans [i, i + 1), rows from the top). None if nothing was rendered there."""
    img = bpy.data.images.load(str(path))
    img.colorspace_settings.name = "Non-Color"           # the stored values, no transfer curve
    px = img.pixels[:]
    ch = img.channels
    sw = sx = sy = 0.0
    for row in range(max(0, int(v0) - half), min(h, int(v0) + half + 1)):
        brow = h - 1 - row                       # Blender image rows start at the bottom
        for col in range(max(0, int(u0) - half), min(w, int(u0) + half + 1)):
            val = px[(brow * w + col) * ch]
            if val > 0.02:
                sw += val
                sx += val * (col + 0.5)
                sy += val * (row + 0.5)
    bpy.data.images.remove(img)
    return None if sw == 0 else [sx / sw, sy / sw]


def main():
    a = args()
    cases = json.load(open(a["--cases"], encoding="utf-8"))
    out = Path(a["--out"]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    for c in cases:
        sc = bpy.data.scenes.new(f"audit_{c['id']}")
        cd = bpy.data.cameras.new("cam")
        cd.lens, cd.sensor_width = c["lens"], c["sensor_width"]
        cd.sensor_height = c.get("sensor_height", 24.0)
        cd.sensor_fit = c.get("sensor_fit", "AUTO")
        cd.shift_x, cd.shift_y = c.get("shift_x", 0.0), c.get("shift_y", 0.0)
        cd.clip_start, cd.clip_end = 0.01, 1000.0
        cam = bpy.data.objects.new("cam", cd)
        sc.collection.objects.link(cam)
        cam.location = c["location"]
        cam.rotation_euler = Euler([math.radians(x) for x in c["rotation_deg"]], "XYZ")
        sc.camera = cam
        r = sc.render
        r.engine = "BLENDER_WORKBENCH"
        r.resolution_x, r.resolution_y, r.resolution_percentage = c["width"], c["height"], 100
        r.pixel_aspect_x, r.pixel_aspect_y = c.get("pixel_aspect", [1.0, 1.0])
        r.image_settings.file_format = "PNG"
        r.image_settings.color_mode = "BW"
        r.image_settings.color_depth = "16"
        sc.display_settings.display_device = "sRGB"
        sc.view_settings.view_transform = "Standard"
        sh = sc.display.shading
        sh.light = "FLAT"
        sh.color_type = "SINGLE"
        sh.single_color = (1.0, 1.0, 1.0)
        sh.background_type = "VIEWPORT"
        sh.background_color = (0.0, 0.0, 0.0)
        sc.display.render_aa = "32"
        sc.world = bpy.data.worlds.new("w")
        sc.view_layers[0].update()
        cam_eval = cam
        mw = cam.matrix_world.copy()
        fx = c["lens"] / c["sensor_width"] * c["width"]
        views = []
        centroids = []
        for k, p in enumerate(c["points"]):
            v = world_to_camera_view(sc, cam_eval, Vector(p))
            views.append([v.x, v.y, v.z])
            depth = v.z
            rad = c.get("radius_px", 3.0) * depth / fx
            me = bpy.data.meshes.new(f"disc{k}")
            n = 64
            verts = [(rad * math.cos(2 * math.pi * i / n), rad * math.sin(2 * math.pi * i / n), 0.0) for i in range(n)]
            me.from_pydata(verts, [], [list(range(n))])
            ob = bpy.data.objects.new(f"disc{k}", me)
            # face the camera: local +Z towards the camera, same orientation as the camera
            ob.matrix_world = mw.to_3x3().to_4x4()
            ob.location = p
            sc.collection.objects.link(ob)
            for o2 in sc.collection.objects:
                if o2.name.startswith("disc"):
                    o2.hide_render = o2 is not ob
            r.filepath = str(out / f"{c['id']}_{k}.png")
            bpy.ops.render.render(write_still=True, scene=sc.name)
            centroids.append(_centroid(out / f"{c['id']}_{k}.png", c["width"], c["height"], v.x * c["width"],
                                       (1.0 - v.y) * c["height"]))
        json.dump({"id": c["id"], "world_to_camera_view": views, "matrix_world": [list(x) for x in mw],
                   "centroids_px": centroids, "blender": bpy.app.version_string},
                  open(out / f"{c['id']}.json", "w"), indent=1)


main()
