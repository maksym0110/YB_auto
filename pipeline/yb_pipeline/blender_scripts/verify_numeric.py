"""Read-only numerical reference from Blender (v0.5 tests and diagnostics).

    blender -b [scene.blend] --factory-startup --python verify_numeric.py -- --cases CASES.json --out OUT.json

CASES.json:
  {"cameras": [{"id", "location", "rotation_deg" | "look_at", "lens", "sensor_width", "sensor_height",
                "sensor_fit", "shift_x", "shift_y", "width", "height", "pixel_aspect", "points": [[x,y,z], ...]}],
   "scene_frames": [blender frames]}   # optional: sample the opened scene's camera and character parts
For each camera case a temporary camera is created in a NEW empty scene (the opened file is never saved), and
bpy_extras.object_utils.world_to_camera_view is evaluated for the points, together with the camera's matrix_world
and rotation_euler. For scene_frames, the opened scene's active camera (matrix_world, lens, view of every character
part origin) and every object with a `yb_character` property are sampled.
"""
import json
import sys

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Euler, Vector
import math


def args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {}
    for i in range(0, len(argv) - 1, 2):
        out[argv[i]] = argv[i + 1]
    return out


def mat(m):
    return [list(r) for r in m]


def main():
    a = args()
    cases = json.load(open(a["--cases"], encoding="utf-8"))
    out = {"blender_version": bpy.app.version_string, "cameras": [], "scene_frames": {}}
    opened = bpy.context.scene
    tmp = bpy.data.scenes.new("yb_verify_tmp")
    for c in cases.get("cameras", []):
        cd = bpy.data.cameras.new("yb_verify_cam")
        cd.lens = c.get("lens", 50.0)
        cd.sensor_width = c.get("sensor_width", 36.0)
        if "sensor_height" in c:
            cd.sensor_height = c["sensor_height"]
        cd.sensor_fit = c.get("sensor_fit", "AUTO")
        cd.shift_x, cd.shift_y = c.get("shift_x", 0.0), c.get("shift_y", 0.0)
        cam = bpy.data.objects.new("yb_verify_cam", cd)
        tmp.collection.objects.link(cam)
        cam.location = c["location"]
        if "look_at" in c:
            d = Vector(c["look_at"]) - Vector(c["location"])
            cam.rotation_euler = d.to_track_quat("-Z", "Y").to_euler("XYZ")
        else:
            cam.rotation_euler = Euler([math.radians(x) for x in c["rotation_deg"]], "XYZ")
        r = tmp.render
        r.resolution_x, r.resolution_y, r.resolution_percentage = c["width"], c["height"], 100
        r.pixel_aspect_x, r.pixel_aspect_y = c.get("pixel_aspect", [1.0, 1.0])
        tmp.camera = cam
        tmp.view_layers[0].update()          # evaluates matrix_world in this (non-active) scene
        if cam.matrix_world.translation != Vector(c["location"]):
            raise SystemExit("camera matrix_world was not evaluated")
        views = [list(world_to_camera_view(tmp, cam, Vector(p))) for p in c["points"]]
        out["cameras"].append({"id": c["id"], "matrix_world": mat(cam.matrix_world),
                               "rotation_euler_deg": [math.degrees(x) for x in cam.rotation_euler],
                               "sensor_height": cd.sensor_height, "views": views})
        bpy.data.objects.remove(cam)
        bpy.data.cameras.remove(cd)
    frames = cases.get("scene_frames", [])
    if frames:
        sc = opened
        chars = [o for o in sc.objects if "yb_character" in o.keys() and o.type == "MESH"]
        for f in frames:
            sc.frame_set(f)
            cam = sc.camera
            entry = {"camera": None, "parts": {}}
            if cam is not None:
                entry["camera"] = {"matrix_world": mat(cam.matrix_world), "lens": cam.data.lens,
                                   "rotation_euler_deg": [math.degrees(x) for x in cam.rotation_euler]}
            for o in chars:
                p = o.matrix_world.translation
                entry["parts"][o.name] = {"matrix_world": mat(o.matrix_world),
                                          "view": list(world_to_camera_view(sc, cam, p)) if cam else None}
            out["scene_frames"][str(f)] = entry
    with open(a["--out"], "w", encoding="utf-8") as fh:
        json.dump(out, fh)


main()
