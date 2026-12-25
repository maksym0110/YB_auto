"""Native packaging operations using the paired, versioned scene codec."""
import argparse
import json
from pathlib import Path
import sys
import bpy
sys.path.insert(0, str(Path(__file__).resolve().parent))
from codec_bundle import runtime_codec


def codec():
    return runtime_codec()


def inspect(scene):
    r = scene.render
    c = codec()
    return {'blender_version': bpy.app.version_string, 'scene': scene.name,
            'scene_count': len(bpy.data.scenes),
            'scenes': [{'name': s.name, 'meshes': sum(o.type == 'MESH' and bool(o.data.polygons) for o in s.objects)} for s in bpy.data.scenes],
            'objects': len(scene.objects),
            'mesh_objects': sum(o.type == 'MESH' and bool(o.data.polygons) for o in scene.objects),
            'polygons': sum(len(o.data.polygons) for o in scene.objects if o.type == 'MESH'),
            'armatures': sum(o.type == 'ARMATURE' for o in scene.objects),
            'camera': scene.camera.name if scene.camera else None,
            'frame_start': scene.frame_start, 'frame_end': scene.frame_end,
            'frames': scene.frame_end-scene.frame_start+1,
            'fps': r.fps, 'fps_base': r.fps_base,
            'resolution': [round(r.resolution_x*r.resolution_percentage/100), round(r.resolution_y*r.resolution_percentage/100)],
            'pixel_aspect': [r.pixel_aspect_x, r.pixel_aspect_y],
            'animated_controls': [{'object': o.name, 'channels': len(c.fcurves_of(o)),
                                   'paths': sorted({f.data_path for f in c.fcurves_of(o)})}
                                  for o in scene.objects if c.fcurves_of(o)],
            'reconstruction_adapters_needed': c.audit()}


def main():
    args = sys.argv[sys.argv.index('--')+1:]
    p = argparse.ArgumentParser()
    p.add_argument('command', choices=['inspect','export','render'])
    p.add_argument('--out', required=True)
    p.add_argument('--scene')
    a = p.parse_args(args)
    if a.scene:
        selected = bpy.data.scenes.get(a.scene)
        if selected is None:
            raise ValueError('找不到指定场景：'+a.scene)
        bpy.context.window.scene = selected
    scene = bpy.context.scene
    if a.command == 'inspect':
        with Path(a.out).open('x',encoding='utf-8') as f:
            json.dump(inspect(scene),f,ensure_ascii=False,allow_nan=False,indent=2)
    elif a.command == 'export':
        codec().export(a.out)
    else:
        if not scene.camera:
            raise ValueError('当前场景没有摄影机，无法生成白模视频')
        out = Path(a.out).resolve()
        out.mkdir(parents=True,exist_ok=True)
        scene.render.threads_mode='FIXED'
        scene.render.threads=1
        scene.render.image_settings.file_format='PNG'
        scene.render.filepath=str(out/'frame-')
        bpy.ops.render.render(animation=True)


if __name__ == '__main__':
    main()
