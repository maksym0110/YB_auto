"""Build one self-contained, versioned reconstructor from the preserved reader.

The reference codec is retained verbatim for old packages.  Hooks are checked
exactly once, so a change to the reference cannot silently drop an extension.
"""
from pathlib import Path
import hashlib
import types

HERE = Path(__file__).resolve().parent
CODEC_VERSION = 2


def source():
    base = (HERE / 'scene_codec.py').read_text(encoding='utf-8')
    feature = (HERE / 'scene_features.py').read_text(encoding='utf-8')
    marker = "if __name__ == '__main__':"
    body, sep, main = base.rpartition(marker)
    if not sep:
        raise ValueError('恢复器入口缺失，不能生成不完整的恢复脚本')
    hooks = [
        ("    bad = audit()\n    if bad:", "    D.update(feature_export())\n    bad = audit()\n    if bad:"),
        ("    bad = []\n    for m in list(bpy.data.materials):", "    bad = []\n    feature_allocate(D, out)\n    for m in list(bpy.data.materials):"),
        ("        elif d['edges']:", "        if d['edges']:"),
        ("'edges': ed if not me.polygons else []", "'edges': ed"),
        ("[round(x, 6) for x in v]", "v"),
        ("round(g.weight, 6)", "g.weight"),
        ("'ARMATURE': bpy.data.armatures}\n    obs = {}", "'ARMATURE': bpy.data.armatures, 'CURVE': bpy.data.curves, 'FONT': bpy.data.curves}\n    obs = {}"),
        ("    for d in D['objects']:                     # armatures:", "    feature_meshes_and_keys(D, obs)\n    for d in D['objects']:                     # armatures:"),
        ("    sc.frame_set(sc.frame_start)\n    bpy.ops.wm.save_as_mainfile", "    feature_finish(D, obs)\n    sc.frame_set(sc.frame_start)\n    bpy.ops.wm.save_as_mainfile"),
    ]
    for old, new in hooks:
        if body.count(old) != 1:
            raise ValueError('恢复器与扩展版本不匹配：' + old[:65])
        body = body.replace(old, new, 1)
    return (body + '\n# ---- Versioned scene features; no installed module required ----\n'
            + feature + '\nfeature_install(globals())\n\n' + marker + main)


def write_reconstructor(path):
    content = source().encode('utf-8')
    Path(path).write_bytes(content)
    return {'version': CODEC_VERSION, 'sha256': hashlib.sha256(content).hexdigest()}


def runtime_codec():
    module = types.ModuleType('bingzi_scene_codec_v2')
    module.__file__ = str(HERE / 'reconstruct.py')
    exec(compile(source(), module.__file__, 'exec'), module.__dict__)
    return module
