"""在 Blender 里经交付相机渲染每个角色的遮罩，供对齐 IoU 使用。

甲方的对齐判据：每个人经交付相机渲染、场景自己的物体挡在前面，与原片里的人比 IoU。
所以这里渲染整个场景：角色各涂一种纯色，布景一律涂黑照常遮挡，背景透明。
Workbench 引擎、平光、按物体着色、关抗锯齿，渲出来的颜色就是精确的调色板颜色，按颜色反查角色。

这个文件在 Blender 的解释器里跑，不能 import 本仓库的任何东西。

用法（由 align.py 调起，不手动跑）：
    blender -b <主工程.blend> -P blender_masks.py -- <参数.json> <输出.npz>
参数：{"frames": [场景帧], "width": 渲染宽度, "characters": {角色根: {"rig": 骨架对象名或 null, "meshes": [角色网格名]}}}
输出：frames (N,)、masks (N,H,W) uint8（0 背景，1..K 角色，255 布景）、roots（与 1..K 对应的角色根）
"""

import json
import os
import sys
import tempfile

import bpy
import numpy as np

OCCLUDER = 255
LEVELS = (0.0, 0.5, 1.0)


def _argv() -> list[str]:
    return sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def _palette(n: int) -> list[tuple[float, float, float]]:
    """n 种互不相同的纯色（线性值），不含黑色——黑色留给布景。"""
    colors = [(r, g, b) for r in LEVELS for g in LEVELS for b in LEVELS if (r, g, b) != (0.0, 0.0, 0.0)]
    colors.sort(key=lambda c: (-sum(x in (0.0, 1.0) for x in c), c))      # 先用 0/1 组成的高对比色
    if n > len(colors):
        raise SystemExit(f"角色太多（{n}），调色板只有 {len(colors)} 色")
    return colors[:n]


def _to_srgb(x: float) -> float:
    return 12.92 * x if x <= 0.0031308 else 1.055 * x ** (1 / 2.4) - 0.055


def _members(root_name: str, rig_name: str | None, meshes: list[str]) -> set[str]:
    """角色根、骨架、角色网格以及它们的全部后代，加上挂着指向这根骨架的 ARMATURE 修改器的蒙皮网格。

    角色根可能是按网格名前缀归出来的（Char_01_Body 这类网格没有共同的父空物体），.blend 里没有这个对象，
    只能靠调用方给出的角色网格认人。
    """
    out = set()
    for name in filter(None, (root_name, rig_name, *meshes)):
        obj = bpy.data.objects.get(name)
        if obj is None:
            continue
        out.add(obj.name)
        out.update(o.name for o in obj.children_recursive)
    rig = bpy.data.objects.get(rig_name) if rig_name else None
    if rig is not None:
        out.update(o.name for o in bpy.data.objects
                   if o.type == "MESH" and any(m.type == "ARMATURE" and m.object == rig for m in o.modifiers))
    return out


def _setup(scene, width: int) -> None:
    scene.render.engine = "BLENDER_WORKBENCH"
    shading = scene.display.shading
    shading.light = "FLAT"
    shading.color_type = "OBJECT"
    for attr in ("show_shadows", "show_cavity", "show_object_outline", "show_specular_highlight",
                 "show_xray", "use_dof", "show_backface_culling"):
        if hasattr(shading, attr):
            setattr(shading, attr, False)
    scene.display.render_aa = "OFF"
    scene.render.film_transparent = True
    scene.render.use_border = False
    scene.render.use_compositing = False
    scene.render.use_sequencer = False
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    scene.display_settings.display_device = "sRGB"
    image = scene.render.image_settings
    if hasattr(image, "media_type"):        # Blender 5 起，输出存成视频的工程得先切回图片才有 PNG 可选
        image.media_type = "IMAGE"
    image.file_format = "PNG"
    image.color_mode = "RGBA"
    image.color_depth = "8"
    scene.render.resolution_percentage = max(1, min(100, round(100 * width / scene.render.resolution_x)))


def _camera_at(scene, frame: int):
    """Blender 的规则：取帧号不大于当前帧的最后一个绑相机标记，之前没有就取最早的；都没有用场景相机。"""
    bound = sorted(((m.frame, m.camera) for m in scene.timeline_markers if m.camera), key=lambda x: x[0])
    if not bound:
        return scene.camera
    cam = bound[0][1]
    for f, c in bound:
        if f <= frame:
            cam = c
    return cam


def render(spec: dict, out_path: str) -> None:
    scene = bpy.context.scene
    _setup(scene, int(spec.get("width") or 640))
    roots = list(spec["characters"])
    colors = _palette(len(roots))
    owner = {}
    for k, root in enumerate(roots, 1):
        info = spec["characters"][root]
        for name in _members(root, info.get("rig"), info.get("meshes") or []):
            owner.setdefault(name, k)
    for obj in bpy.data.objects:
        k = owner.get(obj.name)
        rgb = colors[k - 1] if k else (0.0, 0.0, 0.0)
        obj.color = (*rgb, 1.0)

    want = np.array([[_to_srgb(c) for c in rgb] for rgb in colors]) * 255.0
    tmp = tempfile.mkdtemp(prefix="qc_masks_")
    frames, masks = [], []
    for f in spec["frames"]:
        scene.frame_set(int(f))
        cam = _camera_at(scene, int(f))
        if cam is None:
            continue
        scene.camera = cam
        path = os.path.join(tmp, f"{int(f):06d}.png")
        scene.render.filepath = path
        bpy.ops.render.render(write_still=True)
        img = bpy.data.images.load(path)
        w, h = img.size
        px = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, 4)[::-1]
        bpy.data.images.remove(img)
        os.remove(path)
        rgb, alpha = px[..., :3] * 255.0, px[..., 3]
        ids = np.zeros((h, w), np.uint8)
        solid = alpha > 0.5
        if len(want):
            d = ((rgb[:, :, None, :] - want[None, None]) ** 2).sum(-1)      # (H,W,K)
            near = d.argmin(-1)
            colored = solid & (d.min(-1) < 40.0 ** 2)
            ids[colored] = (near[colored] + 1).astype(np.uint8)
            ids[solid & ~colored] = OCCLUDER
        else:
            ids[solid] = OCCLUDER
        frames.append(int(f))
        masks.append(ids)
    os.rmdir(tmp)
    np.savez_compressed(out_path, frames=np.array(frames, np.int32),
                        masks=np.stack(masks) if masks else np.zeros((0, 1, 1), np.uint8),
                        roots=np.array(roots))
    print(f"QC_MASKS_OK frames={len(frames)} characters={len(roots)}", flush=True)


def main() -> None:
    args = _argv()
    if len(args) < 2:
        raise SystemExit("用法: -- 参数.json 输出.npz")
    with open(args[0], encoding="utf-8") as fh:
        spec = json.load(fh)
    render(spec, args[1])


if __name__ == "__main__":
    main()
