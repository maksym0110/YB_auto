"""在 Blender 里逐帧采样骨骼角色，供几何层使用。

骨骼绑定的角色，肢体最终落在哪儿是 IK 解算和整条约束链算出来的结果。
scene.json 里只有控制骨的关键帧——实测一条 Rigify 角色 706 根骨、533 条约束，
而动画只打在 8 根控制骨上，160 根形变骨里 144 根靠约束推导。
这种数据在 Python 里近似求值只会得到错的位置，而悬浮、脚滑这些判据对位置极敏感，
算错比不算更糟。所以这一步放回 Blender：打开主工程，逐帧读求值后的骨骼与形变网格。

这个文件在 Blender 的解释器里跑，不能 import 本仓库的任何东西，
骨名到语义部件的对应关系由外面算好、以 JSON 传进来。

用法（由 geom.py 调起，不手动跑）：
    blender -b <主工程.blend> -P blender_probe.py -- <骨段映射.json> <输出.json> [采样点数]
"""

import json
import sys

import bpy

DEFAULT_POINTS = 160          # 每帧从形变网格上取多少个点做穿模判定


def _argv() -> list[str]:
    return sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def _sample_indices(total: int, want: int) -> list[int]:
    """等距取点。顶点顺序与网格拓扑相关，等距比随机更稳定可复现。"""
    if total <= want:
        return list(range(total))
    step = total / want
    return [min(total - 1, int(i * step)) for i in range(want)]


def _evaluated_mesh(depsgraph, obj):
    """求值后的网格——带上骨骼形变和修改器的结果，不是静止的原始网格。"""
    try:
        return obj.evaluated_get(depsgraph).to_mesh()
    except RuntimeError:
        return None


def probe(mapping: dict, out_path: str, points: int) -> dict:
    scene = bpy.context.scene
    start, end = scene.frame_start, scene.frame_end
    depsgraph = bpy.context.evaluated_depsgraph_get()

    # mapping: {角色根: {"rig": 骨架对象名, "bones": {部件: [起点骨, 终点骨]}}}。
    # 键是角色根（常是空物体），真正的骨架另在 rig 字段，骨架对象才有 pose。
    rigs, parts_of = {}, {}
    for root, entry in mapping.items():
        parts_of[root] = entry.get("bones") or {}
        obj = bpy.data.objects.get(entry.get("rig")) if entry.get("rig") else None
        rigs[root] = obj if (obj is not None and getattr(obj, "pose", None)) else None

    bodies = {}
    for root, rig in rigs.items():
        if rig is None:
            bodies[root] = []
            continue
        # 角色身体网格有两种绑法，都要收：
        #   1) 蒙皮网格：挂着 ARMATURE 修改器指向这根骨架
        #   2) 挂点式：各部件网格挂在骨架下的 *_mount 空物体上（骨架的 MESH 后代）
        skinned = [o for o in bpy.data.objects
                   if o.type == "MESH"
                   and any(m.type == "ARMATURE" and m.object == rig
                           for m in o.modifiers)]
        mounted, stack = [], list(rig.children)
        while stack:
            o = stack.pop()
            stack.extend(o.children)
            if o.type == "MESH":
                mounted.append(o)
        seen, merged = set(), []
        for o in skinned + mounted:
            if o.name not in seen:
                seen.add(o.name)
                merged.append(o)
        bodies[root] = merged

    result = {
        "frames": list(range(start, end + 1)),
        "fps": scene.render.fps / (scene.render.fps_base or 1.0),
        "segments": {root: {part: {"head": [], "tail": []} for part in parts_of[root]}
                     for root in mapping},
        "body_low": {root: [] for root in mapping},
        "body_points": {root: [] for root in mapping},
        "missing_rigs": [root for root, rig in rigs.items() if rig is None],
    }

    cached_indices: dict[str, list[list[int]]] = {}
    for frame in result["frames"]:
        scene.frame_set(frame)
        depsgraph = bpy.context.evaluated_depsgraph_get()

        for root in mapping:
            rig = rigs.get(root)
            if rig is None:
                continue
            pose, world = rig.pose, rig.matrix_world
            for part, (head_bone, tail_bone) in parts_of[root].items():
                a, b = pose.bones.get(head_bone), pose.bones.get(tail_bone)
                if a is None or b is None:
                    continue
                slot = result["segments"][root][part]
                slot["head"].append(list(world @ a.head))
                slot["tail"].append(list(world @ b.tail))

            lowest, sampled = None, []
            for i, body in enumerate(bodies.get(root) or []):
                mesh = _evaluated_mesh(depsgraph, body)
                if mesh is None:
                    continue
                matrix = body.evaluated_get(depsgraph).matrix_world
                coords = [matrix @ v.co for v in mesh.vertices]
                if coords:
                    low = min(coords, key=lambda c: c.z)
                    if lowest is None or low.z < lowest.z:
                        lowest = low
                    key = f"{root}:{i}"
                    if key not in cached_indices:
                        cached_indices[key] = _sample_indices(len(coords), points)
                    sampled += [list(coords[j]) for j in cached_indices[key]]
                body.evaluated_get(depsgraph).to_mesh_clear()
            result["body_low"][root].append(list(lowest) if lowest else None)
            result["body_points"][root].append(sampled)

    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(result, fh)
    print(f"QC_PROBE_OK frames={len(result['frames'])} rigs={len(mapping)}", flush=True)
    return result


def main() -> None:
    args = _argv()
    if len(args) < 2:
        raise SystemExit("用法: -- 骨段映射.json 输出.json [采样点数]")
    with open(args[0], encoding="utf-8") as fh:
        mapping = json.load(fh)
    probe(mapping, args[1], int(args[2]) if len(args) > 2 else DEFAULT_POINTS)


if __name__ == "__main__":
    main()
