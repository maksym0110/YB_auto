"""交付包声明：场景相机、演员关联、场景帧与画面到原片的映射。

甲方的自动检查是拿交付的三维场景去对原片：先用场景相机渲染，再按演员关联把场景里的角色
对到画面里的人，按声明的帧率、帧映射、裁切与补边把场景帧和画面对齐。这三样缺一样，检查就跑不起来，
所以都按否决项算。这些都是声明层面的东西，与画面和几何质量无关，补上就能过。

meta.json 要看原文：probe 会拿 scene.json 的值补齐缺的声明，那是为了核对一致性，不能算作写明了。
"""

import json
from pathlib import Path

from . import config, scenedoc


def check(clip_dir: Path, scene, characters: dict, footage_res: tuple | None,
          padding: dict | None = None) -> list[dict]:
    """padding 是原片两侧对称黑边的合计厚度 {"x": 左右, "y": 上下}（原片像素，effres 算的）。"""
    try:
        meta = json.loads((clip_dir / config.P_META).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        meta = {}                                   # 缺件、解析失败另有 manifest / probe 报
    if not isinstance(meta, dict):
        meta = {}
    return (_camera(scene) + _actor_links(meta, scene, characters)
            + _mapping(meta, scene, footage_res, padding))


def _level() -> str:
    return "fail" if config.PACKAGE_DECLARATIONS_ENFORCED else "warn"


def _camera(scene) -> list[dict]:
    """每一帧都要有能用的活动相机：时间线绑相机的标记，或场景相机。"""
    active = scene.active_camera()
    missing = [int(f) for f, c in zip(scene.frames, active)
               if c is None or (scene.objects.get(c) or {}).get("type") != "CAMERA"]
    if missing:
        where = "整段" if len(missing) == len(active) else f"第 {missing[0]}-{missing[-1]} 帧中有 {len(missing)} 帧"
        return [{"id": "scene_camera_missing", "level": "fail",
                 "msg": f"{where}没有能用的场景相机（场景没指定相机，也没有绑相机的时间线标记），无法按交付相机渲染核对"}]
    bad = []
    for cam in dict.fromkeys(active):
        p = scene.camera_params(cam)
        if p is None:
            bad.append(f"{cam} 没有相机数据")
        elif p["type"] == "ORTHO" and (p["ortho_scale"] <= 0).any():
            bad.append(f"{cam} 的正交尺寸不是正数")
        elif p["type"] != "ORTHO" and ((p["lens"] <= 0).any() or p["sensor_width"] <= 0 or p["sensor_height"] <= 0):
            bad.append(f"{cam} 的焦距或传感器尺寸不是正数")
    if bad:
        return [{"id": "scene_camera_missing", "level": "fail",
                 "msg": f"场景相机不能用：{'；'.join(bad)}"}]
    return []


def _owners(scene, characters: dict) -> dict[str, str]:
    """场景对象名 → 所属角色根。角色根、骨架以及它们底下的所有对象都算这个角色。"""
    owner = {}
    for root, info in characters.items():
        for top in filter(None, (root, info.get("rig"))):
            owner.setdefault(top, root)
            for name in scenedoc._descendants(scene.objects, top):
                owner.setdefault(name, root)
    return owner


def _pick(entry: dict, keys: tuple) -> str | None:
    for k in keys:
        v = entry.get(k)
        if v not in (None, ""):
            return str(v)
    return None


def _actor_links(meta: dict, scene, characters: dict) -> list[dict]:
    """演员关联：场景里每个角色都要声明对应画面里的哪个人，且只能指向场景里真实存在的角色。"""
    raw = next((meta[k] for k in config.ACTOR_LINK_KEYS if meta.get(k)), None)
    if raw is None:
        return [{"id": "actor_links", "level": _level(),
                 "msg": f"meta.json 没有声明演员关联（场景里 {len(characters)} 个角色各对应画面里的哪个人）"}]
    if isinstance(raw, dict):                       # {场景对象: 画面人物}
        links = [(str(k), None if v in (None, "") else str(v)) for k, v in raw.items()]
    elif isinstance(raw, list):
        links = [(_pick(e, config.ACTOR_SCENE_KEYS), _pick(e, config.ACTOR_FOOTAGE_KEYS))
                 if isinstance(e, dict) else (str(e), None) for e in raw]
    else:
        return [{"id": "actor_links", "level": _level(), "msg": "meta.json 的演员关联写法认不出来"}]

    owner = _owners(scene, characters)
    problems, covered, footage_seen = [], {}, {}
    for obj, person in links:
        root = owner.get(obj or "")
        if not obj or obj not in scene.objects:
            problems.append(f"指向不存在的对象 {obj}")
        elif root is None:
            problems.append(f"{obj} 不是角色")
        elif root in covered:
            problems.append(f"角色 {root} 关联了两次")
        else:
            covered[root] = person
        if person is None:
            problems.append(f"{obj} 没写对应画面里的哪个人")
        elif person in footage_seen:
            problems.append(f"画面人物 {person} 同时关联了 {footage_seen[person]} 和 {obj}")
        else:
            footage_seen[person] = obj
    if missing := [r for r in characters if r not in covered]:
        problems.append(f"没有关联的角色：{'、'.join(missing)}")
    if problems:
        return [{"id": "actor_links", "level": _level(),
                 "msg": f"演员关联无效：{'；'.join(problems[:6])}" + ("……" if len(problems) > 6 else "")}]
    return []


def _mapping(meta: dict, scene, footage_res: tuple | None, padding: dict | None) -> list[dict]:
    """场景帧和画面如何对应到原片：帧率、场景帧对原片帧，以及画面有裁切或补边时要写明。"""
    missing = []
    if not any(meta.get(k) not in (None, "") for k in config.FPS_KEYS):
        missing.append("帧率")
    has_range = (meta.get("frame_start") is not None and meta.get("frame_end") is not None) or meta.get("frames")
    if not has_range or not any(meta.get(k) is not None for k in config.FRAME_MAP_KEYS):
        missing.append("场景帧对应原片的哪些帧")
    rx, ry = scene.doc.get("resolution") or (None, None)
    aspect_flagged = False
    if rx and ry and footage_res and all(footage_res):
        fw, fh = footage_res
        # 宽高比对不上，画面必然经过了裁切或补边；只是等比缩放（如 960x540 渲染、1920x1080 交付）不算
        if abs(rx / ry - fw / fh) > 0.01 * fw / fh and not any(meta.get(k) for k in config.PICTURE_MAP_KEYS):
            missing.append(f"画面的裁切或补边（场景渲染 {rx}x{ry} 与原片 {fw}x{fh} 宽高比不同）")
            aspect_flagged = True
    # 甲方要求写明任何黑边补边：场景按整幅渲染、原片自带黑边时宽高比对得上，也得写明黑边在哪
    pad = padding or {}
    if not aspect_flagged and (pad.get("x") or pad.get("y")) and not any(meta.get(k) for k in config.PADDING_KEYS):
        sides = "、".join(f"{where}各 {total // 2} 像素" for where, total in
                          (("上下", pad.get("y") or 0), ("左右", pad.get("x") or 0)) if total)
        missing.append(f"原片自带的黑边（{sides}）")
    if missing:
        return [{"id": "mapping_undeclared", "level": _level(),
                 "msg": f"meta.json 没写明场景如何对应到原片：{'、'.join(missing)}"}]
    return []
