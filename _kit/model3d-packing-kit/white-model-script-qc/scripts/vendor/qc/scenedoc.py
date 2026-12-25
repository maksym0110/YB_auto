"""scene.json 的 schema 归一。

两家供应商导出的布局完全不同，下游只认这里归一后的形态：

  clay    方块人。顶层 `scene` / `world` 单数，对象自带 `basis`、`mpi`、`props`、`anim`，
          网格顶点压成扁平数组。columnized 这批的 clay 另有网格逐点、按列表或内联在
          对象里给出的写法，见 `_clay_meshes_cameras`。
  rigged  Rigify 一系。顶层 `scenes` / `worlds` 复数，对象属性在 `settings` 里，
          动画挂在顶层 `actions` 上按 slot 取，网格顶点是逐点的列表。

归一的目标形态是 clay——它贴着 `geom.py` 已有的求值器，改这一侧的代价最小。

角色的表达方式与 schema 无关，三种都见过：十个独立部件（中文名或 Char_NN_ 英文名）、
十七骨级的简单绑定、以及七百骨的 Rigify。部件角色能在这里直接还原；
骨骼角色的肢体位置由 IK 和约束决定，scene.json 里没有，得靠 `blender_probe.py` 取。
"""

import json
import re
from pathlib import Path

CLAY = "clay"
RIGGED = "rigged"
# rigged 写法里对象自身的变换键，geom 按它们现算 matrix_basis
_TRANSFORM_KEYS = ("location", "rotation_mode", "rotation_euler", "rotation_quaternion", "scale")

# 角色部件的语义名。消息里直接用，所以取中文。
TORSO, HEAD = "躯干", "头"
PARTS = (TORSO, HEAD,
         "左大臂", "左小臂", "右大臂", "右小臂",
         "左大腿", "左小腿", "右大腿", "右小腿")
FEET = ("左小腿", "右小腿")

# 骨架拓扑。部件角色没有骨骼，相连处靠打键对齐，很容易散开。
JOINT_PAIRS = ((TORSO, HEAD),
               (TORSO, "左大臂"), ("左大臂", "左小臂"),
               (TORSO, "右大臂"), ("右大臂", "右小臂"),
               (TORSO, "左大腿"), ("左大腿", "左小腿"),
               (TORSO, "右大腿"), ("右大腿", "右小腿"))

# 部件网格的命名词表。xuedong 用中文后缀，bingzi 的部件角色用 Char_NN_ 英文后缀。
# 顺序有意义：先匹配到的先算，所以 Leg_L_1 必须排在 Leg_L 之前。
PART_ALIASES: dict[str, tuple[str, ...]] = {
    TORSO: ("躯干", "Body", "Torso"),
    HEAD: ("头", "Head"),
    "左大臂": ("左大臂", "Arm_L_1", "UpperArm_L"),
    "左小臂": ("左小臂", "Arm_L_2", "LowerArm_L", "Forearm_L"),
    "右大臂": ("右大臂", "Arm_R_1", "UpperArm_R"),
    "右小臂": ("右小臂", "Arm_R_2", "LowerArm_R", "Forearm_R"),
    "左大腿": ("左大腿", "Leg_L_1", "Thigh_L"),
    "左小腿": ("左小腿", "Leg_L_2", "Shin_L", "Calf_L"),
    "右大腿": ("右大腿", "Leg_R_1", "Thigh_R"),
    "右小腿": ("右小腿", "Leg_R_2", "Shin_R", "Calf_R"),
}

# 骨骼词表。Rigify 把四肢拆成两段形变骨，取第一段的 head 到第二段的 tail 才是整根骨段；
# 这里只记骨段的起止骨名，取端点的事交给 blender_probe。
BONE_ALIASES: dict[str, tuple[tuple[str, str], ...]] = {
    TORSO: (("DEF-spine", "DEF-spine.003"), ("pelvis", "chest"),
            ("pelvis", "torso"), ("torso", "torso"), ("spine", "chest")),
    HEAD: (("DEF-spine.006", "DEF-spine.006"), ("head", "head")),
    "左大臂": (("DEF-upper_arm.L", "DEF-upper_arm.L.001"), ("upper_arm.L", "upper_arm.L")),
    "左小臂": (("DEF-forearm.L", "DEF-forearm.L.001"), ("forearm.L", "forearm.L")),
    "右大臂": (("DEF-upper_arm.R", "DEF-upper_arm.R.001"), ("upper_arm.R", "upper_arm.R")),
    "右小臂": (("DEF-forearm.R", "DEF-forearm.R.001"), ("forearm.R", "forearm.R")),
    "左大腿": (("DEF-thigh.L", "DEF-thigh.L.001"), ("thigh.L", "thigh.L")),
    "左小腿": (("DEF-shin.L", "DEF-shin.L.001"), ("shin.L", "shin.L")),
    "右大腿": (("DEF-thigh.R", "DEF-thigh.R.001"), ("thigh.R", "thigh.R")),
    "右小腿": (("DEF-shin.R", "DEF-shin.R.001"), ("shin.R", "shin.R")),
}

# Native Rigify ORG chains and rigid copies use the same anatomical joints,
# with one bone per limb segment. Do not treat .001 control/pole bones as the
# second half of a segment: only the existing DEF aliases have that meaning.
BONE_FALLBACKS: dict[str, tuple[tuple[str, str], ...]] = {
    TORSO: (("ORG-spine", "ORG-spine.003"), ("DEF-torso", "DEF-torso"),
            ("body", "body"), ("Torso", "Torso"), ("骨干", "骨干"),
            ("上半身_整体转动", "上半身_整体转动")),
    HEAD: (("ORG-spine.006", "ORG-spine.006"), ("DEF-head", "DEF-head"),
           ("Head", "Head"), ("头", "头"), ("头部", "头部")),
    **{part: (("ORG-" + bone, "ORG-" + bone),)
       for part, bone in (("左大臂", "upper_arm.L"), ("左小臂", "forearm.L"),
                          ("右大臂", "upper_arm.R"), ("右小臂", "forearm.R"),
                          ("左大腿", "thigh.L"), ("左小腿", "shin.L"),
                          ("右大腿", "thigh.R"), ("右小腿", "shin.R"))},
}
# Exact anatomical aliases observed in delivered native FK/IK rigs. Keep the
# two-segment DEF rules above first; a one-bone DEF rig has no .001 endpoint.
for _side, _suffix, _english in (("左", "L", "L"), ("右", "R", "R")):
    for _part, _base, _short, _english_part, _chinese, _fk in (
            ("大臂", "upper_arm", "upper", "Upper arm", "大臂", "上臂"),
            ("小臂", "forearm", "fore", "Forearm", "小臂", "前臂"),
            ("大腿", "thigh", "thigh", "Thigh", "大腿骨", "大腿"),
            ("小腿", "shin", "shin", "Shin", "小腿骨", "小腿")):
        _key = _side + _part
        _names = (f"DEF-{_base}.{_suffix}", f"{_short}.{_suffix}",
                  f"{_english} {_english_part}", f"{_part}_{_suffix}",
                  f"{_chinese}.{_suffix}", f"{_fk}_正向_{_side}")
        BONE_FALLBACKS[_key] += tuple((name, name) for name in _names)

# 角色根的命名。部件挂在这些空物体下面。
ROOT_PATTERNS = (re.compile(r"^人物_"), re.compile(r"^Char_\d+_Root\d*$"),
                 re.compile(r"^P\d+_整体位置$"), re.compile(r"^P\d+_root$"))


def detect(data: dict) -> str | None:
    """认出 scene.json 属于哪种 schema。"""
    if isinstance(data.get("scene"), dict) and isinstance(data.get("objects"), list):
        return CLAY
    if isinstance(data.get("scenes"), list) and isinstance(data.get("objects"), list):
        return RIGGED
    return None


def _fcurves(raw: list) -> list[dict]:
    """rigged 的关键帧是逐点的字典，压成 clay 的扁平形态，好让 fcurve.py 直接吃。"""
    out = []
    for fc in raw or []:
        keys = fc.get("keyframes") or []
        if not keys:
            continue
        co, hl, hr, interp = [], [], [], []
        for k in keys:
            point = k.get("co") or [0.0, 0.0]
            co += list(point)
            hl += list(k.get("handle_left") or point)
            hr += list(k.get("handle_right") or point)
            interp.append(k.get("interpolation", "BEZIER"))
        settings = fc.get("settings") or {}
        out.append({
            "path": fc.get("data_path", ""), "index": fc.get("array_index", 0),
            "extrapolation": settings.get("extrapolation", "CONSTANT"),
            "mute": bool(settings.get("mute", False)),
            "co": co, "hl": hl, "hr": hr, "interp": interp,
        })
    return out


def _action_curves(actions: dict, anim: dict | None) -> list[dict]:
    """顺着对象的 animation_data 找到它那条 action 的 fcurve 列表。

    action 按 slot 分 channelbag，一个 action 可能同时放着对象和骨骼的曲线。
    """
    if not anim:
        return []
    action = actions.get(anim.get("action"))
    if not action:
        return []
    slot = anim.get("slot")
    out: list[dict] = []
    for layer in action.get("layers") or []:
        for strip in layer.get("strips") or []:
            for bag in strip.get("channelbags") or []:
                if slot and bag.get("slot") and bag["slot"] != slot:
                    continue
                out += _fcurves(bag.get("fcurves"))
    return out


def _flatten_mesh(mesh: dict) -> dict:
    """逐点列表写法的网格转成 clay 的 v / lt / pv 三件套。

    rigged 一系的面叫 polygons；columnized 这批 clay 的列表式、内联式网格叫 faces。
    """
    verts = mesh.get("vertices") or []
    polys = mesh.get("polygons") or mesh.get("faces") or []
    flat: list[float] = []
    for v in verts:
        flat += list(v)
    loops: list[int] = []
    totals: list[int] = []
    for p in polys:
        loops += list(p)
        totals.append(len(p))
    return {"v": flat, "lt": totals, "pv": loops}


def _hidden_clay(collections: dict) -> set[str]:
    """clay 的集合是一棵树，隐藏沿树往下传。"""
    hidden: set[str] = set()

    def walk(node: dict, inherited: bool) -> None:
        props = node.get("props") or {}
        off = (inherited or bool(props.get("hide_render"))
               or bool(node.get("exclude")) or bool(node.get("lc_hide")))
        if off:
            hidden.update(node.get("objects") or [])
        for child in node.get("children") or []:
            walk(child, off)

    walk(collections or {}, False)
    return hidden


def _hidden_rigged(collections: list) -> set[str]:
    """rigged 的集合是平铺的，children 里记的是子集合名，隐藏同样要传下去。"""
    by_name = {c.get("name"): c for c in collections or []}
    hidden: set[str] = set()

    def walk(name: str, inherited: bool) -> None:
        node = by_name.get(name)
        if node is None:
            return
        settings = node.get("settings") or {}
        off = inherited or bool(settings.get("hide_render"))
        if off:
            hidden.update(node.get("objects") or [])
        for child in node.get("children") or []:
            walk(child, off)

    for name in by_name:
        walk(name, False)
    return hidden


def _markers(raw) -> list[dict]:
    """时间线标记，归一成 [{name, frame, camera}]。camera 是绑定的相机名，没绑就是 None。"""
    out = []
    for m in raw or []:
        if isinstance(m, dict):
            name, frame, cam = m.get("name"), m.get("frame"), m.get("camera")
        elif isinstance(m, (list, tuple)) and len(m) >= 2:
            name, frame, cam = m[0], m[1], (m[2] if len(m) > 2 else None)
        else:
            continue
        try:
            frame = int(frame)
        except (TypeError, ValueError):
            continue
        out.append({"name": name, "frame": frame, "camera": _ref_name(cam)})
    return out


def _ref_name(ref) -> str | None:
    """对象引用归一成名字。见过四种写法：直接写名字、{"name": 名字}、
    {"$id": ["objects", 名字]}（rigged 的场景相机就是这样）、["objects", 名字]。"""
    if isinstance(ref, dict):
        rid = ref.get("$id")
        return rid[-1] if isinstance(rid, (list, tuple)) and rid else ref.get("name")
    if isinstance(ref, (list, tuple)) and len(ref) == 2 and all(isinstance(x, str) for x in ref):
        return ref[1]
    return ref or None


def _normalize_pose(raw) -> dict:
    """Preserve names in both pose.bones and the clay pose-list schema."""
    if isinstance(raw, list):
        return {"bones": raw}
    if isinstance(raw, dict):
        bones = raw.get("bones")
        if isinstance(bones, dict):
            return {**raw, "bones": [{**value, "name": name}
                    if isinstance(value, dict) else {"name": name}
                    for name, value in bones.items()]}
        return raw
    return {}


def _armatures(data: dict) -> dict:
    raw = data.get("armatures") or {}
    if isinstance(raw, list):
        return {entry["name"]: entry for entry in raw
                if isinstance(entry, dict) and isinstance(entry.get("name"), str)}
    return raw if isinstance(raw, dict) else {}


def _normalize_rigged(data: dict) -> dict:
    actions = {a.get("name"): a for a in data.get("actions") or []}
    objects = {}
    for o in data["objects"]:
        settings = o.get("settings") or {}
        objects[o["name"]] = {
            "name": o["name"], "type": o.get("type"),
            "parent": o.get("parent"), "parent_type": o.get("parent_type"),
            "parent_bone": o.get("parent_bone"),
            "data": o.get("data"),
            # rigged 没导出 matrix_basis，留空让 geom 按 props 现算
            "basis": None,
            "mpi": o.get("matrix_parent_inverse"),
            "matrix_world": o.get("matrix_world"),
            # 位置、旋转、缩放写在对象顶层，settings 里只有 delta_*。漏掉它们，没打关键帧的物体
            # 就落回原点、丢了朝向：地面被算到 z=0，人看起来陷进地里；相机朝向丢失，入画判断全错
            "props": {**{k: o[k] for k in _TRANSFORM_KEYS if o.get(k) is not None}, **settings},
            "anim": _action_curves(actions, o.get("animation_data")),
            "constraints": o.get("constraints") or [],
            "pose": _normalize_pose(o.get("pose")),
            "collections": o.get("collections") or [],
        }
    scene = (data.get("scenes") or [{}])[0]
    settings = scene.get("settings") or {}
    render = settings.get("render") or {}
    return {
        "profile": RIGGED,
        "objects": objects,
        "armatures": _armatures(data),
        "meshes": {m.get("name"): _flatten_mesh(m) for m in data.get("meshes") or []},
        # 相机数据自己也会打关键帧（焦距、shift），曲线挂在它的 animation_data 上
        "cameras": {c.get("name"): {"props": c.get("settings") or {},
                                    "anim": _action_curves(actions, c.get("animation_data"))}
                    for c in data.get("cameras") or []},
        "frame_start": int(settings.get("frame_start", 1)),
        "frame_end": int(settings.get("frame_end", settings.get("frame_start", 1))),
        "fps": float(render.get("fps", 25)),
        "fps_base": float(render.get("fps_base") or 1.0),
        "resolution": (render.get("resolution_x"), render.get("resolution_y")),
        "markers": _markers(scene.get("timeline_markers") or settings.get("timeline_markers")
                            or scene.get("markers") or settings.get("markers")),
        "camera": _ref_name(settings.get("camera") or scene.get("camera")),
    }


def _clay_meshes_cameras(data: dict) -> tuple[dict, dict]:
    """clay 的网格与相机统一成按名索引的字典。

    原本的写法就是字典（网格已是 v / lt / pv）。columnized 这批另有两种：
    列表式——顶层 meshes / cameras 是带 name 的列表，网格逐点、相机参数在 properties 里，
    对象的 data 有的直接写名字，有的写成 ["meshes", 名字] 这种带类型的引用；
    内联式——顶层没有 meshes / cameras，网格和相机直接写在对象的 data 里，由调用方抽出。
    """
    meshes = data.get("meshes") or {}
    if isinstance(meshes, list):
        meshes = {m.get("name"): _flatten_mesh(m) for m in meshes}
    cameras = data.get("cameras") or {}
    if isinstance(cameras, list):
        cameras = {c.get("name"): {"props": c.get("properties") or c.get("settings") or {},
                                   "anim": c.get("anim") or []}
                   for c in cameras}
    return meshes, cameras


def _normalize_clay(data: dict) -> dict:
    meshes, cameras = _clay_meshes_cameras(data)
    objects = {}
    for o in data["objects"]:
        ref = o.get("data")
        if isinstance(ref, dict):                    # 内联式：抽到顶层，data 换回名字
            name = ref.get("name") or o["name"]
            if o.get("type") == "CAMERA":
                cameras[name] = {"props": ref.get("properties") or ref.get("settings") or {},
                                 "anim": ref.get("anim") or []}
            elif "vertices" in ref:
                meshes[name] = _flatten_mesh(ref)
            ref = name
        elif (isinstance(ref, (list, tuple)) and len(ref) == 2
              and all(isinstance(x, str) for x in ref)):
            ref = ref[1]                             # 带类型的引用：["meshes", "立方体.006"]
        objects[o["name"]] = {
            "name": o["name"], "type": o.get("type"),
            "parent": o.get("parent"), "parent_type": o.get("parent_type"),
            "parent_bone": o.get("parent_bone"),
            "data": ref,
            "basis": o.get("basis"),
            "mpi": o.get("mpi"),
            "matrix_world": None,
            "props": o.get("props") or {},
            "anim": o.get("anim") or [],
            "constraints": o.get("constraints") or [],
            "pose": _normalize_pose(o.get("pose")),
            "collections": o.get("collections") or [],
        }
    scene = data.get("scene") or {}
    props = scene.get("props") or {}
    render = scene.get("render") or {}
    return {
        "profile": CLAY,
        "objects": objects,
        "armatures": _armatures(data),
        "meshes": meshes,
        "cameras": cameras,
        "frame_start": int(props.get("frame_start", 1)),
        "frame_end": int(props.get("frame_end", props.get("frame_start", 1))),
        "fps": float(render.get("fps", 25)),
        "fps_base": float(render.get("fps_base") or 1.0),
        "resolution": (render.get("resolution_x"), render.get("resolution_y")),
        "markers": _markers(scene.get("markers") or scene.get("timeline_markers")),
        "camera": _ref_name(scene.get("camera")),
    }


def normalize(data: dict) -> dict:
    profile = detect(data)
    if profile is None:
        raise KeyError("认不出 scene.json 的 schema（既没有 scene 也没有 scenes）")
    return _normalize_clay(data) if profile == CLAY else _normalize_rigged(data)


def load(path: Path) -> dict:
    return normalize(json.loads(path.read_text(encoding="utf-8")))


def part_of(name: str) -> str | None:
    """网格名属于哪个语义部件。认不出来就不是角色部件。"""
    for part, aliases in PART_ALIASES.items():
        for alias in aliases:
            if name.endswith(alias):
                return part
    return None


def resolve_bones(doc: dict, rig: str) -> dict[str, tuple[str, str]]:
    """把骨架里真实存在的骨名对到语义部件上，返回 {部件: (起点骨, 终点骨)}。

    Rigify 把四肢拆成两段形变骨，一根骨段要取第一段的 head 到第二段的 tail；
    简单绑定一根骨就是一段，起止同名。词表按顺序试，先命中的算。
    """
    pose = (doc["objects"].get(rig) or {}).get("pose") or {}
    names = {b.get("name") for b in _normalize_pose(pose).get("bones") or []
             if isinstance(b, dict) and isinstance(b.get("name"), str)}
    out: dict[str, tuple[str, str]] = {}
    for part, options in BONE_ALIASES.items():
        for head, tail in (*options, *BONE_FALLBACKS.get(part, ())):
            if head in names and tail in names:
                out[part] = (head, tail)
                break
    # This native rig uses Blender's default names for its torso and head.
    # Names alone are ambiguous: accept this layout only with all eight named
    # limb bones and their exact rest-pose parent chains. Never map arbitrary
    # "骨骼.001" bones in unrelated rigs or rename the delivered engineering data.
    native = {TORSO: "骨骼.001", HEAD: "骨骼.002",
              **{side + part: part + "_" + suffix
                 for side, suffix in (("左", "L"), ("右", "R"))
                 for part in ("大臂", "小臂", "大腿", "小腿")}}
    if not {TORSO, HEAD} <= out.keys() and set(native.values()) <= names:
        obj = doc["objects"].get(rig) or {}
        armature = (doc.get("armatures") or {}).get(_ref_name(obj.get("data"))) or {}
        rest = {b.get("name"): b for b in armature.get("bones") or []
                if isinstance(b, dict)}
        parents = {native[HEAD]: native[TORSO]}
        for side in ("左", "右"):
            for proximal, distal in (("大臂", "小臂"), ("大腿", "小腿")):
                parents[native[side + proximal]] = native[TORSO]
                parents[native[side + distal]] = native[side + proximal]
        if all(_ref_name((rest.get(child) or {}).get("parent")) == parent
               for child, parent in parents.items()):
            for part in (TORSO, HEAD):
                out.setdefault(part, (native[part], native[part]))
    return out


def _descendants(objects: dict, root: str) -> list[str]:
    """root 底下所有层级的对象。部件未必直接挂在根上。"""
    out, frontier = [], [root]
    while frontier:
        parent = frontier.pop()
        for name, obj in objects.items():
            if obj.get("parent") == parent and name not in out:
                out.append(name)
                frontier.append(name)
    return out


def characters(doc: dict) -> dict[str, dict]:
    """找出场景里的角色。

    返回 {角色根: {"kind": "parts"|"bones", "parts": {语义部件: 网格名}, "rig": 骨架对象名}}。
    `parts` 类的肢体位置能从 scene.json 直接求值，`bones` 类必须去 Blender 里取。
    """
    objects = doc["objects"]
    found: dict[str, dict] = {}

    # 先按骨架认：有骨架就一定是骨骼角色，根取它的父空物体
    for name, obj in objects.items():
        if obj.get("type") != "ARMATURE":
            continue
        parent = obj.get("parent")
        root = parent if parent in objects else name
        found[root] = {"kind": "bones", "rig": name, "parts": {}}

    # 再按部件认：根是空物体，底下挂着认得出语义的网格
    for name, obj in objects.items():
        if obj.get("type") != "EMPTY" or name in found:
            continue
        if not any(p.match(name) for p in ROOT_PATTERNS):
            continue
        parts, meshes = {}, []
        for child in _descendants(objects, name):
            if objects[child].get("type") != "MESH":
                continue
            meshes.append(child)
            if (part := part_of(child)) and part not in parts:
                parts[part] = child
        if parts:
            found[name] = {"kind": "parts", "rig": None, "parts": parts}
        elif meshes:
            # 角色是一整张网格，没有可分辨的肢体。粗粒度的检查还能做，
            # 关节、脚滑这些逐肢体的判据无从谈起。
            found[name] = {"kind": "whole", "rig": None, "parts": {}, "meshes": meshes}

    # 角色根常常套着两层空物体（Char_01_Root0 下面还有 Root1），只留最外面那层，
    # 否则同一个角色会被当成两个各带十个部件的角色重复统计。
    for root in list(found):
        parent = objects.get(root, {}).get("parent")
        while parent:
            if parent in found:
                found.pop(root, None)
                break
            parent = objects.get(parent, {}).get("parent")

    # 兜底：根本没有空物体根，但网格名自带角色前缀（Char_01_Body 这类）
    if not found:
        grouped: dict[str, dict[str, str]] = {}
        for name, obj in objects.items():
            if obj.get("type") != "MESH":
                continue
            m = re.match(r"^((?:Char_\d+|P\d+)_)", name)
            if m and (part := part_of(name)):
                grouped.setdefault(m.group(1).rstrip("_"), {}).setdefault(part, name)
        for root, parts in grouped.items():
            found[root] = {"kind": "parts", "rig": None, "parts": parts}

    return found
