"""Tier 1：几何层。

从 scene.json 逐帧还原世界矩阵，纯数值地查物理合理性和时间连续性。

角色有两种表达方式，走两条路：

  部件角色  十个各自打键的盒体。世界矩阵能在这里直接求值，不开 Blender，
            也不解码任何一帧画面，这是原本就有的那条路。
  骨骼角色  肢体位置由 IK 和约束算出来，scene.json 里没有现成答案。
            这条路要借 `blender_probe.py` 去 Blender 里逐帧取，取不到就只做
            粗粒度的那几项，并在报告里写明肢体级检查没做。

两条路最后汇到同一组判据上——判据本身不随供应商变。
"""

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from . import config, fcurve, package, scenedoc
from .scenedoc import FEET, HEAD, JOINT_PAIRS, PARTS, TORSO

# ---------------------------------------------------------------- 阈值
FLOAT_GAP_M = 0.10            # 足底高于自校准地面多少算悬浮
FLOAT_GAP_SEVERE_M = 0.15     # 严重悬浮
# 悬浮的定义是整个人没有支撑，不是脚没踩地。坐在车座、椅子、台面上或躺着的人，
# 支撑物在躯干下方而非脚下方，脚本来就该离地——实测这类占 floating 命中的一半
# （Baby Driver 的「女乘客」、Singin' in the Rain 的「台面上的男人」等）。
# 躯干最低点离下方支撑面不超过这个距离，就认为人是被托着的，该帧不计悬浮。
SEAT_CONTACT_M = 0.20
# 座椅本身常常没被重建进场景（只建了车门车顶），这时臀下也找不到面。
# 但坐着的人间隙是恒定的——那是静态抬高，不是悬浮检查要抓的"物理不合理的飘动"。
# 间隙恒定且幅度在常见坐高以内时只告警，交人工判断；幅度更大的仍判不合格。
FLOAT_STATIC_RATIO = 0.9      # 中位/最大，接近 1 即视为恒定
FLOAT_SEAT_MAX_M = 1.0        # 车座、摩托座、床、台面都在这个高度以内
# 瞬移判据。原先用"米/帧"，不随帧率归一化——样本里有 24/23.976/25/30/29.97 五种
# 帧率，同样的动作在 30fps 下被放宽 25%。改成米/秒，与 _foot_slide 的既有做法一致。
# 末端部件天生比躯干快得多：实测命中部位 Top4 全是小腿和小臂。
TELEPORT_MPS = 8.0            # 躯干、头、大臂、大腿的速度上限
TELEPORT_MPS_TIP = 15.0       # 小臂、小腿等末端部件的速度上限
TELEPORT_MPS_ABSURD = 50.0    # 超过此速度无需看孤立性，必然是数据坏了
# 真瞬移是孤立尖峰（位移远大于前后帧），快速挥动则是连续高速段。
# 实测：命中点里 85.3% 与邻帧位移相当，只有 13.6% 是孤立尖峰。
TELEPORT_SPIKE_RATIO = 3.0
TELEPORT_TIPS = ("左小臂", "右小臂", "左小腿", "右小腿")
# 甲方的相机判据（同一镜头内、原片画面本身没动时）：单帧移动超过 CAM_JUMP_M 或转动超过 CAM_JUMP_DEG，
# 且超过这台相机平时步长的 CAM_JUMP_SPIKE 倍；或焦距（正交相机为正交尺寸）单帧变化超过 CAM_ZOOM_REL
CAM_JUMP_M = 0.5
CAM_JUMP_DEG = 10.0
CAM_JUMP_SPIKE = 10.0
CAM_ZOOM_REL = 0.10
# 原片这一步的帧间差超过它自身中位数的这么多倍，就算画面本身在动（甩镜头、急推拉），相机大幅动是对的
FOOTAGE_MOVE_RATIO = 3.0
TELEPORT_WHOLE_BODY = 0.6     # 同一帧超过这个比例的部件一起跳，记为整体位移
SCALE_JUMP_REL = 0.10         # 缩放的帧间相对变化上限
GROUND_PERCENTILE = 5         # 脚下没有任何支撑面时的兜底地面高度
SUPPORT_MARGIN_M = 0.05       # 支撑面判定的水平外扩与允许的轻微穿插
SUPPORT_MIN_NZ = 0.5          # 面法向与竖直夹角超过 60° 的（墙、陡坡）不当地面
SURFACE_CHUNK = 4096          # 求面高时每批处理的三角形数，限住大地形的内存
# 脚陷在地面以下：脚上方这个距离以内有面，脚下 FLOAT_GAP_M 以内却没有面。
# 支撑面原先只往下找，这种帧会被当成脚下没有面，或拿更低处的面算出一个假悬浮
SINK_SEARCH_M = 0.5
# 甲方的接触判据：承重部位浮空或陷入超过 CONTACT_TOL_M 的帧，占接触点在画面里的帧超过 CONTACT_MAX_FRAC 即不合格
CONTACT_TOL_M = 0.05
CONTACT_MAX_FRAC = 0.10
# 甲方原文没有帧数下限，接触点可见的帧再少也照判；少于这个数时在消息里注明：
# 一帧可见、那一帧刚好超标，占比就是 100%，复核和申诉时要知道这一点
CONTACT_MIN_FRAMES = 10
SEAT_SINK_SEARCH_M = 0.20     # 坐着时臀部压进座面，往上只看这么远
OCCLUSION_END_M = 0.10        # 视线在离接触点这么近以内碰到的面不算遮挡：脚下那张面就在这里
SEAT_NEAR_M = 0.25            # 骨骼角色的臀部：髋关节附近这个水平范围内……
SEAT_DROP_M = 0.30            # ……往下这么深以内的形变网格最低点
# 甲方要求每个人下方都有面，原文没给容差：脚下和臀下都没有任何场景面的帧，有一帧即不合格。
# 零星的空缺多是测量噪声——跨过两块地面拼接处的缝、擦过台阶边缘都会丢一帧——
# 空缺不到 NO_GROUND_NOISE_FRAMES 帧或不到 NO_GROUND_NOISE_FRAC 的，照判，只在消息里注明
NO_GROUND_MAX_FRAC = 0.0
NO_GROUND_MIN_FRAMES = 1
NO_GROUND_NOISE_FRAMES = 3
NO_GROUND_NOISE_FRAC = 0.02
# 甲方的运动判据（同一镜头内）：人单帧位移超过 JUMP_M，且明显超出前后帧（取 JUMP_SPIKE_RATIO 倍）；
# 大臂、小臂、大腿、小腿单帧甩开（与前后两帧都差 LIMB_SNAP_DEG 以上）或单帧转过 LIMB_TURN_DEG
JUMP_M = 0.3
JUMP_SPIKE_RATIO = 3.0
JUMP_WINDOW = 3               # 和前后各这么多步的中位位移比
LIMB_SNAP_DEG = 30.0
LIMB_TURN_DEG = 90.0
LIMBS = ("左大臂", "左小臂", "右大臂", "右小臂", "左大腿", "左小腿", "右大腿", "右小腿")

PENETRATION_M = 0.10          # 角色部件嵌入场景多深算穿模（拿不到身高时的兜底值）
# 阈值随角色体型缩放：0.06 × 1.7m ≈ 0.10m，与原绝对阈值在标准人身上等价，
# 但小体型角色不会再被绝对值误伤
PENETRATION_BODY_FRAC = 0.06
PENETRATION_MIN_M = 0.05
# 超过阈值这么多倍才判不合格。实测命中里 43.5% 落在刚过线的一档，
# 近似网格加上脚陷进地面，这个量级的重叠未必是缺陷
PENETRATION_FAIL_X = 2.0
# 两个角色贴身接触（打斗、双人舞）时网格天然互相重叠，判得宽一些
PENETRATION_CHARACTER_X = 3.0
# 穿模判定假设每个网格都是凸体：点在所有外向面的内侧才算在体内。远山、夜空、
# 树林这类远景背板是巨大的开放壳体，人站在它前面就落进了这些面的公共内侧，
# 于是报出几十上百米的"嵌入"。实测最深 191m，是人嵌进了远山。
# 嵌入深度超过角色自身尺度这么多倍时，几何上不可能，判为凸体假设失效。
PENETRATION_IMPLAUSIBLE_X = 10.0
CONTACT_GAP_M = 0.02          # 足底间隙小于此值才算真正踩实
MIN_CONTACT_FRAMES = 5        # 支撑段至少这么长才算一个支撑相
FOOT_SLIDE_MPS = 0.20         # 支撑相内接触点水平速度的中位上限。
                              # 逐部件重建没有 IK，0.15 左右的残留滑移是常态，
                              # 定得太低会在正常行走的镜头上大面积报警。
OBJECT_FLOAT_M = 0.05         # 静态物件底面高出地面且无依附多少算悬浮
JOINT_GAP_M = 0.10            # 关节间距相对自身基线的允许抬升
# 这一项是用来抓缩放错误的，不是用来卡身材。片中常有儿童角色——实测《闪灵》的
# 小孩只有 0.68m、另有 rig.Child 1.25m，按成人区间会被全部误判。下界取 0.60m：
# 1 岁幼儿约 0.75m，再矮就不可能是站立的人了。上界取 2.30m，高于在世最高的人。
HUMAN_HEIGHT_RANGE = (0.60, 2.30)


def _translation(mat: np.ndarray) -> np.ndarray:
    """从 (N,4,4) 取出平移分量 (N,3)。"""
    return mat[:, :3, 3]


def _quat_to_mat(q: np.ndarray) -> np.ndarray:
    """四元数 (N,4) 按 Blender 的 (w,x,y,z) 顺序转旋转矩阵 (N,3,3)。"""
    norm = np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = (q / np.where(norm > 0, norm, 1.0)).T
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], axis=1)


def _euler_to_mat(e: np.ndarray, order: str) -> np.ndarray:
    """欧拉角 (N,3) 转旋转矩阵。order 形如 "XYZ"，表示先绕 X 再绕 Y 最后绕 Z。"""
    n = len(e)
    axes = {}
    for i, axis in enumerate("XYZ"):
        c, s = np.cos(e[:, i]), np.sin(e[:, i])
        one, zero = np.ones(n), np.zeros(n)
        if axis == "X":
            rows = [[one, zero, zero], [zero, c, -s], [zero, s, c]]
        elif axis == "Y":
            rows = [[c, zero, s], [zero, one, zero], [-s, zero, c]]
        else:
            rows = [[c, -s, zero], [s, c, zero], [zero, zero, one]]
        axes[axis] = np.stack([np.stack(r, -1) for r in rows], axis=1)
    out = np.broadcast_to(np.eye(3), (n, 3, 3)).copy()
    for axis in order:                       # "XYZ" 意为 R = Rz @ Ry @ Rx
        out = axes[axis] @ out
    return out


class Scene:
    """一条数据的 scene.json，逐帧求值世界矩阵。"""

    def __init__(self, path: Path):
        self.doc = scenedoc.load(path)
        self.profile = self.doc["profile"]
        self.objects = self.doc["objects"]
        self.meshes = self.doc["meshes"]
        self.frame_start = self.doc["frame_start"]
        self.frame_end = self.doc["frame_end"]
        self.frames = np.arange(self.frame_start, self.frame_end + 1, dtype=np.float64)
        self.fps = self.doc["fps"] / (self.doc["fps_base"] or 1.0)
        self._curves: dict[str, dict] = {}
        self._world: dict[str, np.ndarray] = {}
        self._tris: dict[str, np.ndarray | None] = {}
        self._cam_params: dict[str, dict | None] = {}
        self.markers = self.doc.get("markers") or []
        self.scene_camera = self.doc.get("camera")
        self.extra_cuts: dict[int, str] = {}     # 外部给的硬切帧（像素层），场景帧号
        self._cuts: dict[int, str] | None = None

    @property
    def frame_count(self) -> int:
        return len(self.frames)

    def curves(self, name: str) -> dict:
        if name not in self._curves:
            self._curves[name] = fcurve.build(self.objects[name].get("anim"))
        return self._curves[name]

    def basis(self, name: str) -> np.ndarray:
        """逐帧的 matrix_basis (N,4,4)。无动画时直接复用导出的静态矩阵。"""
        obj = self.objects[name]
        curves = self.curves(name)
        n = self.frame_count
        if not curves and obj.get("basis") is not None:
            return np.broadcast_to(np.asarray(obj["basis"], float), (n, 4, 4)).copy()

        # 没有导出 matrix_basis 的那一支，由 props 现算。下面这段在没有曲线时
        # 取的全是静态属性值，结果与直接合成一致。
        p = obj["props"]
        get = lambda path, i, default: fcurve.sample(curves, path, i, self.frames, default)

        loc = np.stack([get("location", i, p.get("location", [0, 0, 0])[i])
                        + get("delta_location", i, p.get("delta_location", [0, 0, 0])[i])
                        for i in range(3)], -1)
        scale = np.stack([get("scale", i, p.get("scale", [1, 1, 1])[i])
                          * get("delta_scale", i, p.get("delta_scale", [1, 1, 1])[i])
                          for i in range(3)], -1)

        mode = p.get("rotation_mode", "XYZ")
        if mode == "QUATERNION":
            q = np.stack([get("rotation_quaternion", i,
                              p.get("rotation_quaternion", [1, 0, 0, 0])[i])
                          for i in range(4)], -1)
            rot = _quat_to_mat(q)
            dq = np.asarray(p.get("delta_rotation_quaternion", [1, 0, 0, 0]), float)
            if not np.allclose(dq, [1, 0, 0, 0]):
                rot = _quat_to_mat(np.broadcast_to(dq, (n, 4))) @ rot
        else:
            e = np.stack([get("rotation_euler", i, p.get("rotation_euler", [0, 0, 0])[i])
                          for i in range(3)], -1)
            rot = _euler_to_mat(e, mode if len(mode) == 3 else "XYZ")
            de = np.asarray(p.get("delta_rotation_euler", [0, 0, 0]), float)
            if np.any(de):
                rot = _euler_to_mat(np.broadcast_to(de, (n, 3)), "XYZ") @ rot

        mat = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
        mat[:, :3, :3] = rot * scale[:, None, :]
        mat[:, :3, 3] = loc
        return mat

    def world(self, name: str) -> np.ndarray:
        """逐帧的 matrix_world (N,4,4)，沿父子链求值。"""
        if name in self._world:
            return self._world[name]
        obj = self.objects[name]
        n = self.frame_count
        if obj.get("parent_type") == "BONE":
            # 挂在骨头上的道具，位置随骨骼走，这里算不出来。退回导出时那一帧的
            # 世界矩阵当静态值——它只参与场景物件那几项粗粒度检查，够用。
            snapshot = obj.get("matrix_world")
            self._world[name] = (np.broadcast_to(np.asarray(snapshot, float), (n, 4, 4)).copy()
                                 if snapshot is not None
                                 else np.broadcast_to(np.eye(4), (n, 4, 4)).copy())
            return self._world[name]
        mpi = obj.get("mpi")
        local = self.basis(name) if mpi is None else np.asarray(mpi, float) @ self.basis(name)
        parent = obj.get("parent")
        self._world[name] = self.world(parent) @ local if parent in self.objects else local
        return self._world[name]

    def vertices(self, name: str) -> np.ndarray | None:
        """部件网格的局部顶点 (V,3)。"""
        mesh = self.meshes.get(self.objects[name].get("data") or "")
        if not mesh or not mesh.get("v"):
            return None
        return np.asarray(mesh["v"], float).reshape(-1, 3)

    def world_vertices(self, name: str) -> np.ndarray | None:
        """部件网格逐帧的世界顶点 (N,V,3)。"""
        v = self.vertices(name)
        if v is None:
            return None
        w = self.world(name)
        return np.einsum("nij,vj->nvi", w[:, :3, :3], v) + w[:, None, :3, 3]

    def world_face_bounds(self, name: str) -> tuple[np.ndarray, np.ndarray] | None:
        """逐帧每个面的世界 AABB，各为 (N,F,3)。

        大地形是一整个物体但高低起伏，按整体 AABB 取顶面会严重高估，必须细到面。
        """
        vw = self.world_vertices(name)
        mesh = self.meshes.get(self.objects[name].get("data") or "")
        if vw is None or not mesh:
            return None
        totals, loops = mesh.get("lt"), mesh.get("pv")
        if not totals or not loops:
            return None
        offsets = np.concatenate([[0], np.cumsum(totals)[:-1]]).astype(int)
        corners = vw[:, np.asarray(loops, int), :]        # (N, L, 3)
        return (np.minimum.reduceat(corners, offsets, axis=1),
                np.maximum.reduceat(corners, offsets, axis=1))

    def triangles(self, name: str) -> np.ndarray | None:
        """网格的三角形顶点下标 (T,3)，多边形按扇形切分。"""
        key = self.objects[name].get("data") or ""
        if key not in self._tris:
            mesh = self.meshes.get(key)
            totals, loops = (mesh or {}).get("lt"), (mesh or {}).get("pv")
            tris = None
            if totals and loops:
                loops = np.asarray(loops, int)
                starts = np.concatenate([[0], np.cumsum(totals)[:-1]]).astype(int)
                tris = [(loops[s], loops[s + k], loops[s + k + 1])
                        for s, n in zip(starts, totals) for k in range(1, n - 1)]
                tris = np.asarray(tris, int).reshape(-1, 3) if tris else None
            self._tris[key] = tris
        return self._tris[key]

    def world_face_planes(self, name: str) -> np.ndarray | None:
        """逐帧每个面的外向平面 (N,F,4)，形如 [nx, ny, nz, d]，体内满足 n·p + d < 0。

        面包围盒对旋转过的几何会严重放大：一堵绕 Z 转过的墙，它侧面那张平四边形
        的轴对齐包围盒能有两米多厚。结构件都是凸盒体，用平面判内外才准。
        """
        vw = self.world_vertices(name)
        mesh = self.meshes.get(self.objects[name].get("data") or "")
        if vw is None or not mesh:
            return None
        totals, loops = mesh.get("lt"), mesh.get("pv")
        if not totals or not loops:
            return None
        offsets = np.concatenate([[0], np.cumsum(totals)[:-1]]).astype(int)
        keep = np.asarray(totals) >= 3
        if not keep.any():
            return None
        loops = np.asarray(loops, int)
        a, b, c = (vw[:, loops[offsets[keep] + k], :] for k in range(3))

        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal, axis=2, keepdims=True)
        normal = np.divide(normal, length, out=np.zeros_like(normal), where=length > 1e-12)
        # 法向统一朝外：与"面心指向物体质心"的方向相反
        outward = np.einsum("nfi,nfi->nf", normal, vw.mean(axis=1)[:, None, :] - a)
        normal *= np.where(outward > 0, -1.0, 1.0)[:, :, None]
        d = -np.einsum("nfi,nfi->nf", normal, a)
        # 退化面（零面积）用一个恒为外部的平面顶掉，避免干扰最小值
        plane = np.concatenate([normal, d[:, :, None]], axis=2)
        plane[length[:, :, 0] <= 1e-12] = [0.0, 0.0, 0.0, 1e9]
        return plane

    def visibility(self, name: str) -> np.ndarray:
        """逐帧是否可见。hide_render / hide_viewport 任一为真即不可见。"""
        curves = self.curves(name)
        p = self.objects[name]["props"]
        hidden = np.zeros(self.frame_count, dtype=bool)
        for key in ("hide_render", "hide_viewport"):
            hidden |= fcurve.sample(curves, key, 0, self.frames,
                                    float(p.get(key, False))) > 0.5
        return ~hidden

    def active_camera(self) -> list[str | None]:
        """逐帧的活动相机。按 Blender 规则：取帧号不大于当前帧的最后一个绑相机标记，
        当前帧之前没有标记时取最早的那个；没有绑相机的标记就一直是场景相机。"""
        bound = sorted((m["frame"], m["camera"]) for m in self.markers
                       if m.get("camera") in self.objects)
        if not bound:
            return [self.scene_camera] * self.frame_count
        out = []
        for f in self.frames:
            cam = bound[0][1]
            for mf, mc in bound:
                if mf <= f:
                    cam = mc
            out.append(cam)
        return out

    def in_frame(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """逐帧判断世界坐标点 (N,3) 是否落在活动相机的画面里：(在画面里, 这一帧相机取得到)。

        不少 scene.json 没记场景相机、也没有绑相机的标记；场景里只有一台相机时就用它，
        有好几台又说不清用哪台的，这些帧判不了。投影按 Blender 的规则：相机看向局部 -Z，
        传感器尺寸对应 sensor_fit 选定的那一边（AUTO 取较长边、用 sensor_width），shift 以较长边为单位。
        """
        n = self.frame_count
        seen, known = np.zeros(n, bool), np.zeros(n, bool)
        rx, ry = (r or d for r, d in zip(self.doc.get("resolution") or (None, None), (1920, 1080)))
        cams = self.frame_cameras()
        for cam in {c for c in cams if c in self.objects}:
            p = self.camera_params(cam)
            if p is None:
                continue
            idx = np.array([i for i, c in enumerate(cams) if c == cam])
            local = np.einsum("nij,nj->ni", np.linalg.inv(self.world(cam)[idx]),
                              np.c_[points[idx], np.ones(len(idx))])[:, :3]
            fit = p["sensor_fit"]
            horizontal = rx >= ry if fit == "AUTO" else fit == "HORIZONTAL"
            depth = -local[:, 2]
            if p["type"] == "ORTHO":
                u, v = (local[:, :2] / p["ortho_scale"][idx][:, None]).T
            else:
                size = (p["sensor_height"] if fit == "VERTICAL" else p["sensor_width"]) / p["lens"][idx]
                u, v = (local[:, :2] / np.maximum(depth, 1e-9)[:, None] / size[:, None]).T
            unit = max(rx, ry) / (rx if horizontal else ry)        # shift 换算到 u、v 的单位
            u, v = u - p["shift_x"][idx] * unit, v - p["shift_y"][idx] * unit
            half_u, half_v = (0.5, 0.5 * ry / rx) if horizontal else (0.5 * rx / ry, 0.5)
            seen[idx] = (depth > p["clip_start"]) & (np.abs(u) <= half_u) & (np.abs(v) <= half_v)
            known[idx] = True
        return seen, known

    def frame_cameras(self) -> list[str | None]:
        """逐帧取景的相机：活动相机；没记场景相机、也没有绑相机的标记时，场景里只有一台相机就用它。"""
        cams = self.active_camera()
        only = [k for k, o in self.objects.items() if o.get("type") == "CAMERA"]
        if len(only) == 1:
            cams = [c or only[0] for c in cams]
        return cams

    def occluded(self, points: np.ndarray, exclude: set[str], frames: np.ndarray) -> np.ndarray:
        """frames 标出的各帧里，取景相机看世界坐标点 (N,3) 的视线是否先被场景面挡住。

        exclude 里的物体和当帧隐藏的物体不算遮挡；视线在离点 OCCLUSION_END_M 以内碰到的面也不算，
        接触点就贴着它踩的那张面。正交相机的视线沿相机朝向。线段与三角形求交用 Möller–Trumbore。
        """
        out = np.zeros(self.frame_count, bool)
        cams = self.frame_cameras()
        idx = np.array([i for i in np.flatnonzero(frames) if cams[i] in self.objects], int)
        if not len(idx):
            return out
        cw = np.stack([self.world(cams[i])[i] for i in idx])
        back = cw[:, :3, 2] / np.maximum(np.linalg.norm(cw[:, :3, 2], axis=1, keepdims=True), 1e-12)
        ortho = np.array([(self.camera_params(cams[i]) or {}).get("type") == "ORTHO" for i in idx])
        p = points[idx]
        reach = np.maximum(np.einsum("ki,ki->k", cw[:, :3, 3] - p, back), 0.0)
        origin = np.where(ortho[:, None], p + back * reach[:, None], cw[:, :3, 3])
        d = p - origin
        t_end = (1.0 - OCCLUSION_END_M / np.maximum(np.linalg.norm(d, axis=1), 1e-9))[:, None]
        lo, hi = np.minimum(origin, p).min(axis=0), np.maximum(origin, p).max(axis=0)
        hit = np.zeros(len(idx), bool)
        for name, obj in self.objects.items():
            if obj["type"] != "MESH" or name in exclude:
                continue
            tri, v = self.triangles(name), self.vertices(name)
            if tri is None or v is None:
                continue
            w = self.world(name)
            vw = (v @ w[0, :3, :3].T + w[0, :3, 3])[None] if np.allclose(w, w[:1]) else \
                np.einsum("kij,vj->kvi", w[idx, :3, :3], v) + w[idx, None, :3, 3]
            t = vw[:, tri]                                    # (1|K, T, 3, 3)
            near = np.flatnonzero(np.all((t.max(axis=(0, 2)) >= lo) & (t.min(axis=(0, 2)) <= hi), axis=1))
            shown = self.visibility(name)[idx][:, None]
            for s in range(0, len(near), SURFACE_CHUNK):
                a, b, c = (t[:, near[s:s + SURFACE_CHUNK], k] for k in range(3))
                e1, e2 = b - a, c - a
                pv = np.cross(d[:, None, :], e2)
                det = (e1 * pv).sum(-1)
                ok = np.abs(det) > 1e-12
                inv = np.divide(1.0, det, out=np.zeros_like(det), where=ok)
                tv = origin[:, None, :] - a
                u = (tv * pv).sum(-1) * inv
                qv = np.cross(tv, e1)
                vv = (d[:, None, :] * qv).sum(-1) * inv
                tt = (e2 * qv).sum(-1) * inv
                hit |= (ok & shown & (u >= 0) & (vv >= 0) & (u + vv <= 1) & (tt > 0) & (tt < t_end)).any(axis=1)
        out[idx] = hit
        return out

    def camera_params(self, cam: str) -> dict | None:
        """相机逐帧的内参。焦距、正交尺寸、shift 都可能打了关键帧，按曲线逐帧求值；
        相机对象找不到对应的相机数据、或数据里一个参数都没有时返回 None。"""
        if cam not in self._cam_params:
            data = self.doc["cameras"].get((self.objects.get(cam) or {}).get("data") or "") or {}
            p, out = data.get("props") or {}, None
            if p:
                curves = fcurve.build(data.get("anim"))

                def get(key: str, default: float) -> np.ndarray:
                    v = p.get(key)
                    return fcurve.sample(curves, key, 0, self.frames, default if v is None else v)

                out = {"type": p.get("type") or "PERSP", "sensor_fit": p.get("sensor_fit") or "AUTO",
                       "sensor_width": float(p.get("sensor_width") or 36.0),
                       "sensor_height": float(p.get("sensor_height") or 24.0),
                       "clip_start": float(p.get("clip_start") or 0.0),
                       "lens": get("lens", 50.0), "ortho_scale": get("ortho_scale", 6.0),
                       "shift_x": get("shift_x", 0.0), "shift_y": get("shift_y", 0.0)}
            self._cam_params[cam] = out
        return self._cam_params[cam]

    def cut_frames(self) -> dict[int, str]:
        """{切镜帧: 依据}。切镜帧 f 指 f-1 → f 这一步跨了镜头。两个来源取并集：

        - 活动相机换了（时间线上绑相机的标记，Blender 多机位剪辑的标准做法）；
        - 外部给的硬切帧（像素层从原片检出的）。

        相机自己单帧大跳不再当作切镜：镜头以原片为准，原片没切而相机跳了，是甲方要抓的缺陷。
        """
        if self._cuts is not None:
            return self._cuts
        cuts: dict[int, str] = {}
        active = self.active_camera()
        for i in range(1, self.frame_count):
            if active[i] != active[i - 1] and active[i] is not None:
                cuts[int(self.frames[i])] = f"活动相机换成 {active[i]}"
        for f, why in self.extra_cuts.items():
            if self.frame_start < f <= self.frame_end:
                cuts.setdefault(int(f), why)
        self._cuts = dict(sorted(cuts.items()))
        return self._cuts

    def cut_steps(self) -> np.ndarray:
        """逐步（长度 N-1）是否跨切镜。"""
        return np.isin(self.frames[1:], list(self.cut_frames()))

    def characters(self) -> dict[str, dict]:
        """{角色根: {kind, parts, rig}}。三种表达方式都认，见 scenedoc。"""
        return scenedoc.characters(self.doc)


def _shown(scene: Scene, parts: dict[str, str]) -> np.ndarray:
    """逐帧：角色的部件是否全部可见。隐藏（出画、别的镜头）的帧画面上看不到，不参与几何判定。"""
    shown = np.ones(scene.frame_count, bool)
    for mesh in parts.values():
        shown &= scene.visibility(mesh)
    return shown


def _mesh_solids(scene: Scene, name: str) -> tuple[list[dict], int]:
    """把场景网格按共边拆成连通块，只留封闭的块（每条边恰好两个面），它们才有"内部"。

    开口的块——地面片、背板、四面围合的布景外壳、没底的坡面——没有内外之分：
    人站在布景外壳围出来的空间里，按凸体算就成了"嵌在墙体里"。
    返回 ([{faces, verts, convex}], 开口块数)，局部坐标下算一次、按物体名缓存。
    """
    cache = scene.__dict__.setdefault("_solids_cache", {})
    if name in cache:
        return cache[name]
    mesh = scene.meshes.get(scene.objects[name].get("data") or "")
    v = scene.vertices(name)
    if v is None or not mesh or not mesh.get("lt") or not mesh.get("pv"):
        cache[name] = ([], 0)
        return cache[name]
    totals = np.asarray(mesh["lt"], int)
    loops = np.asarray(mesh["pv"], int)
    offsets = np.concatenate([[0], np.cumsum(totals)[:-1]]).astype(int)
    faces = [loops[o:o + n] for o, n in zip(offsets, totals) if n >= 3]
    edge_faces: dict[tuple[int, int], list[int]] = {}
    for fi, f in enumerate(faces):
        for k in range(len(f)):
            a, b = int(f[k]), int(f[(k + 1) % len(f)])
            edge_faces.setdefault((min(a, b), max(a, b)), []).append(fi)
    parent = list(range(len(faces)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for fs in edge_faces.values():
        for other in fs[1:]:
            parent[find(other)] = find(fs[0])
    comp: dict[int, list[int]] = {}
    for fi in range(len(faces)):
        comp.setdefault(find(fi), []).append(fi)
    open_faces = set()
    for fs in edge_faces.values():
        if len(fs) != 2:
            open_faces.update(fs)

    solids, n_open = [], 0
    for fids in comp.values():
        if any(fi in open_faces for fi in fids):
            n_open += 1
            continue
        verts = np.unique(np.concatenate([faces[fi] for fi in fids]))
        tris = np.array([(faces[fi][0], faces[fi][k], faces[fi][k + 1])
                         for fi in fids for k in range(1, len(faces[fi]) - 1)], int)
        a, b, c = v[tris[:, 0]], v[tris[:, 1]], v[tris[:, 2]]
        nrm = np.cross(b - a, c - a)
        ln = np.linalg.norm(nrm, axis=1, keepdims=True)
        nrm = np.divide(nrm, ln, out=np.zeros_like(nrm), where=ln > 1e-12)
        nrm *= np.where(np.einsum("fi,fi->f", nrm, v[verts].mean(axis=0) - a) > 0, -1.0, 1.0)[:, None]
        pv = v[verts]
        size = float(np.linalg.norm(pv.max(axis=0) - pv.min(axis=0)))
        tol = 1e-4 * size + 1e-6
        offset = np.einsum("fi,fi->f", nrm, a)
        convex = True
        # 分批算：一次性展开 (V,F) 的有符号距离，几万面的封闭网格就要几十 GB
        for k in range(0, len(nrm), 256):
            if float((pv @ nrm[k:k + 256].T - offset[k:k + 256]).max()) > tol:
                convex = False
                break
        solids.append({"faces": [fi for fi in fids], "tris": tris, "verts": verts,
                       "loops": [faces[fi] for fi in fids], "convex": convex})
    cache[name] = (solids, n_open)
    return cache[name]


def _solid_planes(vw: np.ndarray, solid: dict) -> np.ndarray:
    """凸块逐帧的外向平面 (N,F,4)，同 Scene.world_face_planes，但质心取这一块自己的。"""
    first = np.array([f[:3] for f in solid["loops"]], int)
    a, b, c = (vw[:, first[:, k], :] for k in range(3))
    normal = np.cross(b - a, c - a)
    length = np.linalg.norm(normal, axis=2, keepdims=True)
    normal = np.divide(normal, length, out=np.zeros_like(normal), where=length > 1e-12)
    centroid = vw[:, solid["verts"], :].mean(axis=1)
    outward = np.einsum("nfi,nfi->nf", normal, centroid[:, None, :] - a)
    normal *= np.where(outward > 0, -1.0, 1.0)[:, :, None]
    d = -np.einsum("nfi,nfi->nf", normal, a)
    plane = np.concatenate([normal, d[:, :, None]], axis=2)
    plane[length[:, :, 0] <= 1e-12] = [0.0, 0.0, 0.0, 1e9]
    return plane


_RAY_DIRS = np.array([[0.0, 0.0, 1.0], [0.31, 0.53, 0.79], [-0.6, 0.2, -0.77]])


def _inside_closed(pts: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """射线奇偶判点在封闭网格内（非凸也成立）。三条不共面的射线投票，避开擦边。pts (M,3)。"""
    e1, e2 = b - a, c - a
    votes = np.zeros(len(pts), int)
    for d in _RAY_DIRS / np.linalg.norm(_RAY_DIRS, axis=1, keepdims=True):
        h = np.cross(d, e2)                                   # (T,3)
        det = np.einsum("ti,ti->t", e1, h)
        ok = np.abs(det) > 1e-12
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        s = pts[:, None, :] - a[None]                         # (M,T,3)
        u = inv * np.einsum("mti,ti->mt", s, h)
        q = np.cross(s, e1[None])
        w = inv * (q @ d)
        t = inv * np.einsum("ti,mti->mt", e2, q)
        hit = ok & (u >= 0) & (w >= 0) & (u + w <= 1) & (t > 1e-9)
        votes += hit.sum(axis=1) % 2
    return votes >= 2


def _dist_to_tris(pts: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """点到三角面集合的最近距离 (M,)：投影落在三角形内取到平面的距离，否则取到三条边的距离。"""
    n = np.cross(b - a, c - a)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.divide(n, ln, out=np.zeros_like(n), where=ln > 1e-12)
    s = pts[:, None, :] - a[None]                             # (M,T,3)
    dn = np.einsum("mti,ti->mt", s, n)
    proj = pts[:, None, :] - dn[:, :, None] * n[None]
    def side(p, q):
        return np.einsum("mti,ti->mt", np.cross(q[None] - p[None], proj - p[None]), n)
    s1, s2, s3 = side(a, b), side(b, c), side(c, a)
    inside = ((s1 >= 0) & (s2 >= 0) & (s3 >= 0)) | ((s1 <= 0) & (s2 <= 0) & (s3 <= 0))
    best = np.where(inside & (ln[:, 0] > 1e-12)[None], np.abs(dn), np.inf)
    for p, q in ((a, b), (b, c), (c, a)):
        e = q - p
        t = np.clip(np.einsum("mti,ti->mt", pts[:, None, :] - p[None], e)
                    / np.maximum(np.einsum("ti,ti->t", e, e), 1e-12), 0.0, 1.0)
        best = np.minimum(best, np.linalg.norm(pts[:, None, :] - (p[None] + t[:, :, None] * e[None]),
                                               axis=2))
    return best.min(axis=1)


def _intervals(flags: np.ndarray, frames: np.ndarray) -> list[list[int]]:
    """把逐帧布尔数组压成 [[起始帧, 结束帧], ...]。"""
    out, start = [], None
    for i, on in enumerate(flags):
        if on and start is None:
            start = int(frames[i])
        elif not on and start is not None:
            out.append([start, int(frames[i - 1])])
            start = None
    if start is not None:
        out.append([start, int(frames[-1])])
    return out


def _surfaces(scene: Scene, exclude: set[str], xy: np.ndarray, z: np.ndarray,
              reach: float = 0.0, enclosed: bool = False):
    """逐帧求水平位置 xy 处的场景面高度：(不高于 z + SUPPORT_MARGIN_M 的最高面, 其上 reach 以内的最低面)。

    面高按真实平面算：xy 落在三角形的水平投影里（外扩 SUPPORT_MARGIN_M），再由平面方程求高度。
    按面包围盒的顶面取会高估斜面——坡地、路拱、坡道上的人明明踩在面上，却被当成脚下没有面。
    只取不高于脚的面当支撑，否则屋檐、棚顶这些头顶上的东西会被当成地面。没有为 -inf / +inf。

    enclosed 为真时多返回一项：点被哪个物体包在里面（同一个物体在点的正下方、正上方 reach 内都有面，
    水平投影不外扩），点到它顶面的深度，没有为 0。臀部压进座面要这样认，旁边桌腿、头顶搁板的面不算。
    """
    n, m = len(z), SUPPORT_MARGIN_M
    below, above, depth = np.full(n, -np.inf), np.full(n, np.inf), np.zeros(n)
    lo, hi = xy.min(axis=0) - m, xy.max(axis=0) + m
    p, zc = xy[:, None, :], z[:, None]
    for name, obj in scene.objects.items():
        if obj["type"] != "MESH" or name in exclude:
            continue
        tri, v = scene.triangles(name), scene.vertices(name)
        if tri is None or v is None:
            continue
        w = scene.world(name)
        # 静止的物体（绝大多数布景）只算一帧顶点
        vw = (v @ w[0, :3, :3].T + w[0, :3, 3])[None] if np.allclose(w, w[:1]) else \
            np.einsum("nij,vj->nvi", w[:, :3, :3], v) + w[:, None, :3, 3]
        t = vw[:, tri]                                    # (1|N, T, 3, 3)
        near = np.flatnonzero(np.all((t[..., :2].max(axis=(0, 2)) >= lo)
                                     & (t[..., :2].min(axis=(0, 2)) <= hi), axis=1))
        shown = scene.visibility(name)[:, None]           # 隐藏的物体（别的镜头的布景）不算
        own_below, own_above = np.full(n, -np.inf), np.full(n, np.inf)
        for s in range(0, len(near), SURFACE_CHUNK):      # 大地形落在脚边的三角形也可能上万个
            a, b, c = (t[:, near[s:s + SURFACE_CHUNK], k] for k in range(3))
            normal = np.cross(b - a, c - a)
            nz = normal[..., 2]
            flat = np.abs(nz) > SUPPORT_MIN_NZ * np.linalg.norm(normal, axis=-1)   # 退化的零面积三角形也排除
            margin = np.full((n, a.shape[1]), np.inf)     # 到三条边的有向距离里最小的
            for e0, e1 in ((a, b), (b, c), (c, a)):
                edge, rel = (e1 - e0)[..., :2], p - e0[..., :2]
                cross = edge[..., 0] * rel[..., 1] - edge[..., 1] * rel[..., 0]
                margin = np.minimum(margin, np.sign(nz) * cross
                                    / np.maximum(np.linalg.norm(edge, axis=-1), 1e-12))
            h = a[..., 2] - (normal[..., 0] * (p[..., 0] - a[..., 0])
                             + normal[..., 1] * (p[..., 1] - a[..., 1])) / np.where(flat, nz, 1.0)
            ok = (margin >= -m) & flat & shown
            below = np.maximum(below, np.where(ok & (h <= zc + m), h, -np.inf).max(axis=1))
            if reach:
                above = np.minimum(above, np.where(ok & (h > zc + m) & (h <= zc + reach),
                                                   h, np.inf).min(axis=1))
            if enclosed:
                strict = (margin >= 0) & flat & shown
                own_below = np.maximum(own_below, np.where(strict & (h <= zc), h, -np.inf).max(axis=1))
                own_above = np.minimum(own_above, np.where(strict & (h > zc) & (h <= zc + reach),
                                                           h, np.inf).min(axis=1))
        if enclosed:
            inside = np.isfinite(own_below) & np.isfinite(own_above)
            depth = np.maximum(depth, np.where(inside, own_above - z, 0.0))
    return (below, above, depth) if enclosed else (below, above)


def _support_height(scene: Scene, exclude: set[str], foot_xy: np.ndarray,
                    foot_z: np.ndarray) -> np.ndarray:
    """脚下方的支撑面高度，逐帧。"""
    return _surfaces(scene, exclude, foot_xy, foot_z)[0]


def _ground(scene: Scene, exclude: set[str], foot_xy: np.ndarray,
            foot_z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """逐帧的支撑面高度与陷入深度。

    脚上方近处有面、脚下贴近处却没有面，是脚陷在了地面以下：支撑面取上方那个面，
    陷入深度为它与足底的高差。否则支撑面取脚下的面，陷入深度为 0。两处都没有面为 -inf。
    """
    below, above = _surfaces(scene, exclude, foot_xy, foot_z, SINK_SEARCH_M)
    sunk = np.isfinite(above) & ~(foot_z - below <= FLOAT_GAP_M)
    return np.where(sunk, above, below), np.where(sunk, above - foot_z, 0.0)


def _seated(scene: Scene, exclude: set[str], torso_xy: np.ndarray,
            torso_z: np.ndarray) -> np.ndarray:
    """躯干下方是否紧邻支撑面，逐帧。True 表示人被托着，脚离地是应该的。"""
    support = _support_height(scene, exclude, torso_xy, torso_z)
    found = np.isfinite(support)
    gap = np.where(found, torso_z - support, np.inf)
    return found & (gap <= SEAT_CONTACT_M)


def _floating_stats(gap: np.ndarray, unsupported: np.ndarray, frames,
                    seated: np.ndarray | None) -> dict:
    """由足底间隙汇总悬浮指标。坐着或躺着被托住的帧不计入悬浮占比。"""
    if seated is None:
        seated = np.zeros(len(gap), bool)
    standing = ~seated
    n = int(standing.sum())
    above = (gap > FLOAT_GAP_M) & standing
    live = gap[standing] if n else gap
    med, mx = float(np.median(live)), float(live.max())
    static_offset = bool(mx > 0 and med / mx > FLOAT_STATIC_RATIO
                         and med <= FLOAT_SEAT_MAX_M)
    return {
        "static_offset": static_offset,
        "available": True,
        "unsupported_frac": float(unsupported.mean()),
        "seated_frac": float(seated.mean()),
        "max_gap_m": float(gap.max()),
        "min_gap_m": float(gap.min()),
        "median_gap_m": float(np.median(gap)),
        "frac_above_float": float(above.sum() / n) if n else 0.0,
        "frac_above_severe": (float(((gap > FLOAT_GAP_SEVERE_M) & standing).sum() / n)
                              if n else 0.0),
        "worst_frames": [int(frames[i]) for i in np.argsort(-np.where(standing, gap, -np.inf))[:5]
                         if standing[i] and gap[i] > FLOAT_GAP_M],
    }


def _floating(scene: Scene, parts: dict[str, str]) -> dict:
    """足底间隙：足底最低点到其正下方支撑面的高度差。"""
    verts = [vw for s in FEET if s in parts
             and (vw := scene.world_vertices(parts[s])) is not None]
    if not verts:
        return {"available": False}

    stacked = np.concatenate(verts, axis=1)              # (N, V, 3)
    lowest = stacked[np.arange(len(stacked)), stacked[:, :, 2].argmin(axis=1)]
    foot_z, foot_xy = lowest[:, 2], lowest[:, :2]

    support, _ = _ground(scene, set(parts.values()), foot_xy, foot_z)
    # 脚下什么都没有时退回到本片足底最低高度，悬浮判定不把缺建模当成悬浮，地面缺失另判
    fallback = float(np.percentile(foot_z, GROUND_PERCENTILE))
    unsupported = ~np.isfinite(support)
    support = np.where(unsupported, fallback, support)

    seated = None
    if (torso := parts.get(TORSO)) is not None and \
            (tv := scene.world_vertices(torso)) is not None:
        low = tv[np.arange(len(tv)), tv[:, :, 2].argmin(axis=1)]
        seated = _seated(scene, set(parts.values()), low[:, :2], low[:, 2])
    # 隐藏的帧不计：人出画后被挪开、或放在别的镜头的位置，脚下自然不对
    shown = _shown(scene, parts)
    if not shown.any():
        return {"available": False}
    return _floating_stats((foot_z - support)[shown], unsupported[shown], scene.frames[shown],
                           None if seated is None else seated[shown])


def _contact(scene: Scene, exclude: set[str], low: np.ndarray, seat: np.ndarray | None,
             shown: np.ndarray, people: set[str]) -> dict:
    """甲方的接触判据，逐帧看承重部位离场景面多远，以及身下有没有面。

    承重部位：全身最低点（站着是脚，跪、爬、躺时是膝、手、背）；坐着被托住的帧（臀部 SEAT_CONTACT_M 内有面）
    再加上臀部。浮空要两处都没贴上面才算——坐着时脚悬空是对的；陷入则哪一处陷进去都算。
    只数接触点（贴面的那个部位，陷入时取腿与地面的交界）看得见的帧：落在取景相机的画面里，
    视线也没被布景挡住（people 是各角色自己的网格，不算遮挡）。画外、桌子后面的接触甲方看不到。

    臀部只往下找座面；压进座面要点被同一个物体上下包住，深度只看 SEAT_SINK_SEARCH_M 以内。
    它离地一米上下，头顶的屋檐、搁板常在半米之内，旁边还有桌腿；照搬脚的那套（往上找半米）
    会把站着的人当成坐着、还陷进了头顶的东西里。
    """
    support, sink = _ground(scene, exclude, low[:, :2], low[:, 2])
    gap = low[:, 2] - support                       # 陷入的帧为负；脚下没有面为 +inf
    n = len(low)
    seated, seat_touch, seat_sink, under_seat = (np.zeros(n, bool), np.zeros(n, bool),
                                                 np.zeros(n), np.zeros(n, bool))
    if seat is not None:
        below, _, inside = _surfaces(scene, exclude, seat[:, :2], seat[:, 2], SEAT_SINK_SEARCH_M,
                                     enclosed=True)
        p_gap = seat[:, 2] - below                  # 臀下没有面为 +inf
        under_seat = np.isfinite(below)
        seated = p_gap <= SEAT_CONTACT_M
        seat_touch = seated & (p_gap <= CONTACT_TOL_M)
        seat_sink = np.where(seated, inside, 0.0)
    floating = np.isfinite(gap) & (gap > CONTACT_TOL_M) & ~seat_touch
    sinking = (sink > CONTACT_TOL_M) | (seat_sink > CONTACT_TOL_M)
    point = np.c_[low[:, :2], low[:, 2] + sink]
    if seat is not None:
        point = np.where(seat_touch[:, None], seat, point)
    seen, known = scene.in_frame(point)
    framed = seen & known & shown
    hidden = scene.occluded(point, people, framed)
    visible = framed & ~hidden
    bad = (floating | sinking) & visible
    void = ~np.isfinite(support) & ~under_seat & shown
    depth = np.maximum(sink, seat_sink)
    worst = np.where(bad, np.maximum(np.where(floating, gap, 0.0), depth), -np.inf)
    nv, ns = int(visible.sum()), int(shown.sum())
    return {
        "available": True,
        "visible_frames": nv,
        "occluded_frames": int(hidden.sum()),
        "frac_violation": float(bad.sum() / nv) if nv else 0.0,
        "frac_float": float((floating & visible).sum() / nv) if nv else 0.0,
        "frac_sink": float((sinking & visible).sum() / nv) if nv else 0.0,
        "max_float_m": float(gap[floating & visible].max()) if (floating & visible).any() else 0.0,
        "max_sink_m": float(depth[sinking & visible].max()) if (sinking & visible).any() else 0.0,
        "worst_frames": [int(scene.frames[i]) for i in np.argsort(-worst)[:5] if bad[i]],
        "seated_frac": float(seated[shown].mean()) if ns else 0.0,
        "void_frames": int(void.sum()),
        "void_frac": float(void.sum() / ns) if ns else 0.0,
    }


def _contact_parts(scene: Scene, parts: dict[str, str], people: set[str]) -> dict:
    """部件角色的承重部位：全部部件网格的最低点（与骨骼角色取形变网格最低点一致），臀部取躯干网格的最低点。"""
    if not any(s in parts for s in FEET):
        return {"available": False}
    verts = [vw for m in parts.values() if (vw := scene.world_vertices(m)) is not None]
    stacked = np.concatenate(verts, axis=1)
    low = stacked[np.arange(len(stacked)), stacked[:, :, 2].argmin(axis=1)]
    seat = None
    if (torso := parts.get(TORSO)) is not None and (tv := scene.world_vertices(torso)) is not None:
        seat = tv[np.arange(len(tv)), tv[:, :, 2].argmin(axis=1)]
    return _contact(scene, set(parts.values()), low, seat, _shown(scene, parts), people)


def _contact_findings(root: str, c: dict, airborne: bool) -> list[dict]:
    """接触：浮空或陷入超过 5cm 的帧超过一成判不合格，不到一成的告警；身下没有面判不合格。

    都按甲方原文判。接触点可见帧不足 CONTACT_MIN_FRAMES、身下只是零星空缺的，消息里注明，便于复核和申诉。
    """
    if not c.get("available"):
        return []
    out = []
    if c["frac_violation"] > 0:
        few = (f"（接触点只有 {c['visible_frames']} 帧看得见，不足 {CONTACT_MIN_FRAMES} 帧）"
               if c["visible_frames"] < CONTACT_MIN_FRAMES else "")
        out.append({
            "id": "contact", "level": "fail" if c["frac_violation"] > CONTACT_MAX_FRAC else "warn",
            "msg": f"{root} 接触点看得见（在画面里、没被布景挡住）的 {c['visible_frames']} 帧中，"
                   f"{c['frac_violation']:.0%} 的帧承重部位浮空或陷入超过 {CONTACT_TOL_M * 100:.0f}cm"
                   f"（浮空 {c['frac_float']:.0%}、最高 {c['max_float_m']:.2f}m；陷入 {c['frac_sink']:.0%}、"
                   f"最深 {c['max_sink_m']:.2f}m；第 {c['worst_frames'][:3]} 帧）{few}",
        })
    if c["void_frames"] >= NO_GROUND_MIN_FRAMES and c["void_frac"] > NO_GROUND_MAX_FRAC:
        sparse = c["void_frames"] < NO_GROUND_NOISE_FRAMES or c["void_frac"] <= NO_GROUND_NOISE_FRAC
        out.append({
            "id": "no_ground", "level": "fail",
            "msg": f"{root} 有 {c['void_frames']} 帧（{c['void_frac']:.0%}）身下没有任何场景面"
                   + (f"；空缺不到 {NO_GROUND_NOISE_FRAMES} 帧或不到 {NO_GROUND_NOISE_FRAC:.0%}，"
                      f"多为地面拼缝或台阶边缘的零星空缺" if sparse else "")
                   + ("；meta.json 声明了悬空，但甲方要求每个人下方都有面" if airborne else ""),
        })
    return out


def _declared_airborne(clip_dir: Path) -> set[str]:
    """meta.json 的 airborne 声明本就悬空的角色（飞行、悬吊），按角色根或骨架名对应；true 表示全部。"""
    try:
        meta = json.loads((clip_dir / config.P_META).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    v = meta.get("airborne") if isinstance(meta, dict) else None
    if v is True:
        return {"*"}
    if isinstance(v, str):
        return {v}
    return {str(x) for x in v} if isinstance(v, list) else set()


def _teleport_from_steps(steps: dict[str, np.ndarray], frames, fps: float,
                         skip: dict[str, np.ndarray] | None = None) -> dict:
    """由各部件的帧间位移序列判瞬移。两条判据要同时成立。

    一是速度超过该部件的上限——按 fps 换算成米/秒，末端部件限速更高。
    二是该帧为孤立尖峰，位移远大于前后帧；快速挥臂踢腿是连续高速段，不是瞬移。
    速度离谱到不可能是真实运动时，不再要求孤立性。
    skip 标出不判的步（跨切镜、任一端不可见）：这些步的位移不是运动，
    既不判，也不拿来当邻帧比较。
    """
    if not steps:
        return {"available": False}

    skip = skip or {}
    kept, offenders = [], []
    for part, d in list(steps.items()):
        mask = skip.get(part)
        if mask is not None and mask.any():
            kept.append(d[~mask])
            d = np.where(mask, 0.0, d)
        else:
            kept.append(d)
        limit = TELEPORT_MPS_TIP if part in TELEPORT_TIPS else TELEPORT_MPS
        speed = d * fps
        for i in np.where(speed > limit)[0]:
            prev = float(d[i - 1]) if i > 0 else 0.0
            nxt = float(d[i + 1]) if i + 1 < len(d) else 0.0
            ratio = float(d[i]) / max(prev, nxt, 1e-6)
            absurd = bool(speed[i] > TELEPORT_MPS_ABSURD)
            if not absurd and ratio < TELEPORT_SPIKE_RATIO:
                continue
            offenders.append({
                "part": part, "frame": int(frames[i + 1]), "step_m": float(d[i]),
                "speed_mps": float(speed[i]), "spike_ratio": round(ratio, 1),
                "severe": absurd or bool(speed[i] > 2 * limit),
            })

    # 同一帧大部分部件一起跳 = 整个人被挪了位置（多半是重新摆位或漏标的切镜），合成一条
    per_frame: dict[int, int] = {}
    for o in offenders:
        per_frame[o["frame"]] = per_frame.get(o["frame"], 0) + 1
    need = max(3, TELEPORT_WHOLE_BODY * len(steps))
    whole = {f for f, n in per_frame.items() if n >= need}
    merged = [o for o in offenders if o["frame"] not in whole]
    for f in whole:
        os_ = [o for o in offenders if o["frame"] == f]
        top = max(os_, key=lambda o: o["step_m"])
        merged.append({**top, "part": "全身", "whole_body": True, "parts": len(os_),
                       "severe": any(o["severe"] for o in os_)})
    offenders = sorted(merged, key=lambda o: -o["step_m"])

    allsteps = np.concatenate(kept) if kept else np.zeros(0)
    if not allsteps.size:
        allsteps = np.zeros(1)
    return {
        "available": True,
        "fps": fps,
        "max_step_m": float(allsteps.max()),
        "max_speed_mps": float(allsteps.max() * fps),
        "p99_step_m": float(np.percentile(allsteps, 99)),
        "offenders": offenders[:10],
        "severe": any(o["severe"] for o in offenders),
    }


def _teleport_findings(root: str, tele: dict) -> list[dict]:
    """瞬移结论。速度离谱或远超限速的判不合格，孤立但幅度一般的只告警。"""
    if not (tele.get("available") and tele["offenders"]):
        return []
    o = tele["offenders"][0]
    what = (f"全身（{o['parts']} 个部件同帧整体位移）" if o.get("whole_body") else o["part"])
    return [{
        "id": "teleport", "level": "fail" if tele.get("severe") else "warn",
        "msg": f"{root} 检出 {len(tele['offenders'])} 处瞬移，最严重在第 "
               f"{o['frame']} 帧的 {what}，单帧位移 {o['step_m']:.3f}m"
               f"（{o['speed_mps']:.1f} m/s，是前后帧位移的 {o['spike_ratio']} 倍）",
    }]


def _neighbor_median(d: np.ndarray, k: int) -> np.ndarray:
    """逐步取前后各 k 步（不含自己，nan 不算）的中位数；一步都没有为 0。

    单帧跳出去又跳回来是连续两大步，只和紧挨着的一步比，两步互相掩护，都显不出是尖峰。
    """
    pad = np.r_[np.full(k, np.nan), d, np.full(k, np.nan)]
    win = pad[np.arange(len(d))[:, None] + np.r_[np.arange(k), np.arange(k + 1, 2 * k + 1)]]
    out = np.zeros(len(d))
    has = np.isfinite(win).any(axis=1)
    out[has] = np.nanmedian(win[has], axis=1)
    return out


def _motion(scene: Scene, center: np.ndarray | None, limbs: dict[str, np.ndarray],
            shown: np.ndarray) -> dict:
    """甲方的运动判据，同一镜头内逐步看：人整体单帧跳动，四肢单帧甩开或猛转。

    center 是人的位置（躯干中心），limbs 是各段肢体的方向向量，均为逐帧 (N,3)。
    跨切镜的一步、任一端人不可见的一步不判，也不拿来当邻帧比较。
    """
    ok = ~scene.cut_steps() & shown[:-1] & shown[1:]
    jumps = []
    if center is not None and len(center) > 1:
        d = np.where(ok, np.linalg.norm(np.diff(center, axis=0), axis=1), np.nan)
        near = _neighbor_median(d, JUMP_WINDOW)
        hit = ok & (d > JUMP_M) & (d > JUMP_SPIKE_RATIO * near)
        for i in np.flatnonzero(hit & ~np.r_[False, hit[:-1]]):    # 跳出去又跳回来是相邻两步，记一处
            jumps.append({"frame": int(scene.frames[i + 1]), "step_m": round(float(d[i]), 3),
                          "neighbor_m": round(float(near[i]), 3)})
    snaps, turns = [], []
    for part, v in limbs.items():
        u = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
        ang = np.degrees(np.arccos(np.clip(np.einsum("ni,ni->n", u[:-1], u[1:]), -1.0, 1.0)))
        turns += [{"part": part, "frame": int(scene.frames[i + 1]), "deg": round(float(ang[i]), 1)}
                  for i in np.where(ok & (ang > LIMB_TURN_DEG))[0]]
        # 单帧甩开按甲方原文：中间这一帧与前后两帧都差 LIMB_SNAP_DEG 以上，前后两步都得可判。
        # 前后两帧之间也差这么多的是匀速快挥（小臂每帧 35° 挥过去，每一帧都满足），原文照判，
        # 只记下前后两帧的夹角，消息里注明，便于复核和申诉
        skip = np.degrees(np.arccos(np.clip(np.einsum("ni,ni->n", u[:-2], u[2:]), -1.0, 1.0)))
        both = ok[:-1] & ok[1:] & (ang[:-1] > LIMB_SNAP_DEG) & (ang[1:] > LIMB_SNAP_DEG)
        snaps += [{"part": part, "frame": int(scene.frames[i + 1]),
                   "deg": round(float(min(ang[i], ang[i + 1])), 1),
                   "neighbor_deg": round(float(skip[i]), 1)} for i in np.where(both)[0]]
    return {"available": True,
            "jump_count": len(jumps), "jumps": sorted(jumps, key=lambda x: -x["step_m"])[:10],
            "snap_count": len(snaps),
            "swing_count": sum(1 for s in snaps if s["neighbor_deg"] >= LIMB_SNAP_DEG),
            "snaps": sorted(snaps, key=lambda x: -x["deg"])[:10],
            "turn_count": len(turns), "turns": sorted(turns, key=lambda x: -x["deg"])[:10]}


def _motion_findings(root: str, m: dict) -> list[dict]:
    out = []
    if m.get("jump_count"):
        j = m["jumps"][0]
        out.append({"id": "person_jump", "level": "fail",
                    "msg": f"{root} 镜头内有 {m['jump_count']} 处单帧跳动超过 {JUMP_M}m，最大在第 {j['frame']} 帧："
                           f"{j['step_m']:.2f}m（前后几帧每帧只动 {j['neighbor_m']:.2f}m 上下）"})
    if m.get("snap_count"):
        s = m["snaps"][0]
        swings = m.get("swing_count", 0)
        between = (f"前后两帧之间也差 {s['neighbor_deg']:.0f}°，属匀速快挥"
                   if s.get("neighbor_deg", 0) >= LIMB_SNAP_DEG
                   else f"而前后两帧之间只差 {s.get('neighbor_deg', 0):.0f}°（甩出去又回来）")
        out.append({"id": "limb_snap", "level": "fail",
                    "msg": f"{root} 有 {m['snap_count']} 处肢体单帧甩开"
                           + (f"（其中 {swings} 处前后两帧之间也差 {LIMB_SNAP_DEG:.0f}° 以上，属匀速快挥）"
                              if swings else "")
                           + f"，最严重在第 {s['frame']} 帧的{s['part']}：与前后两帧都差 {s['deg']:.0f}° 以上，"
                           + between})
    if m.get("turn_count"):
        t = m["turns"][0]
        out.append({"id": "limb_turn", "level": "fail",
                    "msg": f"{root} 有 {m['turn_count']} 处肢体单帧转动超过 {LIMB_TURN_DEG:.0f}°，"
                           f"最大在第 {t['frame']} 帧的{t['part']}：{t['deg']:.0f}°"})
    return out


def _motion_parts(scene: Scene, parts: dict[str, str]) -> dict:
    """部件角色：人的位置取躯干网格中心，肢体方向取部件的局部 z 轴（盒体部件的 z 轴就是骨段方向）。"""
    center = None
    if (torso := parts.get(TORSO)) is not None and (tv := scene.world_vertices(torso)) is not None:
        center = tv.mean(axis=1)
    limbs = {p: scene.world(parts[p])[:, :3, 2] for p in LIMBS if p in parts}
    return _motion(scene, center, limbs, _shown(scene, parts))


def _motion_bones(scene: Scene, motion: "BoneMotion") -> dict:
    """骨骼角色：人的位置取躯干骨段中点（没有躯干骨段时取形变网格的中心），肢体方向取骨段向量。"""
    if (seg := motion.segments.get(TORSO)) is not None:
        center = (seg[0] + seg[1]) / 2
    else:
        center = motion.body_points.mean(axis=1) if motion.body_points is not None else None
    limbs = {p: tail - head for p, (head, tail) in motion.segments.items() if p in LIMBS}
    return _motion(scene, center, limbs, np.ones(scene.frame_count, bool))


def _camera_motion(scene: Scene, footage_steps: list[float] | None) -> dict:
    """甲方的相机判据：同一镜头内、原片画面本身没动时，活动相机单帧跳动或焦距突变。

    footage_steps 是原片逐步的帧间差，按场景帧对齐（原片第 k 帧对场景第 frame_start + k 帧）。
    拿不到时只按切镜判，不看画面动没动。
    """
    active, n = scene.active_camera(), scene.frame_count
    cut = scene.cut_steps()
    moving = np.zeros(n - 1, bool)
    if footage_steps:
        f = np.asarray(footage_steps[:n - 1], float)
        moving[:len(f)] = f > FOOTAGE_MOVE_RATIO * max(float(np.median(f)), 1e-6)
    jumps, zooms = [], []
    for cam in {c for c in active if c in scene.objects}:
        ok = np.array([active[i] == cam == active[i + 1] for i in range(n - 1)], bool) & ~cut
        if not ok.any():
            continue
        w = scene.world(cam)
        t = np.linalg.norm(np.diff(w[:, :3, 3], axis=0), axis=1)
        r = w[:, :3, :3] / np.maximum(np.linalg.norm(w[:, :3, :3], axis=1, keepdims=True), 1e-9)
        a = np.degrees(np.arccos(np.clip((np.einsum("nij,nij->n", r[:-1], r[1:]) - 1) / 2, -1, 1)))
        t_med, a_med = float(np.median(t[ok])), float(np.median(a[ok]))
        hit = ok & ~moving & (((t > CAM_JUMP_M) & (t > CAM_JUMP_SPIKE * t_med))
                              | ((a > CAM_JUMP_DEG) & (a > CAM_JUMP_SPIKE * a_med)))
        jumps += [{"camera": cam, "frame": int(scene.frames[i + 1]), "step_m": round(float(t[i]), 3),
                   "step_deg": round(float(a[i]), 1), "usual_m": round(t_med, 4), "usual_deg": round(a_med, 2)}
                  for i in np.where(hit)[0]]
        if (p := scene.camera_params(cam)) is not None:
            z = p["ortho_scale"] if p["type"] == "ORTHO" else p["lens"]
            rel = np.diff(z) / np.maximum(np.abs(z[:-1]), 1e-9)
            zooms += [{"camera": cam, "frame": int(scene.frames[i + 1]), "from": round(float(z[i]), 2),
                       "to": round(float(z[i + 1]), 2), "rel": round(float(rel[i]), 3)}
                      for i in np.where(ok & ~moving & (np.abs(rel) > CAM_ZOOM_REL))[0]]
    jumps.sort(key=lambda j: -max(j["step_m"] / CAM_JUMP_M, j["step_deg"] / CAM_JUMP_DEG))
    zooms.sort(key=lambda z: -abs(z["rel"]))
    return {"available": True, "footage_motion_checked": bool(footage_steps),
            "jump_count": len(jumps), "jumps": jumps[:10], "zoom_count": len(zooms), "zooms": zooms[:10]}


def _camera_findings(c: dict) -> list[dict]:
    out = []
    if c.get("jump_count"):
        j = c["jumps"][0]
        out.append({"id": "camera_jump", "level": "fail",
                    "msg": f"镜头内相机有 {c['jump_count']} 处单帧跳动，最大在第 {j['frame']} 帧：{j['camera']} "
                           f"移动 {j['step_m']:.2f}m、转动 {j['step_deg']:.1f}°（平时每帧 {j['usual_m']:.3f}m、"
                           f"{j['usual_deg']:.2f}°），原片这一步没有切镜，画面本身也没有大动"})
    if c.get("zoom_count"):
        z = c["zooms"][0]
        out.append({"id": "camera_zoom_jump", "level": "fail",
                    "msg": f"镜头内相机焦距有 {c['zoom_count']} 处单帧突变，最大在第 {z['frame']} 帧："
                           f"{z['camera']} 从 {z['from']} 变到 {z['to']}（{z['rel']:+.0%}），原片画面本身没有大动"})
    return out


def _teleport(scene: Scene, parts: dict[str, str]) -> dict:
    """部件世界原点的帧间位移。跨切镜的步、任一端不可见的步不判。"""
    steps, skip = {}, {}
    cut = scene.cut_steps()
    for part, mesh in parts.items():
        d = np.linalg.norm(np.diff(_translation(scene.world(mesh)), axis=0), axis=1)
        if len(d):
            vis = scene.visibility(mesh)
            steps[part] = d
            skip[part] = cut | ~(vis[:-1] & vis[1:])
    return _teleport_from_steps(steps, scene.frames, scene.fps, skip)


def _visibility(scene: Scene, parts: dict[str, str]) -> dict:
    """突然出现/消失。读 hide 曲线还原可见区间，片中途切换才算问题。"""
    spans, mid_switch = {}, []
    cuts, at_cut = scene.cut_frames(), 0
    for part, mesh in parts.items():
        vis = scene.visibility(mesh)
        spans[part] = _intervals(vis, scene.frames)
        switch = np.where(np.diff(vis.astype(np.int8)) != 0)[0]
        for i in switch:
            frame = int(scene.frames[i + 1])
            if frame in cuts:
                at_cut += 1                               # 切镜时换人上下场是正常剪辑
                continue
            if scene.frame_start < frame <= scene.frame_end:
                mid_switch.append({"part": part, "frame": frame,
                                   "to": "可见" if vis[i + 1] else "隐藏"})

    signatures = {tuple(map(tuple, s)) for s in spans.values()}
    return {
        "available": True,
        "spans": spans,
        "mid_clip_switches": mid_switch[:10],
        "switches_at_cut": at_cut,
        "parts_disagree": len(signatures) > 1,
        "always_visible": all(s == [[scene.frame_start, scene.frame_end]]
                              for s in spans.values()),
    }


def _axis_endpoints(scene: Scene, name: str) -> tuple[np.ndarray, np.ndarray]:
    """部件沿自身 z 轴的两个端点，逐帧 (N,3)。盒体部件的 z 轴就是骨段方向。"""
    vw = scene.world_vertices(name)
    w = scene.world(name)
    axis = w[:, :3, 2]
    axis = axis / np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-12)
    center = vw.mean(axis=1)
    proj = np.einsum("nvi,ni->nv", vw - center[:, None, :], axis)
    return (center + axis * proj.min(axis=1)[:, None],
            center + axis * proj.max(axis=1)[:, None])


def _bone_length(scene: Scene, name: str) -> np.ndarray:
    lo, hi = _axis_endpoints(scene, name)
    return np.linalg.norm(hi - lo, axis=1)


def _obb_corners(scene: Scene, name: str) -> np.ndarray | None:
    """部件有向包围盒的 8 个世界角点 (N,8,3)。

    部件是盒体，直接取世界轴对齐包围盒会把旋转的肢体撑大很多，
    拿去判穿模会凭空多出十几厘米的"嵌入"。局部包围盒再变换过去才贴合。
    """
    v = scene.vertices(name)
    if v is None:
        return None
    lo, hi = v.min(axis=0), v.max(axis=0)
    corners = np.array([[x, y, z] for x in (lo[0], hi[0])
                        for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    w = scene.world(name)
    return np.einsum("nij,cj->nci", w[:, :3, :3], corners) + w[:, None, :3, 3]


def _rig_widgets(scene: Scene) -> set[str]:
    """Rigify 的控制器网格。

    它们不挂在骨架的父子链下，而是放在 WGTS 集合里充当骨骼的自定义形状，
    本身不是场景结构，也不是角色身体。实测一个包里能有两百多个，
    混进场景面里会被当成静物判悬空，也会被当成碰撞体。
    """
    return {name for name, obj in scene.objects.items()
            if obj.get("type") == "MESH"
            and (any("WGTS" in c for c in obj.get("collections") or [])
                 or name.rsplit("_", 1)[-1].startswith("WGT-")
                 or name.startswith("WGT-"))}


def _all_character_meshes(scene: Scene) -> set[str]:
    """角色自身的网格名，含骨架控制器。

    用来把"撞到别的角色"与"撞到场景"区分开，也用来把角色排除在场景面之外。
    """
    owned: set[str] = set(_rig_widgets(scene))
    for root, info in scene.characters().items():
        owned |= set((info.get("parts") or {}).values())
        owned |= _character_meshes(scene, root, info.get("rig"))
    return owned


def _penetration_threshold(height_m: float | None) -> float:
    """穿模阈值。随角色身高缩放，拿不到身高时退回绝对值。"""
    if not height_m:
        return PENETRATION_M
    return max(PENETRATION_MIN_M, height_m * PENETRATION_BODY_FRAC)


def _penetration_findings(root: str, pen: dict, height_m: float | None) -> list[dict]:
    """穿模结论。刚过线的只告警，深到明显不合理才判不合格。"""
    if not pen.get("available"):
        return []
    worst = pen["worst"]
    limit = _penetration_threshold(height_m)
    depth = worst["depth_m"]
    if depth <= limit:
        return []
    # 深到不可能是真穿模：多半撞上了远景背板这类开放网格，凸体假设在那里不成立
    if height_m and depth > height_m * PENETRATION_IMPLAUSIBLE_X:
        return [{
            "id": "penetration_implausible", "level": "info",
            "msg": f"{root} 的 {worst['part']} 对 {worst['object']} 测出 {depth:.1f}m 嵌入深度，"
                   f"超过自身身高 {height_m:.2f}m 的 {PENETRATION_IMPLAUSIBLE_X:.0f} 倍，"
                   f"几何上不可能——该物件多半是远景背板一类的开放网格，"
                   f"凸体判定在那里不成立，本项不作数",
        }]
    # 贴身接触的两个角色网格天然互相重叠，门槛放宽
    factor = PENETRATION_CHARACTER_X if worst.get("is_character") else PENETRATION_FAIL_X
    target = "另一个角色的 " if worst.get("is_character") else ""
    return [{
        "id": "penetration", "level": "fail" if depth > limit * factor else "warn",
        "msg": f"{root} 的 {worst['part']} 在第 {worst['frame']} 帧嵌入{target}"
               f"{worst['object']} {depth:.3f}m（阈值 {limit:.3f}m）",
    }]


def _colliders(scene: Scene, exclude: set[str], others: set[str]):
    """逐个产出能当碰撞体的场景网格：(名字, 逐帧世界顶点, 实心块列表, 是否含开口块)。

    场景网格只取封闭的连通块（见 _mesh_solids）；别的角色的部件是凸的基本体，
    整体按凸体判（人偶的头在脖子处留了口，不能按"封闭"筛）。
    """
    for name, obj in scene.objects.items():
        if obj["type"] != "MESH" or name in exclude:
            continue
        if not scene.visibility(name).any():
            continue                     # 整段都不可见的物件不该当碰撞体
        vw = scene.world_vertices(name)
        if vw is None:
            continue
        if name in others:
            planes = scene.world_face_planes(name)
            if planes is not None:
                yield name, vw, [(vw.min(axis=1), vw.max(axis=1), planes, None)], False
            continue
        solids, n_open = _mesh_solids(scene, name)
        pieces = []
        for solid in solids:
            sub = vw[:, solid["verts"], :]
            pieces.append((sub.min(axis=1), sub.max(axis=1),
                           _solid_planes(vw, solid) if solid["convex"] else None, solid))
        if pieces or n_open:
            yield name, vw, pieces, bool(n_open)


def _piece_depth(vw: np.ndarray, piece: tuple, pts: np.ndarray,
                 live: np.ndarray) -> np.ndarray | None:
    """点集 (N,C,3) 落进一个实心块的深度 (N,C)，不在体内为 0；live 是逐帧两方都可见。

    凸块用外向平面：到每张面的有符号距离全为负才在体内，深度是最浅的那一面。
    非凸块用射线奇偶判内外，深度取到表面三角形的最近距离。
    """
    box_lo, box_hi, planes, solid = piece
    in_box = live[:, None] & np.all((pts >= box_lo[:, None, :]) & (pts <= box_hi[:, None, :]),
                                    axis=2)
    if not in_box.any():
        return None
    if planes is not None:
        signed = np.einsum("nci,nfi->ncf", pts, planes[:, :, :3]) + planes[:, None, :, 3]
        return np.where(in_box, -signed.max(axis=2), 0.0)
    depth = np.zeros(in_box.shape)
    tri = solid["tris"]
    for i in np.where(in_box.any(axis=1))[0]:
        cs = np.where(in_box[i])[0]
        a, b, c = vw[i, tri[:, 0]], vw[i, tri[:, 1]], vw[i, tri[:, 2]]
        inside = _inside_closed(pts[i, cs], a, b, c)
        if inside.any():
            depth[i, cs[inside]] = _dist_to_tris(pts[i, cs[inside]], a, b, c)
    return depth


def _penetration(scene: Scene, parts: dict[str, str],
                 characters: set[str] | None = None) -> dict:
    """角色部件嵌入场景结构：有向包围盒角点落进场景实心块内部的深度。

    只判封闭的块（见 _mesh_solids）；凸块用平面判，非凸块用射线奇偶判内外、到表面的最近距离算深度。
    部件或物体任一方在这一帧隐藏，就不判。
    """
    corners = {part: c for part, mesh in parts.items()
               if (c := _obb_corners(scene, mesh)) is not None}
    if not corners:
        return {"available": False}
    part_vis = {part: scene.visibility(parts[part]) for part in corners}

    others = (characters or set()) - set(parts.values())
    worst = {"depth_m": 0.0, "part": None, "object": None, "frame": None,
             "is_character": False}
    open_meshes = []
    for name, vw, pieces, is_open in _colliders(scene, set(parts.values()), others):
        if is_open:
            open_meshes.append(name)
        obj_vis = scene.visibility(name)
        for piece in pieces:
            for p, pts in corners.items():
                depth = _piece_depth(vw, piece, pts, obj_vis & part_vis[p])
                if depth is None:
                    continue
                i = int(depth.max(axis=1).argmax())
                if (dm := float(depth[i].max())) > worst["depth_m"]:
                    worst = {"depth_m": dm, "part": p, "object": name,
                             "frame": int(scene.frames[i]), "is_character": name in others}
    return {"available": True, "worst": worst, "open_meshes_skipped": open_meshes[:20],
            "detected": worst["depth_m"] > PENETRATION_M}   # 兼容旧字段，判定见 findings


def _foot_slide(scene: Scene, parts: dict[str, str], fps: float) -> dict:
    """脚滑：脚真正踩在地上的那几帧里，接触点仍在水平移动。

    判支撑脚要严。走路时摆动腿离地才几厘米，若把它也当成着地，
    摆动相本就正常的高速就会被当成脚滑报出来。
    """
    anchors, gaps = {}, {}
    exclude = set(parts.values())
    for part in (s for s in FEET if s in parts):
        mesh = parts[part]
        vw = scene.world_vertices(mesh)
        if vw is None:
            continue
        low = vw[np.arange(len(vw)), vw[:, :, 2].argmin(axis=1)]
        support = _support_height(scene, exclude, low[:, :2], low[:, 2])
        gaps[part] = low[:, 2] - np.where(np.isfinite(support), support, low[:, 2])
        # 接触点取小腿下端的中心而不是最低顶点：脚一转，最低顶点会在脚跟脚尖之间
        # 来回跳，凭空造出每帧十几厘米的"位移"。
        a, b = _axis_endpoints(scene, mesh)
        anchors[part] = np.where((a[:, 2] <= b[:, 2])[:, None], a, b)
    if not anchors:
        return {"available": False}

    lowest = np.stack([gaps[p] for p in anchors]).argmin(axis=0)
    shown = _shown(scene, parts)
    worst = {"median_speed_mps": 0.0, "peak_speed_mps": 0.0,
             "part": None, "frames": None}
    contact_frac, segments = 0.0, 0

    for k, p in enumerate(anchors):
        # 支撑脚必须贴地，且是两脚中较低的那只
        contact = (gaps[p] < CONTACT_GAP_M) & (lowest == k) & shown
        contact_frac = max(contact_frac, float(contact.mean()))
        speed = np.linalg.norm(np.diff(anchors[p][:, :2], axis=0), axis=1) * fps
        cuts = scene.cut_steps()
        if len(cuts) == len(speed):
            speed = np.where(cuts, 0.0, speed)   # 切镜处的换位不是脚滑
        for a, b in _intervals(contact, scene.frames):
            i0, i1 = int(a - scene.frame_start), int(b - scene.frame_start)
            if i1 - i0 + 1 < MIN_CONTACT_FRAMES:
                continue                                     # 太短，算不上一个支撑相
            seg = speed[i0:i1]
            if not len(seg):
                continue
            segments += 1
            # 看整段的中位速度。只看峰值的话，摆动腿贴着台阶掠过就会被当成打滑。
            med = float(np.median(seg))
            if med > worst["median_speed_mps"]:
                worst = {"median_speed_mps": med, "peak_speed_mps": float(seg.max()),
                         "part": p, "frames": [int(a), int(b)]}

    return {"available": True, "worst": worst, "contact_frac": contact_frac,
            "stance_segments": segments,
            "detected": worst["median_speed_mps"] > FOOT_SLIDE_MPS}


def _joints(scene: Scene, parts: dict[str, str]) -> dict:
    """关节脱节：相邻部件端点间距相对自身基线是否突然变大。

    判据只能是相对的。肩和髋本来就长在躯干侧面而不是躯干 z 轴的端点上，
    端点间距天然有二十多厘米，那是结构，不是缺陷；真脱节表现为间距离开常值。
    """
    ends = {part: _axis_endpoints(scene, mesh) for part, mesh in parts.items()}
    # 隐藏的帧不计：出画期间部件不再更新或被挪走，间距没有意义，也不该进基线
    vis = {part: scene.visibility(mesh) for part, mesh in parts.items()}

    worst = {"excess_m": 0.0, "gap_m": 0.0, "baseline_m": 0.0,
             "joint": None, "frame": None}
    details = {}
    for a, b in JOINT_PAIRS:
        if a not in ends or b not in ends:
            continue
        gaps = np.min(np.stack([np.linalg.norm(x - y, axis=1)
                                for x in ends[a] for y in ends[b]]), axis=0)
        live = vis[a] & vis[b]
        if not live.any():
            continue
        baseline = float(np.median(gaps[live]))
        excess = np.where(live, gaps - baseline, -np.inf)
        i = int(excess.argmax())
        details[f"{a}-{b}"] = {"baseline_m": baseline, "max_excess_m": float(excess[i])}
        if excess[i] > worst["excess_m"]:
            worst = {"excess_m": float(excess[i]), "gap_m": float(gaps[i]),
                     "baseline_m": baseline, "joint": f"{a}-{b}",
                     "frame": int(scene.frames[i])}
    return {"available": bool(details), "worst": worst, "joints": details,
            "detected": worst["excess_m"] > JOINT_GAP_M}


def _body_scale(scene: Scene, parts: dict[str, str]) -> dict:
    """人体尺度：身高与骨段长度是否落在人体测量学区间。"""
    head = parts.get(HEAD)
    feet = [parts[s] for s in FEET if s in parts]
    if not head or not feet:
        return {"available": False}

    bones = {part: float(np.median(_bone_length(scene, mesh)))
             for part, mesh in parts.items()}
    # 身高要按骨段长度累加。直接取头顶减脚底，角色一蹲下就会被算成一米出头。
    height = sum(bones.get(s, 0.0) for s in (HEAD, TORSO, "左大腿", "左小腿"))
    standing = float(np.max(scene.world_vertices(head)[:, :, 2].max(axis=1)
                            - np.min(np.stack([scene.world_vertices(f)[:, :, 2].min(axis=1)
                                               for f in feet]), axis=0)))
    lo, hi = HUMAN_HEIGHT_RANGE
    return {"available": True, "height_m": height,
            "max_standing_extent_m": standing, "bones_m": bones,
            "in_range": lo <= height <= hi}


def _floating_objects(scene: Scene, character_parts: set[str]) -> dict:
    """静态物件悬浮：底面离地却不与任何其他物件接触。

    挂在墙上的屋檐、窗框会因为与墙体相交而自动豁免，不需要白名单。
    """
    boxes = {}
    for name, obj in scene.objects.items():
        if obj["type"] != "MESH" or name in character_parts:
            continue
        vw = scene.world_vertices(name)
        if vw is not None:
            boxes[name] = (vw.min(axis=(0, 1)), vw.max(axis=(0, 1)))
    if len(boxes) < 2:
        return {"available": False}

    floor = min(lo[2] for lo, _ in boxes.values())
    m = OBJECT_FLOAT_M
    floating = []
    for name, (lo, hi) in boxes.items():
        if lo[2] <= floor + m:
            continue                                        # 落地
        attached = any(
            other != name
            and np.all(np.minimum(hi, o_hi) - np.maximum(lo, o_lo) > -m)
            for other, (o_lo, o_hi) in boxes.items())
        if not attached:
            floating.append({"object": name, "bottom_z": float(lo[2]),
                             "height_above_floor_m": float(lo[2] - floor)})
    floating.sort(key=lambda f: -f["height_above_floor_m"])
    return {"available": True, "floor_z": float(floor),
            "objects_checked": len(boxes), "floating": floating[:10]}


def _scale(scene: Scene, parts: dict[str, str]) -> dict:
    """缩放突变。角色没有骨架，scale_z 承载骨段长度，x/y 本该恒定。"""
    worst = {"axis": None, "rel": 0.0, "part": None, "frame": None}
    xy_drift = 0.0
    cut = scene.cut_steps()
    for part, mesh in parts.items():
        vis = scene.visibility(mesh)
        live = ~cut & vis[:-1] & vis[1:]                  # 跨切镜、任一端隐藏的步不判
        curves = scene.curves(mesh)
        props = scene.objects[mesh]["props"]
        for axis in range(3):
            v = fcurve.sample(curves, "scale", axis, scene.frames,
                              props.get("scale", [1, 1, 1])[axis])
            base = np.where(np.abs(v[:-1]) > 1e-9, np.abs(v[:-1]), 1.0)
            rel = np.where(live, np.abs(np.diff(v)) / base, 0.0)
            if axis < 2:
                xy_drift = max(xy_drift, float(rel.max()) if len(rel) else 0.0)
            if len(rel) and rel.max() > worst["rel"]:
                i = int(rel.argmax())
                worst = {"axis": "xyz"[axis], "rel": float(rel[i]), "part": part,
                         "frame": int(scene.frames[i + 1])}
    return {"available": True, "worst_jump": worst, "xy_max_drift": xy_drift}


PROBE_TIMEOUT_S = 900


def probe_bones(clip_dir: Path, blend_rel: str | None,
                mapping: dict[str, dict]) -> dict:
    """开 Blender 把骨骼角色逐帧采下来。

    这一步只为骨骼角色跑，部件角色用不上。拿不到就返回 available=False，
    由调用方决定降级成哪些检查，绝不拿近似值去判。
    """
    from . import manifest                      # 复用它的 Blender 定位逻辑

    blender = manifest.find_blender()
    if blender is None:
        return {"available": False,
                "reason": "没找到 Blender，骨骼角色的肢体位置取不到"}
    if not blend_rel or not (clip_dir / blend_rel).exists():
        return {"available": False, "reason": "没有主工程 .blend，无法求值骨骼"}

    script = Path(__file__).with_name("blender_probe.py")
    with tempfile.TemporaryDirectory(prefix="qc_bones_") as tmp:
        tmp = Path(tmp)
        map_path, out_path = tmp / "mapping.json", tmp / "probe.json"
        map_path.write_text(json.dumps(mapping, ensure_ascii=False), encoding="utf-8")
        cmd = [blender, "--factory-startup", "--disable-autoexec",
               "-b", str((clip_dir / blend_rel).resolve()), "--python-exit-code", "1",
               "-P", str(script), "--", str(map_path), str(out_path)]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True,
                               errors="replace", timeout=PROBE_TIMEOUT_S)
        except (OSError, subprocess.SubprocessError) as exc:
            return {"available": False, "reason": f"Blender 采样失败: {exc}"}
        if r.returncode != 0 or not out_path.exists():
            tail = ((r.stdout or "") + (r.stderr or ""))[-600:]
            return {"available": False, "reason": f"Blender 没有产出采样: {tail}"}
        data = json.loads(out_path.read_text(encoding="utf-8"))

    return {"available": True, "data": data}


class BoneMotion:
    """一个骨骼角色的逐帧采样。把 Blender 采回来的点摆成几何层要的形状。"""

    def __init__(self, sample: dict, root: str, expected_frames=None):
        frames = sample.get("frames") or []
        self.frame_count = len(frames)
        self.frames_match = (expected_frames is None
                             or frames == [int(f) for f in expected_frames])

        def points(raw, shape):
            try:
                array = np.asarray(raw, float)
            except (TypeError, ValueError):
                return None
            return (array if self.frames_match and self.frame_count > 0
                    and array.shape == shape and np.isfinite(array).all() else None)

        self.segments = {}
        for part, ends in ((sample.get("segments") or {}).get(root) or {}).items():
            if part not in PARTS or not isinstance(ends, dict):
                continue
            head = points(ends.get("head"), (self.frame_count, 3))
            tail = points(ends.get("tail"), (self.frame_count, 3))
            if head is not None and tail is not None:
                self.segments[part] = (head, tail)
        # Never drop empty frames: doing so shifts all subsequent samples onto
        # the wrong scene frames and can turn a sampling gap into a false result.
        self.body_low = points((sample.get("body_low") or {}).get(root), (self.frame_count, 3))
        raw_points = (sample.get("body_points") or {}).get(root) or []
        # 逐帧点数相同才能堆成一个数组；形变网格顶点数不变，正常都相同
        counts = {len(p) for p in raw_points if isinstance(p, list)}
        self.body_points = (points(raw_points, (self.frame_count, next(iter(counts)), 3))
                            if len(counts) == 1 and counts != {0} else None)

    @property
    def available(self) -> bool:
        return bool(self.segments) and self.body_low is not None

    def length(self, part: str) -> float:
        head, tail = self.segments[part]
        return float(np.median(np.linalg.norm(tail - head, axis=1)))


def _floating_bones(scene: Scene, motion: BoneMotion, exclude: set[str]) -> dict:
    """足底间隙。骨骼角色的足底取形变网格的逐帧最低点，判据与部件角色一致。"""
    low = motion.body_low
    foot_z, foot_xy = low[:, 2], low[:, :2]
    support, _ = _ground(scene, exclude, foot_xy, foot_z)
    fallback = float(np.percentile(foot_z, GROUND_PERCENTILE))
    unsupported = ~np.isfinite(support)
    support = np.where(unsupported, fallback, support)

    seated = None
    if (pelvis := _pelvis_bones(motion)) is not None:
        seated = _seated(scene, exclude, pelvis[:, :2], pelvis[:, 2])
    return _floating_stats(foot_z - support, unsupported, scene.frames, seated)


def _pelvis_bones(motion: BoneMotion) -> np.ndarray | None:
    """骨骼角色没有躯干网格，用躯干骨段的下端近似臀部位置。"""
    if (seg := motion.segments.get(TORSO)) is None:
        return None
    head, tail = seg
    return np.where((head[:, 2] <= tail[:, 2])[:, None], head, tail)


def _seat_bones(motion: BoneMotion) -> np.ndarray | None:
    """骨骼角色的臀部接触点。躯干骨段下端是髋关节，在身体里面、比臀部表面高十来厘米，
    坐着时它离座面总差这一截；取它附近（水平 SEAT_NEAR_M、往下 SEAT_DROP_M 内）形变网格的最低点。"""
    pelvis, pts = _pelvis_bones(motion), motion.body_points
    if pelvis is None or pts is None:
        return pelvis
    near = ((np.linalg.norm(pts[:, :, :2] - pelvis[:, None, :2], axis=2) < SEAT_NEAR_M)
            & (pts[:, :, 2] <= pelvis[:, None, 2]) & (pts[:, :, 2] >= pelvis[:, None, 2] - SEAT_DROP_M))
    z = np.where(near, pts[:, :, 2], np.inf)
    lowest = pts[np.arange(len(pts)), z.argmin(axis=1)]
    return np.where(np.isfinite(z.min(axis=1))[:, None], lowest, pelvis)


def _teleport_bones(scene: Scene, motion: BoneMotion) -> dict:
    """骨段起点的帧间位移。判据与部件角色共用，跨切镜的步不判。"""
    steps, skip = {}, {}
    cut = scene.cut_steps()
    for part, (head, _) in motion.segments.items():
        d = np.linalg.norm(np.diff(head, axis=0), axis=1)
        if len(d):
            steps[part] = d
            skip[part] = cut[:len(d)]
    return _teleport_from_steps(steps, scene.frames, scene.fps, skip)


def _penetration_bones(scene: Scene, motion: BoneMotion, exclude: set[str],
                       characters: set[str] | None = None) -> dict:
    """角色嵌入场景结构：形变网格上的采样点落进场景面内部的深度。

    部件角色用有向包围盒的角点，骨骼角色直接用表面采样点，判据和阈值不变。
    """
    pts = motion.body_points
    if pts is None:
        return {"available": False}

    others = (characters or set()) - exclude
    worst = {"depth_m": 0.0, "part": "角色网格", "object": None, "frame": None,
             "is_character": False}
    open_meshes = []
    for name, vw, pieces, is_open in _colliders(scene, exclude, others):
        if is_open:
            open_meshes.append(name)
        obj_vis = scene.visibility(name)
        for piece in pieces:
            depth = _piece_depth(vw, piece, pts, obj_vis)
            if depth is None:
                continue
            i = int(depth.max(axis=1).argmax())
            if (dm := float(depth[i].max())) > worst["depth_m"]:
                worst = {"depth_m": dm, "part": "角色网格", "object": name,
                         "frame": int(scene.frames[i]), "is_character": name in others}
    return {"available": True, "worst": worst, "open_meshes_skipped": open_meshes[:20],
            "detected": worst["depth_m"] > PENETRATION_M}   # 兼容旧字段，判定见 findings


def _foot_slide_bones(scene: Scene, motion: BoneMotion, floating: dict,
                      fps: float) -> dict:
    """脚滑。踝关节取小腿骨段的下端，着地与否以足底间隙为准。"""
    ankles = {}
    for part in FEET:
        if part not in motion.segments:
            continue
        head, tail = motion.segments[part]
        ankles[part] = np.where((head[:, 2] <= tail[:, 2])[:, None], head, tail)
    if not ankles or not floating.get("available"):
        return {"available": False}

    # 着地判据回到足底：形变网格最低点贴地才算踩实。哪只脚在承重，
    # 看两只踝的相对高低——摆动腿的踝一定更高。
    contact_all = _foot_gap(scene, motion) < CONTACT_GAP_M
    lowest = np.stack([ankles[p][:, 2] for p in ankles]).argmin(axis=0)

    worst = {"median_speed_mps": 0.0, "peak_speed_mps": 0.0,
             "part": None, "frames": None}
    contact_frac, segments = 0.0, 0
    for k, part in enumerate(ankles):
        contact = contact_all & (lowest == k)
        contact_frac = max(contact_frac, float(contact.mean()))
        speed = np.linalg.norm(np.diff(ankles[part][:, :2], axis=0), axis=1) * fps
        cuts = scene.cut_steps()
        if len(cuts) == len(speed):
            speed = np.where(cuts, 0.0, speed)   # 切镜处的换位不是脚滑
        for a, b in _intervals(contact, scene.frames):
            i0, i1 = int(a - scene.frame_start), int(b - scene.frame_start)
            if i1 - i0 + 1 < MIN_CONTACT_FRAMES:
                continue
            seg = speed[i0:i1]
            if not len(seg):
                continue
            segments += 1
            med = float(np.median(seg))
            if med > worst["median_speed_mps"]:
                worst = {"median_speed_mps": med, "peak_speed_mps": float(seg.max()),
                         "part": part, "frames": [int(a), int(b)]}

    return {"available": True, "worst": worst, "contact_frac": contact_frac,
            "stance_segments": segments,
            "detected": worst["median_speed_mps"] > FOOT_SLIDE_MPS}


def _foot_gap(scene: Scene, motion: BoneMotion) -> np.ndarray:
    """足底到支撑面的逐帧间隙。判着地要按帧看，不能只拿统计量。"""
    low = motion.body_low
    support = _support_height(scene, set(), low[:, :2], low[:, 2])
    return low[:, 2] - np.where(np.isfinite(support), support, low[:, 2])


def _body_scale_bones(motion: BoneMotion) -> dict:
    """人体尺度。骨段长度直接来自骨骼，比包围盒更准。"""
    bones = {part: motion.length(part) for part in motion.segments}
    if HEAD not in bones or TORSO not in bones:
        return {"available": False}
    height = sum(bones.get(s, 0.0) for s in (HEAD, TORSO, "左大腿", "左小腿"))
    lo, hi = HUMAN_HEIGHT_RANGE
    return {"available": True, "height_m": height, "bones_m": bones,
            "max_standing_extent_m": None, "in_range": lo <= height <= hi}


def _character_meshes(scene: Scene, root: str, rig: str | None) -> set[str]:
    """角色自身的形变网格名：root 与 rig 名下（含多层父子）的所有 MESH。

    穿模/悬浮判定要把角色自己的网格排除在"场景面"之外，否则会拿角色自身当支撑面
    或碰撞体。骨骼角色在 scene.json 里 parts 为空，只能顺着父子链把自己的网格收齐。
    """
    owned = {n for n in (root, rig) if n}
    changed = True
    while changed:
        changed = False
        for name, obj in scene.objects.items():
            if name not in owned and obj.get("parent") in owned:
                owned.add(name)
                changed = True
    return {name for name in owned
            if (o := scene.objects.get(name)) and o.get("type") == "MESH"}


def _check_bones(scene: Scene, root: str, info: dict, sample: dict,
                 findings: list[dict], airborne: bool) -> dict:
    """骨骼绑定角色的几何检查。肢体位置来自 Blender 采样（sample），
    判据与阈值沿用部件角色；可见性/缩放/关节这几项对骨骼不适用，不做。"""
    result = {"kind": "bones", "parts": 0,
              "checked": {"contact": False, "motion": False},
              "missing_parts": list(PARTS)}
    if not sample.get("available") or not sample.get("data"):
        # 采样整体拿不到（没 Blender 或没主工程），run() 已统一记过 bones_unprobed
        return result

    motion = BoneMotion(sample["data"], root, scene.frames)
    result["missing_parts"] = [part for part in PARTS if part not in motion.segments]
    result["parts"] = len(motion.segments)
    if not motion.available:
        findings.append({
            "id": "bones_unprobed", "level": "warn",
            "msg": f"{root} 的人物身体和动作数据没有读全，本次未完成接触和动作检查"
                   f"（已读到 {len(motion.segments)}/{len(PARTS)} 个身体部位"
                   + ("，未取得身体表面数据" if motion.body_low is None else "") + "）",
        })
        return result

    if result["missing_parts"]:
        findings.append({
            "id": "bones_partial", "level": "warn",
            "msg": f"{root} 只完成部分身体部位的检查，未读到："
                   + "、".join(result["missing_parts"]),
        })

    exclude = _character_meshes(scene, root, info.get("rig"))
    floating = _floating_bones(scene, motion, exclude)
    contact = _contact(scene, exclude, motion.body_low, _seat_bones(motion),
                       np.ones(scene.frame_count, bool), _all_character_meshes(scene))
    move = _motion_bones(scene, motion)
    tele = _teleport_bones(scene, motion)
    pen = _penetration_bones(scene, motion, exclude, _all_character_meshes(scene))
    slide = _foot_slide_bones(scene, motion, floating, scene.fps)
    body = _body_scale_bones(motion)
    result = {"kind": "bones", "parts": len(motion.segments),
              "checked": {"contact": bool(contact.get("available")),
                          "motion": bool(move.get("available")) and not result["missing_parts"]},
              "missing_parts": result["missing_parts"],
              "floating": floating, "contact": contact, "motion": move, "teleport": tele,
              "penetration": pen, "foot_slide": slide, "body": body}

    findings += _contact_findings(root, contact, airborne)
    findings += _motion_findings(root, move)
    if floating.get("available") and floating["frac_above_float"] > 0:
        # 严重档由 score 的 floating_severe 单独作为否决项，这里只记一次，不重复处罚
        findings.append({
            "id": "floating", "level": "warn",
            "msg": f"{root} 有 {floating['frac_above_float']:.1%} 的帧足底高于支撑面 "
                   f"{FLOAT_GAP_M}m 以上，最大 {floating['max_gap_m']:.3f}m"
                   f"（第 {floating['worst_frames'][:3]} 帧）",
        })
    findings += _teleport_findings(root, tele)
    findings += _penetration_findings(root, pen, (body or {}).get("height_m"))
    if slide.get("detected"):
        x = slide["worst"]
        findings.append({
            "id": "foot_slide", "level": "warn",
            "msg": f"{root} 的 {x['part']} 在第 {x['frames'][0]}-{x['frames'][1]} 帧"
                   f"支撑期间持续水平滑动，中位 {x['median_speed_mps']:.2f} m/s"
                   f"（峰值 {x['peak_speed_mps']:.2f}）",
        })
    if body.get("available") and not body["in_range"]:
        findings.append({
            "id": "body_height", "level": "warn",
            "msg": f"{root} 骨段累加身高 {body['height_m']:.2f}m，超出 "
                   f"{HUMAN_HEIGHT_RANGE[0]}-{HUMAN_HEIGHT_RANGE[1]}m，"
                   f"该区间已放宽到可容纳儿童，超出多半是缩放出了问题",
        })
    return result


def run(clip_dir: Path, cut_frames: list[int] | None = None,
        footage_res: tuple[int, int] | None = None, footage_steps: list[float] | None = None,
        padding: dict | None = None) -> dict:
    """跑完一条数据的几何检查。cut_frames 是像素层从原片检出的硬切（解码帧序号，0 起），
    footage_res 是原片的宽高、padding 是原片的对称黑边（这两样交付声明的核对要用），
    footage_steps 是原片逐步的帧间差（相机跳变要对照）。"""
    findings: list[dict] = []
    path = config.scene_json_path(clip_dir)
    if not path.exists():
        return {"findings": [{"id": "scene_missing", "level": "fail",
                              "msg": f"找不到 {path.name}"}], "characters": {}}
    try:
        scene = Scene(path)
    except (ValueError, KeyError, OSError) as exc:
        return {"findings": [{"id": "scene_parse", "level": "fail",
                              "msg": f"scene.json 解析失败: {exc}"}], "characters": {}}

    for k in cut_frames or []:
        scene.extra_cuts[scene.frame_start + int(k)] = "原片硬切"
    if cuts := scene.cut_frames():
        findings.append({
            "id": "teleport_cut_skip", "level": "info",
            "msg": f"切镜处的位移不判瞬移：第 {list(cuts)[:8]} 帧"
                   f"（{'；'.join(sorted(set(cuts.values())))[:120]}）",
        })

    characters = scene.characters()
    if not characters:
        findings.append({"id": "no_character", "level": "warn",
                         "msg": "场景里没有找到角色"})
    findings += package.check(clip_dir, scene, characters, footage_res, padding)
    camera = _camera_motion(scene, footage_steps)
    findings += _camera_findings(camera)

    # 骨骼角色的肢体位置得去 Blender 里取，一条数据只开一次，所有角色一起采
    bone_roots = {r: i for r, i in characters.items() if i["kind"] == "bones"}
    sample: dict = {"available": False, "reason": "没有骨骼角色"}
    if bone_roots:
        # 按角色根归类，但带上真正的骨架对象名——根常是空物体，骨架另在 i["rig"]
        mapping = {r: {"rig": i["rig"],
                       "bones": scenedoc.resolve_bones(scene.doc, i["rig"])}
                   for r, i in bone_roots.items()}
        # 骨骼求值要在主工程 .blend 里做，文件名含 clip id，按通配定位
        blends = sorted(clip_dir.glob("model_3d/*.blend"))
        blend_rel = str(blends[0].relative_to(clip_dir)) if blends else None
        sample = probe_bones(clip_dir, blend_rel, mapping)
        if not sample["available"]:
            findings.append({
                "id": "bones_unprobed", "level": "warn",
                "msg": f"{'、'.join(bone_roots)} 是骨骼绑定角色，肢体位置由 IK 和约束"
                       f"算出，scene.json 里没有，本次未做肢体级检查："
                       f"{sample['reason']}",
            })

    declared = _declared_airborne(clip_dir)

    def airborne(root: str, info: dict) -> bool:
        return bool(declared & {"*", root, info.get("rig")})

    result = {}
    for root, info in characters.items():
        kind, parts = info["kind"], info["parts"]
        if kind == "whole":
            findings.append({
                "id": "character_not_segmented", "level": "warn",
                "msg": f"{root} 是一整张网格，分不出肢体，"
                       f"悬浮、穿模、脚滑、关节这几项无从判定",
            })
            result[root] = {"kind": kind, "parts": 0}
            continue
        if kind == "bones":
            result[root] = _check_bones(scene, root, info, sample, findings, airborne(root, info))
            continue

        if missing := [s for s in PARTS if s not in parts]:
            findings.append({"id": "parts_missing", "level": "warn",
                             "msg": f"{root} 缺少部件：{'、'.join(missing)}"})

        float_, tele = _floating(scene, parts), _teleport(scene, parts)
        contact = _contact_parts(scene, parts, _all_character_meshes(scene))
        move = _motion_parts(scene, parts)
        vis, scl = _visibility(scene, parts), _scale(scene, parts)
        pen = _penetration(scene, parts, _all_character_meshes(scene))
        slide = _foot_slide(scene, parts, scene.fps)
        joints, body = _joints(scene, parts), _body_scale(scene, parts)
        result[root] = {"kind": kind, "parts": len(parts),
                        "floating": float_, "contact": contact, "motion": move, "teleport": tele,
                        "visibility": vis, "scale": scl, "penetration": pen,
                        "foot_slide": slide, "joints": joints, "body": body}

        findings += _contact_findings(root, contact, airborne(root, info))
        findings += _motion_findings(root, move)
        if float_.get("available") and float_["frac_above_float"] > 0:
            # 严重档由 score 的 floating_severe 单独否决，这里不重复处罚
            findings.append({
                "id": "floating", "level": "warn",
                "msg": f"{root} 有 {float_['frac_above_float']:.1%} 的帧足底高于支撑面 "
                       f"{FLOAT_GAP_M}m 以上，最大 {float_['max_gap_m']:.3f}m"
                       f"（第 {float_['worst_frames'][:3]} 帧）",
            })
        findings += _teleport_findings(root, tele)
        if vis["parts_disagree"]:
            findings.append({"id": "visibility_disagree", "level": "fail",
                             "msg": f"{root} 各部件的可见区间不一致，会出现半个人"})
        if vis["mid_clip_switches"]:
            s = vis["mid_clip_switches"][0]
            findings.append({
                "id": "mid_clip_visibility", "level": "warn",
                "msg": f"{root} 在片中途改变可见性：第 {s['frame']} 帧 {s['part']} "
                       f"转为{s['to']}（共 {len(vis['mid_clip_switches'])} 处）",
            })
        w = scl["worst_jump"]
        if w["rel"] > SCALE_JUMP_REL:
            findings.append({
                "id": "scale_jump", "level": "warn",
                "msg": f"{root} 的 {w['part']} 在第 {w['frame']} 帧 scale_{w['axis']} "
                       f"单帧变化 {w['rel']:.1%}",
            })
        findings += _penetration_findings(root, pen, (body or {}).get("height_m"))
        if slide.get("detected"):
            x = slide["worst"]
            findings.append({
                "id": "foot_slide", "level": "warn",
                "msg": f"{root} 的 {x['part']} 在第 {x['frames'][0]}-{x['frames'][1]} 帧"
                       f"支撑期间持续水平滑动，中位 {x['median_speed_mps']:.2f} m/s"
                       f"（峰值 {x['peak_speed_mps']:.2f}）",
            })
        if joints.get("detected"):
            x = joints["worst"]
            findings.append({
                "id": "joint_gap", "level": "fail",
                "msg": f"{root} 的 {x['joint']} 关节在第 {x['frame']} 帧比常态多张开 "
                       f"{x['excess_m']:.3f}m（{x['baseline_m']:.3f}m → {x['gap_m']:.3f}m），"
                       f"部件之间没有骨架约束",
            })
        if body.get("available") and not body["in_range"]:
            findings.append({
                "id": "body_height", "level": "warn",
                "msg": f"{root} 骨段累加身高 {body['height_m']:.2f}m，超出 "
                       f"{HUMAN_HEIGHT_RANGE[0]}-{HUMAN_HEIGHT_RANGE[1]}m，"
                       f"该区间已放宽到可容纳儿童，超出多半是缩放出了问题",
            })

    # 这里要排掉角色自身的网格。原先写成遍历 info 字典，拿到的是 kind/parts/rig
    # 三个键名，等于什么都没排除，Rigify 的控制器部件也被当静物判了悬空
    objects = _floating_objects(scene, _all_character_meshes(scene))
    if objects.get("floating"):
        o = objects["floating"][0]
        findings.append({
            "id": "object_floating", "level": "warn",
            "msg": f"{len(objects['floating'])} 个场景物件悬空且不与任何其他物件接触，"
                   f"最高的是 {o['object']}，底面离地 {o['height_above_floor_m']:.2f}m",
        })

    return {
        "static_objects": objects,
        "frame_start": scene.frame_start,
        "frame_end": scene.frame_end,
        "object_count": len(scene.objects),
        "cut_frames": sorted(scene.cut_frames()),
        "camera": camera,
        "characters": result,
        "findings": findings,
    }
