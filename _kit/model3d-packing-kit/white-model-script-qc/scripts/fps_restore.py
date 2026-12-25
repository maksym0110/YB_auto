#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fps_restore.py：24/25 fps 原片被插重复帧做成 30 fps 的交付包 → 恢复原帧率。
原片、白模、对比视频、blend、scene.json、meta、校验和一次改完，白模和原片逐帧同步。

    python3 fps_restore.py IN OUT_DIR [--zip OUT.zip] [--blender /usr/local/bin/blender]

IN 是交付包目录或 zip（包根目录下有 target/original.mp4、white_model/、comparison/、model_3d/、meta/），
IN 不会被改动；OUT_DIR 必须不存在。需要 ffmpeg/ffprobe、Blender 5.x、numpy。

做法（抽帧，不插值）：
 1. 检测：原片相邻帧差，找「每 P 帧一个重复帧」的固定规律（P=5 → 24 fps，P=6 → 25 fps）。
    规律上的槽位必须全是重复帧，否则报错（可用 --period/--phase 指定）。
 2. 视频：三条视频去掉同样的槽位，音轨原样复制。新第 k 帧 = 旧第 keep[k] 帧。
 3. blend：每条 fcurve 在旧帧 F_k = S + keep[k] 处取值（Blender 自己求值），写成新帧 S + k 的关键帧
    （LINEAR/CONSTANT，去掉共线冗余点）；驱动表达式里的 frame 比较、时间线标记、场景 fps/帧范围/当前帧一起换算。
 4. scene.json：同样换算（whitebox-scene-json-v1 和 rigify-scene-inline-v2 的 $properties 引用都支持），
    v1 的 verification 逐帧数组按 keep 抽取，meta 块改帧范围、fps 和源 blend 的 sha256/大小。
 5. 用包里自带的 reconstruct.py 从新 scene.json 重建，包里有 rebuilt.blend 的换成新的。
 6. 核对：(a) 旧 blend 在 F_k vs 新 blend 在 S+k（物体矩阵、骨骼、显隐、当前相机、焦距）；
    (b) 新 json 重建 vs 新 blend，附基线（旧 json 重建 vs 旧 blend）；视频逐帧对上旧帧；校验和全对。
 7. meta.json / meta.jsonl：改过的文件的 sha256 和大小、帧数、fps、时长；两份 checksums.sha256 跟着改。
    历史记录（repair_history、prior/previous/upstream/provenance/external 等）不动；
    其他报告 json 默认不动（是对方当时的核对记录），--refs all 时也换 sha。
报告写在包外：<OUT_DIR>.fps_restore.json。不往包里加文件。
"""
import argparse
import bisect
import copy
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile

TAG = "FPSR_RESULT "
VIDEOS = ["target/original.mp4", "white_model/blendervid.mp4", "comparison/comparison.mp4"]
SCENE = "model_3d/reconstruction/scene.json"
RECON = "model_3d/reconstruction/reconstruct.py"
REBUILT = "model_3d/reconstruction/rebuilt.blend"
CHECKSUMS = ["model_3d/reconstruction/checksums.sha256", "meta/checksums.sha256"]
META_FILES = ["meta/meta.json", "meta/meta.jsonl"]
HIST_KEY = re.compile(r"prior|histor|previous|upstream|receipt|repair|provenance|original_meta|backup|legacy|external", re.I)
HIST_FILE = re.compile(r"repair_history|histor|previous|upstream|backup|上游", re.I)
H264_PROFILES = {"High": "high", "Main": "main", "Baseline": "baseline", "Constrained Baseline": "baseline",
                 "High 10": "high10", "High 4:2:2": "high422", "High 4:4:4 Predictive": "high444"}
FLT_EPS = 1.1920928955078125e-07
SMALL = -1.0e-10
DEVNULL = subprocess.DEVNULL


class Fail(RuntimeError):
    pass


def log(*a):
    print(*a, flush=True)


# ============================================================ fcurve 求值（照 Blender fcurve.cc 的规则）
def _cbrt(x):
    return math.copysign(abs(x) ** (1.0 / 3.0), x)


def _solve_cubic(c0, c1, c2, c3):
    """Blender 的 solve_cubic：返回 [SMALL, 1.000001] 里的根，顺序同 Blender。"""
    ok = lambda v: SMALL <= v <= 1.000001
    if c3 != 0.0:
        a = c2 / c3 / 3.0
        b = c1 / c3
        c = c0 / c3
        p = b / 3 - a * a
        q = (2 * a * a * a - a * b + c) / 2
        d = q * q + p * p * p
        if d > 0.0:
            t = math.sqrt(d)
            r = _cbrt(-q + t) + _cbrt(-q - t) - a
            return [r] if ok(r) else []
        if d == 0.0:
            t = _cbrt(-q)
            return [r for r in (2 * t - a, -t - a) if ok(r)]
        phi = math.acos(max(-1.0, min(1.0, -q / math.sqrt(-(p * p * p)))))
        t = math.sqrt(-p)
        p = math.cos(phi / 3)
        q = math.sqrt(max(0.0, 3 - 3 * p * p))
        return [r for r in (2 * t * p - a, -t * (p + q) - a, -t * (p - q) - a) if ok(r)]
    a, b, c = c2, c1, c0
    if a != 0.0:
        p = b * b - 4 * a * c
        if p > 0:
            p = math.sqrt(p)
            return [r for r in ((-b - p) / (2 * a), (-b + p) / (2 * a)) if ok(r)]
        if p == 0:
            r = -b / (2 * a)
            return [r] if ok(r) else []
        return []
    if b != 0.0:
        r = -c / b
        return [r] if ok(r) else []
    return [0.0] if c == 0.0 else []


class Curve:
    """一条 fcurve。keys: [(x, y, hl_x, hl_y, hr_x, hr_y, interpolation)]，按 x 排好序。"""

    def __init__(self, keys, extend="CONSTANT", discrete=False):
        self.k = keys
        self.x = [k[0] for k in keys]
        self.ext = extend
        self.disc = discrete

    def _extrap(self, i, d, t):
        k = self.k[i]
        if k[6] == "CONSTANT" or self.ext == "CONSTANT" or self.disc:
            return k[1]
        dx = k[0] - t
        if k[6] == "LINEAR":
            if len(self.k) == 1:
                return k[1]
            nb = self.k[i + d]
            fac = nb[0] - k[0]
            return k[1] if fac == 0.0 else k[1] - (nb[1] - k[1]) / fac * dx
        hx, hy = (k[2], k[3]) if d > 0 else (k[4], k[5])
        fac = k[0] - hx
        return k[1] if fac == 0.0 else k[1] - (k[1] - hy) / fac * dx

    def ev(self, t):
        k, x, n = self.k, self.x, len(self.k)
        if t <= x[0]:
            return self._extrap(0, 1, t)
        if t >= x[-1]:
            return self._extrap(n - 1, -1, t)
        i = bisect.bisect_left(x, t)
        for j in (i - 1, i):
            if abs(x[j] - t) < 1e-4:
                return k[j][1]
        a, b = k[i - 1], k[i]
        dur = b[0] - a[0]
        if a[6] == "CONSTANT" or self.disc or dur == 0:
            return a[1]
        if a[6] == "LINEAR":
            return (b[1] - a[1]) * (t - a[0]) / dur + a[1]
        if a[6] != "BEZIER":
            raise Fail("不支持的插值类型 %s" % a[6])
        v1, v2, v3, v4 = [a[0], a[1]], [a[4], a[5]], [b[2], b[3]], [b[0], b[1]]
        if abs(v1[1] - v4[1]) < FLT_EPS and abs(v2[1] - v3[1]) < FLT_EPS and abs(v3[1] - v4[1]) < FLT_EPS:
            return v1[1]
        h1 = (v1[0] - v2[0], v1[1] - v2[1])
        h2 = (v4[0] - v3[0], v4[1] - v3[1])
        ln, l1, l2 = v4[0] - v1[0], abs(h1[0]), abs(h2[0])
        if l1 + l2 != 0.0 and l1 + l2 > ln:  # BKE_fcurve_correct_bezpart：手柄重叠时按比例缩短
            f = ln / (l1 + l2)
            v2 = [v1[0] - f * h1[0], v1[1] - f * h1[1]]
            v3 = [v4[0] - f * h2[0], v4[1] - f * h2[1]]
        r = _solve_cubic(v1[0] - t, 3.0 * (v2[0] - v1[0]), 3.0 * (v1[0] - 2.0 * v2[0] + v3[0]),
                         v4[0] - v1[0] + 3.0 * (v2[0] - v3[0]))
        if not r:
            return 0.0
        u = r[0]
        c0, c1 = v1[1], 3.0 * (v2[1] - v1[1])
        c2, c3 = 3.0 * (v1[1] - 2.0 * v2[1] + v3[1]), v4[1] - v1[1] + 3.0 * (v2[1] - v3[1])
        return c0 + u * c1 + u * u * c2 + u * u * u * c3


def is_discrete(data_path):
    """布尔/枚举属性的 fcurve 在 Blender 里是阶梯值（FCURVE_DISCRETE_VALUES），按属性名猜。"""
    last = (data_path or "").rsplit(".", 1)[-1]
    if last.startswith("["):
        return False
    last = last.split("[", 1)[0]
    return last.startswith(("hide_", "show_", "use_", "is_", "visible_")) or last in ("hide", "mute", "enabled", "rotation_mode", "active")


def _near(a, b):
    return abs(a - b) <= 1e-6 * max(1.0, abs(b))


def decimate(pts):
    """去掉落在前后两点连线上的 LINEAR 点、和前一点同值的 CONSTANT 点（整数帧上取值不变）。"""
    if len(pts) <= 2:
        return pts
    out, skip = [pts[0]], []
    for j in range(1, len(pts) - 1):
        p, c, nx = out[-1], pts[j], pts[j + 1]
        drop = False
        if p[2] == c[2] == "CONSTANT":
            drop = c[1] == p[1]
        elif p[2] == c[2] == "LINEAR":
            drop = all(_near(p[1] + (nx[1] - p[1]) * (s[0] - p[0]) / (nx[0] - p[0]), s[1]) for s in skip + [c])
        if drop:
            skip.append(c)
        else:
            out.append(c)
            skip = []
    out.append(pts[-1])
    return out


def resample(cur, F, S, vals=None):
    """新关键帧：[(新帧 S+k, 值, 插值, 模板关键帧下标)]。值 = 旧曲线在 F_k 的值（vals 给了就用 vals）。"""
    pts = []
    for k, f in enumerate(F):
        y = cur.ev(f) if vals is None else vals[k]
        g = max(0, bisect.bisect_right(cur.x, f + 1e-4) - 1)
        ipo = "CONSTANT" if (cur.disc or cur.k[g][6] == "CONSTANT") else "LINEAR"
        pts.append((S + k, y, ipo, g))
    return decimate(pts)


def cmap(F, S, old):
    """旧帧 → 新帧（取 ≥ 旧帧的第一个保留帧）：标记、当前帧、动作范围起点用。"""
    return S + bisect.bisect_left(F, old)


_FX = re.compile(r"\bframe\s*(<=|>=|==|!=|<|>)\s*(-?\d+(?:\.\d+)?)|(-?\d+(?:\.\d+)?)\s*(<=|>=|==|!=|<|>)\s*frame\b")
_FLIP = {"<": ">", ">": "<", "<=": ">=", ">=": "<=", "==": "==", "!=": "!="}


def map_expr(e, F, S):
    """驱动表达式里 frame 和常数的比较换算到新帧号；frame 的其他用法报错。"""
    if not re.search(r"\bframe\b", e):
        return e

    def conv(m):
        if m.group(1):
            op, x = m.group(1), float(m.group(2))
        else:
            op, x = _FLIP[m.group(4)], float(m.group(3))
        if op == "<":
            return "frame < %d" % (S + bisect.bisect_left(F, x))
        if op == ">=":
            return "frame >= %d" % (S + bisect.bisect_left(F, x))
        if op == "<=":
            return "frame <= %d" % (S + bisect.bisect_right(F, x) - 1)
        if op == ">":
            return "frame > %d" % (S + bisect.bisect_right(F, x) - 1)
        raise Fail("驱动表达式里 frame %s 没法换算：%r" % (op, e))

    if re.search(r"\bframe\b", _FX.sub("", e)):
        raise Fail("驱动表达式里 frame 的用法没法换算：%r" % e)
    return _FX.sub(conv, e)


# ============================================================ Blender 端（脚本被 blender --python 调用时）
def _bl_ids(bpy):
    seen = set()
    for name in dir(bpy.data):
        coll = getattr(bpy.data, name, None)
        if not isinstance(coll, bpy.types.bpy_prop_collection):
            continue
        for idb in coll:
            if not isinstance(idb, bpy.types.ID):
                break
            for x in (idb, getattr(idb, "node_tree", None)):
                if x is not None and x.as_pointer() not in seen:
                    seen.add(x.as_pointer())
                    yield x


def _bl_fcurves(act):
    out = []
    for L in getattr(act, "layers", []):
        for st in L.strips:
            for cb in getattr(st, "channelbags", []):
                out += list(cb.fcurves)
    if not out and hasattr(act, "fcurves"):
        try:
            out = list(act.fcurves)
        except Exception:
            pass
    return out


def bl_retime(bpy, prm):
    F, S, N, M, fps = prm["F"], prm["S"], prm["N"], prm["M"], prm["fps"]
    st = dict(fcurves=0, keys_in=0, keys_out=0, eval_mismatch=0.0, eval_worst="", write_err=0.0, write_worst="",
              drivers=0, driver_exprs={}, markers=[], scenes=[], action_ranges=[], warnings=[])
    W = st["warnings"]
    ids = list(_bl_ids(bpy))
    for idb in ids:
        ad = getattr(idb, "animation_data", None)
        if ad is not None and any(len(t.strips) for t in ad.nla_tracks):
            raise Fail("%s 有 NLA 片段，脚本不处理" % idb.name)
    for act in bpy.data.actions:
        if act.library:
            W.append("链接进来的 action 没改（在它的库文件里改）：%s" % act.name)
            continue
        if getattr(act, "use_cyclic", False):
            raise Fail("action %s 是循环动作，脚本不处理" % act.name)
        if act.use_frame_range:
            a, b = act.frame_start, act.frame_end
            act.frame_start, act.frame_end = S + bisect.bisect_left(F, a), S + bisect.bisect_right(F, b) - 1
            st["action_ranges"].append([act.name, a, b, act.frame_start, act.frame_end])
        for fc in _bl_fcurves(act):
            kps = fc.keyframe_points
            if not len(kps):
                continue
            if len(fc.modifiers):
                raise Fail("fcurve 有修改器，脚本不处理：%s %s" % (act.name, fc.data_path))
            keys = [(k.co[0], k.co[1], k.handle_left[0], k.handle_left[1], k.handle_right[0], k.handle_right[1], k.interpolation) for k in kps]
            tm = [(k.handle_left_type, k.handle_right_type, k.easing, k.type, k.back, k.amplitude, k.period) for k in kps]
            name = "%s %s[%d]" % (act.name, fc.data_path, fc.array_index)
            cur = Curve(keys, fc.extrapolation, is_discrete(fc.data_path))
            vals = [fc.evaluate(f) for f in F]  # Blender 自己求值，作为真值
            try:
                mm = max(abs(cur.ev(f) - v) for f, v in zip(F, vals))
            except Fail:
                mm = float("inf")
            if mm > st["eval_mismatch"]:
                st["eval_mismatch"], st["eval_worst"] = mm, name
            pts = resample(cur, F, S, vals)
            kps.clear()
            kps.add(len(pts))
            for kp, p in zip(kps, pts):
                t = tm[p[3]]
                kp.interpolation = p[2]
                kp.handle_left_type, kp.handle_right_type = t[0], t[1]
                kp.easing, kp.type = t[2], t[3]
                kp.back, kp.amplitude, kp.period = t[4], t[5], t[6]
            kps.foreach_set("co", [c for p in pts for c in (p[0], p[1])])
            kps.foreach_set("handle_left", [c for p in pts for c in (p[0] - 1.0 / 3.0, p[1])])
            kps.foreach_set("handle_right", [c for p in pts for c in (p[0] + 1.0 / 3.0, p[1])])
            we = max(abs(fc.evaluate(S + k) - vals[k]) for k in range(M))
            if we > st["write_err"]:
                st["write_err"], st["write_worst"] = we, name
            st["fcurves"] += 1
            st["keys_in"] += len(keys)
            st["keys_out"] += len(pts)
    for idb in ids:
        if getattr(idb, "library", None):
            continue
        ad = getattr(idb, "animation_data", None)
        if ad is None:
            continue
        for fc in ad.drivers:
            d = fc.driver
            for v in d.variables:
                for t in v.targets:
                    if re.search(r"\bframe_(current|float)\b", getattr(t, "data_path", "") or ""):
                        raise Fail("驱动变量读当前帧，脚本不处理：%s %s" % (idb.name, fc.data_path))
            if d.type == "SCRIPTED":
                e = d.expression
                e2 = map_expr(e, F, S)
                if e2 != e:
                    if any(v.name == "frame" for v in d.variables):
                        raise Fail("驱动有叫 frame 的变量，脚本不处理：%s %s" % (idb.name, fc.data_path))
                    d.expression = e2
                    st["drivers"] += 1
                    st["driver_exprs"][e] = e2
    for sc in bpy.data.scenes:
        if sc.frame_start != S or sc.frame_end != S + N - 1:
            W.append("场景 %s 帧范围 %d-%d 不是 %d-%d，没改" % (sc.name, sc.frame_start, sc.frame_end, S, S + N - 1))
            continue
        for m in sc.timeline_markers:
            o = m.frame
            m.frame = cmap(F, S, o)
            st["markers"].append([sc.name, m.name, o, m.frame])
        old = [sc.render.fps, sc.render.fps_base, sc.frame_current]
        sc.frame_end = S + M - 1
        sc.render.fps = int(round(fps))
        sc.render.fps_base = round(fps) / fps
        sc.frame_current = min(max(cmap(F, S, sc.frame_current), S), S + M - 1)
        if sc.use_preview_range:
            a, b = sc.frame_preview_start, sc.frame_preview_end
            sc.frame_preview_start, sc.frame_preview_end = S + bisect.bisect_left(F, a), S + bisect.bisect_right(F, b) - 1
        st["scenes"].append([sc.name, old, [sc.render.fps, sc.render.fps_base, sc.frame_current, sc.frame_end]])
        if sc.sequence_editor and len(getattr(sc.sequence_editor, "strips_all", getattr(sc.sequence_editor, "sequences_all", []))):
            W.append("场景 %s 有视频序列片段，时间没改" % sc.name)
        if sc.rigidbody_world:
            W.append("场景 %s 有刚体模拟，缓存没改" % sc.name)
    for ob in bpy.data.objects:
        for md in ob.modifiers:
            if md.type in ("PARTICLE_SYSTEM", "CLOTH", "SOFT_BODY", "FLUID", "DYNAMIC_PAINT", "OCEAN", "EXPLODE", "WAVE", "BUILD", "MESH_CACHE", "MESH_SEQUENCE_CACHE"):
                W.append("物体 %s 有随时间变化的修改器 %s，没改" % (ob.name, md.type))
    for ng in bpy.data.node_groups:
        for n in ng.nodes:
            if n.bl_idname in ("GeometryNodeInputSceneTime", "GeometryNodeSimulationInput", "GeometryNodeSimulationOutput"):
                W.append("节点组 %s 用了场景时间/模拟节点 %s" % (ng.name, n.bl_idname))
    for im in bpy.data.images:
        if im.source in ("MOVIE", "SEQUENCE"):
            W.append("图像 %s 是视频/序列（%s），时间没改" % (im.name, im.source))
    for cu in bpy.data.curves:
        if getattr(cu, "use_path", False) and not (cu.animation_data and cu.animation_data.action):
            W.append("曲线 %s 路径动画按场景帧走，没改" % cu.name)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=prm["out"], compress=prm["compress"], relative_remap=True)
    return st


def bl_dump(bpy, prm):
    """逐帧记下场景状态：物体世界矩阵、显隐、骨骼矩阵、当前相机、相机焦距。"""
    import numpy as np
    sc = bpy.context.scene
    obs = sorted(o.name for o in sc.objects)
    ob_ref = [sc.objects[n] for n in obs]
    colls = sorted(c.name for c in bpy.data.collections)
    co_ref = [bpy.data.collections[n] for n in colls]
    bones, b_ref = [], []
    for o in ob_ref:
        if o.type == "ARMATURE" and o.pose:
            for b in o.pose.bones:
                bones.append(o.name + "/" + b.name)
                b_ref.append(b)
    cams = [o for o in ob_ref if o.type == "CAMERA"]
    fr = prm["frames"]
    nf = len(fr)
    Mw = np.zeros((nf, len(obs), 16))
    H = np.zeros((nf, len(obs) + len(colls), 2), bool)
    B = np.zeros((nf, len(bones), 16))
    L = np.zeros((nf, len(cams)))
    C = []
    for i, f in enumerate(fr):
        sc.frame_set(int(f))
        for j, o in enumerate(ob_ref):
            Mw[i, j] = [x for row in o.matrix_world for x in row]
            H[i, j] = (o.hide_render, o.hide_viewport)
        for j, c in enumerate(co_ref):
            H[i, len(obs) + j] = (c.hide_render, c.hide_viewport)
        for j, b in enumerate(b_ref):
            B[i, j] = [x for row in b.matrix for x in row]
        for j, o in enumerate(cams):
            L[i, j] = o.data.lens
        C.append(sc.camera.name if sc.camera else "")
    np.savez(prm["out"] + ".npz", Mw=Mw, H=H, B=B, L=L)
    with open(prm["out"] + ".json", "w", encoding="utf-8") as fh:
        json.dump(dict(obs=obs, colls=colls, bones=bones, cams=[o.name for o in cams], cam=C, frames=fr, scene=sc.name), fh, ensure_ascii=False)
    return dict(objects=len(obs), bones=len(bones), frames=nf)


def blender_main(argv):
    import bpy
    mode, prm = argv[0], json.load(open(argv[1], encoding="utf-8"))
    res = bl_retime(bpy, prm) if mode == "--bl-retime" else bl_dump(bpy, prm)
    print(TAG + json.dumps(res, ensure_ascii=False), flush=True)


# ============================================================ 外部工具
def run(cmd, **kw):
    return subprocess.run(cmd, stdin=DEVNULL, capture_output=True, **kw)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def tail(r, n=1500):
    out = (r.stdout or b"") + b"\n" + (r.stderr or b"") if isinstance(r.stdout, bytes) else (r.stdout or "") + "\n" + (r.stderr or "")
    if isinstance(out, bytes):
        out = out.decode("utf-8", "replace")
    return out[-n:]


class Tools:
    def __init__(self, blender):
        self.blender = blender
        for t in ("ffmpeg", "ffprobe", blender):
            if not shutil.which(t):
                raise Fail("找不到 %s" % t)
        v = run(["ffmpeg", "-version"], text=True).stdout
        m = re.search(r"ffmpeg version n?(\d+)\.(\d+)", v)
        new = m and (int(m.group(1)), int(m.group(2))) >= (5, 1)
        self.cfr = ["-fps_mode", "cfr"] if new else ["-vsync", "cfr"]
        self.passthrough = ["-fps_mode", "passthrough"] if new else ["-vsync", "passthrough"]

    def probe(self, p):
        r = run(["ffprobe", "-v", "error", "-show_entries",
                 "stream=index,codec_type,codec_name,profile,pix_fmt,width,height,r_frame_rate,bit_rate,"
                 "color_range,color_space,color_transfer,color_primaries,codec_tag_string:format=duration,bit_rate",
                 "-of", "json", p], text=True)
        if r.returncode:
            raise Fail("ffprobe 失败 %s：%s" % (p, tail(r, 300)))
        j = json.loads(r.stdout)
        v = [s for s in j["streams"] if s.get("codec_type") == "video"]
        if not v:
            raise Fail("没有视频流：%s" % p)
        num, den = v[0]["r_frame_rate"].split("/")
        return dict(v=v[0], fps=float(num) / float(den), audio=[s.get("codec_name") for s in j["streams"] if s.get("codec_type") == "audio"],
                    duration=float(j.get("format", {}).get("duration") or 0))

    def gray(self, p, w=192, h=108):
        import numpy as np
        r = run(["ffmpeg", "-nostdin", "-v", "error", "-i", p, "-map", "0:v:0"] + self.passthrough +
                ["-vf", "scale=%d:%d,format=gray" % (w, h), "-f", "rawvideo", "-"])
        if r.returncode:
            raise Fail("解码失败 %s：%s" % (p, tail(r, 300)))
        return np.frombuffer(r.stdout, np.uint8).reshape(-1, h, w).astype(np.float32)

    def encode(self, src, dst, P, R, fps, crf, info):
        v = info["v"]
        fs = fmtnum(fps)
        vf = "select=not(eq(mod(n\\,%d)\\,%d)*gte(n\\,1)),setpts=N/(%s*TB)" % (P, R, fs)
        cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", src, "-map", "0:v:0", "-map", "0:a?", "-vf", vf, "-r", fs] + self.cfr
        if v.get("codec_name") == "hevc":
            cmd += ["-c:v", "libx265", "-preset", "slow", "-crf", str(crf), "-x265-params", "log-level=error"]
            if v.get("codec_tag_string") in ("hvc1", "hev1"):
                cmd += ["-tag:v", v["codec_tag_string"]]
        else:
            cmd += ["-c:v", "libx264", "-preset", "slow", "-crf", str(crf)]
            if v.get("codec_name") == "h264" and H264_PROFILES.get(v.get("profile") or ""):
                cmd += ["-profile:v", H264_PROFILES[v["profile"]]]
        if v.get("pix_fmt"):
            cmd += ["-pix_fmt", v["pix_fmt"]]
        for opt, key in (("-color_range", "color_range"), ("-colorspace", "color_space"),
                         ("-color_trc", "color_transfer"), ("-color_primaries", "color_primaries")):
            x = v.get(key)
            if x and x not in ("unknown", "reserved", "unspecified"):
                cmd += [opt, x]
        cmd += ["-c:a", "copy", "-movflags", "+faststart", dst]
        r = run(cmd)
        if r.returncode:
            raise Fail("编码失败 %s：%s" % (dst, tail(r, 600)))

    def blender_run(self, args, blend=None, script=None, cwd=None, timeout=3600):
        cmd = [self.blender, "-b", "--factory-startup", "-noaudio", "--disable-autoexec"]
        if blend:
            cmd.append(blend)
        cmd += ["--python-exit-code", "1", "--python", script or os.path.abspath(__file__), "--"] + list(args)
        r = run(cmd, cwd=cwd, timeout=timeout)
        out = r.stdout.decode("utf-8", "replace")
        res = None
        for line in out.splitlines():
            if line.startswith(TAG):
                res = json.loads(line[len(TAG):])
        return r, res, out


def fmtnum(x):
    return str(int(round(x))) if abs(x - round(x)) < 1e-9 else repr(x)


# ============================================================ 检测
def detect(g, period=None, phase=None):
    import numpy as np
    n = len(g)
    d = np.r_[np.inf, np.abs(np.diff(g, axis=0)).mean(axis=(1, 2))]
    cands = []
    for P in ([period] if period else (5, 6)):
        for R in ([phase] if phase is not None else range(P)):
            dup = [i for i in range(1, n) if i % P == R]
            oth = [i for i in range(1, n) if i % P != R]
            if not dup or not oth:
                continue
            med = float(np.median(d[oth]))
            thr = max(0.25, 0.08 * med)
            cands.append(dict(period=P, phase=R, threshold=round(thr, 4), median_diff=round(med, 3),
                              dup_diff_max=round(float(d[dup].max()), 4), not_dup=[i for i in dup if d[i] >= thr],
                              natural_static=int((d[oth] < thr).sum())))
    ok = [c for c in cands if not c["not_dup"]]
    forced = period is not None and phase is not None
    if forced and cands:
        return cands[0], d
    if len(ok) != 1:
        summ = "; ".join("P=%d r=%d 漏 %d 个" % (c["period"], c["phase"], len(c["not_dup"])) for c in sorted(cands, key=lambda c: len(c["not_dup"]))[:4])
        raise Fail(("找不到唯一的重复帧规律（%s）。" % summ) + ("有多个规律都成立，画面可能太静，" if len(ok) > 1 else "") + "可以用 --period/--phase 指定")
    return ok[0], d


# ============================================================ scene.json
class Props:
    """rigify-scene-inline-v2 的 {"$properties", "$order", "overrides"} 引用：读时合并，写时只写 overrides。"""

    def __init__(self, data):
        self.t = data.get("property_sets") or {}
        self.o = data.get("property_orders") or {}

    @staticmethod
    def ref(n):
        return isinstance(n, dict) and "$properties" in n

    def has(self, n, k):
        if self.ref(n):
            return k in n["overrides"] or k in self.t[n["$properties"]]
        return isinstance(n, dict) and k in n

    def get(self, n, k, default=None):
        if self.ref(n):
            return n["overrides"][k] if k in n["overrides"] else self.t[n["$properties"]].get(k, default)
        return n.get(k, default) if isinstance(n, dict) else default

    def put(self, n, k, v):
        if self.ref(n):
            if k not in n["overrides"] and k not in self.t[n["$properties"]]:
                raise KeyError(k)
            n["overrides"][k] = v
        else:
            n[k] = v

    def setp(self, n, path, v):
        """按路径写值（写时复制，不碰共享的 property_sets）。路径不存在就不写。返回改没改。"""
        if not self.has(n, path[0]):
            return False
        old = self.get(n, path[0])
        if len(path) == 1:
            if old == v and type(old) is type(v):
                return False
            self.put(n, path[0], v)
            return True
        child = copy.deepcopy(old)
        if not isinstance(child, dict) or not self.setp(child, path[1:], v):
            return False
        self.put(n, path[0], child)
        return True

    def expand(self, n):
        if self.ref(n):
            base = dict(self.t[n["$properties"]])
            base.update(n["overrides"])
            return {k: self.expand(base[k]) for k in self.o[n["$order"]]}
        if isinstance(n, dict):
            return {k: self.expand(v) for k, v in n.items()}
        if isinstance(n, list):
            return [self.expand(v) for v in n]
        return n


def _plain(n, what):
    if Props.ref(n):
        raise Fail("scene.json 的 %s 是 $properties 引用，脚本没覆盖这种结构" % what)
    return n


def _json_fcurves(act):
    _plain(act, "action")
    for L in act.get("layers") or []:
        for st in _plain(L, "layer").get("strips") or []:
            for cb in _plain(st, "strip").get("channelbags") or []:
                for fc in _plain(cb, "channelbag").get("fcurves") or []:
                    yield _plain(fc, "fcurve")
    for fc in act.get("fcurves") or []:
        yield _plain(fc, "fcurve")


def _typed(old, new):
    return int(round(new)) if isinstance(old, int) and not isinstance(old, bool) and abs(new - round(new)) < 1e-9 else float(new)


def edit_scene_json(data, c):
    """关键帧、驱动、标记、场景设置、meta 块、v1 verification。返回改动摘要。"""
    F, S, N, M, keep = c["F"], c["S"], c["N"], c["M"], c["keep"]
    P = Props(data)
    meta = data["meta"]
    s = dict(schema=data.get("schema"), fcurves=0, keys_in=0, keys_out=0, drivers={}, markers=[], scene={}, action_ranges=[])
    if P.get(meta, "strategy", "curves") != "curves" or data.get("baked"):
        raise Fail("scene.json 不是 strategy=curves，脚本不处理")
    if P.get(meta, "frame_start") != S or P.get(meta, "frame_end") != S + N - 1:
        raise Fail("scene.json meta 帧范围 %s-%s 和视频 %d 帧对不上" % (P.get(meta, "frame_start"), P.get(meta, "frame_end"), N))
    for act in data.get("actions") or []:
        ast = act.get("settings")
        if ast is not None and P.get(ast, "use_frame_range"):
            a, b = P.get(ast, "frame_start"), P.get(ast, "frame_end")
            na, nb = S + bisect.bisect_left(F, a), S + bisect.bisect_right(F, b) - 1
            P.setp(act, ["settings", "frame_start"], float(na))
            P.setp(act, ["settings", "frame_end"], float(nb))
            P.setp(act, ["settings", "frame_range"], [float(na), float(nb)])
            s["action_ranges"].append([act.get("name"), a, b, na, nb])
        if ast is not None and P.get(ast, "use_cyclic"):
            raise Fail("action %s 是循环动作，脚本不处理" % act.get("name"))
        for fc in _json_fcurves(act):
            kl = fc.get("keyframes") or []
            if not kl:
                continue
            if fc.get("modifiers"):
                raise Fail("fcurve 有修改器，脚本不处理：%s %s" % (act.get("name"), P.get(fc, "data_path")))
            ks = [P.expand(k) for k in kl]
            ext = P.get(fc.get("settings") or {}, "extrapolation", "CONSTANT")
            cur = Curve([(k["co"][0], k["co"][1], k["handle_left"][0], k["handle_left"][1], k["handle_right"][0], k["handle_right"][1],
                          k["interpolation"]) for k in ks], ext, is_discrete(P.get(fc, "data_path", "")))
            new = []
            for x, y, ipo, g in resample(cur, F, S):
                d = copy.deepcopy(ks[g])
                d["co"], d["handle_left"], d["handle_right"] = [float(x), y], [x - 1.0 / 3.0, y], [x + 1.0 / 3.0, y]
                d["interpolation"] = ipo
                new.append(d)
            fc["keyframes"] = new
            s["fcurves"] += 1
            s["keys_in"] += len(ks)
            s["keys_out"] += len(new)

    def drivers(o):
        if isinstance(o, dict):
            e = o.get("expression")
            if isinstance(e, str):
                e2 = map_expr(e, F, S)
                if e2 != e:
                    if any(isinstance(v, dict) and v.get("name") == "frame" for v in (o.get("variables") or [])):
                        raise Fail("驱动有叫 frame 的变量，脚本不处理：%r" % e)
                    o["expression"] = e2
                    s["drivers"][e] = [e2, s["drivers"].get(e, [None, 0])[1] + 1]
            for v in o.values():
                drivers(v)
        elif isinstance(o, list):
            for v in o:
                drivers(v)
    drivers(data)

    for sc in data["scenes"]:
        st = P.get(sc, "settings")
        if P.get(st, "frame_start") != S or P.get(st, "frame_end") != S + N - 1:
            raise Fail("scene.json 场景帧范围对不上")
        cur0 = P.get(sc, "frame_current", P.get(st, "frame_current", S))
        cur1 = min(max(cmap(F, S, cur0), S), S + M - 1)
        if P.has(sc, "frame_current"):
            P.put(sc, "frame_current", cur1)
        P.setp(sc, ["settings", "frame_current"], cur1)
        P.setp(sc, ["settings", "frame_float"], float(cur1))
        P.setp(sc, ["settings", "frame_end"], S + M - 1)
        if P.get(st, "use_preview_range"):
            a, b = P.get(st, "frame_preview_start"), P.get(st, "frame_preview_end")
            P.setp(sc, ["settings", "frame_preview_start"], S + bisect.bisect_left(F, a))
            P.setp(sc, ["settings", "frame_preview_end"], S + bisect.bisect_right(F, b) - 1)
        rnd = P.get(st, "render") or {}
        old_fps = P.get(rnd, "fps")
        P.setp(sc, ["settings", "render", "fps"], _typed(old_fps, round(c["fps"])))
        P.setp(sc, ["settings", "render", "fps_base"], round(c["fps"]) / c["fps"])
        s["scene"] = dict(fps=[old_fps, round(c["fps"])], frame_current=[cur0, cur1], frame_end=[S + N - 1, S + M - 1])
        mk = P.get(sc, "timeline_markers") or []
        if mk:
            new = []
            for m in mk:
                m2 = copy.deepcopy(m)
                f0 = P.get(m2, "frame")
                P.put(m2, "frame", cmap(F, S, f0))
                new.append(m2)
                s["markers"].append([P.get(m2, "name"), f0, P.get(m2, "frame")])
            P.put(sc, "timeline_markers", new)
            if len({x[2] for x in s["markers"]}) < len({x[1] for x in s["markers"]}):
                s["warning"] = "有两个标记落到同一新帧"

    P.setp(data, ["meta", "frame_end"], S + M - 1)
    P.setp(data, ["meta", "fps"], _typed(P.get(meta, "fps"), c["fps"]))
    P.setp(data, ["meta", "fps_base"], 1.0)

    ver = data.get("verification")
    if isinstance(ver, dict) and ver:
        if ver.get("frames") != list(range(S, S + N)):
            raise Fail("scene.json verification.frames 不是 %d..%d" % (S, S + N - 1))

        def rs(o):
            if isinstance(o, list):
                if len(o) == N and (not o or not isinstance(o[0], dict)):
                    return [o[i] for i in keep]
                return [rs(v) for v in o]
            if isinstance(o, dict):
                return {k: (v if k in ("frames", "frame_step", "unresolved_channels") else rs(v)) for k, v in o.items()}
            return o
        nv = rs(ver)
        nv["frames"] = list(range(S, S + M))
        data["verification"] = nv
        s["verification_frames"] = [N, M]
    return s


# ============================================================ json 改写（尽量保持原来的排版）
def _layout(t):
    m = re.match(r"\s*[\{\[][ \t]*\r?\n([ \t]+)", t)
    if m:
        ws = m.group(1)
        return ("\t" if ws.startswith("\t") else len(ws)), (",", ": ")
    return None, ((", ", ": ") if re.search(r'"\s*:\s', t[:4000]) else (",", ":"))


def dump_like(obj, text):
    bom = text.startswith("\ufeff")
    t = text[1:] if bom else text
    indent, seps = _layout(t)
    out = json.dumps(obj, indent=indent, ensure_ascii=all(ord(ch) < 128 for ch in t), separators=seps)
    if t.endswith("\n"):
        out += "\n"
    return ("\ufeff" if bom else "") + out


def read_text(p):
    return open(p, "rb").read().decode("utf-8")


def write_text(p, t):
    with open(p, "wb") as fh:
        fh.write(t.encode("utf-8"))


SIZE_KEY = re.compile(r"(^|_)(bytes|size|size_bytes|file_size)$", re.I)


def fix_refs(o, shamap, sizes, path, ch):
    """把改过文件的旧 sha256 换成新的；同一层的字节数字段跟着换。历史子树不动。"""
    if isinstance(o, dict):
        rep = {}
        for k in list(o.keys()):
            if HIST_KEY.search(str(k)):
                continue
            v = o[k]
            if isinstance(v, str):
                h = v[7:] if v.startswith("sha256:") else v
                if h in shamap:
                    o[k] = v.replace(h, shamap[h])
                    rep[h] = shamap[h]
                    ch.append([path + "." + str(k), v, o[k]])
            elif isinstance(v, (dict, list)):
                fix_refs(v, shamap, sizes, path + "." + str(k), ch)
        if rep:
            for k in list(o.keys()):
                v = o[k]
                if SIZE_KEY.search(str(k)) and isinstance(v, int) and not isinstance(v, bool):
                    for h in rep:
                        if v == sizes[h][0] and sizes[h][0] != sizes[h][1]:
                            o[k] = sizes[h][1]
                            ch.append([path + "." + str(k), v, o[k]])
                            break
    elif isinstance(o, list):
        for i, v in enumerate(o):
            if isinstance(v, str) and v in shamap:
                o[i] = shamap[v]
                ch.append(["%s[%d]" % (path, i), v, o[i]])
            elif isinstance(v, (dict, list)):
                fix_refs(v, shamap, sizes, "%s[%d]" % (path, i), ch)


FRAMES_KEYS = {"frames", "frame_count", "nb_frames", "n_frames", "num_frames", "total_frames", "frames_checked", "total_scene_frames", "video_frames"}
FPS_KEYS = {"fps", "frame_rate", "framerate", "r_frame_rate", "avg_frame_rate"}


def _decimals(v):
    r = repr(float(v))
    if "e" in r or "." not in r:
        return None
    d = len(r.split(".")[1])
    return None if d >= 12 else d


def fix_time(o, c, path, ch):
    """meta.json 里描述交付物的帧数、fps、时长、帧范围。历史子树不动。"""
    if isinstance(o, dict):
        for k in list(o.keys()):
            if HIST_KEY.search(str(k)):
                continue
            v, kl, new = o[k], str(k).lower(), None
            if isinstance(v, bool):
                continue
            if isinstance(v, (int, float)):
                if (kl in FRAMES_KEYS or kl.endswith("_frames")) and isinstance(v, int) and v == c["N"]:
                    new = c["M"]
                elif kl in ("frame_end", "end_frame", "last_frame") and v == c["S"] + c["N"] - 1:
                    new = c["S"] + c["M"] - 1
                elif (kl in FPS_KEYS or kl.endswith("_fps")) and abs(v - c["fps_old"]) < 1e-6:
                    new = _typed(v, c["fps"])
                elif (kl == "duration" or kl.endswith("_duration") or kl in ("duration_s", "duration_sec", "duration_seconds")) \
                        and isinstance(v, float) and abs(v - c["N"] / c["fps_old"]) < 0.02:
                    d = _decimals(v)
                    new = c["M"] / c["fps"] if d is None else round(c["M"] / c["fps"], d)
            elif isinstance(v, str) and (kl in FPS_KEYS or kl.endswith("_fps")) and v in ("%s/1" % fmtnum(c["fps_old"]), fmtnum(c["fps_old"])):
                new = v.replace(fmtnum(c["fps_old"]), fmtnum(c["fps"]))
            elif isinstance(v, list) and len(v) == 2 and all(isinstance(x, int) and not isinstance(x, bool) for x in v) \
                    and ("frame" in kl or "range" in kl) and v == [c["S"], c["S"] + c["N"] - 1]:
                new = [c["S"], c["S"] + c["M"] - 1]
            if new is not None and new != v:
                o[k] = new
                ch.append([path + "." + str(k), v, new])
            elif isinstance(v, (dict, list)):
                fix_time(v, c, path + "." + str(k), ch)
    elif isinstance(o, list):
        for i, v in enumerate(o):
            fix_time(v, c, "%s[%d]" % (path, i), ch)


def fix_json_file(p, rel, shamap, sizes, ch, tctx=None):
    txt = read_text(p)
    if p.endswith(".jsonl"):
        out = []
        for i, ln in enumerate(txt.split("\n")):
            if not ln.strip():
                out.append(ln)
                continue
            o, c0 = json.loads(ln.lstrip("\ufeff")), len(ch)
            fix_refs(o, shamap, sizes, "%s:%d" % (rel, i + 1), ch)
            if tctx:
                fix_time(o, tctx, "%s:%d" % (rel, i + 1), ch)
            out.append(dump_like(o, ln).rstrip("\n") if len(ch) > c0 else ln)
        new = "\n".join(out)
    else:
        o, c0 = json.loads(txt.lstrip("\ufeff")), len(ch)
        fix_refs(o, shamap, sizes, rel, ch)
        if tctx:
            fix_time(o, tctx, rel, ch)
        new = dump_like(o, txt) if len(ch) > c0 else txt
    if new != txt:
        write_text(p, new)


def fix_checksum_file(p, rel, shamap, ch):
    txt = read_text(p)
    out = []
    for ln in txt.splitlines(keepends=True):
        m = re.match(r"([0-9a-fA-F]{64})(.*)", ln, re.S)
        if m and m.group(1).lower() in shamap:
            h = shamap[m.group(1).lower()]
            ln = (h.upper() if m.group(1).isupper() else h) + m.group(2)
            ch.append([rel + ":" + m.group(2).strip(), m.group(1), h])
        out.append(ln)
    new = "".join(out)
    if new != txt:
        write_text(p, new)


def verify_checksums(root, rel):
    p = os.path.join(root, rel)
    if not os.path.exists(p):
        return None
    base, bad, n = os.path.dirname(p), [], 0
    for ln in read_text(p).splitlines():
        m = re.match(r"\s*([0-9a-fA-F]{64})\s+\*?(.+?)\s*$", ln)
        if not m:
            continue
        n += 1
        name = m.group(2).replace("\\", "/")
        fp = next((q for q in (os.path.join(base, name), os.path.join(root, name)) if os.path.isfile(q)), None)
        if fp is None:
            bad.append([name, "missing"])
        elif sha256(fp) != m.group(1).lower():
            bad.append([name, "mismatch"])
    return dict(lines=n, bad=bad)


# ============================================================ 输入输出
def safe_extract(zpath, dst):
    with zipfile.ZipFile(zpath) as z:
        for info in z.infolist():
            name = info.filename.replace("\\", "/")
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise Fail("zip 里有符号链接：%s" % name)
            parts = [x for x in name.split("/") if x not in ("", ".")]
            if name.startswith("/") or re.match(r"^[A-Za-z]:", name) or ".." in parts:
                raise Fail("zip 里有不安全路径：%s" % name)
            if not parts:
                continue
            out = os.path.join(dst, *parts)
            if name.endswith("/"):
                os.makedirs(out, exist_ok=True)
                continue
            os.makedirs(os.path.dirname(out), exist_ok=True)
            with z.open(info) as src, open(out, "wb") as fh:
                shutil.copyfileobj(src, fh, 1 << 20)


def find_pkg(root):
    hits = [d for d, _, fs in os.walk(root) if "original.mp4" in fs and os.path.basename(d) == "target"]
    if len(hits) != 1:
        raise Fail("找不到唯一的包根目录（target/original.mp4）：%d 个" % len(hits))
    return os.path.dirname(hits[0])


def make_zip(src, zpath, top):
    tmp = zpath + ".part"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for d, ds, fs in os.walk(src):
            ds.sort()
            for f in sorted(fs):
                p = os.path.join(d, f)
                z.write(p, "/".join([x for x in [top, os.path.relpath(p, src).replace(os.sep, "/")] if x]))
    os.replace(tmp, zpath)


def file_table(root):
    t = {}
    for d, _, fs in os.walk(root):
        for f in fs:
            p = os.path.join(d, f)
            t[os.path.relpath(p, root).replace(os.sep, "/")] = (sha256(p), os.path.getsize(p))
    return t


# ============================================================ 核对
def cmp_dump(a, b):
    import numpy as np
    A, B = np.load(a + ".npz"), np.load(b + ".npz")
    ja, jb = json.load(open(a + ".json", encoding="utf-8")), json.load(open(b + ".json", encoding="utf-8"))
    r = {}

    def align(na, nb):
        ib = {n: i for i, n in enumerate(nb)}
        com = [n for n in na if n in ib]
        return com, [na.index(n) for n in com], [ib[n] for n in com]

    com, ia, ib = align(ja["obs"], jb["obs"])
    r["objects"] = [len(com), len(ja["obs"]), len(jb["obs"])]
    if com:
        dd = np.abs(A["Mw"][:, ia] - B["Mw"][:, ib]).max(axis=(0, 2))
        r["obj_max"] = float(dd.max())
        r["obj_worst"] = com[int(dd.argmax())]
    hn_a, hn_b = ja["obs"] + ["COLL:" + x for x in ja["colls"]], jb["obs"] + ["COLL:" + x for x in jb["colls"]]
    com, ia, ib = align(hn_a, hn_b)
    if com:
        mis = (A["H"][:, ia] != B["H"][:, ib]).any(axis=2)
        r["hide_mismatch"] = int(mis.sum())
        if mis.any():
            fi, oi = np.argwhere(mis)[0]
            r["hide_first"] = [com[oi], ja["frames"][fi], jb["frames"][fi]]
    com, ia, ib = align(ja["bones"], jb["bones"])
    r["bones"] = [len(com), len(ja["bones"]), len(jb["bones"])]
    if com:
        dd = np.abs(A["B"][:, ia] - B["B"][:, ib]).max(axis=(0, 2))
        r["bone_max"] = float(dd.max())
        r["bone_worst"] = com[int(dd.argmax())]
    r["camera_mismatch"] = sum(1 for x, y in zip(ja["cam"], jb["cam"]) if x != y)
    com, ia, ib = align(ja["cams"], jb["cams"])
    if com:
        r["lens_max"] = float(np.abs(A["L"][:, ia] - B["L"][:, ib]).max())
    return r


def dump_ok(r, base=None, tol=1e-3):
    lim = lambda k: max(tol, 2 * (base or {}).get(k, 0.0))
    return (r.get("obj_max", 0.0) <= lim("obj_max") and r.get("bone_max", 0.0) <= lim("bone_max")
            and r.get("lens_max", 0.0) <= lim("lens_max")
            and r.get("hide_mismatch", 0) <= (base or {}).get("hide_mismatch", 0)
            and r["camera_mismatch"] <= (base or {}).get("camera_mismatch", 0)
            and r["objects"][0] > 0)


# ============================================================ 主流程
def process(a):
    t0 = time.time()
    tools = Tools(a.blender)
    out = os.path.abspath(a.out)
    if os.path.exists(out):
        raise Fail("输出目录已存在：%s" % out)
    work = out + ".work"
    if os.path.exists(work):
        shutil.rmtree(work)
    os.makedirs(work)
    rep = dict(input=os.path.abspath(a.inp), output=out, warnings=[], ok=False)
    W = rep["warnings"]

    # ---- 输入
    top = ""
    if os.path.isfile(a.inp) and zipfile.is_zipfile(a.inp):
        safe_extract(a.inp, os.path.join(work, "in"))
        src = find_pkg(os.path.join(work, "in"))
        top = os.path.relpath(src, os.path.join(work, "in")).replace(os.sep, "/")
        top = "" if top == "." else top
    else:
        src = find_pkg(os.path.abspath(a.inp))
    for d, ds, fs in os.walk(src):
        for x in ds + fs:
            if os.path.islink(os.path.join(d, x)):
                raise Fail("包里有符号链接：%s" % os.path.join(d, x))
    log("包：%s" % src)

    # ---- 检测
    info = tools.probe(os.path.join(src, VIDEOS[0]))
    g0 = tools.gray(os.path.join(src, VIDEOS[0]))
    N = len(g0)
    cand, d = detect(g0, a.period, a.phase)
    P, R = cand["period"], cand["phase"]
    keep = [i for i in range(N) if not (i >= 1 and i % P == R)]
    M = len(keep)
    fps_old = info["fps"]
    fps = fps_old * (P - 1) / P
    if abs(fps - round(fps)) > 1e-6:
        W.append("新帧率不是整数：%r" % fps)
    rep.update(period=P, phase=R, fps_old=fps_old, fps_new=fps, frames_old=N, frames_new=M, detection=cand,
               dropped_slots=[i for i in range(N) if i not in set(keep)])
    log("重复帧：每 %d 帧一个（槽位 ≡ %d mod %d），%d 帧 @ %s → %d 帧 @ %s fps" % (P, R, P, N, fmtnum(fps_old), M, fmtnum(fps)))
    if a.detect_only:
        return rep

    shutil.copytree(src, out, symlinks=True)
    old = file_table(src)

    sj = json.loads(read_text(os.path.join(src, SCENE)).lstrip("\ufeff")) if os.path.exists(os.path.join(src, SCENE)) else None
    S = int(sj["meta"]["frame_start"]) if sj else 1
    F = [S + i for i in keep]
    ctx = dict(F=F, S=S, N=N, M=M, keep=keep, fps=fps, fps_old=fps_old)
    rep["frame_start"] = S

    # ---- 视频
    import numpy as np
    rep["videos"] = {}
    for rel in VIDEOS:
        sp, dp = os.path.join(src, rel), os.path.join(out, rel)
        if not os.path.exists(sp):
            W.append("没有 %s" % rel)
            continue
        vi = tools.probe(sp)
        go = g0 if rel == VIDEOS[0] else tools.gray(sp)
        if len(go) != N:
            raise Fail("%s 有 %d 帧，原片 %d 帧，没法同步" % (rel, len(go), N))
        if abs(vi["fps"] - fps_old) > 1e-6:
            raise Fail("%s 帧率 %r 和原片 %r 不一样" % (rel, vi["fps"], fps_old))
        tools.encode(sp, dp, P, R, fps, a.crf, vi)
        gn = tools.gray(dp)
        vo = tools.probe(dp)
        mae = np.abs(gn - go[keep]).mean(axis=(1, 2)) if len(gn) == M else None
        dn = np.abs(np.diff(gn, axis=0)).mean(axis=(1, 2)) if len(gn) > 1 else np.zeros(0)
        v = dict(codec=vi["v"].get("codec_name"), frames=[N, len(gn)], fps=[vi["fps"], vo["fps"]], duration=[vi["duration"], vo["duration"]],
                 audio=vi["audio"], bytes=[old[rel][1], os.path.getsize(dp)],
                 frame_mae_max=None if mae is None else round(float(mae.max()), 3),
                 residual_static=int((dn < cand["threshold"]).sum()))
        v["ok"] = len(gn) == M and abs(vo["fps"] - fps) < 1e-6 and mae is not None and float(mae.max()) < 4.0
        rep["videos"][rel] = v
        log("视频 %s：%d → %d 帧，逐帧误差最大 %s，%s" % (rel, N, len(gn), v["frame_mae_max"], "OK" if v["ok"] else "不对"))
    m0 = os.path.join(out, VIDEOS[0])
    for rel in VIDEOS[1:]:
        if rel in rep["videos"]:
            dv = abs(tools.probe(os.path.join(out, rel))["duration"] - tools.probe(m0)["duration"])
            rep["videos"][rel]["duration_vs_original"] = round(dv, 4)

    # ---- blend
    blends = sorted(r for r in old if re.fullmatch(r"model_3d/[^/]+\.blend", r))
    groups = {}
    for r in blends:
        groups.setdefault(old[r][0], []).append(r)
    rep["blends"] = {}
    for h, rels in groups.items():
        first = rels[0]
        p = os.path.join(out, first)
        with open(p, "rb") as fh:
            magic = fh.read(7)
        prm = dict(F=F, S=S, N=N, M=M, fps=fps, out=p, compress=not magic.startswith(b"BLENDER"))
        pj = os.path.join(work, "retime_%s.json" % h[:12])
        json.dump(prm, open(pj, "w"))
        r, res, txt = tools.blender_run(["--bl-retime", pj], blend=p, cwd=work)
        if r.returncode or res is None:
            raise Fail("blend 重定时失败 %s：\n%s" % (first, txt[-2000:]))
        for other in rels[1:]:
            shutil.copyfile(p, os.path.join(out, other))
        res["same_file_as"] = rels[1:]
        rep["blends"][first] = res
        W += ["%s：%s" % (first, w) for w in res["warnings"]]
        log("blend %s：%d 条曲线 %d → %d 个关键帧，驱动 %d 个，标记 %s；求值器偏差 %.2g，写回误差 %.2g"
            % (first, res["fcurves"], res["keys_in"], res["keys_out"], res["drivers"], [m[2:] for m in res["markers"]], res["eval_mismatch"], res["write_err"]))

    # ---- scene.json
    shamap, sizes = {}, {}

    def note_changes():
        new = file_table(out)
        for rel, (h1, s1) in new.items():
            if rel in old and old[rel][0] != h1:
                h0 = old[rel][0]
                if h0 in shamap and shamap[h0] != h1:
                    W.append("同一个旧文件 %s 改成了两个不同的新文件" % rel)
                shamap[h0], sizes[h0] = h1, (old[rel][1], s1)
        return new

    note_changes()
    if sj is not None:
        txt0 = read_text(os.path.join(src, SCENE))
        rep["scene_json"] = edit_scene_json(sj, ctx)
        ch = []
        fix_refs(sj["meta"], shamap, sizes, "scene.json:meta", ch)
        rep["scene_json"]["meta_refs"] = ch
        rep["scene_json"]["layout_exact"] = dump_like(json.loads(txt0.lstrip("\ufeff")), txt0) == txt0
        write_text(os.path.join(out, SCENE), dump_like(sj, txt0))
        s = rep["scene_json"]
        log("scene.json（%s）：%d 条曲线 %d → %d 个关键帧，驱动 %s，标记 %s"
            % (s["schema"], s["fcurves"], s["keys_in"], s["keys_out"], {k: v[0] for k, v in s["drivers"].items()}, [m[1:] for m in s["markers"]]))

    # ---- 用包里的 reconstruct.py 重建
    chk = rep["checks"] = {}
    primary = next((r for r in blends if not r.endswith("_material.blend")), blends[0] if blends else None)
    new_rb = os.path.join(work, "new_rebuilt.blend")
    old_rb = os.path.join(work, "old_rebuilt.blend")
    if sj is not None and os.path.exists(os.path.join(out, RECON)):
        r, _, txt = tools.blender_run([os.path.join(out, SCENE), new_rb], script=os.path.join(out, RECON), cwd=work)
        ok = os.path.exists(new_rb) and ("RECONSTRUCT OK" in txt or "REBUILD_RESULT" in txt)
        chk["rebuild_new_json"] = dict(ok=ok, returncode=r.returncode)
        if not ok:
            raise Fail("用新 scene.json 重建失败：\n%s" % txt[-3000:])
        log("新 scene.json 用包里的 reconstruct.py 重建成功")
        if os.path.exists(os.path.join(out, REBUILT)):
            shutil.copyfile(new_rb, os.path.join(out, REBUILT))
        if not a.fast:
            r, _, txt = tools.blender_run([os.path.join(src, SCENE), old_rb], script=os.path.join(src, RECON), cwd=work)
            if not os.path.exists(old_rb):
                W.append("旧 scene.json 重建失败，没有基线：%s" % txt[-500:])

    # ---- 核对 (a)(b)
    newf = list(range(S, S + M))

    def dump(blend, frames, name):
        pj = os.path.join(work, name + ".prm.json")
        json.dump(dict(frames=frames, out=os.path.join(work, name)), open(pj, "w"))
        r, res, txt = tools.blender_run(["--bl-dump", pj], blend=blend, cwd=work)
        if r.returncode or res is None:
            raise Fail("dump 失败 %s：\n%s" % (blend, txt[-2000:]))
        return os.path.join(work, name)

    if not a.skip_verify and blends:
        for h, rels in groups.items():
            rel = rels[0]
            da = dump(os.path.join(src, rel), F, "old_" + h[:12])
            db = dump(os.path.join(out, rel), newf, "new_" + h[:12])
            c = cmp_dump(da, db)
            c["ok"] = dump_ok(c)
            chk["a:" + rel] = c
            log("核对(a) %s 旧@F_k vs 新@k：物体 %.2g 骨骼 %.2g 显隐不一致 %d 相机不一致 %d → %s"
                % (rel, c.get("obj_max", 0), c.get("bone_max", 0), c.get("hide_mismatch", 0), c["camera_mismatch"], "OK" if c["ok"] else "不对"))
        if os.path.exists(new_rb) and primary:
            hp = old[primary][0][:12]
            base = None
            if os.path.exists(old_rb):
                base = cmp_dump(dump(old_rb, F, "oldrb"), os.path.join(work, "old_" + hp))
                chk["b0:old_json_rebuild_vs_old_blend"] = base
            c = cmp_dump(dump(new_rb, newf, "newrb"), os.path.join(work, "new_" + hp))
            c["ok"] = dump_ok(c, base)
            chk["b:new_json_rebuild_vs_new_blend"] = c
            log("核对(b) 新 json 重建 vs 新 blend：物体 %.2g 骨骼 %.2g 显隐 %d 相机 %d（基线 物体 %s 骨骼 %s）→ %s"
                % (c.get("obj_max", 0), c.get("bone_max", 0), c.get("hide_mismatch", 0), c["camera_mismatch"],
                   base and "%.2g" % base.get("obj_max", 0), base and "%.2g" % base.get("bone_max", 0), "OK" if c["ok"] else "不对"))

    # ---- meta / 校验和
    note_changes()
    targets = [CHECKSUMS[0]] + META_FILES
    if a.refs == "all":
        for d0, _, fs in os.walk(out):
            for f in fs:
                rel = os.path.relpath(os.path.join(d0, f), out).replace(os.sep, "/")
                if (rel.startswith("meta/") or rel.startswith("model_3d/reconstruction/")) and rel.endswith((".json", ".jsonl")) \
                        and rel not in META_FILES and rel != SCENE and not HIST_FILE.search(rel):
                    targets.append(rel)
    targets.append(CHECKSUMS[1])
    targets = [t for t in targets if os.path.exists(os.path.join(out, t))]
    mch = rep["meta_changes"] = []
    for it in range(6):
        changed = False
        for rel in targets:
            p = os.path.join(out, rel)
            h0, s0 = sha256(p), os.path.getsize(p)
            if rel.endswith(".sha256"):
                fix_checksum_file(p, rel, shamap, mch)
            else:
                fix_json_file(p, rel, shamap, sizes, mch, ctx if (it == 0 and rel in META_FILES) else None)
            h1 = sha256(p)
            if h1 != h0:
                changed = True
                for k in list(shamap):
                    if shamap[k] == h0:
                        shamap[k] = h1
                        sizes[k] = (sizes[k][0], os.path.getsize(p))
                if h0 not in shamap:
                    shamap[h0], sizes[h0] = h1, (s0, os.path.getsize(p))
        if not changed:
            break
    else:
        W.append("meta 文件之间互相引用 sha256，改不到稳定（循环）")
    log("meta：改了 %d 处（sha256/大小/帧数/fps/时长）" % len(mch))
    for rel in META_FILES:
        p = os.path.join(out, rel)
        if os.path.exists(p):
            t = read_text(p)
            for k in re.findall(r'"([A-Za-z_]*(?:signature|proof)[A-Za-z_]*)"\s*:', t):
                W.append("%s 里的 %s 是对方工具算的，脚本没重算" % (rel, k))
    new = file_table(out)
    stale = sorted({rel for rel in new for h in shamap if rel.endswith((".md", ".txt"))
                    and h in read_text(os.path.join(out, rel))}) if shamap else []
    if stale:
        W.append("这些说明文件里还写着旧 sha256（没改）：%s" % ", ".join(stale))
    unchanged_same = [rel for rel in new if new[rel][0] in shamap]
    if unchanged_same:
        W.append("没改的文件和改过的文件旧 sha256 相同，引用可能被换错：%s" % unchanged_same)

    cs = chk["checksums"] = {}
    for rel in CHECKSUMS:
        b, n_ = verify_checksums(src, rel), verify_checksums(out, rel)
        if n_ is not None:
            cs[rel] = dict(before=b["bad"], after=n_["bad"], lines=n_["lines"], ok=all(x in b["bad"] for x in n_["bad"]))

    # ---- v2：按 meta.json 绑定重建（对方的 --meta 模式会核对 meta 里的 scene.json sha256 和脚本原文）
    mp = os.path.join(out, META_FILES[0])
    if not a.fast and sj is not None and os.path.exists(mp) and "generation_python" in json.loads(read_text(mp).lstrip("\ufeff")) \
            and "--meta" in read_text(os.path.join(out, RECON)):
        mb = os.path.join(work, "meta_rebuilt.blend")
        r, _, txt = tools.blender_run(["--meta", mp, mb], script=os.path.join(out, RECON), cwd=work)
        chk["rebuild_from_meta"] = dict(ok=os.path.exists(mb) and r.returncode == 0)
        if not chk["rebuild_from_meta"]["ok"]:
            W.append("按 meta.json 绑定重建失败：%s" % txt[-800:])
        log("按 meta.json 绑定重建：%s" % ("OK" if chk["rebuild_from_meta"]["ok"] else "失败"))

    rep["files_changed"] = {rel: [old[rel][0], new[rel][0], old[rel][1], new[rel][1]] for rel in new if rel in old and old[rel][0] != new[rel][0]}
    oks = [v["ok"] for v in rep["videos"].values()] + [v["ok"] for k, v in chk.items() if isinstance(v, dict) and "ok" in v] \
        + [v["ok"] for v in cs.values()]
    rep["ok"] = all(oks) and bool(rep["videos"])
    if a.zip and rep["ok"]:
        make_zip(out, os.path.abspath(a.zip), top)  # 和输入 zip 同样的目录层级（目录输入：文件放在 zip 根）
        rep["zip"] = os.path.abspath(a.zip)
        log("zip：%s" % a.zip)
    rep["seconds"] = round(time.time() - t0, 1)
    if not a.keep_work:
        shutil.rmtree(work, ignore_errors=True)
    return rep


def main():
    if "--" in sys.argv and any(x in sys.argv for x in ("--bl-retime", "--bl-dump")):
        return blender_main(sys.argv[sys.argv.index("--") + 1:])
    ap = argparse.ArgumentParser(description="30 fps 误剪包（插了重复帧）恢复原帧率：视频、blend、scene.json、meta、校验和一起改")
    ap.add_argument("inp", help="交付包目录或 zip")
    ap.add_argument("out", help="输出包目录（必须不存在）")
    ap.add_argument("--zip", help="另外打一个 zip（核对全过才打）")
    ap.add_argument("--blender", default="blender")
    ap.add_argument("--period", type=int, help="强制规律：每 P 帧一个重复帧")
    ap.add_argument("--phase", type=int, help="强制规律：重复帧槽位 ≡ phase (mod P)")
    ap.add_argument("--crf", type=int, default=14, help="视频重编码质量（默认 14）")
    ap.add_argument("--refs", choices=("meta", "all"), default="meta", help="sha256 引用改到哪：meta=只改 meta.json/jsonl（默认）；all=meta/ 下所有非历史 json")
    ap.add_argument("--report", help="报告路径（默认 <out>.fps_restore.json）")
    ap.add_argument("--detect-only", action="store_true", help="只检测重复帧规律")
    ap.add_argument("--fast", action="store_true", help="跳过基线重建和按 meta 重建")
    ap.add_argument("--skip-verify", action="store_true", help="跳过 blend 逐帧核对")
    ap.add_argument("--keep-work", action="store_true", help="保留 <out>.work 中间文件")
    a = ap.parse_args()
    try:
        rep = process(a)
    except Fail as e:
        log("失败：%s" % e)
        return 2
    rp = a.report or (os.path.abspath(a.out) + ".fps_restore.json")
    if not a.detect_only:
        with open(rp, "w", encoding="utf-8") as fh:
            json.dump(rep, fh, ensure_ascii=False, indent=1)
        log("报告：%s" % rp)
    for w in rep["warnings"]:
        log("注意：%s" % w)
    log("结果：%s（%s 秒）" % ("全部核对通过" if rep.get("ok") else ("只检测" if a.detect_only else "有核对没过，看报告"), rep.get("seconds", "-")))
    return 0 if rep.get("ok") or a.detect_only else 1


if __name__ == "__main__":
    sys.exit(main())
