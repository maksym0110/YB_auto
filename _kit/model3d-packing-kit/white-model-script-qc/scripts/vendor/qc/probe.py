"""Tier 0：封装与元数据交叉校验。

只靠 ffprobe 和 meta.json，不解码任何一帧。
"""

import json
import subprocess
from fractions import Fraction
from pathlib import Path

from . import config, scenedoc


def _fraction(text: str) -> Fraction | None:
    """ffprobe 的帧率形如 "30000/1001"。帧率必须按分数比，浮点相等会误判 29.97。"""
    try:
        return Fraction(text)
    except (ValueError, ZeroDivisionError, TypeError):
        return None


def _sar(text: str | None) -> float | None:
    """像素宽高比 "N:D" 换成小数。没写或写成 0:1（未指定）按方形像素处理，返回 None。"""
    try:
        n, d = (int(x) for x in str(text).split(":"))
    except ValueError:
        return None
    return n / d if n > 0 and d > 0 else None


def ffprobe(path: Path) -> dict:
    """返回视频流和音频流的关键字段。文件不存在或探测失败时返回 {"error": ...}。"""
    if not path.exists():
        return {"error": "文件不存在"}
    cmd = [
        "ffprobe", "-v", "error", "-of", "json",
        "-show_entries",
        "stream=codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate,"
        "nb_frames,duration,pix_fmt,bit_rate,sample_aspect_ratio",
        str(path),
    ]
    try:
        raw = subprocess.run(cmd, capture_output=True, timeout=120).stdout
        streams = json.loads(raw).get("streams", [])
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return {"error": f"ffprobe 失败: {exc}"}

    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video is None:
        return {"error": "没有视频流"}
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)

    r_fps = _fraction(video.get("r_frame_rate", ""))
    a_fps = _fraction(video.get("avg_frame_rate", ""))
    return {
        "width": int(video["width"]),
        "height": int(video["height"]),
        "codec": video.get("codec_name"),
        "pix_fmt": video.get("pix_fmt"),
        "r_frame_rate": str(r_fps) if r_fps else None,
        "avg_frame_rate": str(a_fps) if a_fps else None,
        "fps": float(r_fps) if r_fps else None,
        "nb_frames": int(video["nb_frames"]) if video.get("nb_frames") else None,
        "duration": float(video["duration"]) if video.get("duration") else None,
        "bit_rate": int(video["bit_rate"]) if video.get("bit_rate") else None,
        "sar": video.get("sample_aspect_ratio"),
        "sar_value": _sar(video.get("sample_aspect_ratio")),
        "has_audio": audio is not None,
        "_r": r_fps,
        "_a": a_fps,
    }


# 对照视频画布尺寸的容差：按宽高比判定，放宽对对比视频绝对分辨率的要求。
# 分辨率红线只盯原片与白模，对照视频是辅助件，整体缩放、改尺寸都允许，
# 只要拼法（上下叠 or 装箱）还认得出，就不因尺寸把它判为不合格。
_LAYOUT_AR_TOL = 0.05


def comparison_layout(src: dict, comp: dict) -> str | None:
    """对照视频是怎么拼的。两家都是原片在上白模在下，按宽高比判定，
    不再要求画布尺寸与原片逐像素一致：

      stacked  原片与白模上下叠起来，整体宽高比约为原片的一半
      boxed    两幅装进一张与原片同宽高比的画布，四周可留黑边

    认不出拼法才返回 None——拼得对不对由 pixel 层的 PSNR 比对说了算，
    这里只看画布形状。对照视频即使被整体缩小，宽高比不变，一样认得出。
    """
    sw, sh = src.get("width"), src.get("height")
    cw, ch = comp.get("width"), comp.get("height")
    if not (sw and sh and cw and ch):
        return None
    src_ar = sw / sh
    comp_ar = cw / ch
    if abs(comp_ar - src_ar / 2) <= _LAYOUT_AR_TOL * (src_ar / 2):
        return "stacked"
    if abs(comp_ar - src_ar) <= _LAYOUT_AR_TOL * src_ar:
        return "boxed"
    return None


def _res_pair(v) -> list[int] | None:
    """[宽, 高] 这种扁平写法，不是就返回 None。"""
    if (isinstance(v, (list, tuple)) and len(v) == 2
            and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)):
        return [int(v[0]), int(v[1])]
    return None


def _rate(v) -> float | None:
    """帧率声明转成数：数字原样，"24000/1001" 这种分数字符串按分数算。"""
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        num, _, den = v.strip().partition("/")
        try:
            return float(num) / float(den) if den else float(num)
        except (ValueError, ZeroDivisionError):
            return None
    return None


def _normalize_declared_timing(meta: dict) -> None:
    """帧率、帧数声明统一成数字。

    columnized 这批有的把帧率写成 "24000/1001"，有的把 frames 写成
    {"start", "end", "fps"}。不归一的话，下面拿 float() / int() 一转就崩，
    整条数据被兜底成 0 分「不予接收」——崩在解析上，和数据质量无关。
    """
    if isinstance(fr := meta.get("frames"), dict):
        start, end = fr.get("start"), fr.get("end")
        meta["frames"] = (end - start + 1
                          if isinstance(start, int) and isinstance(end, int) else None)
        if start is not None and meta.get("frame_start") is None:
            meta["frame_start"] = start
        if end is not None and meta.get("frame_end") is None:
            meta["frame_end"] = end
        if meta.get("fps") is None:
            meta["fps"] = fr.get("fps")
    for k in ("fps", "fps_base"):
        if meta.get(k) is not None:
            meta[k] = _rate(meta[k])


def _normalize_declared_res(meta: dict) -> None:
    """把 video_resolution 统一成「按视频名索引」的字典。

    内部一律用 {"source": [w, h], "white_model": [w, h]}，但各家 meta.json 的
    写法不同：columnized 这批写的是一个扁平的 [宽, 高]，指原片与白模的交付尺寸
    （对照视频另写在 comparison_resolution 里，等 _fill_from_scene 之后再并进来）。
    不归一的话，下面按视频名取声明值会直接拿到 list 而崩掉。
    """
    if (wh := _res_pair(meta.get("video_resolution"))) is not None:
        meta["video_resolution"] = {"source": wh, "white_model": wh}


def _fill_from_scene(meta: dict, clip_dir: Path) -> list[str]:
    """meta.json 没写的帧率/帧数/分辨率，改从 scene.json 的场景设置取。

    并非所有供应商都把这些写进 meta.json。少了它们，下面一整组交叉校验会静默
    不执行——而帧率正是验收红线之一，不能就这么放过去。scene.json 是主工程的
    导出，拿它当声明值同样有据可依，只是要在报告里说清这一次比的是哪一份。
    """
    wanted = ("fps", "fps_base", "frames", "frame_start", "frame_end", "video_resolution")
    if all(meta.get(k) is not None for k in ("fps", "frames")):
        return []

    scene_path = config.scene_json_path(clip_dir)
    if not scene_path.exists():
        return []
    try:
        doc = scenedoc.load(scene_path)
    except (ValueError, KeyError, OSError):
        return []

    start, end = doc["frame_start"], doc["frame_end"]
    width, height = doc.get("resolution") or (None, None)
    fallback = {"fps": doc["fps"], "fps_base": doc["fps_base"],
                "frame_start": start, "frame_end": end, "frames": end - start + 1}
    if width and height:
        # 渲染尺寸就是原片与白模的尺寸。对照视频不列进来——它的画布尺寸取决于拼法，
        # 两种拼法都合法，由 comparison_layout 单独判。
        fallback["video_resolution"] = {"source": [width, height],
                                        "white_model": [width, height]}

    filled = [k for k in wanted if meta.get(k) is None and fallback.get(k) is not None]
    for k in filled:
        meta[k] = fallback[k]
    return filled


def run(clip_dir: Path) -> dict:
    """探测三支视频并与 meta.json 交叉校验。"""
    findings: list[dict] = []
    def fail(fid, msg): findings.append({"id": fid, "level": "fail", "msg": msg})
    def warn(fid, msg): findings.append({"id": fid, "level": "warn", "msg": msg})

    vids = {
        "source": ffprobe(clip_dir / config.P_SOURCE),
        "white_model": ffprobe(clip_dir / config.P_WHITE),
        "comparison": ffprobe(clip_dir / config.P_COMPARISON),
    }
    meta: dict = {}
    meta_path = clip_dir / config.P_META
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except ValueError as exc:
            fail("meta_parse", f"meta.json 解析失败: {exc}")
    else:
        fail("meta_missing", "缺少 meta/meta.json")

    _normalize_declared_timing(meta)
    _normalize_declared_res(meta)
    declared_from = _fill_from_scene(meta, clip_dir)
    # 对照视频的声明值单列一个字段，并到 _fill_from_scene 之后：它不参与
    # 「原片/白模有没有声明分辨率」的判断，早并进去会挡掉从 scene.json 兜底那一路
    if (wh := _res_pair(meta.get("comparison_resolution"))) is not None:
        meta["video_resolution"] = dict(meta.get("video_resolution") or {},
                                        comparison=wh)

    for name, v in vids.items():
        if "error" in v:
            fail(f"video_{name}", f"{name}: {v['error']}")

    ok = [n for n, v in vids.items() if "error" not in v]

    # --- 可变帧率
    for name in ok:
        v = vids[name]
        if v["_r"] is not None and v["_a"] is not None and v["_r"] != v["_a"]:
            fail("vfr", f"{name} 是可变帧率: r={v['r_frame_rate']} avg={v['avg_frame_rate']}")

    # --- 三支视频之间
    if {"source", "white_model"} <= set(ok):
        s, w = vids["source"], vids["white_model"]
        if (s["width"], s["height"]) != (w["width"], w["height"]):
            fail("res_mismatch",
                 f"原片 {s['width']}x{s['height']} 与白模 {w['width']}x{w['height']} 分辨率不一致")
    if {"source", "comparison"} <= set(ok):
        s, c = vids["source"], vids["comparison"]
        if (layout := comparison_layout(s, c)) is None:
            # 分辨率红线只针对原片与白模；对照视频的画布尺寸已放宽，拼法认不出
            # 也不判不合格，只是没法自动比对拼接，降级为告警交人工目视确认。
            warn("comparison_layout",
                 f"对比视频拼法无法识别（原片 {s['width']}x{s['height']}，"
                 f"对比 {c['width']}x{c['height']}，宽高比对不上上下叠或装箱）；"
                 f"对比视频分辨率已放宽、不判不合格，但无法自动比对拼接，需目视确认")
        else:
            c["layout"] = layout

    fps_set = {vids[n]["_r"] for n in ok if vids[n]["_r"] is not None}
    if len(fps_set) > 1:
        fail("fps_mismatch",
             "三支视频帧率不一致: " + ", ".join(f"{n}={vids[n]['r_frame_rate']}" for n in ok))
    frames_set = {vids[n]["nb_frames"] for n in ok if vids[n]["nb_frames"] is not None}
    if len(frames_set) > 1:
        fail("frames_mismatch",
             "三支视频帧数不一致: " + ", ".join(f"{n}={vids[n]['nb_frames']}" for n in ok))

    # --- 与 meta.json 比对。补过的字段要标明出处，否则看报告的人会以为是自报值
    src_label = "meta" if not declared_from else "scene.json"
    if declared_from:
        findings.append({
            "id": "meta_declared_from_scene", "level": "info",
            "msg": f"meta.json 里没有 {'、'.join(declared_from)}，"
                   f"这几项改用 scene.json 的场景设置当声明值来核对",
        })
    if meta and "source" in ok:
        s = vids["source"]
        m_fps = meta.get("fps")
        m_base = meta.get("fps_base") or 1.0
        if m_fps and s["fps"]:
            declared = float(m_fps) / float(m_base)
            if abs(declared - s["fps"]) > 1e-6 * max(1.0, s["fps"]):
                fail("meta_fps", f"{src_label} 声明 {declared:.6f} fps，实测 "
                                 f"{s['r_frame_rate']} ({s['fps']:.6f})")
        if meta.get("frames") and s["nb_frames"] and int(meta["frames"]) != s["nb_frames"]:
            fail("meta_frames",
                 f"{src_label} 声明 {meta['frames']} 帧，实测 {s['nb_frames']} 帧")
        fs, fe = meta.get("frame_start"), meta.get("frame_end")
        if fs is not None and fe is not None and meta.get("frames") is not None:
            if fe - fs + 1 != int(meta["frames"]):
                fail("meta_range",
                     f"{src_label} 帧区间 [{fs}, {fe}] 共 {fe - fs + 1} 帧，"
                     f"与 frames={meta['frames']} 不符")
        # 分辨率的声明值若是从 scene.json 的渲染设置补来的，就不能当交付声明用：
        # 渲染尺寸与交付尺寸本就可以不同（实测 bingzi 全部 176 条命中都属此类，
        # 典型是渲染 2586x1080、交付 1920x1080）。这种情况只记录，不判不合格。
        res_from_scene = "video_resolution" in declared_from
        res_mismatch = []
        for name in ok:
            want = (meta.get("video_resolution") or {}).get(name)
            if want and [vids[name]["width"], vids[name]["height"]] != list(want):
                if res_from_scene and name != "comparison":
                    res_mismatch.append(
                        f"{name} 声明 {want[0]}x{want[1]}、实测 "
                        f"{vids[name]['width']}x{vids[name]['height']}")
                    continue
                if name == "comparison":
                    # 对照视频分辨率已放宽，与声明不符只记录、不扣分
                    findings.append({
                        "id": "meta_res_comparison", "level": "info",
                        "msg": f"{src_label} 声明对比视频为 {want[0]}x{want[1]}，实测 "
                               f"{vids[name]['width']}x{vids[name]['height']}；"
                               f"对比视频分辨率已放宽，仅记录不扣分"})
                else:
                    fail("meta_res", f"{src_label} 声明 {name} 为 {want[0]}x{want[1]}，"
                                     f"实测 {vids[name]['width']}x{vids[name]['height']}")
        if res_mismatch:
            # 原片与白模通常一起对不上，合成一条，不按视频各报一次
            findings.append({
                "id": "meta_res_from_scene", "level": "info",
                "msg": f"交付尺寸与 scene.json 的渲染尺寸不同（{'；'.join(res_mismatch)}）。"
                       f"meta.json 没有声明 video_resolution，渲染尺寸不等于交付规格，"
                       f"仅记录不扣分",
            })

    for name in ok:
        if not vids[name]["has_audio"]:
            warn("no_audio", f"{name} 没有音轨")

    for v in vids.values():
        v.pop("_r", None)
        v.pop("_a", None)

    return {
        "videos": vids,
        "meta": meta,
        "declared_from_scene": declared_from,
        "findings": findings,
    }
