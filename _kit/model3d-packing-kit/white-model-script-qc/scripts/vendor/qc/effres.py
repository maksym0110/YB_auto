"""有效分辨率：三路独立取证。

ffprobe 读到的宽高只是名义值。画面可能是裁掉台标后插值放大回来的，
真实像素远少于名义值，而这件事只有制作方自己在 meta.json 里写 logo_crop 才会暴露。
所以除了读元数据，还要从相机参数和像素本身各取一次证。
"""

import subprocess
from pathlib import Path

import numpy as np

from . import config, scenedoc

# H.264 自身 8 像素变换块/去块栅格留下的峰，固定在 1/8，不可能是放大证据
_CODEC_GRID_FREQ = 1 / 8
# 1/16 是歧义频率：既是 H.264 的 16x16 宏块栅格，也正好是 8 像素栅格被放大 2 倍的结果。
# 两者在频谱上无法区分，所以这里只记录、不据此降级。
_AMBIGUOUS_FREQ = 1 / 16
_NOTCH_HALFWIDTH = 0.004
# 搜峰区间（cycles/pixel）。下界避开低频趋势残留，上界贴着 1/8 的编码栅格
_SEARCH_LO, _SEARCH_HI = 0.045, 0.122
# 峰必须同时够强、够尖。只看强度会抓到编码栅格主峰的裙边
_MIN_PEAK_SNR = 50.0
_MIN_PEAK_PROMINENCE = 10.0
# 两个方向估出的放大倍数相差超过这个比例就判定峰是噪声
_ISOTROPY_TOL = 0.01
# 低于这个放大倍数的证据太弱，不足以推翻名义宽度
_MIN_TRUSTED_SCALE = 1.05
# 要据此推翻名义宽度，两个方向的突出度都得够强。只有一个方向强说明抓到的是
# 柔焦画面自然的频谱滚降肩部，不是被放大搬移的编码栅格
_MIN_TRUSTED_PROMINENCE = 50.0
# 等比放大是各向同性的，两个方向的突出度不该相差太悬殊
_PROMINENCE_BALANCE = 0.2
# 交叉校验：真放大上来的画面，原生宽度以上不该还有真实能量
_ENERGY_TOL = 0.15
# 平滑谱高过噪声底这么多倍，才算该频率上还有真实细节
_ENERGY_FLOOR_MULT = 4.0
# 像素估计值与 logo_crop 声明值的允许偏差
_DECLARED_TOL = 0.03


def _sample_frames(path: Path, width: int, height: int, count: int = 10,
                   step: int = 15) -> np.ndarray | None:
    """等间隔抽若干帧灰度图。返回 (k, height, width) 的 uint8，失败返回 None。"""
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(path),
        "-vf", f"select='not(mod(n\\,{step}))'", "-vsync", "0",
        "-frames:v", str(count), "-f", "rawvideo", "-pix_fmt", "gray", "-",
    ]
    try:
        raw = subprocess.run(cmd, capture_output=True, timeout=300).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    k = len(raw) // (width * height)
    if k < 2:
        return None
    return np.frombuffer(raw[: k * width * height], np.uint8).reshape(k, height, width)


def _grid_profile(frames: np.ndarray, axis: int) -> np.ndarray:
    """沿指定轴取二阶差分幅值，在另一轴上平均成一维序列。

    插值放大会让原始编码栅格的位置呈周期性，而二阶差分对这种栅格最敏感。
    """
    acc = None
    for f in frames:
        img = f.astype(np.float32)
        if axis == 0:
            img = img.T
        d2 = np.abs(img[:, 2:] - 2.0 * img[:, 1:-1] + img[:, :-2]).mean(axis=0)
        acc = d2 if acc is None else acc + d2
    return acc / len(frames)


def _peak(profile: np.ndarray) -> dict:
    """在一维周期信号里找出可用于判定放大倍数的峰。

    返回最强的可用峰，以及 1/16 处的歧义峰（只记录不判定）。
    """
    r = profile - np.convolve(profile, np.ones(31) / 31, "same")
    r = r[20:-20]
    if len(r) < 128:
        return {"freq": None, "scale": None, "reason": "序列太短"}

    power = np.abs(np.fft.rfft(r * np.hanning(len(r)))) ** 2
    freq = np.fft.rfftfreq(len(r))
    baseline = np.median(power[(freq > 0.03) & (freq < 0.45)]) or 1e-30
    half = max(1, int(0.008 / (freq[1] - freq[0])))

    usable, ambiguous = [], []
    for i in range(1, len(power) - 1):
        if not (_SEARCH_LO < freq[i] < _SEARCH_HI):
            continue
        if not (power[i] > power[i - 1] and power[i] > power[i + 1]):
            continue
        # 突出度：峰值相对左右两侧谷底的高度，用来甄别真峰和主峰的裙边
        left = power[max(0, i - half):i].min() if i > 0 else power[i]
        right = power[i + 1:i + half + 1].min() if i + 1 < len(power) else power[i]
        cand = {
            "freq": float(freq[i]),
            "snr": float(power[i] / baseline),
            "prominence": float(power[i] / max(min(left, right), 1e-30)),
            "scale": float(1.0 / (8.0 * freq[i])),
        }
        if abs(freq[i] - _CODEC_GRID_FREQ) <= _NOTCH_HALFWIDTH:
            continue                                    # 编码自身栅格，直接丢弃
        if abs(freq[i] - _AMBIGUOUS_FREQ) <= _NOTCH_HALFWIDTH:
            ambiguous.append(cand)
            continue
        if cand["snr"] >= _MIN_PEAK_SNR and cand["prominence"] >= _MIN_PEAK_PROMINENCE:
            usable.append(cand)

    ambiguous.sort(key=lambda c: -c["snr"])
    if not usable:
        return {"freq": None, "scale": None, "reason": "无满足强度与突出度的峰",
                "ambiguous": ambiguous[:1]}
    usable.sort(key=lambda c: -c["snr"])
    return {**usable[0], "ambiguous": ambiguous[:1]}


def _energy_cutoff_width(frames: np.ndarray) -> float | None:
    """画面的水平能量一直延伸到多高的空间频率，直接反推可分辨宽度。

    和找峰互相独立：放大上来的画面在原生宽度以上只剩插值残渣，能量应当已经贴着
    噪声底。用它给峰的结论做交叉校验，柔焦素材上的假峰会在这里露馅。
    """
    w = frames.shape[2]
    win = np.hanning(w)[None, :]
    acc = None
    for f in frames:
        img = f.astype(np.float64)
        rows = (img - img.mean(axis=1, keepdims=True)) * win
        p = (np.abs(np.fft.rfft(rows, axis=1)) ** 2).mean(axis=0)
        acc = p if acc is None else acc + p
    power = acc / len(frames)
    if power.max() <= 0:
        return None
    power = power / power.max()
    freq = np.fft.rfftfreq(w)
    floor = power[freq > 0.4].mean()
    if not floor > 0:
        return None
    smooth = np.convolve(power, np.ones(9) / 9, "same")
    above = np.where(smooth > _ENERGY_FLOOR_MULT * floor)[0]
    if not len(above):
        return None
    return float(2.0 * freq[above.max()] * w)


def estimate_from_pixels(path: Path, width: int, height: int) -> dict:
    """从画面本身估计放大倍数。两个方向结果一致才采信。"""
    frames = _sample_frames(path, width, height)
    if frames is None:
        return {"trusted": False, "reason": "抽帧失败"}

    h_peak = _peak(_grid_profile(frames, axis=1))
    v_peak = _peak(_grid_profile(frames, axis=0))
    out = {"horizontal": h_peak, "vertical": v_peak}

    # 始终算一遍并记录：它不依赖找峰，是给结论兜底的独立参考量
    energy_width = _energy_cutoff_width(frames)
    if energy_width is not None:
        out["energy_cutoff_width"] = int(round(energy_width))

    ah = (h_peak.get("ambiguous") or [None])[0]
    av = (v_peak.get("ambiguous") or [None])[0]
    if ah and av and abs(ah["scale"] - av["scale"]) / ah["scale"] < _ISOTROPY_TOL:
        out["ambiguous_note"] = (
            f"1/16 处有两轴一致的峰（s≈{(ah['scale'] + av['scale']) / 2:.3f}）。"
            f"该频率既是 H.264 的 16x16 宏块栅格，也可能是 2 倍上采样留下的，"
            f"无法区分，不作为判定依据"
        )

    sh, sv = h_peak.get("scale"), v_peak.get("scale")
    if sh is None or sv is None:
        return {**out, "trusted": False, "reason": "未找到有效峰"}

    mean_s = (sh + sv) / 2.0
    disagree = abs(sh - sv) / mean_s
    out["isotropy_error"] = disagree
    out["scale"] = mean_s

    if disagree > _ISOTROPY_TOL:
        # 两个方向差这么多说明峰是噪声：等比缩放必然各向同性
        return {**out, "trusted": False,
                "reason": f"水平/垂直不一致 {disagree:.1%}（{sh:.4f} vs {sv:.4f}）"}
    if mean_s < _MIN_TRUSTED_SCALE:
        return {**out, "trusted": False,
                "reason": f"放大倍数 {mean_s:.4f} 低于 {_MIN_TRUSTED_SCALE}，证据不足"}

    ph, pv = h_peak.get("prominence", 0.0), v_peak.get("prominence", 0.0)
    weak, strong = min(ph, pv), max(ph, pv)
    if weak < _MIN_TRUSTED_PROMINENCE:
        return {**out, "trusted": False,
                "reason": f"较弱方向的峰突出度只有 {weak:.1f}，不足 "
                          f"{_MIN_TRUSTED_PROMINENCE}，不足以推翻名义宽度"}
    if weak / strong < _PROMINENCE_BALANCE:
        return {**out, "trusted": False,
                "reason": f"两个方向的突出度相差悬殊（{ph:.1f} vs {pv:.1f}），峰不稳"}

    cand_width = width / mean_s
    if energy_width is not None and energy_width > cand_width * (1.0 + _ENERGY_TOL):
        return {**out, "trusted": False,
                "reason": f"峰估出原生宽 {cand_width:.0f}，但画面能量一直延伸到 "
                          f"{energy_width:.0f}，该宽度以上仍有真实细节，两者矛盾"}

    return {
        **out,
        "trusted": True,
        "effective_width": int(round(width / mean_s)),
        "effective_height": int(round(height / mean_s)),
    }


def check_logo_crop(logo_crop: dict, width: int, height: int,
                    cameras: dict) -> list[dict]:
    """验算台标裁切的相机补偿量。"""
    findings = []
    wx, wy, ww, wh = logo_crop["window"]
    want_shift_x = (wx + ww / 2 - width / 2) / ww
    # Blender 的 y 轴朝上而图像坐标 y 朝下，所以这里要翻号
    want_shift_y = (height / 2 - (wy + wh / 2)) / ww
    want_scale = width / ww

    declared_scale = logo_crop.get("scale")
    if declared_scale and abs(declared_scale - want_scale) > 1e-3:
        findings.append({"id": "logo_crop_scale", "level": "fail",
                         "msg": f"logo_crop.scale={declared_scale}，由裁窗推算应为 {want_scale:.6f}"})

    for name, cam in cameras.items():
        props = cam.get("props", {})
        dx = abs(props.get("shift_x", 0.0) - want_shift_x)
        dy = abs(props.get("shift_y", 0.0) - want_shift_y)
        if dx > 1e-6 or dy > 1e-6:
            findings.append({
                "id": "logo_crop_camera", "level": "fail",
                "msg": f"相机 {name} 的台标补偿与裁窗不自洽："
                       f"shift_x={props.get('shift_x')} (应为 {want_shift_x:.8f})，"
                       f"shift_y={props.get('shift_y')} (应为 {want_shift_y:.8f})",
            })
    return findings


def _padding(width: int, height: int, pixel_result: dict | None) -> dict:
    """原片四周补出来的黑边，换算回原片像素。

    只认两侧对称的那部分：补边是为了把画面居中放进画布，天然左右（上下）等厚。
    两侧不等，说明厚的那侧混进了贴边的暗部内容，或者薄的那侧被画面里的亮东西
    打断了（典型是压在下黑边里的硬字幕）。多出来的那截不能当黑边扣——实测按原样扣
    会把「上下 69 的真遮幅 + 只有右侧 48 的暗边」算成 1824x804 而误判不足 1080P。
    """
    lb = (pixel_result or {}).get("letterbox")
    aw = (pixel_result or {}).get("analysis_width")
    if not lb or not aw:
        return {"x": 0, "y": 0, "letterbox": None}
    ah = (pixel_result or {}).get("analysis_height") or height * aw / width
    sx, sy = width / aw, height / ah
    return {
        "x": int(round(2 * min(lb["left"], lb["right"]) * sx)),
        "y": int(round(2 * min(lb["top"], lb["bottom"]) * sy)),
        "letterbox": {k: lb[k] for k in ("top", "bottom", "left", "right")},
        "scale_note": lb.get("scale_note"),
    }


def run(clip_dir: Path, probe_result: dict, pixel_result: dict | None = None) -> dict:
    """三路取证定出放大倍数，扣掉黑边，按 1080P 框的撑满比例给结论。

    pixel_result 提供原片的黑边；不给就按没有黑边算。
    """
    findings: list[dict] = []
    source = probe_result["videos"].get("source", {})
    if "error" in source:
        return {"findings": [], "effective_width": None, "effective_height": None,
                "verdict": "无法判定：原片探测失败"}

    width, height = source["width"], source["height"]
    meta = probe_result.get("meta") or {}
    logo_crop = meta.get("logo_crop")

    # --- 第 1 路：元数据自报
    declared_width = logo_crop["window"][2] if logo_crop else None

    # --- 第 2 路：相机参数
    cameras: dict = {}
    scene_path = config.scene_json_path(clip_dir)
    if scene_path.exists():
        # 两家的 cameras 一个是字典一个是列表，统一从 scenedoc 取归一后的形态
        try:
            cameras = scenedoc.load(scene_path)["cameras"]
        except (ValueError, KeyError, OSError) as exc:
            findings.append({"id": "scene_parse", "level": "fail",
                             "msg": f"scene.json 解析失败: {exc}"})

    # shift 非零说明画面裁过，由 footage 判原片裁剪；这里只把各相机的 shift 交出去
    shifts = {n: (c.get("props", {}).get("shift_x", 0.0),
                  c.get("props", {}).get("shift_y", 0.0)) for n, c in cameras.items()}

    if logo_crop:
        findings += check_logo_crop(logo_crop, width, height, cameras)

    # --- 第 3 路：像素
    pixels = estimate_from_pixels(clip_dir / config.P_SOURCE, width, height)
    pixel_width = pixels.get("effective_width") if pixels.get("trusted") else None

    # 找到了疑似放大的峰但证据不稳：只提示人工复核，不据此降级
    if not pixels.get("trusted") and pixels.get("scale"):
        findings.append({
            "id": "effective_width_uncertain", "level": "info",   # 规则写明不降级；warn 会把 D1 封顶到 4
            "msg": f"像素取证发现疑似放大（倍数 {pixels['scale']:.2f}，对应宽 "
                   f"{round(width / pixels['scale'])}），但证据不稳未予采信："
                   f"{pixels.get('reason')}；如需确认请目视核对",
        })

    # --- 交叉校验与结论
    if declared_width and pixel_width:
        rel = abs(pixel_width - declared_width) / declared_width
        if rel > _DECLARED_TOL:
            findings.append({"id": "declared_vs_pixel", "level": "fail",
                             "msg": f"像素估计真实宽 {pixel_width}，与 logo_crop 声明的 "
                                    f"{declared_width} 相差 {rel:.1%}，元数据与画面不符"})

    # 放大倍数取两路里更大的那个，等价于真实宽度取更小的：宁可判严
    scales = [s for s in ((width / declared_width) if declared_width else None,
                          pixels.get("scale") if pixel_width else None) if s]
    upscale = max(scales) if scales else 1.0

    pad = _padding(width, height, pixel_result)
    content_w, content_h = width - pad["x"], height - pad["y"]
    eff_w, eff_h = content_w / upscale, content_h / upscale
    fill_w, fill_h = eff_w / config.TARGET_WIDTH, eff_h / config.TARGET_HEIGHT
    fill = max(fill_w, fill_h)
    passed = fill >= 1.0 - config.RES_FILL_TOL

    if not passed:
        basis = []
        if cut := "、".join(f"{axis}共 {n}" for axis, n in
                           (("左右", pad["x"]), ("上下", pad["y"])) if n):
            basis.append(f"扣掉黑边{cut}")
        if declared_width:
            basis.append(f"logo_crop 声明真实宽 {declared_width}")
        if pixel_width:
            basis.append(f"像素取证判定放大 {pixels['scale']:.2f} 倍")
        findings.append({
            "id": "effective_resolution", "level": "fail",
            "msg": f"有效画面 {eff_w:.0f}x{eff_h:.0f}（名义 {width}x{height}"
                   + ("；" + "；".join(basis) if basis else "") + "），"
                   f"按原始画幅放进 {config.TARGET_WIDTH}x{config.TARGET_HEIGHT} "
                   f"只撑满 {fill:.1%}（宽 {fill_w:.1%}、高 {fill_h:.1%}），"
                   f"低于 {1.0 - config.RES_FILL_TOL:.0%}，原生分辨率不足 1080P",
        })

    return {
        "nominal_width": width,
        "nominal_height": height,
        "declared_width": declared_width,
        "pixel_estimate": pixels,
        "camera_shifts": shifts,
        "padding": pad,
        "content_box": [content_w, content_h],
        "upscale": round(upscale, 4),
        "effective_width": int(round(eff_w)),
        "effective_height": int(round(eff_h)),
        "fill": round(fill, 4),
        "binding_axis": "width" if fill_w >= fill_h else "height",
        "pass": passed,
        "findings": findings,
    }
