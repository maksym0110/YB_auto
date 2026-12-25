"""Tier 2：像素层。

解码一次，把水印/台标、马赛克、帧率真实性、黑边、片内硬切、拼接一致性一起算完。
全部基于 numpy 和 ffmpeg，不引入 opencv 或任何需要 GPU 的模型。
"""

import subprocess
from pathlib import Path

import numpy as np

from . import config

# ---------------------------------------------------------------- 阈值
ANALYSIS_WIDTH = 960          # 分析用的缩放宽度，水印和块效应在这个尺度上已经够清楚
BLOCK = 32                    # 水印检测的分块边长（分析尺度下的像素）
STATIC_STD = 2.0              # 块内像素的时间标准差低于此值视为静止
STATIC_DETAIL = 6.0           # 静止块还要够"花"才可能是台标，纯色背景不算
STATIC_RATIO = 0.2            # 还要比画面整体静得多，否则静态镜头会整片命中
MIN_SCENE_MOTION = 5.0        # 画面整体动不起来时，"静止"无从对比，不下结论
WATERMARK_MIN_BLOCKS = 2      # 一个区域至少这么多相邻块（8 邻接）同时静止且有细节才报
WATERMARK_MAX_COVERAGE = 0.08 # 台标和水印都很小，占比过大说明命中的是背景
# 单个区域的宽或高超过画面的这个比例，就不是台标。实测命中过整排顶边块：
# 画面上沿一两像素的暗线让一整行块都"静止且有纹理"
WATERMARK_MAX_SPAN = 0.25
# 画面最外一两像素常有编码留下的暗线（实测顶边一行亮度 6–51，下一行 84–234），
# 它不随画面动又带一条硬边，会让整排边缘块被当成台标。分析前把四周这几像素换成相邻的行列。
WATERMARK_EDGE_PX = 2
# 固定机位时，静止的景物（路面、墙、桌面）和叠加的台标靠"动不动"分不开：
# 每个镜头里相机平移都不到这么多像素（分析尺度），判不适用、转人工，和整幅不动的处理一致。
# 相机架在车船上时，画里的车身船身也算"景物"，同样分不开
CAMERA_STILL_PX = 4.0
CAMERA_CUT_PEAK = 0.03        # 相邻采样帧相位相关峰低于此值视为切镜，相机轨迹在此断开
# 一条直边沿自身方向移动时看起来不动（孔径问题）：横梁、泳池边、屋檐在横摇镜头里都"静止且有纹理"。
# 台标的字和图案横竖两个方向都有边，区域内横向与纵向梯度之比（小比大）低于此值的不算
WATERMARK_MIN_2D = 0.35
# 暗角、光照过渡这类平滑渐变会让块的标准差超过细节门槛，但去掉块内的线性斜面后就没有细节了。
# 区域里去斜面后残余标准差最大的块要到这个值，才像有笔画的台标（实测注入的淡台标 ≥3.9，误报 ≤3.0）
WATERMARK_MIN_SHARP = 3.5
# 判不适用（画面不动、固定机位）时，仍在四个角（左右各 30%、上下各 25%）里按同样的规则找候选，
# 只作目视提示写进 info，不计分（实测 13 条判不了的片：注入的底牌台标指到 11 条，干净片里 2 条有景物候选）
WATERMARK_CORNER_X = 0.3
WATERMARK_CORNER_Y = 0.25
# 持久边缘：相隔一秒以上的两帧，同一像素的梯度强度（灰阶）够强，且方向、大小一致（归一化点积）
WATERMARK_PERSIST_EDGE = 8.0
WATERMARK_PERSIST_CONSIST = 0.85
WATERMARK_PERSIST_FRAC = 0.03 # 一块里持久边缘像素占到这个比例，就当可疑块
WATERMARK_MIN_PAIRS = 4       # 凑不够这么多帧对，持久边缘不作数
WATERMARK_LB_MARGIN_PX = 3     # 黑边交界向画面内多屏蔽这么多像素
# 硬字幕：和持久边缘找半透明水印同一个原理。字幕几乎都压在画面下方，常常就在下黑边里，
# 所以看的是整幅（含黑边）底部这一带，不是扣掉黑边后的内容区
SUBTITLE_BAND = 0.25
SUBTITLE_MIN_SPAN = 3          # 一行字至少横跨这么多块（分析宽 960 时约 96 像素）
SUBTITLE_MAX_ROWS = 3          # 字幕是扁的，一两行字最多压到三个块行
# 横贯整幅的是地平线、黑边交界这类直边，不是字
SUBTITLE_MAX_SPAN = 0.9
SUBTITLE_CENTER_TOL = 0.2      # 区域中心离画面中线不超过画面宽的这个比例：字幕是居中的
# 字幕为了在任何背景上都看得清，是高反差的白字加黑边，持久笔画的边缘强度（灰阶）远高于
# 横摇时沿自身方向滑动而「看起来不动」的桌沿、木板、门格栅（孔径问题）。实测注入的字幕
# 55–82（最低的是小字号无描边的浅灰字），240 条真实数据里的 5 条误报全在 10–21
SUBTITLE_MIN_EDGE = 35.0
DUPLICATE_SAD = 0.12          # 帧间平均绝对差低于此值视为重复帧（0-255 灰度）
DUPLICATE_FRAC = 0.08         # 重复帧占比超过此值说明帧率被转换过
# 重复帧被重新编码过就不再逐像素相同（实测帧间差 0.12-0.5），绝对阈值会漏掉整条片子的节律。
# 前后两对都在动、唯独这一对几乎不变的也算重复帧：帧间差低于前后两对里较小者的这个比例，
# 且较小者高于下限——画面整体不动时，编码噪声的起伏就能凑出这个比例
DUPLICATE_REL = 0.35
DUPLICATE_REL_FLOOR = 0.25
# 重复帧里连续相邻的占比超过此值，说明是画面不动而非周期性插帧
STATIC_DUP_FRAC = 0.5
# 帧率转换作用于整条片子，重复帧的节律要铺满大半条；只在一小段里出现（实测 15 帧内 5-6 个），
# 是片子本身的升格/定格/抽帧剪辑，不是转换
CADENCE_MIN_SPAN = 0.5
# 相对差补判的重复帧，节律还要够密：从第一个到最后一个之间按节律该有的重复帧，至少找到这个比例。
# 实测真节律最低 0.51；「片头一个孤立重复帧 + 中段一小段慢放」凑出来的只有 0.17–0.20
CADENCE_MIN_DENSITY = 0.4
LETTERBOX_LUMA = 16           # 行/列均值低于此值才可能是黑边
# 只看均值会把失焦暗部前景当成黑边（实测暗部行均值 2.5 但全片最大到 95）。
# 真黑边在整段里不会亮起来，所以再要求全片最大值也压在黑位上（limited range 的黑是 16）。
LETTERBOX_BLACK_MAX = 20
LETTERBOX_MIN_FRAC = 0.02     # 厚度不到边长这个比例的不算黑边，暗部压到黑位的几像素不计
# 上下黑边的一致性容差。这条规则是为了保证原片与白模能对齐，差到这个程度才会
# 真的错位；更薄的差异多半是暗部压到黑位的薄边，不是补画幅用的黑边
LETTERBOX_MATCH_TOL = 0.03
# 左右黑边（竖黑边）按"完全一致"比对：窄画幅影片本来就会有竖黑边，宽度不足
# 1920 不算问题，但原片与白模必须严丝合缝。留 2px 是分析尺度缩放的量化误差
LETTERBOX_SIDE_TOL = 2
CUT_CORRELATION = 0.5         # 相邻帧直方图相关性低于此值视为硬切
MOSAIC_BLOCKINESS = 2.5       # 局部块效应强度相对全局的倍数
MOSAIC_MIN_EDGE = 2.0         # 网格位置上的绝对梯度下限（灰阶），滤掉平坦区域的噪声
MOSAIC_MIN_BLOCKS = 4
# 真马赛克在一个块里有好几条网格线都带边（格子 8 像素时 4 条、16 像素时 2 条）；
# 只有 1 条，是画面里一条竖边恰好落在网格列上（实测 3 条误报全是这样）。
# 至少这么多条网格线带边的块才算马赛克核心，紧挨核心的可疑块（马赛克区域的边缘）也算
MOSAIC_MIN_LINES = 2
MOSAIC_LINE_RATIO = 3.0       # 网格列的梯度要是块内非网格列平均的这么多倍才算"带边"
STITCH_MIN_PSNR = 35.0        # 原尺寸拼接时，上下半幅与原片/白模的 PSNR 下限
# 装箱拼接的两幅是缩小后再放回来的，绝对 PSNR 天然被压到 16-36dB（实测 3 条），
# 定不出有意义的绝对下限。改判正序比反序好多少——拼反时这个差必为负，
# 实测正确的 16 条全部在 9.5dB 以上，取 6dB 留足余量。
STITCH_MIN_MARGIN_DB = 6.0
STITCH_LOSSY_PSNR = 28.0      # 上下叠时，正序明显优于反序的前提下放宽到这个下限（半幅被重新编码过）
# 画面局部细节突然消失/凭空出现（重制时被模型抹掉的字、花纹）。
# 判据很严：真要有东西被抹掉，底下的景、四周的景都得原封不动，只少了那层纹理
DROP_MIN_DETAIL = 2.0         # 骤变前这块的梯度强度下限（灰阶）
DROP_RATIO = 0.35             # 细节掉到（或涨到）原来的这个比例
DROP_HOLD = 24                # 骤变之后至少保持这么多帧，闪一下不算
DROP_MIN_LUMA = 40.0          # 太暗的块里"细节"多半是噪点，不判
DROP_GLOBAL_KEEP = 0.85       # 同一时刻全画面细节要基本不变，否则是运动模糊、跑焦
DROP_MAX_FRAC = 0.02          # 同一时刻骤变的块不超过画面的这个比例，否则不是局部事件
DROP_STABLE_TOL = 6.0         # 事件之前这块本身的低频波动上限：有东西正穿过就不算
DROP_RING_W = 40              # 事件包围盒外这么宽一条环带要保持原样
DROP_RING_GAP = 10            # 包围盒再往外留这么多像素不比，笔画的抗锯齿会溢出去
DROP_RING_TOL = 6.0           # 环带前后差上限：有人或景物走过就不是"只有纹理没了"
DROP_SAME_PX = 4.0            # 前后差不到这么多灰阶的像素算"没变"
DROP_MIN_SAME_FRAC = 0.35     # 块里至少这个比例的像素没变：被抹掉的只是上面一层笔画
DROP_SEARCH_PX = 28           # 局部匹配的搜索半径
DROP_MOVED_NCC = 0.80         # 在附近找到了原来的纹理
DROP_MOVED_DETAIL = 0.6       # 且那里细节还有原来的六成 —— 东西只是动了
DROP_FOUND_NCC = 0.90         # 整幅里找得到原来的纹理 —— 同上
DROP_TOLERATE = 0.1           # 窗口里允许这个比例的帧不满足（相机抖动、重采样）


def decode(path: Path, width: int, height: int, scale_to: int | None = None,
           count: int | None = None, step: int = 1,
           size: tuple[int, int] | None = None) -> np.ndarray | None:
    """解码为灰度帧 (N, h, w)。scale_to 指定缩放后的宽度，size 直接指定 (宽, 高)。"""
    if not path.exists():
        return None
    w, h = (width, height)
    vf = []
    if step > 1:
        vf.append(f"select='not(mod(n\\,{step}))'")
    if size:
        w, h = size
        vf.append(f"scale={w}:{h}")
    elif scale_to and scale_to < width:
        h = max(2, int(round(height * scale_to / width)) // 2 * 2)
        w = scale_to
        vf.append(f"scale={w}:{h}")
    cmd = ["ffmpeg", "-v", "error", "-i", str(path)]
    if vf:
        cmd += ["-vf", ",".join(vf), "-vsync", "0"]
    if count:
        cmd += ["-frames:v", str(count)]
    cmd += ["-f", "rawvideo", "-pix_fmt", "gray", "-"]
    try:
        raw = subprocess.run(cmd, capture_output=True, timeout=600).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    n = len(raw) // (w * h)
    if n < 1:
        return None
    return np.frombuffer(raw[: n * w * h], np.uint8).reshape(n, h, w)


def _blocks(arr: np.ndarray, size: int) -> np.ndarray:
    """把 (N,H,W) 切成 (N, by, bx, size, size)，不足一块的边缘丢弃。"""
    n, h, w = arr.shape
    by, bx = h // size, w // size
    return arr[:, : by * size, : bx * size].reshape(n, by, size, bx, size).swapaxes(2, 3)


def _components(mask: np.ndarray) -> list[np.ndarray]:
    """二维布尔网格的 8 邻接连通块，每块返回 (K,2) 的 [y, x]。网格很小，直接广搜。"""
    seen = np.zeros_like(mask, bool)
    h, w = mask.shape
    out = []
    for y0, x0 in zip(*np.where(mask)):
        if seen[y0, x0]:
            continue
        stack, comp = [(y0, x0)], []
        seen[y0, x0] = True
        while stack:
            y, x = stack.pop()
            comp.append((y, x))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < h and 0 <= xx < w and mask[yy, xx] and not seen[yy, xx]:
                        seen[yy, xx] = True
                        stack.append((yy, xx))
        out.append(np.array(comp, int))
    return out


def same_place(a: dict, b: dict, margin: int = 1) -> bool:
    """两个台标区域（block_box）是否在同一位置，留 margin 个块的余量。"""
    ax0, ay0, ax1, ay1 = a["block_box"]
    bx0, by0, bx1, by1 = b["block_box"]
    return (ax0 - margin <= bx1 and bx0 - margin <= ax1
            and ay0 - margin <= by1 and by0 - margin <= ay1)


def _camera_path(frames: np.ndarray, step: int = 3) -> list[tuple[int, int, np.ndarray]]:
    """相机轨迹：[(帧序号, 镜头序号, 累计位移 [dy, dx])]，位移按分析尺度像素计。

    每隔 step 帧和上一个采样帧做相位相关（亚像素），把逐步位移累加起来。
    相关峰低于 CAMERA_CUT_PEAK 说明两帧不是同一个画面（硬切），从那里另起一个镜头。
    """
    g = frames[:, ::2, ::2].astype(np.float32)               # 降一半，够用且快
    if len(g) < 2:
        return []
    h, w = g.shape[1:]
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)

    def sub(a: float, b: float, c: float) -> float:           # 抛物线插值的亚像素偏移
        d = a - 2.0 * b + c
        return 0.5 * (a - c) / d if d < 0 else 0.0

    path, shot, pos, prev = [], 0, np.zeros(2), None
    for i in range(0, len(g), step):
        spec = np.fft.fft2((g[i] - g[i].mean()) * win)
        if prev is not None:
            r = prev * np.conj(spec)
            r = np.fft.ifft2(r / (np.abs(r) + 1e-9)).real
            py, px = np.unravel_index(int(r.argmax()), r.shape)
            if r[py, px] < CAMERA_CUT_PEAK:
                shot, pos = shot + 1, np.zeros(2)
            else:
                dy = py + sub(r[(py - 1) % h, px], r[py, px], r[(py + 1) % h, px])
                dx = px + sub(r[py, (px - 1) % w], r[py, px], r[py, (px + 1) % w])
                dy = dy - h if dy > h / 2 else dy
                dx = dx - w if dx > w / 2 else dx
                pos = pos + (dy, dx)
        path.append((i, shot, 2.0 * pos))
        prev = spec
    return path


def camera_travel(frames: np.ndarray, step: int = 3,
                  path: list | None = None) -> float:
    """相机在单个镜头内的最大平移幅度（分析尺度像素）：各镜头轨迹外包范围的最大值。

    不拿相隔很远的两帧直接比：跨了切镜的两帧相关峰是随机的，会给出几百像素的假位移；
    慢推慢摇每步不到一像素，整数峰也会漏掉。
    """
    path = _camera_path(frames, step) if path is None else path
    best = 0.0
    for shot in {s for _, s, _ in path}:
        p = np.array([q for _, s, q in path if s == shot])
        best = max(best, float(np.hypot(*(p.max(axis=0) - p.min(axis=0)))))
    return best


def _block_structure(mean_img: np.ndarray, by: int, bx: int) -> tuple:
    """时间平均图上逐块的横向、纵向平均梯度，和去掉线性斜面后的残余标准差。

    静止的台标在时间平均图里原样保留，动的东西被抹平，所以在平均图上看结构。
    """
    s = BLOCK
    m = mean_img[:by * s, :bx * s]
    gx = np.pad(np.abs(np.diff(m, axis=1)), ((0, 0), (0, 1))).reshape(by, s, bx, s).mean(axis=(1, 3))
    gy = np.pad(np.abs(np.diff(m, axis=0)), ((0, 1), (0, 0))).reshape(by, s, bx, s).mean(axis=(1, 3))
    yy, xx = np.mgrid[0:s, 0:s].reshape(2, -1) - (s - 1) / 2.0
    design = np.stack([np.ones(s * s), xx, yy], axis=1)
    proj = design @ np.linalg.pinv(design)                  # 投影到"常数 + 斜面"
    b = m.reshape(by, s, bx, s).transpose(0, 2, 1, 3).reshape(by, bx, s * s)
    sharp = (b - b @ proj.T).std(axis=2)
    return gx, gy, sharp


def _wm_regions(suspect: np.ndarray, mean_img: np.ndarray) -> tuple:
    """把可疑块按 8 邻接分成连通区域，逐个过滤，返回 (像台标的区域, 被排除的区域及原因)。"""
    regions, dropped = [], []
    by, bx = suspect.shape
    gx, gy, sharp = _block_structure(mean_img, by, bx)
    for comp in _components(suspect):
        ys, xs = comp[:, 0], comp[:, 1]
        box = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
        span_x, span_y = box[2] - box[0] + 1, box[3] - box[1] + 1
        if len(comp) < WATERMARK_MIN_BLOCKS:
            continue
        why = None
        sx, sy = float(gx[ys, xs].sum()), float(gy[ys, xs].sum())
        if span_x > max(2, WATERMARK_MAX_SPAN * bx) or span_y > max(2, WATERMARK_MAX_SPAN * by):
            why = "跨度过大，不像台标"
        elif min(sx, sy) < WATERMARK_MIN_2D * max(sx, sy):
            why = f"只有一个方向的直边（横纵梯度比 {min(sx, sy) / max(sx, sy, 1e-9):.2f}）"
        elif float(sharp[ys, xs].max()) < WATERMARK_MIN_SHARP:
            why = f"只是平滑渐变（去斜面后细节 {float(sharp[ys, xs].max()):.1f}）"
        if why:
            dropped.append({"block_box": box, "blocks": int(len(comp)), "why": why})
            continue
        regions.append({
            "block_box": box,
            "blocks": int(len(comp)),
            # 画面被四等分，台标通常落在某个角上
            "quadrant": ("上" if ys.mean() < by / 2 else "下")
                        + ("左" if xs.mean() < bx / 2 else "右"),
            "coverage": round(len(comp) / suspect.size, 4),
        })
    regions.sort(key=lambda r: -r["blocks"])
    return regions, dropped


def _persistent_map(f: np.ndarray, path: list, gap: int,
                    lb: dict | None = None) -> tuple[np.ndarray, np.ndarray] | None:
    """逐像素的持久边缘掩码，以及该像素上一致梯度的强度（灰阶）；凑不出帧对时返回 None。

    同一镜头里，给每个采样帧配一个相隔 gap 帧以上的后续帧，比同一像素位置上两帧的
    梯度向量。背景随镜头运动挪开了，两帧的梯度对不上；叠在画面上的台标没动，梯度仍一致。
    半透明水印的像素值随背景变，整块并不静止，但笔画边缘的梯度还在原处。
    整段平均做不到这一点：片子大半时间机位不动时，背景边缘一样"持久"。
    """
    pairs = []
    for k, (i, shot, _) in enumerate(path):
        for j, shot_j, _ in path[k + 1:]:
            if shot_j != shot:
                break
            if j - i >= gap:
                pairs.append((i, j))
                break
    if len(pairs) < WATERMARK_MIN_PAIRS:
        return None

    def grad(x):
        return (np.pad(np.diff(x, axis=1), ((0, 0), (0, 1))),
                np.pad(np.diff(x, axis=0), ((0, 1), (0, 0))))

    dot = np.zeros(f.shape[1:], np.float64)
    mag = np.zeros_like(dot)
    for i, j in pairs:
        (ax, ay), (bx_, by_) = grad(f[i]), grad(f[j])
        dot += ax * bx_ + ay * by_
        mag += np.hypot(ax, ay) * np.hypot(bx_, by_)
    strength = np.sqrt(np.maximum(dot, 0.0) / len(pairs))
    persist = ((strength > WATERMARK_PERSIST_EDGE)
               & (dot > WATERMARK_PERSIST_CONSIST * mag)).astype(np.float32)
    if lb:
        # 黑边与画面的交界线不随相机动，横贯整行整列，不是台标
        m, (h, w) = WATERMARK_LB_MARGIN_PX, persist.shape
        persist[:lb["top"] + m if lb["top"] else 0] = 0
        persist[h - lb["bottom"] - m if lb["bottom"] else h:] = 0
        persist[:, :lb["left"] + m if lb["left"] else 0] = 0
        persist[:, w - lb["right"] - m if lb["right"] else w:] = 0
    return persist, strength


def _persistent_edges(f: np.ndarray, path: list, gap: int,
                      lb: dict | None = None) -> np.ndarray | None:
    """逐块里"持久边缘"像素的占比 (by, bx)；凑不出帧对时返回 None。"""
    m = _persistent_map(f, path, gap, lb)
    return None if m is None else _blocks(m[0][None], BLOCK)[0].mean(axis=(2, 3))


def _corner_mask(shape: tuple[int, int]) -> np.ndarray:
    """四个角区（左右各 WATERMARK_CORNER_X、上下各 WATERMARK_CORNER_Y）的块掩码。"""
    by, bx = shape
    cx, cy = int(np.ceil(bx * WATERMARK_CORNER_X)), int(np.ceil(by * WATERMARK_CORNER_Y))
    corner = np.zeros(shape, bool)
    for ys in (slice(0, cy), slice(by - cy, by)):
        for xs in (slice(0, cx), slice(bx - cx, bx)):
            corner[ys, xs] = True
    return corner


def _float_frames(frames: np.ndarray) -> np.ndarray:
    """转 float32，并把四周 WATERMARK_EDGE_PX 像素的编码暗线换成相邻的行列。"""
    f = frames.astype(np.float32)
    e = WATERMARK_EDGE_PX
    if e and f.shape[1] > 2 * e + 1 and f.shape[2] > 2 * e + 1:
        f[:, :e, :] = f[:, e:e + 1, :]
        f[:, -e:, :] = f[:, -e - 1:-e, :]
        f[:, :, :e] = f[:, :, e:e + 1]
        f[:, :, -e:] = f[:, :, -e - 1:-e]
    return f


def find_watermark(frames: np.ndarray, fps: float | None = None,
                   path: list | None = None) -> dict:
    """水印/台标：画面整体在动，某块却纹丝不动且自身有纹理。

    判据必须是相对的。静态镜头里满屏都"静止"，这时该检测无从下结论，
    直接声明不适用，交给人或模型看，比给一个错的答案强。
    path 是 _camera_path 的结果，硬字幕检测也要用，传进来免得重算。
    """
    f = _float_frames(frames)
    blk = _blocks(f, BLOCK)                                  # (N, by, bx, s, s)
    temporal_std = blk.std(axis=0).mean(axis=(2, 3))          # 每块随时间的变化
    detail = blk.std(axis=(3, 4)).mean(axis=0)                # 每块自身的纹理强度
    motion = float(np.median(temporal_std))

    base = {"scene_motion": round(motion, 2), "total_blocks": int(temporal_std.size)}
    suspect = ((temporal_std < min(STATIC_STD, motion * STATIC_RATIO))
               & (detail > STATIC_DETAIL))
    n_blocks = int(suspect.sum())
    coverage = n_blocks / suspect.size
    mean_img = f.mean(axis=0)

    def undecidable(reason: str) -> dict:
        # 判不了，但台标几乎都在角上：四角里按同样规则过滤后剩下的区域，作为目视提示，不计分
        hints, _ = _wm_regions(suspect & _corner_mask(suspect.shape), mean_img)
        return {**base, "applicable": False, "suspect_blocks": 0, "regions": [], "hints": hints,
                "reason": reason}

    if motion < MIN_SCENE_MOTION:
        return undecidable(f"画面整体几乎不动（块时间标准差中位 {motion:.1f}），"
                           f"静止区域无从与运动背景区分")
    path = _camera_path(frames) if path is None else path
    travel = camera_travel(frames, path=path)
    base["camera_travel_px"] = round(travel, 1)
    if travel < CAMERA_STILL_PX:
        return undecidable(f"固定机位（镜头内相机平移最多约 {travel:.1f} 像素），"
                           f"静止的景物和叠加的台标靠运动分不开")

    # 按规则要"相邻块"：逐个连通块判，零散分布在画面各处的孤立块不能拼成一个台标
    regions, dropped = [], []
    if coverage <= WATERMARK_MAX_COVERAGE:
        regions, dropped = _wm_regions(suspect, mean_img)

    # 整块静止只抓得到盖满整块的不透明台标；笔画只占块的一部分或半透明时，块里其余像素
    # 随背景在动。持久边缘抓得到这类台标，但推拉跟拍时景物也不动，误报太多，
    # 只作提示交视觉评审和人工，不计分。只在四角找：推拉时恰恰是四角的景物挪得最多
    frac = _persistent_edges(f, path, max(1, int(round(fps or 24))), find_letterbox(frames))
    edge_hints = []
    if frac is not None:
        edges = (frac >= WATERMARK_PERSIST_FRAC) & _corner_mask(suspect.shape) & ~suspect
        edge_hints, _ = _wm_regions(edges, mean_img)
        edge_hints = [h for h in edge_hints if not any(same_place(h, r) for r in regions)]
    return {**base, "applicable": True, "suspect_blocks": n_blocks,
            "coverage": round(coverage, 4), "regions": regions, "dropped_regions": dropped[:5],
            "edge_hints": edge_hints[:3]}


def _bottom_band_mask(shape: tuple[int, int]) -> np.ndarray:
    """画面底部 SUBTITLE_BAND 的块掩码。"""
    by, bx = shape
    band = np.zeros(shape, bool)
    band[by - int(np.ceil(by * SUBTITLE_BAND)):, :] = True
    return band


def find_subtitle(frames: np.ndarray, white_frames: np.ndarray | None, path: list,
                  gap: int, lb: dict | None, white_lb: dict | None) -> dict:
    """硬字幕：原片底部有跨帧持久、白模同位置没有、横竖都有笔画的扁长居中区域。

    相机在动时背景挪开了，叠在画面上的字没动，笔画边缘的梯度还在原处。白模是渲染
    出来的，绝不会有字幕；跟着镜头走的东西（被跟拍的人、车里的仪表盘）白模同位置
    也持久，扣掉。不能复用 _wm_regions：它把跨度超过画面 1/4 的区域当背景排除，
    而一行字幕恰恰横贯画面。固定机位时背景也不动，分不开，判不适用。只作提示，不计分。
    """
    travel = camera_travel(frames, path=path)
    if travel < CAMERA_STILL_PX:
        return {"applicable": False, "regions": [], "camera_travel_px": round(travel, 1),
                "reason": f"固定机位（镜头内相机平移最多约 {travel:.1f} 像素），"
                          f"叠加的字和静止的背景分不开"}
    # 块网格从底边起算：字幕贴着底边，从顶边起算时最下面凑不满一块的几十行会被丢掉
    off = frames.shape[1] % BLOCK

    def bottom_aligned(fr, box):
        return (_float_frames(fr)[:, off:],
                dict(box, top=max(0, box["top"] - off)) if box else None)

    f, lb_f = bottom_aligned(frames, lb)
    pm = _persistent_map(f, path, gap, lb_f)
    if pm is None:
        return {"applicable": False, "regions": [], "camera_travel_px": round(travel, 1),
                "reason": "同一镜头里凑不出足够多相隔一秒的帧对"}
    persist, strength = pm
    count = _blocks(persist[None], BLOCK)[0].sum(axis=(2, 3))
    edge = _blocks((persist * strength)[None], BLOCK)[0].sum(axis=(2, 3))
    frac = count / BLOCK ** 2
    by, bx = frac.shape
    suspect = (frac >= WATERMARK_PERSIST_FRAC) & _bottom_band_mask(frac.shape)
    # 横贯整幅的一行是直边：被字幕打断的下黑边，它和画面的交界线没被当成黑边屏蔽掉；
    # 横摇镜头里的地平线也是（孔径问题）。不先去掉，它会和底下的字连成一块整幅宽的区域
    suspect[suspect.sum(axis=1) >= SUBTITLE_MAX_SPAN * bx] = False
    white_checked = False
    if white_frames is not None and len(white_frames) == len(frames):
        wf, wlb_f = bottom_aligned(white_frames, white_lb)
        wfrac = _persistent_edges(wf, path, gap, wlb_f)
        if wfrac is not None and wfrac.shape == frac.shape:
            suspect &= wfrac < WATERMARK_PERSIST_FRAC
            white_checked = True

    gx, gy, sharp = _block_structure(f.mean(axis=0), by, bx)
    regions = []
    for comp in _components(suspect):
        ys, xs = comp[:, 0], comp[:, 1]
        span_x, span_y = int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)
        sx, sy = float(gx[ys, xs].sum()), float(gy[ys, xs].sum())
        center = (xs.min() + xs.max() + 1) / 2 / bx
        stroke = float(edge[ys, xs].sum() / max(count[ys, xs].sum(), 1.0))
        if (SUBTITLE_MIN_SPAN <= span_x <= SUBTITLE_MAX_SPAN * bx
                and span_y <= SUBTITLE_MAX_ROWS and span_x >= 2 * span_y
                and abs(center - 0.5) <= SUBTITLE_CENTER_TOL
                and min(sx, sy) >= WATERMARK_MIN_2D * max(sx, sy)
                and float(sharp[ys, xs].max()) >= WATERMARK_MIN_SHARP
                and stroke >= SUBTITLE_MIN_EDGE):
            regions.append({
                "block_box": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
                "rows_px": [off + int(ys.min()) * BLOCK, off + (int(ys.max()) + 1) * BLOCK],
                "blocks": int(len(comp)),
                "width_frac": round(span_x / bx, 3),
                "stroke_edge": round(stroke, 1),
            })
    regions.sort(key=lambda r: -r["blocks"])
    return {"applicable": True, "regions": regions[:3], "camera_travel_px": round(travel, 1),
            "white_checked": white_checked}


def find_mosaic(frames: np.ndarray) -> dict:
    """马赛克：局部块效应远强于全局，且块内方差塌缩。

    H.264 的压缩块效应是全局均匀的，人为马赛克是局部的、区域内近乎常数。
    """
    f = frames.astype(np.float32)
    dx = np.abs(np.diff(f, axis=2))
    # 8 像素网格上的梯度 vs 其余位置的梯度，比值即块效应强度
    grid = dx[:, :, 7::8]
    other = np.delete(dx, np.s_[7::8], axis=2)
    global_ratio = float(grid.mean() / max(other.mean(), 1e-6))

    blk = _blocks(f, BLOCK)
    local_var = blk.var(axis=(3, 4)).mean(axis=0)
    bdx = _blocks(np.pad(dx, ((0, 0), (0, 0), (0, 1))), BLOCK)
    local_block = bdx[:, :, :, :, 7::8].mean(axis=(0, 3, 4))
    local_other = bdx.mean(axis=(0, 3, 4))
    local_ratio = local_block / np.maximum(local_other, 1e-6)
    cols = bdx.mean(axis=(0, 3))                             # (by, bx, s) 块内每一列的平均梯度
    grid_cols = cols[:, :, 7::8]
    off_grid = np.delete(cols, np.s_[7::8], axis=2).mean(axis=2, keepdims=True)
    lines = (grid_cols > np.maximum(MOSAIC_LINE_RATIO * off_grid, MOSAIC_MIN_EDGE)).sum(axis=2)

    # 比值之外还要看绝对强度：平坦区域的梯度接近零，比值会因噪声剧烈抖动，
    # 真马赛克的块边界是锐利的，网格上的梯度有好几个灰阶。
    suspect = ((local_ratio > global_ratio * MOSAIC_BLOCKINESS)
               & (local_block > MOSAIC_MIN_EDGE)
               & (local_var < 80))
    core = suspect & (lines >= MOSAIC_MIN_LINES)
    near = np.zeros_like(core)
    padded = np.pad(core, 1)
    for dy_ in (0, 1, 2):
        for dx_ in (0, 1, 2):
            near |= padded[dy_:dy_ + core.shape[0], dx_:dx_ + core.shape[1]]
    single_line = int((suspect & ~near).sum())
    suspect &= near
    n = int(suspect.sum())
    return {"global_blockiness": round(global_ratio, 3),
            "max_local_ratio": round(float(local_ratio.max()), 2),
            "max_grid_edge": round(float(local_block.max()), 2),
            "suspect_blocks": n, "total_blocks": int(suspect.size),
            "single_line_dropped": single_line,
            "detected": n >= MOSAIC_MIN_BLOCKS}


def frame_rate_authenticity(frames: np.ndarray, fps: float | None = None) -> dict:
    """帧率真实性：重复帧及其节律。

    电影素材转播出帧率（如 23.976 转 29.97 的 3:2 pulldown）会按固定节律插入重复帧。
    找出重复帧间隔的众数 N，就能反推原始帧率 = 当前帧率 * (N-1)/N。
    """
    sad = np.abs(np.diff(frames.astype(np.float32), axis=0)).mean(axis=(1, 2))
    return frame_rate_from_sad(sad, fps)


def _cadence(idx: np.ndarray, n: int) -> tuple[int, int, int] | None:
    """重复帧下标的稳定节律：(众数间隔, 符合节律的间隔数, 间隔总数)，不成节律返回 None。"""
    if len(idx) < 4:
        return None
    gaps = np.diff(idx)
    counts = np.bincount(gaps)
    mode = int(counts.argmax())
    # 节律稳定的判据：众数间隔（含其整数倍，那是漏检的同一节律）要占多数
    on_cadence = int(sum(c for g, c in enumerate(counts) if g and g % mode == 0))
    span = (idx[-1] - idx[0]) / max(n - 1, 1)
    if 2 <= mode <= 12 and on_cadence >= 0.7 * len(gaps) and span >= CADENCE_MIN_SPAN:
        return mode, on_cadence, len(gaps)
    return None


def frame_rate_from_sad(sad: np.ndarray, fps: float | None = None) -> dict:
    """由相邻帧的平均绝对差序列判重复帧及其节律。"""
    dup_idx = np.where(sad < DUPLICATE_SAD)[0]
    frac = float(len(dup_idx) / len(sad)) if len(sad) else 0.0

    # 插帧是周期性插入孤立的重复帧；而近乎静止的镜头，重复帧是连成一片的。
    # 实测 12 条被误判的全是后者（画面几乎不动，重复帧连续占比 55%-97%）
    all_gaps = np.diff(dup_idx) if len(dup_idx) > 1 else np.array([])
    consecutive = float((all_gaps == 1).mean()) if len(all_gaps) else 0.0
    static_shot = frac > DUPLICATE_FRAC and consecutive > STATIC_DUP_FRAC

    near = np.minimum(np.r_[np.inf, sad[:-1]], np.r_[sad[1:], np.inf])
    rel_idx = np.where((near > DUPLICATE_REL_FLOOR) & (sad < DUPLICATE_REL * near))[0]
    rep_idx = np.union1d(dup_idx, rel_idx)

    cadence, original_fps, pattern = None, None, None
    found = _cadence(dup_idx, len(sad))
    # 补进相对差判出的重复帧后再判一次：只会多判出节律，原来判得出的不会因此判不出
    if not found and (extra := _cadence(rep_idx, len(sad))):
        if len(rep_idx) / ((rep_idx[-1] - rep_idx[0]) / extra[0] + 1) >= CADENCE_MIN_DENSITY:
            found = extra
    if found:
        cadence, on_cadence, n_gaps = found
        pattern = f"重复帧每 {cadence} 帧出现一次，{on_cadence}/{n_gaps} 个间隔符合该节律"
        if fps:
            original_fps = round(fps * (cadence - 1) / cadence, 3)

    return {"duplicate_frac": frac, "duplicate_count": int(len(dup_idx)),
            "repeat_count": int(len(rep_idx)),
            "repeat_frac": float(len(rep_idx) / len(sad)) if len(sad) else 0.0,
            "min_sad": float(sad.min()) if len(sad) else None,
            "median_sad": float(np.median(sad)) if len(sad) else None,
            "consecutive_frac": consecutive, "static_shot": static_shot,
            "cadence": cadence, "inferred_original_fps": original_fps,
            "pattern": pattern,
            "converted": cadence is not None or (frac > DUPLICATE_FRAC
                                                 and not static_shot)}


def find_letterbox(frames: np.ndarray) -> dict:
    """黑边：画面边缘整段都保持纯黑的行或列。"""
    mean_img = frames.mean(axis=0)
    max_img = frames.max(axis=0)
    height, width = mean_img.shape

    def run_length(mean_series, max_series, n):
        black = (mean_series < LETTERBOX_LUMA) & (max_series <= LETTERBOX_BLACK_MAX)
        head = tail = 0
        while head < n and black[head]:
            head += 1
        while tail < n and black[n - 1 - tail]:
            tail += 1
        floor = max(1, round(n * LETTERBOX_MIN_FRAC))
        return (head if head >= floor else 0), (tail if tail >= floor else 0)

    top, bottom = run_length(mean_img.mean(axis=1), max_img.max(axis=1), height)
    left, right = run_length(mean_img.mean(axis=0), max_img.max(axis=0), width)
    return {"top": top, "bottom": bottom, "left": left, "right": right,
            "detected": bool(top or bottom or left or right),
            "scale_note": f"按分析宽度 {width} 计"}


def _pad_range(lb: dict, a: str, b: str) -> tuple[int, int]:
    """一个方向上补边厚度的可能区间 (薄侧, 厚侧)。

    补边是为了把画面居中放进画布，天然两侧等厚。两侧不等，说明厚的那侧混进了
    贴边的暗部，或者薄的那侧被画面里的亮东西打断了（典型是压在下黑边里的硬字幕），
    真实补边只能确定落在这个区间里。
    """
    return tuple(sorted((lb[a], lb[b])))


def letterbox_findings(src_lb: dict, white_lb: dict | None,
                       analysis_shape: tuple[int, int]) -> list[dict]:
    """原片与白模的黑边必须一致，否则两支视频的画幅和裁剪范围根本对不齐。

    画幅够不够 1080P 不在这里判——窄画幅影片（如 1.66:1）放进 16:9 本来就有竖黑边，
    那是 effres 的 effective_resolution 扣掉黑边后按原始画幅判的事。

    上下比的是补边厚度的可能区间，两支视频的区间不重叠才判不一致。直接逐侧比
    会把单侧暗边当成黑边差异：实测 226 条命中里有 51 条全是这种情况，对称的补边其实
    对得上。上下不等厚的遮幅照样是真遮幅（目视 flower_skating_queen 原片 70/122、the_eel 19/62，
    画面偏下或偏上，白模满幅），区间判法正好兜住。
    左右另要求两支视频都是两侧等厚的黑边：夜景两侧的暗部整段都够黑，单侧几十像素就会被当成竖黑边，
    区间判法照样判不一致（xuedong 6 条命中里 5 条是 45/256、28/125 这类，目视全是暗部、人工全判通过）。
    这条一票否决，证据不确定的只提示目视确认，不能错判。
    """
    findings: list[dict] = []
    analysis_height, analysis_width = analysis_shape

    # 画面本身是否达标由 effres 负责，这里只管黑边一致性，
    # 否则同一个缺陷会在两个 id 下各报一次（实测 61 条完全重叠）
    if white_lb is not None:
        axes = (("上下", "top", "bottom", max(2, round(analysis_height * LETTERBOX_MATCH_TOL)), False),
                ("左右", "left", "right", LETTERBOX_SIDE_TOL, True))
        off, unsure = [], []
        for name, a, b, tol, need_symmetric in axes:
            detail = f"{name} 原片 {src_lb[a]}/{src_lb[b]}、白模 {white_lb[a]}/{white_lb[b]}"
            if max(abs(src_lb[a] - white_lb[a]), abs(src_lb[b] - white_lb[b])) <= tol:
                continue
            if need_symmetric:
                certain = all(abs(lb[a] - lb[b]) <= tol for lb in (src_lb, white_lb))
            else:
                (s_lo, s_hi), (w_lo, w_hi) = _pad_range(src_lb, a, b), _pad_range(white_lb, a, b)
                certain = max(s_lo - w_hi, w_lo - s_hi) > tol
            (off if certain else unsure).append(detail)
        scale = f"按分析尺度 {analysis_width}x{analysis_height} 计"
        if off:
            findings.append({
                "id": "letterbox_mismatch", "level": "fail",
                "msg": f"原片与白模的黑边不一致（{'；'.join(off)}；{scale}），"
                       f"两支视频的分辨率、画幅与裁剪范围必须保持一致",
            })
        elif unsure:
            findings.append({
                "id": "letterbox_uncertain", "level": "info",
                "msg": f"原片与白模的黑边逐侧对不上（{'；'.join(unsure)}；{scale}），"
                       f"但差异出在两侧不等厚的黑边上，像是贴边的暗部或被字幕打断的黑边，"
                       f"不足以判不一致；不计分，需目视确认两支视频的画幅是否对齐",
            })
    elif src_lb["detected"]:
        findings.append({
            "id": "letterbox", "level": "info",
            "msg": f"原片有黑边：上 {src_lb['top']} 下 {src_lb['bottom']} "
                   f"左 {src_lb['left']} 右 {src_lb['right']} 像素"
                   f"（{src_lb['scale_note']}），白模未解出无法比对",
        })

    if src_lb["detected"] and not findings:
        findings.append({
            "id": "letterbox", "level": "info",
            "msg": f"检出黑边：上 {src_lb['top']} 下 {src_lb['bottom']} "
                   f"左 {src_lb['left']} 右 {src_lb['right']} 像素"
                   f"（{src_lb['scale_note']}），与白模一致，按合格计",
        })
    return findings


def find_cuts(frames: np.ndarray) -> dict:
    """片内硬切：相邻帧的灰度直方图突然不相关。"""
    hist = np.stack([np.bincount(f.ravel(), minlength=256) for f in frames]).astype(float)
    hist /= hist.sum(axis=1, keepdims=True)
    a, b = hist[:-1], hist[1:]
    corr = ((a - a.mean(1, keepdims=True)) * (b - b.mean(1, keepdims=True))).sum(1) / (
        np.maximum(a.std(1) * b.std(1) * a.shape[1], 1e-12))
    cuts = np.where(corr < CUT_CORRELATION)[0] + 1
    return {"cut_frames": [int(c) for c in cuts[:10]], "count": int(len(cuts)),
            "all_frames": [int(c) for c in cuts]}


def _content_box(frames: np.ndarray) -> tuple[int, int, int, int]:
    """非黑区域的外接框 (y0, y1, x0, x1)。

    黑的口径与 find_letterbox 相同：只看均值会把暗片的画面边缘也裁掉，
    原片和对比视频裁出的范围不同，缩到同一网格后就错位了。
    """
    mean_img, max_img = frames.mean(axis=0), frames.max(axis=0)
    rows = np.where((mean_img.mean(axis=1) >= LETTERBOX_LUMA)
                    | (max_img.max(axis=1) > LETTERBOX_BLACK_MAX))[0]
    cols = np.where((mean_img.mean(axis=0) >= LETTERBOX_LUMA)
                    | (max_img.max(axis=0) > LETTERBOX_BLACK_MAX))[0]
    if not len(rows) or not len(cols):
        return 0, frames.shape[1], 0, frames.shape[2]
    return int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1


def _resize_nn(frames: np.ndarray, height: int, width: int) -> np.ndarray:
    """最近邻缩放到指定大小。只为了把两幅画面摆到同一网格上算 PSNR，不求插值质量。"""
    y = np.linspace(0, frames.shape[1] - 1, height).round().astype(int)
    x = np.linspace(0, frames.shape[2] - 1, width).round().astype(int)
    return frames[:, y][:, :, x]


def _gradient(f: np.ndarray) -> np.ndarray:
    """横纵梯度绝对值之和，形状与输入相同。"""
    f = f.astype(np.float32)
    dx = np.abs(np.diff(f, axis=-1))
    dy = np.abs(np.diff(f, axis=-2))
    return (np.pad(dx, [(0, 0)] * (f.ndim - 1) + [(0, 1)])
            + np.pad(dy, [(0, 0)] * (f.ndim - 2) + [(0, 1), (0, 0)]))


def _lowpass(patch: np.ndarray) -> np.ndarray:
    """块内 8x8 平均，只留轮廓和明暗。"""
    return patch.reshape(BLOCK // 8, 8, BLOCK // 8, 8).mean(axis=(1, 3))


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 1e-6 else 0.0


def _match_anywhere(ref: np.ndarray, frame: np.ndarray) -> float:
    """整幅搜 ref，返回最大归一化互相关。FFT 求分子、积分图求分母，比逐点比快得多。"""
    h, w = frame.shape
    k = BLOCK
    if h < k or w < k:
        return 0.0
    r = ref - ref.mean()
    rn = np.sqrt((r * r).sum())
    if rn < 1e-6:
        return 0.0
    fh, fw = h + k, w + k
    corr = np.fft.irfft2(np.fft.rfft2(frame, (fh, fw))
                         * np.fft.rfft2(r[::-1, ::-1], (fh, fw)), (fh, fw))[k - 1:h, k - 1:w]
    ii = np.pad(frame.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    i2 = np.pad((frame ** 2).cumsum(0).cumsum(1), ((1, 0), (1, 0)))

    def box(a):
        return a[k:, k:] - a[:-k, k:] - a[k:, :-k] + a[:-k, :-k]

    n = k * k
    # 平坦处方差接近 0，再除就把噪声放大成"高度相似"，给方差兜个底
    var = np.maximum(box(i2) - box(ii) ** 2 / n, n * 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        ncc = corr / (rn * np.sqrt(var))
    return float(np.clip(np.nanmax(ncc), -1.0, 1.0))


def _match_near(ref: np.ndarray, frame: np.ndarray, y0: int, x0: int) -> tuple:
    """在 (y0,x0) 附近 ±DROP_SEARCH_PX 搜 ref，返回 (相关, dy, dx, 该处细节)。

    先按 3 像素粗搜，再在最好的位置附近 ±2 精修。
    """
    h, w = frame.shape
    r = DROP_SEARCH_PX

    def scan(offsets):
        best = (-1.0, 0, 0)
        for dy, dx in offsets:
            y, x = y0 + dy, x0 + dx
            if y < 0 or x < 0 or y + BLOCK > h or x + BLOCK > w:
                continue
            c = _ncc(ref, frame[y:y + BLOCK, x:x + BLOCK])
            if c > best[0]:
                best = (c, dy, dx)
        return best

    coarse = scan([(dy, dx) for dy in range(-r, r + 1, 3) for dx in range(-r, r + 1, 3)])
    c, dy, dx = max(coarse, scan([(coarse[1] + dy, coarse[2] + dx)
                                  for dy in range(-2, 3) for dx in range(-2, 3)]))
    y, x = y0 + dy, x0 + dx
    if y < 0 or x < 0 or y + BLOCK > h or x + BLOCK > w:
        return (c, dy, dx, 0.0)
    return (c, dy, dx, float(_gradient(frame[y:y + BLOCK, x:x + BLOCK]).mean()))


def _confirm_dropout(f, g, shift, t, by, bx, comp, rising):
    """复核一个候选。rising=True 表示细节是凭空出现，按时间倒过来走同一套。

    候选的块坐标在"对齐到第 0 帧"的坐标系里，换回第 i 帧要把相机位移加回去。
    """
    nh, nw = f.shape[1:]

    def at(i):
        dy, dx = np.round(shift.get(i, np.zeros(2))).astype(int)
        return by * BLOCK + int(dy), bx * BLOCK + int(dx)

    pre, post = (t - 1, range(t, min(t + DROP_HOLD, len(f)))) if not rising else \
                (min(t + DROP_HOLD, len(f)) - 1, range(t - 1, max(t - 2 - DROP_HOLD, -1), -1))
    y0, x0 = at(pre)
    if not (0 <= y0 <= nh - BLOCK and 0 <= x0 <= nw - BLOCK):
        return None
    ref = f[pre][y0:y0 + BLOCK, x0:x0 + BLOCK].astype(np.float32)
    d_ref = float(g[pre][y0:y0 + BLOCK, x0:x0 + BLOCK].mean())
    if d_ref < DROP_MIN_DETAIL or ref.mean() < DROP_MIN_LUMA:
        return None

    # 事件之前（popin 则之后）这块本身要是稳的：有东西正穿过就不算
    stab = range(pre - 11, pre + 1) if not rising else range(pre, pre + 12)
    lp = []
    for i in stab:
        if not 0 <= i < len(f):
            continue
        yi, xi = at(i)
        if not (0 <= yi <= nh - BLOCK and 0 <= xi <= nw - BLOCK):
            return None
        lp.append(_lowpass(f[i][yi:yi + BLOCK, xi:xi + BLOCK].astype(np.float32)))
    if len(lp) < 6 or np.mean([np.abs(a - lp[-1]).mean() for a in lp]) > DROP_STABLE_TOL:
        return None

    # 事件包围盒外的一条环带必须还是原来的景：有东西从块里移走时，环带同样会变。
    # 环带跟着事件大小走，一行字横跨多块时盒子就大，不会把字自己框进环带里
    by0, by1 = min(c[0] for c in comp) * BLOCK, (max(c[0] for c in comp) + 1) * BLOCK
    bx0, bx1 = min(c[1] for c in comp) * BLOCK, (max(c[1] for c in comp) + 1) * BLOCK
    pad = DROP_RING_W + DROP_RING_GAP

    def ring(i):
        dy, dx = np.round(shift.get(i, np.zeros(2))).astype(int)
        ya, yb = by0 + int(dy) - pad, by1 + int(dy) + pad
        xa, xb = bx0 + int(dx) - pad, bx1 + int(dx) + pad
        if ya < 0 or xa < 0 or yb > nh or xb > nw:
            return None
        a = f[i][ya:yb, xa:xb].astype(np.float32)
        m = np.ones(a.shape, bool)
        m[DROP_RING_W:-DROP_RING_W, DROP_RING_W:-DROP_RING_W] = False
        return a[m]

    post = list(post)
    r_ref = ring(pre)
    if r_ref is None:
        return None
    for i in post[::3]:
        r = ring(i)
        if r is None or np.abs(r - r_ref).mean() > DROP_RING_TOL:
            return None

    bad_shape = bad_detail = moved = 0
    worst = None
    for i in post:
        yi, xi = at(i)
        if not (0 <= yi <= nh - BLOCK and 0 <= xi <= nw - BLOCK):
            return None
        here = f[i][yi:yi + BLOCK, xi:xi + BLOCK].astype(np.float32)
        # 底下的东西还在：多数像素前后没变，变的只是那层笔画
        bad_shape += (np.abs(here - ref) < DROP_SAME_PX).mean() < DROP_MIN_SAME_FRAC
        d = float(g[i][yi:yi + BLOCK, xi:xi + BLOCK].mean())
        bad_detail += d > d_ref * DROP_RATIO
        c, _, _, d_moved = _match_near(ref, f[i].astype(np.float32), yi, xi)
        moved += c >= DROP_MOVED_NCC and d_moved > d_ref * DROP_MOVED_DETAIL
        if worst is None or d < worst[1]:
            worst = (i, d, c)
    # 原来的纹理整幅都找得到，那是挪走了，不是被抹掉
    probe = post[::6]
    if sum(_match_anywhere(ref, f[i].astype(np.float32)) >= DROP_FOUND_NCC
           for i in probe) > len(probe) * 0.5:
        return None

    lim = max(1, int(len(post) * DROP_TOLERATE))
    if bad_shape > lim or bad_detail > lim or moved > len(post) * 0.3 or worst is None:
        return None
    return {"frame": int(t), "block": [int(bx), int(by)], "blocks": len(comp),
            "kind": "popin" if rising else "dropout",
            "detail_before": round(d_ref, 2), "detail_after": round(worst[1], 2)}


def find_detail_dropout(frames: np.ndarray, path: list | None = None) -> dict:
    """画面局部的纹理突然消失或凭空出现：重制时被模型抹掉的字、花纹。

    粗筛按相机位移对齐后分块，找细节单帧骤变、之后不回来的块；
    复核逐个排除"东西只是动了""有人走过""运动模糊"，剩下的才算。
    """
    if len(frames) < DROP_HOLD + 10:
        return {"available": False, "reason": "帧数太少", "events": []}
    path = path if path is not None else _camera_path(frames, step=1)
    shift = {i: s for i, _, s in path}
    shot = {i: s for i, s, _ in path}
    g = _gradient(frames)
    al_g = np.empty_like(g)
    al_f = np.empty(frames.shape, np.float32)
    for i in range(len(frames)):
        dy, dx = -np.round(shift.get(i, np.zeros(2))).astype(int)
        al_g[i] = np.roll(np.roll(g[i], dy, axis=0), dx, axis=1)
        al_f[i] = np.roll(np.roll(frames[i], dy, axis=0), dx, axis=1)
    d = _blocks(al_g, BLOCK).mean(axis=(3, 4))
    lum = _blocks(al_f, BLOCK).mean(axis=(3, 4))

    # np.roll 是回绕的，相机位移扫过的边框整圈都是假内容
    mx = int(np.ceil(max((abs(s).max() for s in shift.values()), default=0) / BLOCK)) + 1
    border = np.zeros(d.shape[1:], bool)
    border[:mx] = border[-mx:] = True
    border[:, :mx] = border[:, -mx:] = True
    gdet = d.mean(axis=(1, 2))
    nblk = d.shape[1] * d.shape[2]

    cands = []
    for t in range(3, len(frames) - DROP_HOLD):
        if shot.get(t) != shot.get(t - 1):
            continue
        if gdet[t:t + DROP_HOLD].mean() < gdet[t - 3:t].mean() * DROP_GLOBAL_KEEP:
            continue                                   # 整幅都在掉：运动模糊、跑焦
        before = d[t - 3:t].mean(axis=0)
        after = d[t:t + DROP_HOLD]
        bright = lum[t - 3:t].mean(axis=0) >= DROP_MIN_LUMA
        drop = (~border) & bright & (before >= DROP_MIN_DETAIL) \
            & (after.max(axis=0) < before * DROP_RATIO)
        rise = (~border) & bright & (after.min(axis=0) >= DROP_MIN_DETAIL) \
            & (before < after.min(axis=0) * DROP_RATIO)
        for mask, rising in ((drop, False), (rise, True)):
            if mask.sum() > nblk * DROP_MAX_FRAC:
                continue                               # 一大片一起变：不是局部事件
            for c in _components(mask):                # 一行字横跨多块，算一处
                mid = len(c) // 2
                cands.append((t, int(c[mid][0]), int(c[mid][1]), rising,
                              [(int(y), int(x)) for y, x in c]))

    events, seen = [], []
    for t, by, bx, rising, comp in sorted(cands):
        if any(abs(t - s[0]) < 15 and abs(by - s[1]) <= 1 and abs(bx - s[2]) <= 1
               for s in seen):
            continue
        e = _confirm_dropout(frames, g, shift, t, by, bx, comp, rising)
        if e:
            seen.append((t, by, bx))
            events.append(e)
    return {"available": True, "candidates": len(cands), "events": events}


def check_stitch(clip_dir: Path, vids: dict, sample: int = 8) -> dict:
    """对比视频的上下半幅必须就是原片和白模，防止拼反、错位或配错片段。"""
    src, white, comp = vids.get("source"), vids.get("white_model"), vids.get("comparison")
    if any("error" in (v or {"error": 1}) for v in (src, white, comp)):
        return {"available": False, "reason": "缺少可用的视频流"}
    layout = comp.get("layout")
    if layout is None:
        return {"available": False, "reason": "对比视频不是上下拼接的尺寸"}

    n = src["nb_frames"] or 0
    step = max(1, n // sample)
    w, h = src["width"], src["height"]
    a = decode(clip_dir / config.P_SOURCE, w, h, ANALYSIS_WIDTH, sample, step)
    b = decode(clip_dir / config.P_WHITE, w, h, ANALYSIS_WIDTH, sample, step)
    if a is None or b is None:
        return {"available": False, "reason": "抽帧失败"}
    # 上下叠的两半必须和原片落在同一网格上。各自按宽度缩放再取偶，半幅与原片会差一行、
    # 纵向比例也不同（1920x806 缩成 402 行，对比视频半幅是 403 行），PSNR 被压到 33-35dB
    size = (a.shape[2], 2 * a.shape[1]) if layout == "stacked" else None
    c = decode(clip_dir / config.P_COMPARISON, comp["width"], comp["height"],
               ANALYSIS_WIDTH, sample, step, size=size)
    if c is None:
        return {"available": False, "reason": "抽帧失败"}

    k = min(len(a), len(b), len(c))
    half = c.shape[1] // 2
    top, bottom = c[:k, :half], c[:k, half:]
    a, b = a[:k], b[:k]

    if layout == "boxed":
        # 装箱的两幅是缩小后居中放的，四周的黑边与原片自身的黑边不是一回事。
        # 先各自裁到有效画面再摆到同一网格，否则比的是黑边不是内容。
        panels = []
        for panel in (top, bottom, a, b):
            y0, y1, x0, x1 = _content_box(panel)
            panels.append(panel[:, y0:y1, x0:x1])
        height = min(p.shape[1] for p in panels)
        width = min(p.shape[2] for p in panels)
        top, bottom, a, b = (_resize_nn(p, height, width) for p in panels)

    def psnr(x, y):
        m = min(x.shape[1], y.shape[1])
        mse = ((x[:, :m].astype(np.float32) - y[:, :m].astype(np.float32)) ** 2).mean()
        return float(10 * np.log10(255.0 ** 2 / max(mse, 1e-9)))

    straight = (psnr(top, a), psnr(bottom, b))
    swapped = (psnr(top, b), psnr(bottom, a))
    margin = min(straight) - min(swapped)
    return {
        "available": True,
        "layout": layout,
        "top_vs_source_db": round(straight[0], 1),
        "bottom_vs_white_db": round(straight[1], 1),
        "margin_db": round(margin, 1),
        "swapped": min(swapped) > min(straight),
        # 上下叠按绝对 PSNR 判。半幅重新编码过时整体会掉到 30~35dB，但正序仍明显优于反序，
        # 内容和顺序都是对的，这种放宽到 STITCH_LOSSY_PSNR
        "ok": (min(straight) >= STITCH_MIN_PSNR
               or (margin >= STITCH_MIN_MARGIN_DB and min(straight) >= STITCH_LOSSY_PSNR)
               if layout == "stacked" else margin >= STITCH_MIN_MARGIN_DB),
    }


def run(clip_dir: Path, probe_result: dict) -> dict:
    """跑完一条数据的像素检查。"""
    findings: list[dict] = []
    vids = probe_result.get("videos", {})
    src = vids.get("source", {})
    if "error" in src:
        return {"findings": [], "available": False}

    frames = decode(clip_dir / config.P_SOURCE, src["width"], src["height"],
                    ANALYSIS_WIDTH)
    if frames is None or len(frames) < 4:
        return {"findings": [{"id": "decode_failed", "level": "warn",
                              "msg": "原片解码失败，像素层检查未执行"}],
                "available": False}

    path = _camera_path(frames)                     # 台标与硬字幕共用
    watermark = find_watermark(frames, src.get("fps"), path)
    detail = find_detail_dropout(frames)
    mosaic = find_mosaic(frames)
    step_sad = np.abs(np.diff(frames.astype(np.float32), axis=0)).mean(axis=(1, 2))
    fps_real = frame_rate_from_sad(step_sad, src.get("fps"))
    letterbox = find_letterbox(frames)
    cuts = find_cuts(frames)
    stitch = check_stitch(clip_dir, vids)

    # 黑边要和白模比对，台标也要看白模同位置有没有，白模解一次两处共用
    white = vids.get("white_model", {})
    white_frames = None
    if "error" not in white:
        wf = decode(clip_dir / config.P_WHITE, white["width"], white["height"],
                    ANALYSIS_WIDTH)
        if wf is not None and len(wf) >= 4:
            white_frames = wf

    white_letterbox = find_letterbox(white_frames) if white_frames is not None else None
    subtitle = find_subtitle(frames, white_frames, path,
                             max(1, int(round(src.get("fps") or 24))),
                             letterbox, white_letterbox)

    # 白模是渲染出来的，绝不该有台标；原片有而白模没有，几乎可以确诊
    white_watermark = None
    if watermark["regions"] and white_frames is not None:
        white_watermark = find_watermark(white_frames, src.get("fps"))

    if not watermark.get("applicable"):
        hints = watermark.get("hints") or []
        where = "、".join(f"{h['quadrant']}角" for h in hints[:3])
        findings.append({"id": "watermark_undecidable", "level": "info",
                         "msg": f"台标/水印未能判定：{watermark['reason']}，需目视确认"
                                + (f"；角上有静止且带纹理的区域，先看{where}" if hints else "")})
    elif watermark["regions"]:
        # 规则是"白模同位置没有才判"：逐个区域比位置，白模别处有静止块不算；
        # 只要有一块是白模同位置没有的就判，报那一块
        white_regions = (white_watermark or {}).get("regions") or []
        only_film = [r for r in watermark["regions"]
                     if not any(same_place(r, w) for w in white_regions)]
        same_in_white = not only_film
        r = only_film[0] if only_film else watermark["regions"][0]
        findings.append({
            # 机器判出的"静止且带纹理"区分不开台标和不动的景物（窗框、门框、桌沿、远处招牌），
            # 全量数据里判出的全是景物，所以只报告警，台标是否存在以视觉评审和人工为准
            "id": "watermark", "level": "warn",
            "msg": f"原片{r['quadrant']}角有 {r['blocks']} 个块长期静止且带纹理，"
                   f"疑似台标或水印（占画面 {r['coverage']:.1%}）"
                   + ("；白模同位置也有，多半是场景本身的静止物" if same_in_white
                      else "；也可能是不动的景物，需目视确认"),
        })
    elif watermark.get("edge_hints"):
        where = "、".join(f"{h['quadrant']}角" for h in watermark["edge_hints"])
        findings.append({"id": "watermark_hint", "level": "info",
                         "msg": f"{where}有跨镜头运动始终不变的笔画边缘，可能是半透明水印或小台标，"
                                f"也可能是推拉跟拍时不动的景物；不计分，需目视确认"})
    if subtitle["regions"]:
        r = subtitle["regions"][0]
        findings.append({
            "id": "hardcoded_subtitle_hint", "level": "info",
            "msg": f"原片底部有一条横跨画面 {r['width_frac']:.0%} 宽的文字笔画，跨帧不随镜头移动"
                   + ("、白模同位置没有" if subtitle["white_checked"] else "")
                   + f"，疑似硬字幕（分析尺度 {frames.shape[2]}x{frames.shape[1]} 的第 "
                     f"{r['rows_px'][0]}-{r['rows_px'][1]} 行）；不计分，需目视确认",
        })
    for e in detail["events"][:3]:
        gone = e["kind"] == "dropout"
        findings.append({
            "id": "detail_dropout", "level": "fail",
            "msg": f"原片第 {e['frame']} 帧起，画面第 {e['block'][0]}、{e['block'][1]} 块"
                   f"（{BLOCK} 像素网格，分析宽 {frames.shape[2]}）"
                   + ("上的纹理突然消失" if gone else "上凭空多出纹理")
                   + f"，底下的景和四周都没变（梯度 {e['detail_before']} → {e['detail_after']}，"
                     f"{e['blocks']} 个块），原片被改动过",
        })
    if mosaic["detected"]:
        findings.append({
            "id": "mosaic", "level": "fail",
            "msg": f"检出 {mosaic['suspect_blocks']} 个块的块效应显著强于全局"
                   f"（全局 {mosaic['global_blockiness']}），疑似马赛克",
        })
    if fps_real.get("static_shot"):
        findings.append({
            "id": "frame_rate_undecidable", "level": "info",
            "msg": f"重复帧占 {fps_real['duplicate_frac']:.1%}，但其中 "
                   f"{fps_real['consecutive_frac']:.0%} 是连续相邻的，"
                   f"说明画面近乎静止而非周期性插帧，帧率真实性无从判定，需目视确认",
        })
    if fps_real["converted"]:
        inferred = (f"，推算原始帧率约 {fps_real['inferred_original_fps']} fps"
                    if fps_real["inferred_original_fps"] else "")
        findings.append({
            "id": "frame_rate_converted", "level": "fail",
            "msg": f"重复帧占 {fps_real['repeat_frac']:.1%}，交付帧率 "
                   f"{src['r_frame_rate']} 并非原始帧率{inferred}"
                   + (f"；{fps_real['pattern']}" if fps_real["pattern"] else ""),
        })
    findings += letterbox_findings(letterbox, white_letterbox, frames.shape[1:3])
    if cuts["count"]:
        findings.append({
            "id": "shot_cut", "level": "warn",
            "msg": f"原片内有 {cuts['count']} 处硬切（第 {cuts['cut_frames'][:3]} 帧），"
                   f"单个镜头片段内不应出现镜头切换",
        })
    if stitch.get("available"):
        if stitch["swapped"]:
            findings.append({"id": "stitch_swapped", "level": "fail",
                             "msg": "对比视频上下拼反了：上半幅更接近白模，下半幅更接近原片"})
        elif not stitch["ok"]:
            basis = (f"低于 {STITCH_MIN_PSNR}dB，且未满足"
                     f"「比拼反好 {STITCH_MIN_MARGIN_DB}dB 以上且不低于 {STITCH_LOSSY_PSNR}dB」"
                     f"（实际比拼反好 {stitch['margin_db']}dB）"
                     if stitch["layout"] == "stacked"
                     else f"比拼反只好 {stitch['margin_db']}dB，"
                          f"不足 {STITCH_MIN_MARGIN_DB}dB")
            findings.append({
                "id": "stitch_mismatch", "level": "fail",
                "msg": f"对比视频与原片/白模对不上："
                       f"上半幅 {stitch['top_vs_source_db']}dB、"
                       f"下半幅 {stitch['bottom_vs_white_db']}dB，{basis}",
            })

    return {
        "available": True,
        "analysis_width": frames.shape[2],
        "analysis_height": frames.shape[1],
        "frames_analyzed": int(len(frames)),
        "watermark": watermark,
        "watermark_in_white_model": white_watermark,
        "subtitle": subtitle,
        "detail_dropout": detail,
        "mosaic": mosaic,
        "frame_rate": fps_real,
        # 原片逐步的帧间差：相机跳变要在「画面本身没动」时才算，几何层拿它对照
        "step_sad": np.round(step_sad, 3).tolist(),
        "letterbox": letterbox,
        "letterbox_white_model": white_letterbox,
        "cuts": cuts,
        "stitch": stitch,
        "findings": findings,
    }
