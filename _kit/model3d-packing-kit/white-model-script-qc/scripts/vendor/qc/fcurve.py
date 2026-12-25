"""Blender F-curve 求值。

scene.json 里每条曲线都带关键帧坐标、左右 handle、逐键插值类型和外推方式，
所以可以逐帧复现主工程里的动画，不需要开 Blender。
下游所有几何指标都建立在这个求值器上，必须精确。
"""

import numpy as np

_BEZIER_ITERATIONS = 30      # 二分解 x，残差远低于下游几何指标的精度需求


class FCurve:
    """一条 F-curve，对应某个属性的某个分量（如 location[2]）。"""

    def __init__(self, data: dict):
        self.path = data["path"]
        self.index = data.get("index", 0)
        self.muted = bool(data.get("mute", False))
        self.extrapolation = data.get("extrapolation", "CONSTANT")

        co = np.asarray(data.get("co", []), dtype=np.float64).reshape(-1, 2)
        order = np.argsort(co[:, 0], kind="stable")
        self.x, self.y = co[order, 0], co[order, 1]
        n = len(self.x)

        def handles(key, fallback):
            raw = data.get(key)
            if raw is None or len(raw) != 2 * n:
                return fallback.copy()
            return np.asarray(raw, dtype=np.float64).reshape(-1, 2)[order]

        self.hl = handles("hl", co[order])
        self.hr = handles("hr", co[order])

        interp = data.get("interp") or ["BEZIER"] * n
        self.interp = np.asarray([interp[i] for i in order] if len(interp) == n
                                 else ["BEZIER"] * n, dtype=object)

    @property
    def keyframe_count(self) -> int:
        return len(self.x)

    def evaluate(self, frames: np.ndarray) -> np.ndarray:
        """在给定帧号上求值。frames 可以是任意形状的数组。"""
        f = np.asarray(frames, dtype=np.float64)
        n = len(self.x)
        if n == 0:
            return np.zeros_like(f)
        if n == 1:
            return np.full_like(f, self.y[0])

        out = np.empty_like(f)

        # 区间内：seg[i] 表示 f[i] 落在 [x[seg], x[seg+1]) 之间
        seg = np.clip(np.searchsorted(self.x, f, side="right") - 1, 0, n - 2)
        inside = (f >= self.x[0]) & (f <= self.x[-1])

        x0, x1 = self.x[seg], self.x[seg + 1]
        y0, y1 = self.y[seg], self.y[seg + 1]
        kind = self.interp[seg]

        span = np.where(x1 > x0, x1 - x0, 1.0)
        lin = y0 + (y1 - y0) * np.clip((f - x0) / span, 0.0, 1.0)
        out[:] = lin                                     # 未知插值类型按线性兜底
        out[kind == "CONSTANT"] = y0[kind == "CONSTANT"]

        bez = kind == "BEZIER"
        if bez.any():
            t = _solve_bezier_t(
                x0[bez], self.hr[seg][bez, 0], self.hl[seg + 1][bez, 0], x1[bez], f[bez]
            )
            out[bez] = _bezier(
                y0[bez], self.hr[seg][bez, 1], self.hl[seg + 1][bez, 1], y1[bez], t
            )

        # 末端关键帧本身不属于任何区间，CONSTANT 段落在这里会错取前一段的值
        out[f >= self.x[-1]] = self.y[-1]

        # 区间外：外推
        if not inside.all():
            before, after = f < self.x[0], f > self.x[-1]
            if self.extrapolation == "LINEAR":
                out[before] = self.y[0] + _edge_slope(self, 0) * (f[before] - self.x[0])
                out[after] = self.y[-1] + _edge_slope(self, -1) * (f[after] - self.x[-1])
            else:
                out[before] = self.y[0]
                out[after] = self.y[-1]
        return out


def _bezier(p0, p1, p2, p3, t):
    """三次贝塞尔求值。"""
    u = 1.0 - t
    return u * u * u * p0 + 3 * u * u * t * p1 + 3 * u * t * t * p2 + t * t * t * p3


def _solve_bezier_t(x0, x1, x2, x3, target):
    """解 x(t) = target。Blender 的 handle 约束保证 x(t) 单调，二分必然收敛。"""
    lo = np.zeros_like(target)
    hi = np.ones_like(target)
    for _ in range(_BEZIER_ITERATIONS):
        mid = 0.5 * (lo + hi)
        low_side = _bezier(x0, x1, x2, x3, mid) < target
        lo = np.where(low_side, mid, lo)
        hi = np.where(low_side, hi, mid)
    return 0.5 * (lo + hi)


def _edge_slope(curve: FCurve, i: int) -> float:
    """端点处的外推斜率：优先用该端的 handle 方向，退化时用相邻关键帧。"""
    handle = curve.hr[i] if i == 0 else curve.hl[i]
    dx = handle[0] - curve.x[i]
    if abs(dx) > 1e-12:
        return float((handle[1] - curve.y[i]) / dx)
    j = 1 if i == 0 else -2
    dx = curve.x[j] - curve.x[i]
    return float((curve.y[j] - curve.y[i]) / dx) if abs(dx) > 1e-12 else 0.0


def build(anim: list[dict]) -> dict[tuple[str, int], FCurve]:
    """把一个对象的 anim 列表编成 {(属性路径, 分量): FCurve}，跳过被静音的曲线。"""
    out: dict[tuple[str, int], FCurve] = {}
    for entry in anim or []:
        curve = FCurve(entry)
        if not curve.muted and curve.keyframe_count:
            out[(curve.path, curve.index)] = curve
    return out


def sample(curves: dict, path: str, index: int, frames: np.ndarray,
           default: float) -> np.ndarray:
    """取某条曲线在各帧上的值；曲线不存在时返回静态属性值。"""
    curve = curves.get((path, index))
    if curve is None:
        return np.full(len(frames), float(default))
    return curve.evaluate(frames)
