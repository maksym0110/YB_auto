"""Why is this arm not where the source shows it? (v0.8 R4C, `yb.arm-reach/1`)

Reads only: no pose is changed. For one arm on one frame it looks for the pose of the SAME figure, at the same shoulder, that comes nearest to the detected
elbow and wrist: once with the joint limits only, once also kept out of the body. The difference to the arm of the scene says where the error comes from:

  not_seen          the detector has no elbow or no wrist here: nothing can be said
  fits              the arm is where the picture shows it
  depth_open        it is, but another arm (forwards instead of backwards) fits the picture just as well: the picture does not decide
  shoulder          the shoulder itself is elsewhere (body direction, lean, shoulder width); with the shoulder in place the arm would fit
  length            the figure's arm is too short to get there
  body_in_the_way   the poses that fit the picture run through the figure's own body
  pose              another pose of this figure, without clipping, fits clearly better: the fit or a correction chose this one

The nearest pose comes from a local search with several starts: a pose at least that good exists; a slightly better one may."""

from __future__ import annotations

import math

from . import contactphase as CP
from . import kinematics as K
from . import posefit as PF
from . import projection as P
from . import selfcollision as SC

SCHEMA = "yb.arm-reach/1"
CAUSES = ("not_seen", "fits", "depth_open", "shoulder", "length", "body_in_the_way", "pose")
RULES = {"fits_share": 0.02,           # of the person's height in the picture: elbow and wrist together (root mean square)
         "explains": 0.5,              # the limit explains the error when at least this share of it cannot be avoided
         "clear_m": 0.005, "limit_deg": 2.0, "other_deg": 40.0}
STEPS = (24.0, 12.0, 6.0, 3.0, 1.5)
SAY = {"not_seen": "elbow or wrist not detected", "fits": "where the picture shows it", "depth_open": "fits, but an arm pointing the other way in depth fits as well",
       "shoulder": "the shoulder is elsewhere (body direction, lean or shoulder width)", "length": "this figure's arm is too short to reach there",
       "body_in_the_way": "only poses that go into the figure's own body fit the picture", "pose": "another pose of this figure without clipping fits better"}


class _Frame:
    def __init__(self, model, x, floor, cam, raster, side, bounds, share):
        self.m, self.arm, self.share, self.lo, self.hi = model, CP.Arm(model, side), share, *bounds
        w = model.world_transforms(*PF.to_pose(x, floor))
        inv, c = K.inverse(w["torso"]), P.camera_transform(cam)
        self.view, self.k, self.cam = K.compose(K.inverse(c), w["torso"]), P.intrinsics(cam, raster), K.compose(inv, c)
        oth = "right" if side == "left" else "left"
        self.other = {p: K.compose(inv, w[p]) for p in ("head", f"{oth}_upper_arm", f"{oth}_forearm")}
        a = self.arm
        want = [{a.fa, "torso"}, {a.ua, "torso"}, {a.fa, "head"}, {a.fa, f"{oth}_forearm"}, {a.fa, f"{oth}_upper_arm"}]
        self.pairs = [q for q in SC.pairs() if set(q) in want]

    def pixel(self, q):
        uv = P.project_camera_space(K.apply(self.view, q), self.k)
        return uv and uv[:2]

    def on_ray(self, centre, radius, uv) -> list:
        """Directions from `centre` to the points of the sphere the picture point may be; the nearest one when the ray misses the sphere."""
        d = CP._unit(K.mat3_vec(self.cam[0], ((uv[0] - self.k["cx"]) / self.k["fx"], -(uv[1] - self.k["cy"]) / self.k["fy"], -1.0)))
        v = CP._sub(centre, self.cam[1])
        t = CP._dot(v, d)
        h2 = CP._dot(v, v) - t * t
        ts = [t - math.sqrt(radius ** 2 - h2), t + math.sqrt(radius ** 2 - h2)] if h2 < radius ** 2 else [t]
        return [CP._unit(tuple(o + s * i - c for o, i, c in zip(self.cam[1], d, centre))) for s in ts]

    def look(self, y, f, want, clear) -> tuple:
        """(cost in px, wrist px, elbow px, allowed) of an upper arm along y and a forearm along f, in the frame of the torso."""
        a = self.arm
        e = tuple(s + a.lu * i for s, i in zip(a.shoulder, y))
        ue, uw = self.pixel(e), self.pixel(tuple(p + a.lf * self.share * i for p, i in zip(e, f)))
        if not ue or not uw:
            return 1e9, 1e9, 1e9, False
        dw, de, c = math.dist(uw, want[0]), math.dist(ue, want[1]), CP._dot(f, y)
        z = tuple(i - c * j for i, j in zip(f, y))
        z = CP._unit(z) if CP._dot(z, z) > 1e-8 else CP._unit(CP._cross(y, (1.0, 0.0, 0.0)))
        x, flex = CP._cross(y, z), math.degrees(math.atan2(CP._dot(f, z), c))
        rot = (x[0], y[0], z[0], x[1], y[1], z[1], x[2], y[2], z[2])
        g = K.matrix_to_euler_xyz(K.mat3_mul(K.mat3_t(K.REST_LIMB_ON_TORSO), rot))
        alt = [(v + 180.0) % 360.0 - 180.0 for v in (g[0] + 180.0, 180.0 - g[1], g[2] + 180.0)]
        over = min(sum(max(0.0, self.lo[q] - v, v - self.hi[q]) for q, v in zip(a.i, r)) for r in (g, alt)) + max(0.0, flex - self.hi[a.i[3]])
        pen = 0.0
        if clear:
            ua, fo = a.frames(rot, e, flex)
            tf = {"torso": K.IDENTITY, a.ua: ua, a.fa: fo, **self.other}
            pen = max(SC.pair_state(self.m, tf, p, q)[0] for p, q in self.pairs)
        px_m = self.k["fx"] / max(0.1, -K.apply(self.view, a.shoulder)[2])
        return (math.hypot(dw, de) / math.sqrt(2) + 0.02 * px_m * max(0.0, over - 0.5 * RULES["limit_deg"]) + 6.0 * px_m * max(0.0, pen - 0.5 * RULES["clear_m"]), dw, de,
                over <= RULES["limit_deg"] and pen <= RULES["clear_m"])

    def search(self, want, clear, starts) -> list:
        """The best pose from every start: [(px both, wrist px, elbow px, y, f)], best first; only allowed ones."""
        out, turn = [], lambda d, k, s: CP._unit(tuple(math.cos(s) * i + math.sin(s) * j for i, j in zip(d, k)))
        for y, f in starts:
            best = self.look(y, f, want, clear)
            for step in STEPS:
                for _ in range(12):
                    was, s = best[0], math.radians(step)
                    for which in (0, 1):
                        d = (y, f)[which]
                        u = CP._unit(CP._cross(d, (0.0, 0.0, 1.0) if abs(d[2]) < 0.9 else (1.0, 0.0, 0.0)))
                        v = CP._cross(d, u)
                        for k in (u, tuple(-i for i in u), v, tuple(-i for i in v)):
                            q = turn(d, k, s)
                            got = self.look(*((q, f) if which == 0 else (y, q)), want, clear)
                            if got[0] < best[0] - 1e-6:
                                best, y, f = got, *((q, f) if which == 0 else (y, q))
                    if best[0] >= was - 1e-6:
                        break
            if best[3]:
                out.append((math.hypot(best[1], best[2]) / math.sqrt(2), best[1], best[2], y, f))
        return sorted(out, key=lambda r: r[0])


def explain(model, x, floor, cam, raster, points, side, *, bounds, height_px, wrist_share=1.0) -> dict:
    """One arm on one frame. points: {landmark: (u, v, score)} of this person, reliable ones only; bounds: (low, high) of the solver vector."""
    d, L = points or {}, RULES
    want = tuple(d[j][:2] if j in d else None for j in (f"{side}_wrist", f"{side}_elbow"))
    if None in want:
        return {"cause": "not_seen", "say": SAY["not_seen"]}
    s = _Frame(model, x, floor, cam, raster, side, bounds, wrist_share)
    a = s.arm
    w, _, rot, _ = a.read(x)
    y0 = (rot[1], rot[4], rot[7])
    e0 = tuple(o + a.lu * i for o, i in zip(a.shoulder, y0))
    f0 = CP._unit(CP._sub(w, e0))
    now = s.look(y0, f0, want, False)
    both = math.hypot(now[1], now[2]) / math.sqrt(2)

    def starts(t):
        return [(y, f) for y in s.on_ray(a.shoulder, a.lu, t[1]) for f in s.on_ray(tuple(o + a.lu * i for o, i in zip(a.shoulder, y)), a.lf * wrist_share, t[0])] + [(y0, f0)]
    free, clear = s.search(want, False, starts(want)), s.search(want, True, starts(want))
    least, open_ = (free[0][0] if free else both), (clear[0][0] if clear else None)
    out = {"wrist_px": round(now[1]), "elbow_px": round(now[2]), "both_px": round(both), "least_px": round(least), "least_without_clipping_px": round(open_) if open_ is not None else None}
    fits = L["fits_share"] * height_px
    sh, su = d.get(f"{side}_shoulder"), s.pixel(a.shoulder)
    if sh and su:
        out["shoulder_px"] = round(math.dist(sh[:2], su))
        put = tuple((q[0] + su[0] - sh[0], q[1] + su[1] - sh[1]) for q in want)
        placed = s.search(put, False, starts(put))
        out["least_with_shoulder_in_place_px"] = round(placed[0][0]) if placed else None
    turned = lambda r: round(max(CP._ang(r[3], y0), CP._ang(r[4], f0)))
    if both <= fits:
        other = [r for r in clear if r[0] <= fits and turned(r) >= L["other_deg"]]
        out.update(cause="depth_open" if other else "fits", **({"other_arm_deg": turned(other[0]), "other_arm_px": round(other[0][0])} if other else {}))
    elif least > fits and least >= L["explains"] * both:
        q = out.get("least_with_shoulder_in_place_px")
        out["cause"] = "shoulder" if q is not None and q <= max(fits, L["explains"] * least) else "length"
    elif open_ is None or (open_ > fits and open_ >= L["explains"] * both):
        out["cause"] = "body_in_the_way"
    else:
        out.update(cause="pose", better_arm_deg=turned(clear[0]))
    return {**out, "say": SAY[out["cause"]]}


def of_track(t, side: str, frames) -> dict:
    """{frame: explanation} for an inspection's track (visualinspect.Track)."""
    share = (getattr(t, "mapping", None) or {}).get("wrist_share", 1.0)
    return {f: explain(t.model, t.x[f], t.floor, t.cam[f], t.raster, t.seen.get(f), side, bounds=t.limits, height_px=t.height_px, wrist_share=share) for f in frames if f in t.x and f in t.seen}
