"""(v0.8 R4B) A hand that rests on the own body, carried out as a movement instead of a switch. Stdlib only.

Until R4A a confirmed contact was a term of the per-frame fit that was on or off: the arm jumped at its ends (67 and 47 deg from one frame to the
next on the task that showed it) and the wrist left its place in the picture. Here the arm of a FINISHED solution is replaced over one stretch:

    approach | establish | sustained | release | return
    ---------|<------ the stated frames ------>|-------

  in contact    the end of the forearm block (L2 has no hand: virtual palm) touches the front of the own torso or the own head; WHERE on the surface
                comes from the detected wrist and elbow, slowly varying, never one fixed point the picture contradicts
  approach      from the solution before, whose pose is kept, to the surface: the palm stays on its line of sight, only its depth changes, along a
  and return    minimum-jerk course; how long comes from the detected movement of the wrist, and longer when the arm would otherwise turn too fast
  shot ends     a contact that lasts from the first or to the last frame of a shot has no approach or no return: nothing is invented
Unknowns per frame: two (contact) or three (transition) offsets of the palm and the swivel of the elbow about the line shoulder - palm; the
hinge, the segment lengths and L2's geometry are exact by construction. All frames are decided together (dynamic programming, coarse to fine):
picture, contact, joint limits and penetration per frame, turning speed between frames. Nothing else of the body moves.

(v0.8 R4C) The way out and back is solved for several elbow configurations (`ELBOWS`) and lengths and chosen by the finished movement (`merit`): how far the
elbow swings out, how far the wrist lags, how fast the arm turns. `bound` says how near wrist and elbow can come to the picture at all while L2 touches
the body without entering it; when that is more than the limits allow, contact and picture contradict each other and a person decides (`conflict`).

The result is applied as a whole or not at all: `check` measures contact, wrist, elbow, penetration and speed on the finished bodies, and a
contact that misses its limits is `failed` and leaves the solution as it was.

States of a contact, kept apart (`state_of`): proposed, ambiguous (the picture allows it, nothing more), assumed (an experiment; nobody has confirmed
it), confirmed (a person), rejected; and what was done with it: applied, verified (measured), failed. This module never confirms anything."""
from __future__ import annotations

import math

from . import contactscope as CSC
from . import kinematics as K
from . import posefit as PF
from . import projection as P
from . import selfcollision as SC

VERSION = "yb.contact-lifecycle/2"
FIGURE_M = 1.70                          # height_px is the height of L2 in the picture
HAND = 0.32                              # palm beyond the wrist, share of elbow - wrist (bodycontact.HAND)
RULES = {
    "turn_deg_s": 288.0,                 # an arm segment's turning speed that is never questioned (12 deg per frame at 24 fps) ...
    "source_turn": 1.2,                  # ... or this many times the speed the detected points show: a fast gesture stays fast
    "approach_s": (0.21, 0.75),          # shortest and longest approach / return from the picture; made longer up to longest_s when the arm must turn far
    "longest_s": 1.25,
    "still_m_s": 0.25,                   # the detected wrist is on its way above this
    "pixel_share": 0.02,                 # sd of a detected joint, share of the figure's height in the picture
    "touch_sd": (2.0, 1.0),              # wrist, elbow on the body, times that sd: L2's forearm is longer than most people's, and what is too much
    "free_sd": (1.0, 1.2),               # slides along the body instead of pushing the elbow away from its place
    "elbow_bend": 25.0,                  # an elbow far from its place keeps costing (the wrist's cost flattens at 6)
    "depth_sd_m": 0.05, "place_sd_m": 0.08, "touch_sd_m": 0.006,
    "turn_sd_deg": 4.0, "roll_sd_deg": 9.0,
    "max_elbow_share": 0.05, "max_elbow_once": 0.09,     # accepted: median and largest elbow error, share of the figure's height
    "max_wrist_share": 0.06,             # accepted: median wrist error of the contact frames, share of the figure's height ...
    "max_worse": 0.02,                   # ... or this much more than before; the same for the elbow (a person whose arms are not L2's is off by that anyway)
    "max_penetration_m": 0.005,
    "conflict_m": 0.06,                  # wrist and elbow this far from their place even in the best touching pose: contact and picture contradict each other
}
ELBOWS = {                               # sd of wrist and elbow on the way (times the pixel sd) and how long a far elbow keeps costing
    "free": {"free_sd": (1.0, 1.2), "elbow_bend": 25.0},             # R4B: the wrist leads, the elbow gives way
    "close": {"free_sd": (1.0, 0.6), "elbow_bend": 100.0},           # the elbow stays near its place in the picture
    "even": {"free_sd": (1.0, 0.8), "elbow_bend": 60.0},
}
PAIRS = ("torso", "head")                # what the arm may not enter; the other arm is added
LEVELS = ((0.05, 24.0), (0.03, 14.0), (0.018, 8.0), (0.01, 5.0), (0.006, 3.0), (0.003, 1.5))       # steps of offsets (m) and swivel (deg)
STATES = ("proposed", "ambiguous", "assumed", "confirmed", "rejected")


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _unit(v):
    n = math.sqrt(_dot(v, v)) or 1.0
    return (v[0] / n, v[1] / n, v[2] / n)


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _ang(u, v):
    return math.degrees(math.acos(max(-1.0, min(1.0, _dot(u, v)))))


def jerk(u: float) -> float:
    """Minimum-jerk course from 0 to 1: starts and ends at rest."""
    u = min(1.0, max(0.0, u))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def state_of(e: dict) -> str:
    """The one word for what is KNOWN about a stretch of `bodycontact` or a statement; never what was done with it."""
    s = e.get("status") or e.get("state")
    return {"supported": "proposed", "possible": "ambiguous"}.get(s, s if s in STATES else "none")


class Arm:
    """One arm in the frame of its torso. pose(palm, swivel) -> elbow, palm reached, upper-arm rotation, elbow flexion."""

    def __init__(self, model, side):
        self.m, self.side = model, side
        self.ua, self.fa = f"{side}_upper_arm", f"{side}_forearm"
        self.shoulder = model.offsets[self.ua]
        self.lu, self.lf = model.offsets[self.fa][1], model.bbox[self.fa][1][1]
        self.lo, self.hi = model.bbox["torso"]
        fl, fh = model.bbox[self.fa]
        self.tip = [(x, fh[1], z) for x in (fl[0], fh[0]) for z in (fl[2], fh[2])]
        self.i = [PF.INDEX[f"{self.ua}.{a}"] for a in "xyz"] + [PF.INDEX[f"{self.fa}.x"]]

    def base(self, d):
        """Two directions across d; the first is the one nearest to 'down and outwards', where an elbow hangs."""
        s = 1.0 if self.side == "left" else -1.0
        r = (0.35 * s, -1.0, -0.25)
        c = _dot(r, d)
        a = _unit((r[0] - c * d[0], r[1] - c * d[1], r[2] - c * d[2]))
        return a, _cross(d, a)

    def pose(self, palm, swivel):
        v = _sub(palm, self.shoulder)
        n = math.sqrt(_dot(v, v))
        d = (v[0] / n, v[1] / n, v[2] / n) if n > 1e-6 else (0.0, -1.0, 0.0)
        r = min(max(n, abs(self.lu - self.lf) + 0.02), self.lu + self.lf - 1e-4)
        a = (self.lu ** 2 - self.lf ** 2 + r * r) / (2 * r)
        h = math.sqrt(max(0.0, self.lu ** 2 - a * a))
        p, q = self.base(d)
        c, s = math.cos(math.radians(swivel)), math.sin(math.radians(swivel))
        out = tuple(c * i + s * j for i, j in zip(p, q))                    # the way the elbow points
        e = tuple(o + a * i + h * j for o, i, j in zip(self.shoulder, d, out))
        w = tuple(o + r * i for o, i in zip(self.shoulder, d))
        y = tuple(i / self.lu for i in _sub(e, self.shoulder))
        c = _dot(out, y)
        z = _unit((c * y[0] - out[0], c * y[1] - out[1], c * y[2] - out[2]))         # front of the arm: away from the elbow's point
        x = _cross(y, z)
        rot = (x[0], y[0], z[0], x[1], y[1], z[1], x[2], y[2], z[2])
        f = _unit(_sub(w, e))
        return e, w, rot, math.degrees(math.atan2(_dot(f, z), _dot(f, y))), n - r

    def read(self, x):
        """(palm, swivel, upper-arm rotation in the torso's frame, flexion) of a solver vector."""
        r = K.mat3_mul(K.REST_LIMB_ON_TORSO, K.euler_xyz([x[j] for j in self.i[:3]]))
        y, z = (r[1], r[4], r[7]), (r[2], r[5], r[8])
        fl = math.radians(x[self.i[3]])
        e = tuple(o + self.lu * v for o, v in zip(self.shoulder, y))
        f = tuple(math.cos(fl) * i + math.sin(fl) * j for i, j in zip(y, z))
        w = tuple(o + self.lf * v for o, v in zip(e, f))
        d = _unit(_sub(w, self.shoulder))
        p, q = self.base(d)
        o = (-z[0], -z[1], -z[2])
        return w, math.degrees(math.atan2(_dot(o, q), _dot(o, p))), r, x[self.i[3]]

    def write(self, x, rot, flex, ref):
        """The solver vector with this arm; of the equal Euler triples the one nearest to `ref`."""
        e = K.matrix_to_euler_xyz(K.mat3_mul(K.mat3_t(K.REST_LIMB_ON_TORSO), rot))
        alt = (e[0] + 180.0, 180.0 - e[1], e[2] + 180.0)
        near = lambda v: [r + (a - r + 180.0) % 360.0 - 180.0 for a, r in zip(v, ref)]
        a, b = near(e), near(alt)
        out = list(x)
        for j, v in zip(self.i[:3], min((a, b), key=lambda v: sum((p - r) ** 2 for p, r in zip(v, ref)))):
            out[j] = v
        out[self.i[3]] = flex
        return out

    def frames(self, rot, e, flex):
        fr = K.mat3_mul(rot, K.rot_x(math.radians(flex)))
        return (rot, self.shoulder), (fr, e)


class Target:
    """The surface a palm rests on, in the torso's frame: front of the torso block, or the head."""

    def __init__(self, arm: Arm, part: str):
        self.arm, self.part = arm, part

    def clearance(self, fore, head, others=()) -> tuple:
        """(distance of the forearm's end face from the surface, distance beyond the surface's outline), m. An arm that already lies on the body is
        part of the surface: with folded arms the second hand rests on the first arm."""
        a = self.arm
        pts = [K.apply(fore, q) for q in a.tip]
        if self.part == "head":
            c, r = head
            return min(math.dist(p, c) for p in pts + [K.apply(fore, (0.0, a.lf, 0.0))]) - r, 0.0
        q = K.apply(fore, (0.0, a.lf, 0.0))
        out = max(max(0.0, q[i] - a.hi[i], a.lo[i] - q[i]) for i in (0, 1))
        gap = min(p[2] for p in pts) - a.hi[2]
        for part, tf in others:
            c, h = SC._box(a.m, a.fa)
            sep = -SC.box_overlap(fore, ((c[0], a.lf * 0.7, c[2]), (h[0], a.lf * 0.3, h[2])), tf, SC._box(a.m, part))[0]     # the hand end of the forearm
            if 0.0 <= sep < abs(gap):
                gap, out = sep, 0.0
        return gap, out

    def meet(self, o, d, head, half) -> tuple | None:
        """Where a line of sight meets the surface, lifted by half the forearm's thickness."""
        if self.part == "head":
            c, r = head
            v, rr = _sub(o, c), r + half
            b, q = _dot(v, d), _dot(v, v) - rr * rr
            disc = b * b - q
            t = -b - math.sqrt(disc) if disc > 0 else -b                      # beside the head: the nearest point of the line
            p = tuple(i + t * j for i, j in zip(o, d))
            n = _unit(_sub(p, c))
            return tuple(i + rr * j for i, j in zip(c, n))
        if d[2] > -0.2:
            return None                                                      # the chest is not seen from the front
        a = self.arm
        t = (a.hi[2] + half - o[2]) / d[2]
        p = [i + t * j for i, j in zip(o, d)]
        return tuple(min(max(p[i], a.lo[i] + 0.02), a.hi[i] - 0.02) if i < 2 else p[2] for i in range(3))


def lies(model, side, part, tf) -> bool:
    """A part of the other arm (`tf` in the torso's frame) touches or nearly touches the front of the torso."""
    lo, hi = model.bbox["torso"]
    for i in range(5):
        q = K.apply(tf, (0.0, model.bbox[part][1][1] * i / 4, 0.0))
        if all(lo[j] - 0.02 <= q[j] <= hi[j] + 0.02 for j in (0, 1)) and 0.0 <= q[2] - hi[2] <= 2.0 * model.bbox[part][1][2] + CSC.HEIGHT_M:
            return True
    return False


def verify(model, worlds: dict, side: str, frames, part: str = "torso") -> dict:
    """Does the palm lie on the own torso (or on an arm that lies there) or on the own head? Measured on finished bodies, whoever made them."""
    arm, got, oth = Arm(model, side), {}, "right" if side == "left" else "left"
    goal, c = Target(arm, part), [(p + q) / 2 for p, q in zip(*model.bbox["head"])]
    for f in range(frames[0], frames[1] + 1):
        w = worlds.get(f)
        if w is None:
            continue
        inv = K.inverse(w["torso"])
        rel = {p: K.compose(inv, w[p]) for p in (f"{oth}_upper_arm", f"{oth}_forearm")}
        g, o = goal.clearance(K.compose(inv, w[arm.fa]), (K.apply(K.compose(inv, w["head"]), c), model.head_radius), [(p, tf) for p, tf in rel.items() if lies(model, side, p, tf)])
        got[f] = max(abs(g), o)
    if not got:
        return {"state": "not_checked", "reason": "no solved body on these frames"}
    v, ok = sorted(got.values()), sum(q <= CSC.HEIGHT_M for q in got.values())
    return {"state": "verified" if ok >= CSC.SHARE * len(got) else "failed", "frames": len(got), "touching_frames": ok, "median_gap_m": round(v[len(v) // 2], 4), "max_gap_m": round(v[-1], 4),
            "worst_frame": max(got, key=got.get), "limits": {"gap_m": CSC.HEIGHT_M, "share": CSC.SHARE}}


def _median_track(per: dict, frames, half: int) -> dict:
    """Slowly varying course of points: median over +-half frames, then a mean; frames without a value take the nearest."""
    if not per:
        return {}
    keys = sorted(per)
    near = lambda f: [per[g] for g in keys if abs(g - f) <= half] or [per[min(keys, key=lambda g: abs(g - f))]]
    mid = {f: [sorted(q[i] for q in v)[len(v) // 2] for i in range(3)] for f in frames for v in [near(f)]}
    out = {}
    for f in frames:
        v = [mid[g] for g in range(f - half, f + half + 1) if g in mid]
        out[f] = tuple(sum(q[i] for q in v) / len(v) for i in range(3))
    return out


def _length(model, x0, x1, arm) -> float:
    return max(_ang(tuple(a[2][k] for k in (1, 4, 7)), tuple(b[2][k] for k in (1, 4, 7))) + 0.5 * abs(a[3] - b[3]) for a, b in [(arm.read(x0), arm.read(x1))])


class Stretch:
    """Everything of one contact that does not depend on the length of its approach and return."""

    def __init__(self, model, xs, floor, cams, raster, points, fps, side, frames, *, part="torso", wrist_share=1.0, bounds, height_px, rules=None):
        self.m, self.x, self.floor, self.fps, self.side, self.rules = model, xs, floor, fps, side, {**RULES, **(rules or {})}
        self.arm = Arm(model, side)
        self.target = Target(self.arm, part)
        self.lo, self.hi = bounds
        self.all = sorted(xs)
        self.a, self.b = max(frames[0], self.all[0]), min(frames[1], self.all[-1])
        self.cams, self.raster, self.points, self.share = cams, raster, points or {}, wrist_share
        self.half = model.bbox[self.arm.fa][1][2]
        self.sd = self.rules["pixel_share"] * height_px
        self.height_px = height_px
        self.world, self.view, self.head, self.other, self.on_body = {}, {}, {}, {}, {}
        c = [(p + q) / 2 for p, q in zip(*model.bbox["head"])]
        oth = "right" if side == "left" else "left"
        for f in self.all:
            w = model.world_transforms(*PF.to_pose(xs[f], floor))
            inv = K.inverse(w["torso"])
            self.world[f] = w
            self.view[f] = (K.compose(K.inverse(P.camera_transform(cams[f])), w["torso"]), P.intrinsics(cams[f], raster), K.compose(inv, P.camera_transform(cams[f])))
            self.head[f] = (K.apply(K.compose(inv, w["head"]), c), model.head_radius)
            self.other[f] = {p: K.compose(inv, w[p]) for p in ("head", f"{oth}_upper_arm", f"{oth}_forearm")}
            self.on_body[f] = [(p, tf) for p, tf in self.other[f].items() if p != "head" and lies(model, side, p, tf)]
        self.rows = {}
        for f in self.all:
            d = self.points.get(f) or {}
            w, e = d.get(f"{side}_wrist"), d.get(f"{side}_elbow")
            if w and e:
                self.rows[f] = (w, e)
        self.caps = self._caps()

    def _caps(self) -> dict:
        """Allowed turn (deg) from the frame before: the fixed speed, or what the picture shows. A joint that moves d pixels about the one before it
        turns its segment by at least d / length. Points and speeds are medians of three frames: one wrong point allows no jump, one fast frame no
        faster arm than the frames beside it."""
        per, side = {f: self.rules["turn_deg_s"] / self.fps for f in self.all}, self.side
        for lo, hi, length in (("shoulder", "elbow", self.arm.lu), ("elbow", "wrist", self.arm.lf * self.share)):
            v = {f: (q[0] - p[0], q[1] - p[1]) for f in self.all for d in [self.points.get(f) or {}] for p, q in [(d.get(f"{side}_{lo}"), d.get(f"{side}_{hi}"))] if p and q}
            v = {f: tuple(sorted(v[g][i] for g in (f - 1, f, f + 1))[1] for i in (0, 1)) for f in v if f - 1 in v and f + 1 in v}
            t = {f: math.dist(v[f], v[f - 1]) * max(0.0, -K.apply(self.view[f][0], self.arm.shoulder)[2]) / (length * self.view[f][1]["fx"]) for f in v if f - 1 in v}
            for f in t:
                per[f] = max(per[f], self.rules["source_turn"] * math.degrees(min(2.0, sorted(t.get(g, 0.0) for g in (f - 1, f, f + 1))[1])))
        return per

    def ray(self, f, u, v):
        cam, k = self.view[f][2], self.view[f][1]
        return cam[1], _unit(K.mat3_vec(cam[0], ((u - k["cx"]) / k["fx"], -(v - k["cy"]) / k["fy"], -1.0)))

    def pixel(self, f, q):
        return P.project_camera_space(K.apply(self.view[f][0], q), self.view[f][1])

    def palm_ray(self, f):
        w, e = self.rows[f]
        return self.ray(f, w[0] + HAND * (w[0] - e[0]), w[1] + HAND * (w[1] - e[1]))

    def moving(self) -> tuple:
        """Frames the detected wrist travels before and after the contact (picture evidence), in the scale of the body."""
        out = []
        n = max(1, round(0.08 * self.fps))
        lo, hi = (round(v * self.fps) for v in self.rules["approach_s"])
        for edge, sign in ((self.a, -1), (self.b, 1)):
            last = 0
            for k in range(1, hi + 1):
                f, g = edge + sign * k, edge + sign * (k - n)
                p, q = self.rows.get(f), self.rows.get(g)
                if not p or not q:
                    continue
                z = -K.apply(self.view[f][0], (0.0, 0.0, 0.0))[2]
                m = math.dist(p[0][:2], q[0][:2]) * z / self.view[f][1]["fx"] * self.fps / n
                if m > self.rules["still_m_s"]:
                    last = k
                elif last and k - last > n:
                    break
            out.append(min(hi, max(lo, last)))
        return tuple(out)

    def solve(self, before: int, after: int, elbow: str = "free") -> dict:
        """One schedule with one elbow configuration. before / after = frames of approach and return (0 at the end of a shot)."""
        A, R = self.arm, {**self.rules, **ELBOWS[elbow]}
        f0, f1 = self.a - before, self.b + after
        fr = list(range(f0, f1 + 1))
        inside = [f for f in fr if self.a <= f <= self.b]
        old = {f: A.read(self.x[f]) for f in fr}
        # the place on the surface: from the picture, else where the solution has the hand
        spot = {}
        for f in inside:
            if f in self.rows:
                p = self.target.meet(*self.palm_ray(f), self.head[f], self.half)
                if p:
                    spot[f] = p
        if not spot:
            for f in inside:
                w = old[f][0]
                spot[f] = (min(max(w[0], A.lo[0] + 0.02), A.hi[0] - 0.02), min(max(w[1], A.lo[1] + 0.02), A.hi[1] - 0.02), A.hi[2] + self.half) if self.target.part == "torso" else w
        place = _median_track(spot, inside, max(1, round(0.12 * self.fps)))
        nominal, phase = {}, {}
        for f in fr:
            if f in place:
                nominal[f] = place[f]
                n = max(1, round(0.12 * self.fps))
                phase[f] = "establish" if f - self.a < n and before else "sustained"
                continue
            approach = f < self.a
            u = jerk((f - f0 + 1) / (before + 1) if approach else (f1 + 1 - f) / (after + 1))         # 0 = the solution as it was, 1 = on the body
            phase[f] = "approach" if approach else "release" if f <= self.b + max(1, after // 2) else "return"
            c, w = place[self.a if approach else self.b], old[f][0]
            p = tuple((1 - u) * i + u * j for i, j in zip(w, c))
            if f in self.rows:                                               # the picture says where; only the depth is ours
                o, d = self.palm_ray(f)
                depth = (1 - u) * _dot(_sub(w, o), d) + u * _dot(_sub(c, o), d)
                q = tuple(i + depth * j for i, j in zip(o, d))
                off = math.dist(q, p)
                k = min(1.0, 0.25 / off) if off > 1e-6 else 1.0              # a detection far from both ends is not followed blindly
                k *= min(1.0, 4 * u * (1 - u) + 0.25)                        # joins the solution before and the contact without a step
                p = tuple(i + k * (j - i) for i, j in zip(p, q))
            nominal[f] = p
        ends = {}
        if before and f0 - 1 in self.x:
            ends[-1] = A.read(self.x[f0 - 1])
        if after and f1 + 1 in self.x:
            ends[len(fr)] = A.read(self.x[f1 + 1])
        cache = {}

        def unary(i, st):
            key = (i, st)
            if key in cache:
                return cache[key]
            f, touch = fr[i], fr[i] in place
            p0 = nominal[f]
            e, w, rot, flex, short = A.pose((p0[0] + st[0], p0[1] + st[1], p0[2] + st[2]), st[3])
            ua, fo = A.frames(rot, e, flex)
            c = (short / 0.02) ** 2
            if touch:
                gap, out = self.target.clearance(fo, self.head[f], self.on_body[f])
                c += (gap / R["touch_sd_m"]) ** 2 + (out / 0.01) ** 2 + (st[0] ** 2 + st[1] ** 2) / R["place_sd_m"] ** 2
            else:
                c += (st[0] ** 2 + st[1] ** 2 + st[2] ** 2) / R["depth_sd_m"] ** 2
                c += ((st[3] - old[f][1] + 180.0) % 360.0 - 180.0) ** 2 / 45.0 ** 2
            row = self.rows.get(f)
            if row:
                mid = tuple(i_ + self.share * (j - i_) for i_, j in zip(e, w))
                kw, ke = R["touch_sd"] if touch else R["free_sd"]
                for q, det, k, flat in ((mid, row[0], kw, 6.0), (e, row[1], ke, R["elbow_bend"])):
                    uv = self.pixel(f, q)
                    z = 9.0 if uv is None else (math.dist(uv[:2], det[:2]) / (k * self.sd)) ** 2
                    c += min(1.0, det[2] if len(det) > 2 else 1.0) * flat * math.log1p(z / flat)      # one wrong point does not pull the arm away
            ang = K.matrix_to_euler_xyz(K.mat3_mul(K.mat3_t(K.REST_LIMB_ON_TORSO), rot))
            over = [max(0.0, self.lo[j] - v, v - self.hi[j]) for j, v in zip(A.i, (*ang, flex))]
            if any(over[:3]):                                                # the same rotation has a second triple of angles
                alt = [(v + 180.0) % 360.0 - 180.0 for v in (ang[0] + 180.0, 180.0 - ang[1], ang[2] + 180.0)]
                ov2 = [max(0.0, self.lo[j] - v, v - self.hi[j]) for j, v in zip(A.i, alt)]
                over = min(over[:3], ov2, key=sum) + over[3:]
            c += sum(v * v for v in over) / 25.0
            c += (max(0.0, e[1] - A.shoulder[1] - 0.05) / 0.08) ** 2         # an elbow above the shoulder needs a reason
            pen = 0.0
            tf = {"torso": K.IDENTITY, A.ua: ua, A.fa: fo, **self.other[f]}
            pairs = [(A.fa, "torso"), (A.ua, "torso"), (A.fa, "head"), (A.fa, A.ua)] + [(a, b) if (a, b) in SC._RULE_KEYS else (b, a) for a in (A.fa, A.ua) for b in self.other[f] if b != "head"]
            for a, b in pairs:
                q = SC.pair_state(self.m, tf, a, b)[0]
                pen += (q / 0.004) ** 2 + (max(0.0, q - 0.6 * R["max_penetration_m"]) / 0.0005) ** 2
            c += min(pen, 900.0)
            cache[key] = (c, (rot[1], rot[4], rot[7]), (fo[0][1], fo[0][4], fo[0][7]), (rot[2], rot[5], rot[8]), rot, flex)
            return cache[key]
        cap = R["turn_deg_s"] / self.fps
        caps = [self.caps[f] for f in fr] + [self.caps.get(f1 + 1, cap)]                      # caps[i]: from i - 1 to i
        s1, s2 = R["turn_sd_deg"] * 24.0 / self.fps, R["roll_sd_deg"] * 24.0 / self.fps

        def turn(p, q, i):
            wide = caps[i] / cap
            u, v, z = _ang(p[1], q[1]), _ang(p[2], q[2]), _ang(p[3], q[3])
            c = ((u / s1) ** 2 + (v / s1) ** 2 + (z / s2) ** 2) / wide ** 2
            m = max(u, v) - caps[i]
            return c + ((m / 1.0) ** 2 if m > 0 else 0.0)
        fixed = {}
        for i, (w, sw, rot, flex) in ends.items():
            fr_ = K.mat3_mul(rot, K.rot_x(math.radians(flex)))
            fixed[i] = (0.0, (rot[1], rot[4], rot[7]), (fr_[1], fr_[4], fr_[7]), (rot[2], rot[5], rot[8]))

        def path(cands):
            best, back = [], []
            for i, cs in enumerate(cands):
                un = [unary(i, c) for c in cs]
                if i == 0:
                    best.append([u[0] + (turn(fixed[-1], u, 0) if -1 in fixed else 0.0) for u in un])
                    back.append([None] * len(cs))
                else:
                    pu = [unary(i - 1, c) for c in cands[i - 1]]
                    row, bk = [], []
                    for u in un:
                        v, k = min((best[-1][j] + turn(p, u, i), j) for j, p in enumerate(pu))
                        row.append(v + u[0])
                        bk.append(k)
                    best.append(row)
                    back.append(bk)
            last = best[-1]
            if len(fr) in fixed:
                last = [v + turn(unary(len(fr) - 1, c), fixed[len(fr)], len(fr)) for v, c in zip(last, cands[-1])]
            k = min(range(len(last)), key=last.__getitem__)
            out = []
            for i in range(len(cands) - 1, -1, -1):
                out.append(cands[i][k])
                k = back[i][k]
            return out[::-1], min(last)
        zero = (0.0, 0.0, 0.0)
        cand = [[(0.0, 0.0, dz, float(s)) for dz in ((0.0, 0.03, 0.06, *((0.10, 0.14, 0.18, 0.22) if self.on_body[f] else ())) if f in place else (-0.05, 0.0, 0.05)) for s in {*range(-180, 180, 24), round(old[f][1], 2)}] for f in fr]
        cand = [sorted(c, key=lambda s, i=i: unary(i, s)[0])[:24] for i, c in enumerate(cand)]
        best, cost = path(cand)
        for dm, ds in LEVELS:
            for _ in range(2):
                moves = [(0.0, 0.0, 0.0, 0.0)] + [tuple(v if j == k else 0.0 for j in range(4)) for k, q in enumerate((dm, dm, dm, ds)) for v in (-q, q)]
                moves += [(0.0, 0.0, a * dm, b * ds) for a in (-1, 1) for b in (-1, 1)]
                new, c = path([[tuple(round(a + b, 4) for a, b in zip(s, m)) for m in moves] for s in best])
                if c >= cost - 1e-6:
                    break
                best, cost = new, c
        out = {}
        for i, (f, st) in enumerate(zip(fr, best)):
            _, _, _, _, rot, flex = unary(i, st)
            ref = [(out.get(f - 1) or self.x[f])[j] for j in A.i[:3]]
            out[f] = PF.clip(A.write(self.x[f], rot, flex, ref), [-1e9 if j not in A.i else v for j, v in enumerate(self.lo)], [1e9 if j not in A.i else v for j, v in enumerate(self.hi)])
        return {"x": out, "phase": phase, "cost": round(cost, 2), "window": [f0, f1], "before": before, "after": after, "elbow": elbow}

    def bound(self, frames) -> dict:
        """(v0.8 R4C) {frame: ...}: the smallest wrist and elbow error (px) of any pose of this arm that touches the surface, keeps the joint limits and does
        not enter the body: a grid over the place on the surface and the swivel. No movement, no weights: what L2's fixed lengths and torso block allow."""
        A, R, out = self.arm, self.rules, {}
        for f in frames:
            row = self.rows.get(f)
            o = row and self.target.meet(*self.ray(f, *row[0][:2]), self.head[f], self.half)
            if not o:
                continue
            got = {}
            for i in range(-6, 7):
                for j in range(-6, 7):
                    for s in range(-180, 180, 10):
                        for dz in (0.0, 0.03) if self.target.part == "torso" else (-0.09, -0.06, -0.03, 0.0, 0.03, 0.06, 0.09):      # the head is round
                            e, w, rot, flex, short = A.pose((o[0] + 0.03 * i, o[1] + 0.03 * j, o[2] + dz), s)
                            if abs(short) > 0.005 or not self.lo[A.i[3]] <= flex <= self.hi[A.i[3]]:
                                continue
                            uv, ue = self.pixel(f, tuple(p + self.share * (q - p) for p, q in zip(e, w))), self.pixel(f, e)
                            if not uv or not ue:
                                continue
                            dw, de = math.dist(uv[:2], row[0][:2]), math.dist(ue[:2], row[1][:2])
                            both = math.hypot(dw, de) / math.sqrt(2)
                            if both >= got.get("clear", (1e9,))[0] and both >= got.get("entering", (1e9,))[0]:
                                continue
                            ang = K.matrix_to_euler_xyz(K.mat3_mul(K.mat3_t(K.REST_LIMB_ON_TORSO), rot))
                            alt = [(v + 180.0) % 360.0 - 180.0 for v in (ang[0] + 180.0, 180.0 - ang[1], ang[2] + 180.0)]
                            if min(sum(max(0.0, self.lo[q] - v, v - self.hi[q]) for q, v in zip(A.i, z)) for z in (ang, alt)) > 2.0:
                                continue
                            ua, fo = A.frames(rot, e, flex)
                            gap, side = self.target.clearance(fo, self.head[f], self.on_body[f])
                            if max(abs(gap), side) > CSC.HEIGHT_M:
                                continue
                            tf = {"torso": K.IDENTITY, A.ua: ua, A.fa: fo, **self.other[f]}
                            pen = max(SC.pair_state(self.m, tf, a, b)[0] for a, b in ((A.fa, "torso"), (A.ua, "torso"), (A.fa, "head")))
                            for name in ("clear", "entering") if pen <= R["max_penetration_m"] else ("entering",):
                                if both < got.get(name, (1e9,))[0]:
                                    got[name] = (both, dw, de)
            if "clear" in got:
                out[f] = got
        return out

    # ------------------------------------------------------------ measured on the finished bodies

    def measure(self, xs: dict, frames) -> dict:
        """Facts of this arm on `frames` of a solution, whatever produced it."""
        A = self.arm
        gap, wrist, elbow, pen, steps, lift, orient, end, palm, out_by = {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
        dirs = {}
        for f in range(frames[0] - 1, frames[1] + 2):
            if f not in xs:
                continue
            w = self.m.world_transforms(*PF.to_pose(xs[f], self.floor))
            dirs[f] = [tuple(w[p][0][k] for k in (1, 4, 7)) for p in (A.ua, A.fa)]
            if f - 1 in dirs:
                steps[f] = max(_ang(p, q) for p, q in zip(dirs[f - 1], dirs[f]))
            if not frames[0] <= f <= frames[1]:
                continue
            inv = K.inverse(w["torso"])
            fo = K.compose(inv, w[A.fa])
            g, o = self.target.clearance(fo, self.head[f], self.on_body[f])
            gap[f] = (g, o)
            y = (fo[0][1], fo[0][4], fo[0][7])
            orient[f] = math.degrees(math.asin(max(-1.0, min(1.0, -y[2]))))
            lift[f] = K.apply(fo, (0.0, 0.0, 0.0))[1] - A.shoulder[1]
            pen[f] = max([SC.pair_depth(self.m, w, p, q) for p in (A.ua, A.fa) for q in SC.PARTS_ if q not in (p,)] or [0.0])
            row = self.rows.get(f)
            if row:
                part, q = self.m.landmarks[f"{self.side}_wrist"]
                for name, det, pt in (("w", row[0], (A.fa, (q[0], A.lf * self.share, q[2]))), ("e", row[1], (A.fa, (0.0, 0.0, 0.0)))):
                    uv = P.project_camera_space(K.apply(K.inverse(P.camera_transform(self.cams[f])), K.apply(w[pt[0]], pt[1])), self.view[f][1])
                    if uv:
                        (wrist if name == "w" else elbow)[f] = math.dist(uv[:2], det[:2])
                        if name == "e":                                      # away from the body's middle line = outwards
                            c = P.project_camera_space(K.apply(K.inverse(P.camera_transform(self.cams[f])), K.apply(w["torso"], (0.0, det_y(A), 0.0))), self.view[f][1])
                            s = 1.0 if c and det[0] > c[0] else -1.0
                            out_by[f] = s * (uv[0] - det[0])
                uv = P.project_camera_space(K.apply(K.inverse(P.camera_transform(self.cams[f])), K.apply(w[A.fa], (0.0, A.lf, 0.0))), self.view[f][1])
                if uv:
                    (q, r) = row
                    end[f] = math.dist(uv[:2], q[:2])
                    palm[f] = math.dist(uv[:2], (q[0] + HAND * (q[0] - r[0]), q[1] + HAND * (q[1] - r[1])))
        return {"gap": gap, "wrist": wrist, "elbow": elbow, "penetration": pen, "steps": steps, "lift": lift, "orient": orient, "end": end, "palm": palm, "outward": out_by}


def det_y(arm) -> float:
    return arm.shoulder[1]


SC.PARTS_ = tuple(dict.fromkeys(p for q in SC.pairs() for p in q))


def _med(v):
    v = sorted(v)
    return v[len(v) // 2] if v else None


def _facts(st: Stretch, xs, window, contact) -> dict:
    m = st.measure(xs, window)
    ins = [f for f in m["gap"] if contact[0] <= f <= contact[1]]
    r = lambda v, n=1: None if v is None else round(v, n)
    g = {f: max(abs(m["gap"][f][0]), m["gap"][f][1]) for f in ins}
    pick = lambda d, keep: {f: v for f, v in d.items() if keep(f)}
    top = max(m["steps"], key=m["steps"].get) if m["steps"] else None
    fast = max((v - st.caps.get(f, 0.0) for f, v in m["steps"].items()), default=0.0)
    return {"touching_frames": sum(v <= CSC.HEIGHT_M for v in g.values()), "contact_frames": len(g), "gap_cm_median": r(100 * _med(g.values()) if g else None), "gap_cm_max": r(100 * max(g.values()) if g else None),
            "wrist_px_median": r(_med(pick(m["wrist"], lambda f: f in g).values())), "wrist_px_max": r(max(pick(m["wrist"], lambda f: f in g).values(), default=None)),
            "wrist_px_median_transitions": r(_med(pick(m["wrist"], lambda f: f not in g).values())), "elbow_px_median": r(_med(m["elbow"].values())), "elbow_px_max": r(max(m["elbow"].values(), default=None)),
            "penetration_mm_max": r(1000 * max(m["penetration"].values(), default=0.0)), "largest_step_deg": r(m["steps"][top] if top is not None else 0.0), "largest_step_frame": top, "over_source_deg": r(max(0.0, fast)),
            "steps_at_ends_deg": {k: r(m["steps"][f]) for k, f in (("start", window[0]), ("end", window[1] + 1)) if f in m["steps"]},
            "elbow_above_shoulder_cm_max": r(100 * max((m["lift"][f] for f in ins), default=0.0)), "forearm_against_surface_deg_median": r(_med(m["orient"][f] for f in ins)),
            "place_wander_cm": r(100 * _wander(st, xs, ins)),
            "elbow_outward_px_max": r(max(m["outward"].values(), default=None)), "elbow_outward_frame": max(m["outward"], key=m["outward"].get) if m["outward"] else None,
            "forearm_end_px_median": r(_med(pick(m["end"], lambda f: f in g).values())), "palm_px_median": r(_med(pick(m["palm"], lambda f: f in g).values())),
            "share_of_height": {k: r(v / st.height_px, 4) for k, v in (("wrist", _med(pick(m["wrist"], lambda f: f in g).values())), ("elbow", _med(m["elbow"].values())),
                                ("elbow_max", max(m["elbow"].values(), default=None)), ("palm", _med(pick(m["palm"], lambda f: f in g).values()))) if v is not None}}


def _wander(st, xs, frames) -> float:
    pts = [st.arm.read(xs[f])[0] for f in frames]
    if len(pts) < 5:
        return 0.0
    out = 0.0
    for i in (0, 1):
        v = sorted(p[i] for p in pts)
        out = max(out, v[int(0.9 * (len(v) - 1))] - v[int(0.1 * (len(v) - 1))])
    return out


def apply(st: Stretch) -> tuple:
    """(solution, document): tries the lengths the picture gives and longer ones until the arm turns slowly enough; accepts only what `check` passes."""
    R, fps = st.rules, st.fps
    doc = {"version": VERSION, "side": st.side, "surface": st.target.part, "frames": [st.a, st.b], "rules": R}
    if st.a > st.b:
        return st.x, {**doc, "state": "failed", "why": "no frame of this shot is meant"}
    b0, a0 = st.moving()
    room = (st.a - st.all[0], st.all[-1] - st.b)
    b0, a0 = min(b0, room[0]), min(a0, room[1])
    cap, longest, tried, options = R["turn_deg_s"] / fps, round(R["longest_s"] * fps), [], []
    doc["picture_transition_frames"] = {"approach": b0, "return": a0}
    start, common = (b0, a0), (st.a - min(longest, room[0]), st.b + min(longest, room[1]))
    for elbow in ELBOWS:
        b0, a0 = start
        for _ in range(5):
            s = st.solve(b0, a0, elbow)
            xs = {**st.x, **s["x"]}
            window = s["window"]
            after = _facts(st, xs, window, (st.a, st.b))
            m = st.measure(xs, window)["steps"]
            way = _way(st, xs, common)
            ok = all(v["ok"] for v in check(_facts(st, st.x, window, (st.a, st.b)), after, cap, st.height_px, R).values())
            tried.append({"before": b0, "after": a0, "elbow": elbow, "largest_step_deg": after["largest_step_deg"], "over_source_deg": after["over_source_deg"],
                          "elbow_px_max": after["elbow_px_max"], "wrist_px_transitions": after["wrist_px_median_transitions"], "way": way, "merit": merit(after, way, st.height_px), "accepted": ok, "cost": s["cost"]})
            options.append((not ok, tried[-1]["merit"], len(options), s, xs, after, window))
            slow = {k: max((v - st.caps.get(f, cap) for f, v in m.items() if (f <= st.a if k == 0 else f > st.b)), default=0.0) for k in (0, 1)}
            grow = [min(longest, room[k], n + max(2, round(0.12 * fps))) if slow[k] > 0.5 else n for k, n in ((0, b0), (1, a0))]
            if grow == [b0, a0]:
                break
            b0, a0 = grow
    _, _, _, s, xs, after, window = min(options, key=lambda o: o[:3])
    before = _facts(st, st.x, window, (st.a, st.b))
    doc.update(window=window, phases=_phases(s["phase"]), elbow=s["elbow"], way_window=list(common), way_before=_way(st, st.x, common), way_after=_way(st, xs, common), before=before, after=after, schedules_tried=tried)
    doc["geometry"] = geometry(st, after)
    why = check(before, after, cap, st.height_px, R)
    doc["checks"] = why
    bad = [k for k, v in why.items() if not v["ok"]]
    if bad:
        return st.x, {**doc, "state": "failed", "applied": False, "why": "; ".join(f"{k}: {why[k]['value']} (limit {why[k]['limit']})" for k in bad)}
    return xs, {**doc, "state": "applied", "applied": True}


def _way(st: Stretch, xs, window) -> dict:
    """Root mean square errors (px) on the way out and back, on ONE window for every schedule: a long return must not hide its errors among good frames."""
    m = st.measure(xs, window)
    rms = lambda d: round(math.sqrt(sum(v * v for v in d) / len(d)), 1) if d else None
    return {k: rms([v for f, v in m[k].items() if not st.a <= f <= st.b]) for k in ("wrist", "elbow")}


def merit(after: dict, way: dict, height_px: float) -> float:
    """(v0.8 R4C) One number for a finished movement, smaller is better: each error in units of what is still good (share of the figure's height, deg)."""
    q = lambda v, unit: ((v or 0.0) / unit) ** 2
    h = height_px
    return round(q(after["wrist_px_median"], 0.04 * h) + q(way["wrist"], 0.04 * h) + q(way["elbow"], 0.03 * h) + q(after["elbow_px_median"], 0.03 * h) + q(after["elbow_px_max"], 0.05 * h)
                 + q(after["over_source_deg"], 2.0) + q(after["penetration_mm_max"], 5.0), 3)


def geometry(st: Stretch, after: dict) -> dict:
    """(v0.8 R4C) How much of the remaining error L2's fixed size asks for, and whether contact and picture contradict each other."""
    n = max(1, (st.b - st.a) // 6)
    got = st.bound(range(st.a, st.b + 1, n))
    if not got:
        return {"status": "not_measured", "why": "no frame of the contact has both joints detected with the surface in view"}
    med = lambda k, i: _med(v[k][i] for v in got.values() if k in v)
    both = math.hypot(after["wrist_px_median"] or 0.0, after["elbow_px_median"] or 0.0) / math.sqrt(2)
    best = min(med("clear", 0), both)                                         # what was reached is possible, whatever the grid found
    lim = st.rules["conflict_m"] / FIGURE_M * st.height_px
    moving = [f for f in range(st.a, st.b + 1) if f in st.rows and f - 2 in st.rows and _speed(st, f) > st.rules["still_m_s"]]
    late = [f for f in moving if all(g in moving for g in range(f, st.b + 1))]
    out = {"frames": sorted(got), "least_px": round(best, 1), "least_wrist_px": round(med("clear", 1), 1), "least_elbow_px": round(med("clear", 2), 1), "least_px_if_it_could_enter_the_body": round(med("entering", 0), 1),
           "reached_px": round(both, 1), "share_from_geometry": round(best / both, 2) if both > 0 else None, "share_of_height": round(best / st.height_px, 4), "limit_px": round(lim, 1), "conflict": best > lim,
           "note": "px = both joints together (root mean square); least = no pose of L2 that touches without entering the body comes nearer to the picture"}
    if late:
        out["hand_leaves_from_frame"] = late[0]
    if out["conflict"]:
        out["question"] = "With this figure the hand cannot touch the body and be where the source shows wrist and elbow. Touch, or the arm's place in the picture?"
    return out


def _speed(st: Stretch, f) -> float:
    """m/s of the detected wrist against the detected shoulder over two frames, in the scale of the body."""
    d = [st.points.get(g) or {} for g in (f - 2, f)]
    s = [q.get(f"{st.side}_shoulder") for q in d]
    p = [st.rows[g][0] for g in (f - 2, f)]
    v = [p[1][i] - p[0][i] - ((s[1][i] - s[0][i]) if s[0] and s[1] else 0.0) for i in (0, 1)]
    return math.hypot(*v) * -K.apply(st.view[f][0], (0.0, 0.0, 0.0))[2] / st.view[f][1]["fx"] * st.fps / 2


def check(before, after, cap, height_px, R) -> dict:
    """The conditions under which a contact is carried out; none of them is about whether it is TRUE."""
    lim = max(R["max_wrist_share"] * height_px, (before["wrist_px_median"] or 0.0) + R["max_worse"] * height_px)
    elb = max(R["max_elbow_share"] * height_px, (before["elbow_px_median"] or 0.0) + R["max_worse"] * height_px)
    step = max(0.25 * cap, 1.02 * before["over_source_deg"])
    row = lambda v, lim_, ok: {"value": v, "limit": lim_, "ok": bool(ok)}
    n = after["contact_frames"]
    return {"contact": row(f"{after['touching_frames']}/{n}", f"{CSC.SHARE:.0%} of the frames within {100 * CSC.HEIGHT_M:.0f} cm", n and after["touching_frames"] >= CSC.SHARE * n),
            "wrist_px": row(after["wrist_px_median"], round(lim, 1), after["wrist_px_median"] is None or after["wrist_px_median"] <= lim),
            "elbow_px": row(after["elbow_px_median"], round(elb, 1), after["elbow_px_median"] is None or after["elbow_px_median"] <= elb),
            "elbow_px_once": row(after["elbow_px_max"], round(R["max_elbow_once"] * height_px, 1), after["elbow_px_max"] is None or after["elbow_px_max"] <= max(R["max_elbow_once"] * height_px, before["elbow_px_max"] or 0.0)),
            "turn_over_source_deg": row(after["over_source_deg"], round(step, 1), after["over_source_deg"] <= step),
            "penetration_mm": row(after["penetration_mm_max"], max(1000 * R["max_penetration_m"], before["penetration_mm_max"]), after["penetration_mm_max"] <= max(1000 * R["max_penetration_m"], before["penetration_mm_max"]) + 0.05),
            "elbow_above_shoulder_cm": row(after["elbow_above_shoulder_cm_max"], 15.0, after["elbow_above_shoulder_cm_max"] <= 15.0)}


def _phases(per: dict) -> list:
    out = []
    for f in sorted(per):
        if out and out[-1]["phase"] == per[f]:
            out[-1]["frames"][1] = f
        else:
            out.append({"phase": per[f], "frames": [f, f]})
    return out


def target_part(e: dict) -> str | None:
    """Own torso or own head of a statement; None: this mechanism has no term for it (an object: `yb contact resolve`; another person; the other arm)."""
    t = e.get("target") or {}
    return t["part"] if t.get("character") == e.get("character") and t.get("part") in ("torso", "head") and e.get("part") == "hand" else None


def carry_out(model, xs, *, floor, cameras, raster, points, fps, statements, bounds, wrist_share=1.0, height_px, rules=None) -> tuple:
    """Every statement (already scoped to this character and shot, contactscope.scoped) in the order of its frames. `assumed` ones are carried out and
    stay marked as nobody's confirmation. -> (solution, [document per statement])"""
    out, docs = dict(xs), []
    for e in sorted(statements, key=lambda e: (e["frames"][0], e["side"])):
        base = {k: e[k] for k in ("character", "shot", "part", "side", "target", "frames", "source", "status") if k in e}
        if e["status"] not in ("confirmed", "assumed"):
            docs.append({**base, "state": "not_applied", "applied": False, "why": f"{e['status']}: only a confirmed contact, or one assumed for an experiment, moves an arm"})
            continue
        part = target_part(e)
        if part is None:
            docs.append({**base, "state": "unsupported", "applied": False, "why": "only a hand on the own torso or the own head has a mechanism here"})
            continue
        st = Stretch(model, out, floor, cameras, raster, points, fps, e["side"], e["frames"], part=part, wrist_share=wrist_share, bounds=bounds, height_px=height_px, rules=rules)
        out, d = apply(st)
        docs.append({**base, **{k: v for k, v in d.items() if k != "frames"}, "contact_frames": d["frames"], "assumption": e["status"] == "assumed",
                     "verified": d["state"] == "applied" and d["checks"]["contact"]["ok"]})
    return out, docs


# ---------------------------------------------------------------- on a finished scene plan

def on_plan(raw: dict, plan: dict, spec: dict, observations: dict, mapping: dict, statements: list, *, rules=None) -> tuple:
    """(new raw plan, report): the stated contacts carried out on the bodies of a finished scene plan. raw = the plan as written, plan = the same
    validated. Only keys of the stated arms inside the measured window change; the input is not modified and nothing is registered or selected."""
    import copy

    from . import visualinspect as VI
    from .sceneplan import one_shot
    v = one_shot(plan)
    start = v["scene"].get("frame_start", 1)
    a, b = str(v["source"]["fps"]).split("/") if "/" in str(v["source"]["fps"]) else (v["source"]["fps"], 1)
    fps, out = float(a) / float(b), copy.deepcopy(raw)
    tracks = [VI.Track(v, spec, s, r, start, fps, observations, mapping.get(r)) for s in v["shots"] for r in s.get("characters") or []]
    named = {e.get("character") for e in statements}
    VI._measure([t for t in tracks if t.root in named], observations, spec)
    docs, review = [], []
    for t in tracks:
        mine, back = CSC.scoped(statements, character=t.root, shot=t.shot, selected=[u.root for u in tracks if u.shot == t.shot], frames=[t.frames[0], t.frames[-1]])
        review += back
        if not mine:
            continue
        if not t.seen:
            review += [{**e, "why": "no detected points of this person"} for e in mine]
            continue
        xs, got = carry_out(t.model, t.x, floor=t.floor, cameras=t.cam, raster=t.raster, points=t.seen, fps=fps, statements=mine, bounds=t.limits,
                            wrist_share=(t.mapping or {}).get("wrist_share", 1.0), height_px=t.height_px, rules=rules)
        ch = next(c for c in out["characters"] if c["root"] == t.root)
        for d in got:
            if d.get("applied"):
                _keys(ch, t, xs, d["window"], d["side"], start)
        docs += got
    left = [e for e in statements if e.get("character") and e["character"] not in {t.root for t in tracks}]
    review += [{**e, "why": f"{e['character']} is not in this scene"} for e in left]
    clash = [{**{k: d[k] for k in ("character", "shot", "part", "side", "target", "frames", "status") if k in d}, "question": d["geometry"]["question"], "least_px": d["geometry"]["least_px"],
              "reached_px": d["geometry"]["reached_px"]} for d in docs if (d.get("geometry") or {}).get("conflict")]
    return out, {"schema": VERSION, "contacts": docs, "needs_review": review, "conflicts": clash, "changed": [{"character": d["character"], "side": d["side"], "source_frames": d["window"]} for d in docs if d.get("applied")],
                 "assumptions": [d["character"] for d in docs if d.get("assumption") and d.get("applied")],
                 "note": "confirmed = a person said so; assumed = an experiment nobody has confirmed; verified = measured on the new bodies; none of them says the contact is true"}


def _keys(ch, t, xs, window, side, start):
    """Replaces the keys of one arm on the window; the frame on each side of it keeps its pose by a key of its own."""
    keep = [f for f in (window[0] - 1, window[1] + 1) if f in xs]
    for part in (f"{side}_upper_arm", f"{side}_forearm"):
        per = {k["frame"]: k for k in ch["part_keys"].get(part) or []}
        val = lambda f: [round(q, 5) for q in PF.to_pose(xs[f], t.floor)[2][part]]
        for f in keep:
            per.setdefault(f + start, {"frame": f + start, "rotation_deg": val(f)})
        for f in range(window[0], window[1] + 1):
            per[f + start] = {**{k: v for k, v in per.get(f + start, {}).items() if k != "rotation_deg"}, "frame": f + start, "rotation_deg": val(f)}
        ch["part_keys"][part] = [per[k] for k in sorted(per)]
