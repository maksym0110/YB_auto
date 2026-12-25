"""(v0.8 R3B-0) Other starts for an elbow that lies at its straight limit.

Why. A hinge at 0 deg can only bend towards the upper arm's own front. While the arm is straight, turning the upper arm about its length
changes nothing in the picture, so that turn is arbitrary; when it points the wrong way, every step out of the straight pose is an
outward step over the limit and the fit stays there although a slightly bent arm explains the picture better. In R3A.1 this kept the
resting left forearm of a real clip at exactly 0 deg on 38 frames.

What. For such an elbow at most two other starts: bent by `BEND_DEG`, the upper arm turned about its length so that the bend goes
    "picture"   towards the detected wrist (only when the wrist is off by more than `MIN_PX_SIGMA` sigma), and
    "front"     towards the front of the body, the way a relaxed elbow bends.
Nothing is forced: the caller fits each start with the complete objective and keeps the cheapest, so a straight arm stays straight."""
from __future__ import annotations

import math

from . import kinematics as K
from . import posefit as PF

LIMIT_DEG = 1.5          # closer to the straight limit than this = "at the limit"
BEND_DEG = 12.0
MIN_PX_SIGMA = 0.25      # of the keypoint sigma of the fit
MIN_GAIN = 0.02          # share of the cost another start has to save (below: numerically the same solution)


def at_limit(x, lower: str, lo) -> bool:
    i = PF.INDEX[f"{lower}.x"]
    return x[i] - lo[i] < LIMIT_DEG


def _towards(prob, x, upper, lower, d_world):
    """x with the upper arm turned about its own length so that the bend goes towards d_world, and the elbow bent."""
    from .stabilize import _euler_near
    w = prob.world(x)
    d = K.mat3_vec(K.mat3_t(w[upper][0]), d_world)
    if math.hypot(d[0], d[2]) < 1e-6:
        return None
    phi = math.atan2(d[0], d[2])
    c, s = math.cos(phi), math.sin(phi)
    idx = [PF.INDEX[f"{upper}.{a}"] for a in "xyz"]
    ref = [x[i] for i in idx]
    r = K.mat3_mul(K.euler_xyz(tuple(ref)), (c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c))
    out = list(x)
    for i, v in zip(idx, _euler_near(r, ref)):
        out[i] = v
    out[PF.INDEX[f"{lower}.x"]] = max(x[PF.INDEX[f"{lower}.x"]], BEND_DEG)
    return out


def starts(prob, x, upper: str, lower: str, lo, hi) -> list:
    """[(name, x0)], at most two; [] when the elbow is not at its limit."""
    if not at_limit(x, lower, lo):
        return []
    side, out = upper.split("_")[0], []
    obs = {n: (u, v, wt) for n, u, v, wt in prob.observed_kp}
    lm, w = prob.landmarks_2d(x)
    wr = obs.get(f"{side}_wrist")
    if wr and lm[f"{side}_wrist"][2] > 0:
        du, dv = wr[0] - lm[f"{side}_wrist"][0], wr[1] - lm[f"{side}_wrist"][1]
        if math.hypot(du, dv) > MIN_PX_SIGMA * prob.sigma:
            r = PF.camera_transform(prob.cam)[0]                 # columns: right, up, back
            out.append(("picture", [du * r[3 * i] - dv * r[3 * i + 1] for i in range(3)]))
    out.append(("front", [w["torso"][0][3 * i + 2] for i in range(3)]))
    res = []
    for how, d in out:
        x0 = _towards(prob, x, upper, lower, d)
        if x0 is not None:
            res.append((f"bent elbow, {how}", PF.clip(x0, lo, hi)))
    return res
