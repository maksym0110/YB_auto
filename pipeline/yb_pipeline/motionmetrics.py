"""(v0.7 R12, metric audit) Motion measures of a solved character, with one definition each.

R11 reported two "largest step" values for the same record (17.9 deg and 22 deg). They were two different measures:

  euler_step (deg)      max over the pose parameters 4.. (every part angle, NOT the root) of |x_f[i] - x_{f-1}[i]|.
                        Space: the solver's parameter vector (Euler XYZ per part relative to its parent, the torso's
                        relative to the root, hinges one angle). What `yb reconstruct compare` reports as
                        temporal.max_angle_step_deg (recon_solver diagnostics "temporal").
  geodesic_step (deg)   per part: the angle of the rotation that takes the part's orientation on frame f-1 to that
                        on frame f, the orientation taken RELATIVE TO ITS PARENT (the torso relative to the world);
                        acos((trace(R_{f-1}^T R_f) - 1) / 2). What the R10/R11 review scripts call the arm / torso
                        step (r10_metrics: "<group>_step_deg" = max over the group's parts).
  world_step (deg)      the same angle with the part's WORLD orientation (r11_metrics head_rot_step): it includes
                        the parents' motion (a still head on a turning torso has a world step, no relative step).

For a change about one axis the Euler and geodesic steps are equal; for simultaneous changes about several axes the
geodesic step is larger (about the root sum of squares for small angles), so a record can have an Euler maximum of
17.9 deg and an arm geodesic step of 22 deg on the same frame pair. Neither is wrong; a report must name which one it
uses, on which frames (source frames n; a scene plan's Blender frames are n + 1), for which character and parts.

Stdlib only. Inputs are solver vectors (posefit.NAMES order) and a kinematics.Model."""
from __future__ import annotations

import math

from . import kinematics as K
from . import posefit as PF


def rotation_angle(r) -> float:
    """Angle (deg) of a 3x3 rotation given row-major."""
    tr = max(-1.0, min(1.0, (r[0] + r[4] + r[8] - 1.0) / 2.0))
    return math.degrees(math.acos(tr))


def _rot_world(model: K.Model, x, floor: float) -> dict:
    w = model.world_transforms(*PF.to_pose(x, floor))
    return {p: w[p][0] for p in w}


def _relative(rots: dict) -> dict:
    out = {}
    for p, r in rots.items():
        parent = K.PARENT.get(p)
        out[p] = r if parent is None or parent not in rots else K.mat3_mul(K.mat3_t(rots[parent]), r)
    return out


def euler_step(x0, x1) -> float:
    """Max |change| of any part angle parameter (deg); the root (indices 0-3) excluded."""
    return max(abs(a - b) for a, b in zip(x0[4:], x1[4:]))


def geodesic_steps(model: K.Model, x0, x1, floor: float = 0.0, *, relative: bool = True) -> dict:
    """Per part: rotation angle (deg) between the two frames, relative to the parent (default) or in the world."""
    r0, r1 = _rot_world(model, x0, floor), _rot_world(model, x1, floor)
    if relative:
        r0, r1 = _relative(r0), _relative(r1)
    return {p: rotation_angle(K.mat3_mul(K.mat3_t(r0[p]), r1[p])) for p in r0}


def step_series(model: K.Model, xs: dict, floor: float = 0.0, frames=None, parts=None) -> list:
    """[(frame, euler_step, max geodesic relative step over `parts` (all if None), part)] for consecutive frames
    present in xs (frame -> vector); `frames` limits the SECOND frame of each pair to that set."""
    fs = sorted(xs)
    out = []
    for a, b in zip(fs, fs[1:]):
        if b != a + 1 or (frames is not None and b not in frames):
            continue
        g = geodesic_steps(model, xs[a], xs[b], floor)
        sel = {p: v for p, v in g.items() if parts is None or p in parts}
        p = max(sel, key=sel.get)
        out.append((b, euler_step(xs[a], xs[b]), sel[p], p))
    return out
