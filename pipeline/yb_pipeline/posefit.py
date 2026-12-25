"""Confidence-weighted 3D pose fitting of the 10-part base model to 2D observations (v0.5). Pure Python.

One person on one frame is described by 26 parameters (docs/RECONSTRUCTION_SPEC.md §4):
    root_x, root_y (m, on the floor plane), root_yaw (deg about world Z), torso_z (m, torso origin height in the
    root frame = pelvis height), torso xyz, head xyz, upper arms xyz, forearms x (hinge), thighs xyz, shins x (hinge)
- angles are the builder's plan rotations (XYZ Euler degrees in the part's rest frame), bounded by joint limits;
- the root stands on the floor (root z = floor z); a seated pelvis is a lower torso_z.

Cost (all residuals dimensionless; least squares on top of a robust loss):
    reprojection   sqrt(w_k) * rho(|proj - obs| / sigma_k)       per COCO keypoint (weights: posefit.keypoint_weights)
    bbox           projected model extent vs observed person extent (untruncated, unoccluded edges only)
    contact        lowest foot on the floor (standing/walking), pelvis on a KNOWN seat, no floor penetration
    temporal       distance to the neighbouring solved frame(s)
    pose prior     weak pull to a neutral pose for the posture (only decides what the image does not show)
Solver: bounded Levenberg-Marquardt with a forward-difference Jacobian (`lm`). Local uncertainty from the
Gauss-Newton Hessian (`covariance`). Silhouette agreement is evaluated separately (silhouette.py).
"""
from __future__ import annotations

import math
import time
from operator import mul

from . import kinematics as K
from .basemodel import PARTS
from .observations import COCO_KEYPOINTS
from .projection import camera_transform, intrinsics, project_camera_space
from .reconschema import HINGES

ROOT_PARAMS = ("root_x", "root_y", "root_yaw", "torso_z")
AXES = {p: (("x",) if p in HINGES else ("x", "y", "z")) for p in PARTS}
NAMES = ROOT_PARAMS + tuple(f"{p}.{a}" for p in PARTS for a in AXES[p])
INDEX = {n: i for i, n in enumerate(NAMES)}
N = len(NAMES)
STEP = [1e-4, 1e-4, 1e-2, 1e-4] + [1e-2] * (N - 4)
_SUBTREE = {p: {q for q in PARTS if q == p or K.PARENT.get(q) == p or K.PARENT.get(K.PARENT.get(q) or "") == p}
            for p in PARTS}
AFFECTS = [{"root"}, {"root"}, {"root"}, set(PARTS)] + [_SUBTREE[n.split(".")[0]] for n in NAMES[4:]]
SCALE = [0.05, 0.05, 15.0, 0.05] + [15.0] * (N - 4)       # typical magnitudes (prior / temporal normalisation)
# pose prior scale (deg) for every angle. A tighter twist prior (15 deg on upper-arm / thigh Y) was tried and did not
# reduce the 2D-equivalent mirror solutions; those are handled by the limb-depth hypotheses (recon_solver.limb_flips)
PRIOR_SCALE = [None] * 4 + [30.0] * (N - 4)
FACE = ("nose", "left_eye", "right_eye", "left_ear", "right_ear")
# extra 2D tolerance of the model's landmark proxies relative to COCO anatomy (multiplies sigma):
# shoulders: the model's arm pivots are wider than anatomical shoulders; wrists/ankles: block ends;
# face: points on a sphere; hips: the model's hip pivots are close to COCO hips but narrower.
PROXY_TOLERANCE = {"left_shoulder": 1.8, "right_shoulder": 1.8, "left_hip": 1.6, "right_hip": 1.6,
                   "left_wrist": 1.4, "right_wrist": 1.4, "left_ankle": 1.4, "right_ankle": 1.4,
                   "nose": 1.5, "left_eye": 1.5, "right_eye": 1.5, "left_ear": 1.8, "right_ear": 1.8}
SWAP = {"left_upper_arm": "right_upper_arm", "left_forearm": "right_forearm", "left_thigh": "right_thigh",
        "left_shin": "right_shin"}


# ---------------------------------------------------------------- parameters <-> pose

def neutral(posture: str, model: K.Model) -> list:
    x = [0.0] * N
    x[INDEX["torso_z"]] = model.standing
    if posture == "seated":
        x[INDEX["torso_z"]] = 0.50
        for side in ("left", "right"):
            x[INDEX[f"{side}_thigh.x"]] = 90.0
            x[INDEX[f"{side}_shin.x"]] = -90.0
    return x


def to_pose(x, floor_z: float = 0.0):
    """(root_loc, root_rot_deg, part_rot, torso_loc) for kinematics.Model.world_transforms."""
    part_rot = {}
    for p in PARTS:
        if p in HINGES:
            part_rot[p] = (x[INDEX[f"{p}.x"]], 0.0, 0.0)
        else:
            part_rot[p] = (x[INDEX[f"{p}.x"]], x[INDEX[f"{p}.y"]], x[INDEX[f"{p}.z"]])
    return ((x[0], x[1], floor_z), (0.0, 0.0, x[2]), part_rot, (0.0, 0.0, x[3]))


def from_pose(root_loc, root_yaw, part_rot: dict, torso_z: float) -> list:
    x = [0.0] * N
    x[0], x[1], x[2], x[3] = root_loc[0], root_loc[1], root_yaw, torso_z
    for p in PARTS:
        r = part_rot.get(p, (0.0, 0.0, 0.0))
        for i, a in enumerate(AXES[p]):
            x[INDEX[f"{p}.{a}"]] = r[i]
    return x


def bounds(limits: dict, posture: str, model: K.Model, seat: dict | None = None):
    lo, hi = [-1e3, -1e3, -1e5, 0.0] + [0.0] * (N - 4), [1e3, 1e3, 1e5, 0.0] + [0.0] * (N - 4)
    st = model.standing
    if posture in ("standing", "walking"):
        lo[3], hi[3] = st - 0.30, st + 0.02            # knees may bend; the pelvis never rises above standing
    elif posture == "seated":
        if seat:                                        # a known seat narrows the pelvis height (contact keeps it)
            lo[3], hi[3] = max(0.15, seat["height"] - 0.05), min(st, seat["height"] + 0.35)
        else:
            lo[3], hi[3] = 0.30, 0.75                   # assumed chair-like range; no seat measurement
    else:
        lo[3], hi[3] = 0.25, st + 0.02
    for p in PARTS:
        for i, a in enumerate(AXES[p]):
            lo[INDEX[f"{p}.{a}"]], hi[INDEX[f"{p}.{a}"]] = limits[p][i]
    return lo, hi


def clip(x, lo, hi):
    return [min(max(v, a), b) for v, a, b in zip(x, lo, hi)]


# ---------------------------------------------------------------- observation weights

def keypoint_weights(row: dict, solver: dict, *, score_floor: float, frame: int, character: dict | None = None,
                     interpolated: list | None = None, reliability: dict | None = None) -> tuple[dict, list]:
    """COCO keypoint -> (u, v, weight, why) for one track row, and notes.

    Raw Keypoint R-CNN scores are heatmap logits, NOT probabilities (they are uncalibrated and unbounded). They are
    used only as a monotone ranking inside the `detected` class:
        detected:        w = dmin + (1 - dmin) * clamp((score - floor) / saturation, 0, 1)    (dmin..1)
        low_confidence:  w = low_confidence_weight (default 0; validated to stay below dmin)
        unavailable:     no coordinates, w = 0
        interpolated:    v0.4 derived layer, interpolated_weight (default 0)
    then: collapsed predictions (>= N keypoints on one pixel) -> 0; face points x face_weight; constraints
    `unreliable_keypoints` -> their weight (default 0); `corrections_2d` replace or remove a point.
    v0.6 `reliability` (one frame of reconreliab.assess_track): every non-manual point is multiplied by its evidence
    weight factor (visible 1, left/right-ambiguous 0.5, occluded / out of frame / unreliable 0)."""
    out, notes = {}, []
    kps = row.get("keypoints") or {}
    dmin, sat = solver["detected_min_weight"], max(solver["keypoint_score_saturation"], 1e-6)
    for name in COCO_KEYPOINTS:
        k = kps.get(name)
        if not k or k.get("px") is None:
            continue
        if k["status"] == "detected":
            u = min(max((k["score"] - score_floor) / sat, 0.0), 1.0)
            w, why = dmin + (1.0 - dmin) * u, "detected"
        elif k["status"] == "low_confidence":
            w, why = solver["low_confidence_weight"], "low_confidence"
        else:
            continue
        out[name] = [k["px"][0], k["px"][1], w, why]
    for ip in interpolated or []:
        if ip["frame"] != frame:
            continue
        cur = out.get(ip["keypoint"])
        if cur is None or cur[3] != "detected":
            out[ip["keypoint"]] = [ip["px"][0], ip["px"][1], solver["interpolated_weight"], "interpolated"]
    # collapsed predictions: the pose head put several joints on one pixel (typical for unseen body parts)
    groups: dict = {}
    for name, (u, v, w, why) in out.items():
        groups.setdefault((round(u * 2) / 2, round(v * 2) / 2), []).append(name)
    for names in groups.values():
        if len(names) >= solver["collapsed_keypoints"]:
            for n in names:
                out[n][2], out[n][3] = 0.0, "collapsed"
            notes.append(f"collapsed:{len(names)}")
    for name in FACE:
        if name in out:
            out[name][2] *= solver["face_weight"]
    for c in (character or {}).get("unreliable_keypoints", []):
        if c["frames"] is None or c["frames"][0] <= frame <= c["frames"][1]:
            for n in c["keypoints"]:
                if n in out:
                    out[n][2] = min(out[n][2], c["weight"])
                    out[n][3] = "unreliable (constraints)"
    if reliability:
        for name, val in out.items():
            k = reliability["keypoints"].get(name)
            if k and k["state"] != "manual" and k["weight_factor"] < 1.0:
                val[2] *= k["weight_factor"]
                if k["weight_factor"] == 0.0 and val[3] == "detected":
                    val[3] = f"{k['state']} (reliability: {k['reasons'][0] if k['reasons'] else ''})"
    for c in (character or {}).get("corrections_2d", []):
        if c["frame"] == frame:
            if c["px"] is None:
                out.pop(c["keypoint"], None)
            else:
                out[c["keypoint"]] = [c["px"][0], c["px"][1], CORRECTION_WEIGHT.get(c["status"], 0.5),
                                      f"corrected ({c['status']})"]
    return out, notes


CORRECTION_WEIGHT = {"measured": 1.0, "user_confirmed": 1.0, "confirmed": 1.0, "estimated": 0.8, "assumed": 0.5}


# ---------------------------------------------------------------- Levenberg-Marquardt

def _solve(a, b):
    """Gaussian elimination with partial pivoting (small dense systems)."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(m[r][c]))
        if abs(m[p][c]) < 1e-14:
            return None
        m[c], m[p] = m[p], m[c]
        piv = m[c][c]
        for r in range(c + 1, n):
            f = m[r][c] / piv
            if f:
                mr, mc = m[r], m[c]
                for k in range(c, n + 1):
                    mr[k] -= f * mc[k]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (m[r][n] - sum(m[r][k] * x[k] for k in range(r + 1, n))) / m[r][r]
    return x


def _invert(a):
    n = len(a)
    cols = []
    for j in range(n):
        e = [0.0] * n
        e[j] = 1.0
        c = _solve(a, e)
        if c is None:
            return None
        cols.append(c)
    return [[cols[j][i] for j in range(n)] for i in range(n)]


def jacobian(fun, x, r0, free, lo, hi):
    cols = []
    for i in free:
        h = STEP[i]
        xs = list(x)
        if xs[i] + h > hi[i]:
            h = -h
        xs[i] += h
        ri = fun(xs)
        cols.append([(a - b) / h for a, b in zip(ri, r0)])
    return cols                                   # column-major: cols[j][row]


def lm(fun, x0, lo, hi, *, free=None, max_iter=40, tol=1e-4, diag=(), jac=None):
    """Bounded Levenberg-Marquardt (projected steps). Returns dict x, cost, iterations, status, nfev, hessian.
    `fun(x)` gives the dense residuals (numeric Jacobian); `diag` = [(index, target, coef)] adds the residuals
    coef * (x[index] - target) with their exact Jacobian (priors and temporal terms)."""
    free = list(range(len(x0))) if free is None else list(free)
    pos = {i: j for j, i in enumerate(free)}
    diag = [(i, t, c) for i, t, c in diag]

    def full(xv, dense):
        return dense + [c * (xv[i] - t) for i, t, c in diag]
    x = clip(x0, lo, hi)
    rd = fun(x)
    r = full(x, rd)
    cost = 0.5 * sum(v * v for v in r)
    nfev, lam, status, it = 1, 1e-3, "max_iterations", 0
    a = None
    for it in range(1, max_iter + 1):
        cols = (jac or (lambda *a: jacobian(fun, *a)))(x, rd, free, lo, hi)
        nfev += len(free)
        n = len(free)
        a = [[0.0] * n for _ in range(n)]
        for i in range(n):
            ci = cols[i]
            for j in range(i, n):
                a[i][j] = a[j][i] = sum(map(mul, ci, cols[j]))
        g = [sum(map(mul, cols[i], rd)) for i in range(n)]
        for (i, t, c), rv in zip(diag, r[len(rd):]):
            if i in pos:
                j = pos[i]
                a[j][j] += c * c
                g[j] += c * rv
        # active set: a variable on a bound whose descent direction points outward stays where it is
        act = [j for j, i in enumerate(free) if not ((x[i] <= lo[i] and g[j] > 0) or (x[i] >= hi[i] and g[j] < 0))]
        if not act or max(abs(g[j]) for j in act) < 1e-10:
            status = "converged"
            break
        accepted = False
        for _ in range(12):
            damped = [[a[i][j] for j in act] for i in act]
            for k, i in enumerate(act):
                damped[k][k] += lam * (a[i][i] + 1e-6)
            d = _solve(damped, [-g[j] for j in act])
            if d is None:
                lam *= 10
                continue
            xn = list(x)
            for k, j in enumerate(act):
                xn[free[j]] += d[k]
            xn = clip(xn, lo, hi)
            rdn = fun(xn)
            rn = full(xn, rdn)
            nfev += 1
            cn = 0.5 * sum(v * v for v in rn)
            if cn < cost:
                accepted = True
                lam = max(lam / 3.0, 1e-9)
                done = cost - cn <= tol * max(cost, 1e-12)
                x, r, rd, cost = xn, rn, rdn, cn
                break
            lam *= 4.0
        if not accepted:
            status = "converged" if lam > 1e6 else "stalled"
            break
        if done:
            status = "converged"
            break
    if not all(math.isfinite(v) for v in x) or not math.isfinite(cost):
        status = "failed"
    return {"x": x, "cost": cost, "iterations": it, "status": status, "nfev": nfev, "hessian": a, "free": free,
            "residuals": len(r)}


def covariance(result) -> dict | None:
    """Local (linearised) posterior standard deviations of the free parameters, scaled by the residual variance.
    Conditional on the camera and on every assumption; not a global uncertainty."""
    a = result.get("hessian")
    if not a:
        return None
    inv = _invert(a)
    if inv is None:
        return None
    dof = max(result["residuals"] - len(result["free"]), 1)
    s2 = max(2 * result["cost"] / dof, 1e-12)
    std = {NAMES[i]: math.sqrt(max(inv[j][j] * s2, 0.0)) for j, i in enumerate(result["free"])}
    return {"std": std, "matrix": inv, "s2": s2}


# ---------------------------------------------------------------- the frame problem

def _rho(e, loss, k):
    """sqrt(rho(e)) / e scaling of a residual of norm e (robust loss in Gauss-Newton form)."""
    if loss == "linear" or e <= 1e-12:
        return 1.0
    if loss == "huber":
        return 1.0 if e <= k else math.sqrt(2 * k * e - k * k) / e
    return math.sqrt(k * k * math.log1p((e / k) ** 2)) / e          # cauchy


_SELF_GROUP = {"left_forearm": 0, "right_forearm": 1, "left_upper_arm": 2, "right_upper_arm": 3}


class FrameProblem:
    """Residuals of one person on one frame."""

    def __init__(self, model: K.Model, cam, raster, *, keypoints: dict, scale_px: float, solver: dict,
                 posture: str, floor_z: float, box=None, box_edges=(), prior=None, temporal=None,
                 temporal_weight=0.0, seat=None, contacts=(), hidden_parts=(), fixed=None, prior_terms=None,
                 comfort=None, inferred_parts=(), point_contacts=(), surface_contacts=(), edge_keypoints=(),
                 reach_edges=()):
        self.model, self.cam, self.raster = model, cam, raster
        self.k = intrinsics(cam, raster)
        self.inv = K.inverse(camera_transform(cam))
        self.kp = [(name, u, v, w) for name, (u, v, w, _) in keypoints.items() if w > 0]
        # (v0.7 R10) half-plane keypoints: (name, u, v, weight, edge, along_factor); appended to the keypoint list
        # (same projection machinery), residuals in _assemble: along the edge (scaled) + one-sided across it
        self._edge = {}
        for name, u, v, w, edge, af in edge_keypoints or ():
            if w > 0 and name not in {k[0] for k in self.kp}:
                self._edge[len(self.kp)] = (edge, af)
                self.kp.append((name, u, v, w))
        self.sigma = max(scale_px, 8.0) * solver["pixel_sigma_fraction"]
        self.solver, self.posture, self.floor = solver, posture, floor_z
        self.box, self.box_edges = box, tuple(box_edges)
        self.prior, self.temporal, self.tw = prior, temporal, temporal_weight
        self.seat, self.contacts = seat, tuple(contacts)
        self.hidden = set(hidden_parts)
        # v0.6: parts without visible evidence (inferred from priors); left out of the extent and silhouette terms
        self.inferred = set(inferred_parts)
        # extent: the blocks that form the silhouette outline (upper arms / thighs lie inside their neighbours')
        self.box_parts = [p for p in ("head", "torso", "left_forearm", "right_forearm", "left_shin", "right_shin")
                          if p not in self.hidden and p not in self.inferred]
        # (v0.7 R12-D) one-sided reach on image edges that cut the person: the whole body (every outline block,
        # seen or not) must reach at least the observed box edge there; reaching beyond it costs nothing
        self.reach_edges = tuple(e for e in reach_edges or () if e in ("left", "top", "right", "bottom"))
        self.reach_parts = ["head", "torso", "left_forearm", "right_forearm", "left_shin", "right_shin"] \
            if self.reach_edges else []
        self.prior_terms = prior_terms          # v0.6: [(index, mean, coefficient)] replaces the uniform prior
        self.comfort = comfort                  # v0.6: (lo list, hi list, weight, sigma_deg, twist_weight[, indices])
        self.point_contacts = tuple(point_contacts)    # v0.6: [(landmark, (x, y, z), sigma_m)]
        # (v0.7 R10) surface contacts (contacts.py): a part proxy inside a tolerance box of an environment surface,
        # optionally the whole part out of the object's box. Residuals: 3 hinge terms + 1 penetration term each.
        self.surface_contacts = []
        for sc in surface_contacts or ():
            from .collisions import sample_points
            from .contacts import proxy_local_points
            part = sc["proxy"]["part"]
            reg = sc["region"]
            self.surface_contacts.append({
                "part": part, "points": proxy_local_points(model, sc["proxy"]),
                "hull": sample_points(model, part, 0.05) if sc.get("solid") else [],
                "origin": tuple(reg["origin"]), "axes": tuple(tuple(a) for a in reg["axes"]),
                "bounds": [tuple(reg["bounds"][k]) for k in ("along", "across", "up")],
                "sigma": float(sc["sigma_m"]) / float(sc["confidence"]), "solid": sc.get("solid")})
        lo, hi = self.model.bbox["left_thigh"]
        self.thigh_half = (hi[2] - lo[2]) / 2.0
        self.loss, self.kloss = solver["loss"], solver["loss_scale"]
        self.fixed = dict(fixed or {})
        self.obstacles = []                     # (v0.7 R11-B) see set_obstacles
        self._selfc = None                      # (v0.8 R2-C) see set_self_collision
        self._armv = self._hang = None          # (v0.8 R3A) see set_arm_evidence
        self._heading = None                    # (v0.8 R3B) see set_heading
        self._palm = None                       # (v0.8 R3B) see set_body_contact
        self._upright = None                    # (v0.8 R3B) see set_upright
        self._planted = {}                      # (v0.8 R4C) see set_planted
        self.frame = None
        self._diag = None
        self._temporal_idx = set()

    def set_self_collision(self, *, tolerance: float, sigma: float, weight: float = 1.0):
        """(v0.8 R2-C) The character's own parts as solids to each other (selfcollision.py: all 45 pairs, local joint
        regions left out). Five residuals, one per moving part group: sqrt(sum of max(0, depth - tolerance)^2) /
        sigma x sqrt(weight), in the plausibility group (never part of the observation cost). Every part hangs on the
        torso, so the depth depends on limb and head angles only: it cannot be reduced by moving or turning the body."""
        from . import selfcollision as SC
        self._selfc = {"tol": tolerance, "k": math.sqrt(weight) / sigma, "pairs": SC.pairs(), "state": SC.pair_state}

    def set_arm_evidence(self, *, visibility: dict | None = None, hanging: dict | None = None, sigma: float = 0.25,
                         weight: float = 1.0, hang_sigma: float = 0.25, hang_weight: float = 1.0, still_flex=(35.0, 20.0), rest_flex: float = 0.0):
        """(v0.8 R3A) visibility = {arm segment: evidence} (armevidence.py): the share of the segment that the own torso hides is
        compared with what the picture shows (armvis.py). hanging = {side: {"state", "confidence"}}: the hand hangs under the shoulder
        along the view axis (the only direction the picture does not give) and the elbow is not bent more than a relaxed arm.
        Both are residuals of the arms only: turning or moving the body cannot reduce them. Neither is part of the observation cost."""
        self._armv = {"ev": dict(visibility), "sigma": sigma / math.sqrt(weight)} if visibility and weight > 0 else None
        if hanging and hang_weight > 0:
            r = camera_transform(self.cam)[0]
            v = (-r[2], -r[5])                                   # horizontal part of the viewing direction (the camera looks along -z)
            n = math.hypot(*v)
            if n > 0.2:                                          # (a camera looking straight down sees that direction itself)
                self._hang = {"ev": dict(hanging), "dir": (v[0] / n, v[1] / n), "k": math.sqrt(hang_weight) / hang_sigma,
                              "flex": still_flex, "rest": rest_flex}

    def set_heading(self, yaw_deg: float, sigma_deg: float):
        """(v0.8 R3B-A) The torso's direction about the vertical (its shoulder axis in the world, so root yaw and spine twist count
        together) is held near the direction all cues of the shot give (heading.py). Not part of the observation cost."""
        self._heading = (yaw_deg, sigma_deg)

    def set_body_contact(self, sides: dict, weight: float = 2.0):
        """(v0.8 R3B-D) sides = {side: (sigma m, place or None)}: the end of that forearm (virtual palm) lies on the front of the own torso
        (bodycontact.py); just before and after a contact sigma grows with the time, since a hand cannot be far away a frame later.
        A residual of the arms only, like the arm evidence; not part of the observation cost."""
        self._palm = {s: (math.sqrt(weight), sigma, place) for s, (sigma, place) in sides.items()} or None

    def set_planted(self, places: dict, sigma_m: float = 0.03, place_sigma_m: float = 0.20):
        """(v0.8 R4C) {side: (x, y, share, standing)} of the feet the picture shows standing (walkground.holds): the sole of a standing foot is on the floor,
        its ankle over one place for the whole run; share 0 .. 1 eases the hold in and out. A foot that is not named is free."""
        self._planted, self._planted_sd = dict(places), (sigma_m, place_sigma_m)

    def set_upright(self, sigma_deg: float):
        """(v0.8 R3B-E) A person seen on one or two frames only: the torso's axis near the vertical, standing or seated. Weak: a lean the
        picture shows costs less than ignoring it."""
        self._upright = math.radians(sigma_deg)

    def _heading_residual(self, st) -> float:
        r = K.compose(st["root"], st["m"]["torso"])[0]
        if math.hypot(r[0], r[3]) < 0.2:
            return 0.0
        d = (math.degrees(math.atan2(r[3], r[0])) - self._heading[0] + 180.0) % 360.0 - 180.0
        d /= self._heading[1]
        return d * _rho(abs(d), "huber", 2.0)

    def _arm_costs(self, x, st, base=None, changed=None) -> dict:
        """{side: [residuals]}, the same number for every pose."""
        from . import armvis as AV
        if base is not None and ("root" in changed or "torso" in changed):
            return base
        out, view = dict(base) if base is not None else {}, None
        for s in ("left", "right"):
            parts = (f"{s}_upper_arm", f"{s}_forearm")
            if base is not None and not (parts[0] in changed or parts[1] in changed):
                continue
            r = []
            if self._armv:
                for p in parts:
                    ev = self._armv["ev"].get(p)
                    if not ev:
                        continue
                    if view is None:
                        view = AV.TorsoView(self.model, K.compose(st["cam_root"], st["m"]["torso"]), self._proj, self.k)
                    r += AV.costs(ev, AV.shares(self.model, K.compose(st["cam_root"], st["m"][p]), p, view, self._proj, self.k["fx"]),
                                  self._armv["sigma"])
            h = self._hang["ev"].get(s) if self._hang else None
            if h:
                le = self.model.bbox[parts[1]][1][1]
                a = K.apply(K.compose(st["root"], st["m"][parts[0]]), (0.0, 0.0, 0.0))
                b = K.apply(K.compose(st["root"], st["m"][parts[1]]), (0.0, le, 0.0))
                d, full = self._hang["dir"], le + math.sqrt(sum(c * c for c in self.model.offsets[parts[1]]))
                q = 1.0 if h["state"] == "resting" else 0.6
                r.append(q * h["confidence"] * self._hang["k"] * ((b[0] - a[0]) * d[0] + (b[1] - a[1]) * d[1]) / full)
                lim, sg = self._hang["flex"]
                e = max(0.0, x[INDEX[f"{parts[1]}.x"]] - (lim if h["state"] == "resting" else lim + 15.0)) / sg
                if self._hang["rest"] and h["state"] == "resting":           # (v0.8 R3B-0) a relaxed elbow is not locked: a bend in depth
                    e -= max(0.0, 1.0 - x[INDEX[f"{parts[1]}.x"]] / self._hang["rest"])      # that the picture cannot show costs less
                r.append(h["confidence"] * e)
            if self._palm and s in self._palm:
                from . import bodycontact as BC
                k, sg, at = self._palm[s]
                r += [k * v * _rho(abs(v), "huber", 3.0) for v in BC.residual(self.model, st["m"]["torso"], st["m"][parts[1]], s, at, sg)]
            out[s] = r
        return out

    def prior_only_cost(self, x) -> float:
        """(v0.8 R3A) The part of the cost that comes from the hanging-arm posture prior alone (not from the picture)."""
        if not self._hang:
            return 0.0
        st = self._state(x)
        end = {s: len(r) - (3 if self._palm and s in self._palm else 0) for s, r in st["arms"].items()}
        return 0.5 * sum(v * v for s, r in st["arms"].items() if self._hang["ev"].get(s) for v in r[end[s] - 2:end[s]])

    def _self_depths(self, m, base=None, changed=None) -> dict:
        sc = self._selfc
        if base is not None and ("root" in changed or "torso" in changed):
            return base                        # the whole body moves: nothing changes between its own parts
        out = dict(base) if base is not None else {}
        # `base` comes only with a finite-difference step (STEP: at most 1 mm at the hand): a pair more than half the
        # tolerance away from costing anything cannot start to cost, so its residual stays exactly 0
        near = 0.5 * sc["tol"]
        for q in sc["pairs"]:
            if base is None or (base[q] > near and (q[0] in changed or q[1] in changed)):
                out[q] = sc["state"](self.model, m, q[0], q[1])[0]
        return out

    def _self_residuals(self, depths) -> list:
        sc, g = self._selfc, [0.0] * 5
        for (a, _), d in depths.items():
            e = d - sc["tol"]
            if e > 0:
                g[_SELF_GROUP.get(a, 4)] += e * e
        return [math.sqrt(v) * sc["k"] for v in g]

    def set_obstacles(self, others, x0, *, tolerance=0.005, sigma=0.01, weight=1.0, spacing=0.05, near=0.15):
        """(v0.7 R11-B) Other characters' parts as fixed solids. `others` = [(name, world transforms {part: tf},
        model)]. For every pair (own part, other part) whose bounding spheres lie within `near` of each other at x0,
        one residual: max(0, depth - tolerance) / sigma x sqrt(weight), depth = the deepest own outline point inside
        the other part or other outline point inside the own part (collisions.py geometry). Residuals go to the
        plausibility group (not the observation cost). The number of residuals is fixed here."""
        from .collisions import sample_points, _part_volume
        own_w = self.world(x0)
        self.obstacles = []
        self._obst = {"tol": tolerance, "k": math.sqrt(weight) / sigma}
        for name, tfs, model in others:
            for q, tq in tfs.items():
                lo, hi = model.bbox[q]
                cq = K.apply(tq, tuple((a + b) / 2 for a, b in zip(lo, hi)))
                rq = math.dist(lo, hi) / 2
                wpts = [K.apply(tq, v) for v in sample_points(model, q, spacing)]
                vol = _part_volume(model, q)
                inv = K.inverse(tq)
                for p in self.model.bbox:
                    plo, phi = self.model.bbox[p]
                    cp = K.apply(own_w[p], tuple((a + b) / 2 for a, b in zip(plo, phi)))
                    if math.dist(cp, cq) > rq + math.dist(plo, phi) / 2 + near:
                        continue
                    self.obstacles.append({"part": p, "other": f"{name}:{q}", "own": sample_points(self.model, p, spacing),
                                           "own_vol": _part_volume(self.model, p), "inv": inv, "vol": vol,
                                           "wpts": wpts})

    def separation(self, st) -> list:
        """(v0.7 R11-B) Depth per obstacle pair at state `st` (metres, 0 when apart)."""
        from .collisions import _depth_in_part
        out = []
        for ob in self.obstacles:
            tf = K.compose(st["root"], st["m"][ob["part"]])
            to_other = K.compose(ob["inv"], tf)            # own part frame -> other part frame, once per pair
            d = max(_depth_in_part(ob["vol"], K.apply(to_other, q)) for q in ob["own"])
            ti = K.inverse(tf)
            d = max(d, max(_depth_in_part(ob["own_vol"], K.apply(ti, w)) for w in ob["wpts"]))
            out.append(max(0.0, d))
        return out

    def world(self, x):
        rl, rr, pr, tl = to_pose(x, self.floor)
        return self.model.world_transforms(rl, rr, pr, tl)

    def project(self, p):
        pc = K.apply(self.inv, p)
        r = project_camera_space(pc, self.k)
        if r is None:
            d = 1e-3
            return (self.k["cx"] + self.k["fx"] * pc[0] / d, self.k["cy"] - self.k["fy"] * pc[1] / d, -1.0)
        return r

    def landmarks_2d(self, x):
        w = self.world(x)
        return {n: self.project(K.apply(w[part], pt)) for n, (part, pt) in self.model.landmarks.items()}, w

    def extent(self, w):
        us, vs = [], []
        points = self.model.hull_points if self.solver.get("outline_geometry", "hull") != "bbox" \
            else self.model.box_corners
        for p in self.box_parts:
            for c in points(w, p):
                u, v, d = self.project(c)
                us.append(u)
                vs.append(v)
        return min(us), min(vs), max(us), max(vs)

    def foot_heights(self, w):
        return {s: min(c[2] for c in self.model.box_corners(w, f"{s}_shin")) for s in ("left", "right")}

    # -- fast evaluation: per-part camera-space points, reused for unchanged subtrees in the Jacobian
    def _setup_fast(self):
        m = self.model
        self._lm_by_part = {p: [] for p in PARTS}
        for i, (name, u, v, wt) in enumerate(self.kp):
            part, pt = m.landmarks[name]
            self._lm_by_part[part].append((i, pt))
        self._corners = {}
        for p in set(self.box_parts) | set(self.reach_parts) | {"left_shin", "right_shin"}:
            lo, hi = m.bbox[p]
            self._corners[p] = [(a, b, c) for a in (lo[0], hi[0]) for b in (lo[1], hi[1]) for c in (lo[2], hi[2])]
            if self.solver.get("outline_geometry", "hull") != "bbox":
                # (v0.7 R4-B) the part's real outline points; equal to the corners when the spec has none
                self._corners[p] = [tuple(c) for c in m.hull[p]]
        self._off = {p: K.compose(K.translation(m.offsets[p]), K.rotation(K.REST_LIMB_ON_TORSO)
                                  if p in K.LIMBS_ON_TORSO else K.IDENTITY) for p in PARTS if p != "torso"}
        self._rest_torso = K.rotation(K.REST_TORSO)
        self._kp_scale = [self.sigma * PROXY_TOLERANCE.get(name, 1.0) for name, *_ in self.kp]
        self._sqw = [math.sqrt(wt) for *_, wt in self.kp]

    def _part_m(self, x, p, m):
        if p in HINGES:
            r = K.rot_x(math.radians(x[INDEX[f"{p}.x"]]))
        else:
            r = K.euler_xyz((x[INDEX[f"{p}.x"]], x[INDEX[f"{p}.y"]], x[INDEX[f"{p}.z"]]))
        if p == "torso":
            m[p] = K.compose(K.compose(K.translation((0.0, 0.0, x[3])), self._rest_torso), (r, (0.0, 0.0, 0.0)))
        else:
            m[p] = K.compose(K.compose(m[K.PARENT[p]], self._off[p]), (r, (0.0, 0.0, 0.0)))

    def _proj(self, pc):
        d = -pc[2]
        k = self.k
        if d <= 1e-9:
            d = 1e-3
            return (k["cx"] + k["fx"] * pc[0] / d, k["cy"] - k["fy"] * pc[1] / d, -1.0)
        return (k["cx"] + k["fx"] * pc[0] / d, k["cy"] - k["fy"] * pc[1] / d, d)

    def _state(self, x, base=None, changed=None):
        if not hasattr(self, "_off"):
            self._setup_fast()
        if base is None:
            changed = set(PARTS)
            root_changed = True
            m = {}
        else:
            root_changed = "root" in changed
            m = dict(base["m"])
        for p in PARTS:
            if p in changed:
                self._part_m(x, p, m)
        if root_changed or base is None:
            root = K.compose(K.translation((x[0], x[1], self.floor)), K.rotation(K.rot_z(math.radians(x[2]))))
            cam_root = K.compose(self.inv, root)
            redo = set(PARTS)
        else:
            root, cam_root = base["root"], base["cam_root"]
            redo = changed
        pts = dict(base["pts"]) if base is not None else {}
        for p in redo:
            cm = K.compose(cam_root, m[p])
            lms = [(i, self._proj(K.apply(cm, pt))) for i, pt in self._lm_by_part[p]]
            cs = self._corners.get(p)
            c2d, cz = None, None
            if cs:
                cc = [K.apply(cm, c) for c in cs]
                c2d = [self._proj(c) for c in cc] if p in self.box_parts or p in self.reach_parts else None
                if p in ("left_shin", "right_shin"):
                    wm = K.compose(root, m[p])
                    cz = min(K.apply(wm, c)[2] for c in cs)
            pts[p] = (lms, c2d, cz)
        st = {"m": m, "root": root, "cam_root": cam_root, "pts": pts}
        if self._selfc:
            st["self"] = self._self_depths(m, None if base is None else base["self"], changed)
        if self._armv or self._hang or self._palm:
            st["arms"] = self._arm_costs(x, st, None if base is None else base["arms"], changed)
        return st

    def _assemble(self, x, st, parts=False):
        res = {"kp": [], "bbox": [], "contact": [], "plausibility": [], "temporal": [], "prior": []}
        proj = [None] * len(self.kp)
        for p in PARTS:
            for i, uv in st["pts"][p][0]:
                proj[i] = uv
        kres = res["kp"]
        for i, (name, u, v, wt) in enumerate(self.kp):
            pu, pv, _ = proj[i]
            s = self._kp_scale[i]
            if i in self._edge:                       # (v0.7 R10) on or beyond a truncated image edge
                edge, af = self._edge[i]
                mg = self.solver.get("clamp_margin_px", 8.0)
                sq = self._sqw[i]
                if edge in ("bottom", "top"):
                    across = min(0.0, pv - (v - mg)) if edge == "bottom" else max(0.0, pv - (v + mg))
                    along = pu - u
                else:
                    across = min(0.0, pu - (u - mg)) if edge == "right" else max(0.0, pu - (u + mg))
                    along = pv - v
                kres.append(along / s * sq * math.sqrt(af))
                kres.append(across / s * sq)
                continue
            du, dv = (pu - u) / s, (pv - v) / s
            f = _rho(math.hypot(du, dv), self.loss, self.kloss) * self._sqw[i]
            kres.append(du * f)
            kres.append(dv * f)
        if self.box and self.box_edges and self.solver["bbox_weight"] > 0 and self.box_parts:
            us = [c[0] for p in self.box_parts for c in st["pts"][p][1]]
            vs = [c[1] for p in self.box_parts for c in st["pts"][p][1]]
            ext = (min(us), min(vs), max(us), max(vs))
            sb = self.sigma * 2.5
            sq = math.sqrt(self.solver["bbox_weight"])
            for i, edge in enumerate(("left", "top", "right", "bottom")):
                if edge in self.box_edges:
                    e = (ext[i] - self.box[i]) / sb
                    res["bbox"].append(e * _rho(abs(e), "huber", self.kloss) * sq)
        if self.box and self.reach_edges and self.solver["bbox_weight"] > 0:
            us = [c[0] for p in self.reach_parts for c in st["pts"][p][1]]
            vs = [c[1] for p in self.reach_parts for c in st["pts"][p][1]]
            sb = self.sigma * 2.5
            sq = math.sqrt(self.solver["bbox_weight"] * self.solver.get("truncation_reach_weight", 1.0))
            short = {"left": min(us) - self.box[0], "top": min(vs) - self.box[1],
                     "right": self.box[2] - max(us), "bottom": self.box[3] - max(vs)}
            for edge in self.reach_edges:
                e = max(0.0, short[edge]) / sb       # > 0 only while the body stops short of the edge
                res["bbox"].append(e * _rho(e, "huber", self.kloss) * sq)
        cw = math.sqrt(self.solver["contact_weight"])
        sc = self.solver["contact_sigma_m"]
        feet = {"left": st["pts"]["left_shin"][2], "right": st["pts"]["right_shin"][2]}
        low = min(feet.values())
        types = set(self.contacts)
        if self.posture in ("standing", "walking") and not types:
            types = {"feet_floor"} if self.posture == "standing" else {"lowest_foot_floor"}
        if "feet_floor" in types:
            res["contact"] += [(feet["left"] - self.floor) / sc * cw, (feet["right"] - self.floor) / sc * cw]
        elif {"left_foot_floor", "right_foot_floor"} & types:
            for side in ("left", "right"):
                if f"{side}_foot_floor" in types:
                    res["contact"].append((feet[side] - self.floor) / sc * cw)
        elif "lowest_foot_floor" in types:
            res["contact"].append((low - self.floor) / sc * cw)
        if ("pelvis_seat" in types or self.posture == "seated") and self.seat:
            res["contact"].append((x[3] - self.thigh_half - self.seat["height"]) / sc * cw)
        res["contact"].append(max(0.0, self.floor - low) / sc * cw * 3.0)          # never below the floor
        for side, at in self._planted.items():  # (v0.8 R4C)
            part, pt = self.model.landmarks[f"{side}_ankle"]
            q, sd = K.apply(K.compose(st["root"], st["m"][part]), pt), self._planted_sd
            res["contact"] += [(q[0] - at[0]) / sd[1] * at[2] * cw, (q[1] - at[1]) / sd[1] * at[2] * cw]
            if at[3]:
                res["contact"].append(max(0.0, feet[side] - self.floor) / sd[0] * cw)
        if self.seat and self.seat.get("location") is not None:
            sl = self.seat["location"]
            ss = self.solver.get("seat_location_sigma_m", 0.08)
            res["contact"] += [(x[0] - sl[0]) / ss * cw, (x[1] - sl[1]) / ss * cw]
        if self.seat and self.seat.get("orientation_deg") is not None:
            d = ((x[2] - self.seat["orientation_deg"] + 180) % 360) - 180
            res["contact"].append(d / 20.0 * cw)
        for name, target, sig in self.point_contacts:
            part, pt = self.model.landmarks[name]
            wp = K.apply(K.compose(st["root"], st["m"][part]), pt)
            res["contact"] += [(wp[i] - target[i]) / sig * cw for i in range(3)]
        for sc in self.surface_contacts:
            res["contact"] += self._surface_residuals(sc, K.compose(st["root"], st["m"][sc["part"]]), cw)
        if self.comfort:
            clo, chi, cwt, csig, twt = self.comfort[:5]
            scope = self.comfort[5] if len(self.comfort) > 5 else None
            if cwt > 0:
                sq = math.sqrt(cwt)
                for i in (range(4, N) if scope is None else scope):
                    v = x[i]
                    res["plausibility"].append((min(0.0, v - clo[i]) + max(0.0, v - chi[i])) / csig * sq)
            if twt > 0:
                tw = x[INDEX["torso.y"]] + x[INDEX["head.y"]]
                res["plausibility"].append(max(0.0, abs(tw) - 70.0) / csig * math.sqrt(twt))
        if self.obstacles:                      # (v0.7 R11-B) other characters' parts
            o = self._obst
            res["plausibility"] += [max(0.0, d - o["tol"]) * o["k"] for d in self.separation(st)]
        if self._selfc:                         # (v0.8 R2-C) the character's own parts
            res["plausibility"] += self._self_residuals(st["self"])
        if self._armv or self._hang or self._palm:            # (v0.8 R3A) arm visibility and hanging arms
            res["plausibility"] += st["arms"]["left"] + st["arms"]["right"]
        if self._upright:                       # (v0.8 R3B) single frames
            r = K.compose(st["root"], st["m"]["torso"])[0]
            res["plausibility"] += [r[1] / self._upright, r[4] / self._upright]
        if self._heading:                       # (v0.8 R3B) direction of the torso
            res["plausibility"].append(self._heading_residual(st))
        return res

    @staticmethod
    def _surface_residuals(sc, tf, cw):
        """(v0.7 R10) along / across / up outside the tolerance box (lowest proxy point along `up`), and the
        deepest point of the part inside the object's box (0 when outside), each / sigma."""
        o, ax = sc["origin"], sc["axes"]
        best = None
        for q in sc["points"]:
            p = K.apply(tf, q)
            d = (p[0] - o[0], p[1] - o[1], p[2] - o[2])
            c = [d[0] * a[0] + d[1] * a[1] + d[2] * a[2] for a in ax]
            if best is None or c[2] < best[2]:
                best = c
        out = []
        for k, (lo, hi) in enumerate(sc["bounds"]):
            out.append((min(0.0, best[k] - lo) + max(0.0, best[k] - hi)) / sc["sigma"] * cw)
        depth = 0.0
        sol = sc["solid"]
        if sol:
            c0, sa, h = sol["centre"], sol["axes"], sol["half"]
            for q in sc["hull"]:
                p = K.apply(tf, q)
                d = (p[0] - c0[0], p[1] - c0[1], p[2] - c0[2])
                dep = min(h[i] - abs(d[0] * sa[i][0] + d[1] * sa[i][1] + d[2] * sa[i][2]) for i in range(3))
                depth = max(depth, dep)
        out.append(depth / min(sc["sigma"], 0.005) * cw)
        return out

    def residuals(self, x, parts=False, dense_only=False):
        res = self._assemble(x, self._state(x))
        if not dense_only:
            for k, (i, t, c) in enumerate(self.diag_terms()):
                res["temporal" if k < len(self._temporal_idx) else "prior"].append(c * (x[i] - t))
        if parts:
            return res
        return res["kp"] + res["bbox"] + res["contact"] + res["plausibility"] + res["temporal"] + res["prior"]

    def dense(self, x):
        st = self._state(x)
        self._last = (list(x), st)
        r = self._assemble(x, st)
        return r["kp"] + r["bbox"] + r["contact"] + r["plausibility"]

    def data_cost(self, x) -> float:
        """Observation terms only (keypoints, extent, contacts): comparable between priors."""
        r = self._assemble(x, self._state(x))
        return 0.5 * sum(v * v for v in r["kp"] + r["bbox"] + r["contact"])

    def jac(self, x, rd, free, lo, hi):
        """Forward-difference Jacobian; a limb parameter re-evaluates only its own subtree."""
        if getattr(self, "_last", None) is not None and self._last[0] == list(x):
            base = self._last[1]
        else:
            base = self._state(x)
        cols = []
        for i in free:
            h = STEP[i]
            xs = list(x)
            if xs[i] + h > hi[i]:
                h = -h
            xs[i] += h
            changed = AFFECTS[i]
            st = self._state(xs, base, changed)
            r = self._assemble(xs, st)
            ri = r["kp"] + r["bbox"] + r["contact"] + r["plausibility"]
            cols.append([(a - b) / h for a, b in zip(ri, rd)])
        return cols

    def diag_terms(self):
        if self._diag is not None:
            return self._diag
        out = []
        self._temporal_idx = set()
        if self.temporal is not None and self.tw > 0:
            t = math.sqrt(self.tw)
            for i, b in enumerate(self.temporal):
                out.append((i, b, t / self.tscale(i)))
                self._temporal_idx.add(i)
        if self.prior_terms is not None:
            out += list(self.prior_terms)
        elif self.prior is not None:
            pw = math.sqrt(self.solver["pose_prior_weight"])
            for i in range(4, N):
                out.append((i, self.prior[i], pw / PRIOR_SCALE[i]))
            if self.posture == "seated" and not self.seat:
                out.append((3, self.prior[3], pw / 0.15))
        self._diag = out
        return out

    def tscale(self, i):
        over = getattr(self, "tscale_over", None)
        if over and i in over:
            return over[i]
        if i < 2 or i == 3:
            return self.solver["temporal_root_sigma_m"]
        return self.solver["temporal_angle_sigma_deg"]

    @property
    def observed_kp(self):
        """(v0.7 R10) the ordinary keypoints (without the half-plane edge keypoints)."""
        return [k for i, k in enumerate(self.kp) if i not in self._edge]

    def solve(self, x0, lo, hi, *, max_iter, free=None):
        lo, hi = list(lo), list(hi)
        for i, v in self.fixed.items():
            lo[i] = hi[i] = v
        free = [i for i in (range(N) if free is None else free) if lo[i] < hi[i]]
        return lm(self.dense, x0, lo, hi, free=free, max_iter=max_iter, tol=self.solver["tolerance"],
                  diag=self.diag_terms(), jac=self.jac)

    def diagnostics(self, x) -> dict:
        lm2d, w = self.landmarks_2d(x)
        errs = []
        for name, u, v, wt in self.observed_kp:
            pu, pv, d = lm2d[name]
            errs.append((name, math.hypot(pu - u, pv - v), wt))
        feet = self.foot_heights(w)
        parts = self.residuals(x, parts=True)
        out = {"keypoints_used": len(errs),
               "reprojection_px": {"weighted_mean": round(sum(e * wt for _, e, wt in errs) / max(sum(wt for *_, wt in errs), 1e-9), 2)
                                   if errs else None,
                                   "median": round(sorted(e for _, e, _ in errs)[len(errs) // 2], 2) if errs else None,
                                   "max": round(max(e for _, e, _ in errs), 2) if errs else None,
                                   "per_keypoint": {n: round(e, 1) for n, e, _ in errs}},
               "reprojection_rel_box": round(sum(e * wt for _, e, wt in errs) / max(sum(wt for *_, wt in errs), 1e-9)
                                             / (self.sigma / self.solver["pixel_sigma_fraction"]), 4) if errs else None,
               "foot_z": {k: round(v - self.floor, 4) for k, v in feet.items()},
               "penetration_m": round(max(0.0, self.floor - min(feet.values())), 4),
               "cost_terms": {k: round(0.5 * sum(v * v for v in r), 4) for k, r in parts.items()}}
        if self.box:
            out["model_extent_px"] = [round(v, 1) for v in self.extent(w)]
        return out


# ---------------------------------------------------------------- initialisation

def initial_root(model: K.Model, cam, raster, keypoints: dict, box, *, floor_z: float, posture: str,
                 bottom_visible: bool):
    """Rough root (x, y) on the floor and the method used. Feet visible: ray through the box bottom centre onto the
    floor. Otherwise: depth from the least foreshortened observed body segment of known model length."""
    from .projection import intersect_plane_z, ray
    k = intrinsics(cam, raster)
    cu = (box[0] + box[2]) / 2
    if bottom_visible and posture in ("standing", "walking"):
        o, d = ray(cam, raster, cu, box[3], k)
        p = intersect_plane_z(o, d, floor_z)
        if p is not None:
            return (p[0], p[1]), "box bottom on the floor plane"
    rest = model.landmarks_world(model.world_transforms((0, 0, 0), (0, 0, 0), {}))

    def seg(a, b):
        return math.dist(rest[a], rest[b])
    pairs = [(("left_shoulder", "right_shoulder"), None), (("left_shoulder", "left_elbow"), None),
             (("right_shoulder", "right_elbow"), None), (("left_hip", "left_knee"), None),
             (("right_hip", "right_knee"), None), (("nose", "left_shoulder"), None), (("nose", "right_shoulder"), None),
             (("left_shoulder", "left_hip"), None), (("right_shoulder", "right_hip"), None)]
    depths = []
    for (a, b), _ in pairs:
        if a in keypoints and b in keypoints and keypoints[a][2] > 0 and keypoints[b][2] > 0:
            lp = math.hypot(keypoints[a][0] - keypoints[b][0], keypoints[a][1] - keypoints[b][1])
            if lp > 4:
                depths.append(k["fx"] * seg(a, b) / lp)
    if depths:
        depth, how = min(depths), "depth from observed segment lengths (least foreshortened)"
    else:
        h = max(box[3] - box[1], 1.0)
        depth, how = k["fy"] * (1.7 if posture != "seated" else 1.3) / h, "depth from box height (assumed body height)"
    o, d = ray(cam, raster, cu, (box[1] + box[3]) / 2, k)
    p = [o[i] + d[i] * depth for i in range(3)]
    return (p[0], p[1]), how


def camera_yaw(cam) -> float:
    """Heading of the camera's view direction (deg): a character with root yaw = this faces the camera."""
    r = K.euler_xyz(cam.rotation_deg)
    f = K.mat3_vec(r, (0.0, 0.0, -1.0))
    return math.degrees(math.atan2(-f[0], f[1]))


def facing_yaws(cam, keypoints: dict, facing: str | None = None) -> list:
    """Yaw hypotheses (deg), most likely first. Shoulder order in the image decides front vs back only when both
    shoulders are detected; otherwise all four headings are tried."""
    base = camera_yaw(cam)
    toward, away, left, right = base, base + 180.0, base - 90.0, base + 90.0
    named = {"toward_camera": toward, "away_from_camera": away, "left": left, "right": right}
    if facing in named:
        return [named[facing]]
    ls, rs = keypoints.get("left_shoulder"), keypoints.get("right_shoulder")
    if ls and rs and ls[2] > 0 and rs[2] > 0:
        first = [toward, away] if ls[0] > rs[0] else [away, toward]
        return first + [left, right]
    return [toward, away, left, right]


class Timer:
    def __init__(self):
        self.t = time.perf_counter()

    def __call__(self):
        return round(time.perf_counter() - self.t, 4)
