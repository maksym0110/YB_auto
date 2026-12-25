"""(v0.7 R12-A) Head orientation track: the head's rotation relative to the torso, fitted on its own after the body.

Why (R11 report §10.1, R12 report §3): inside the whole-body fit the face points are weak (weight face_weight x the
detection weight, pixel sigma scaled by the whole body and widened 1.5-1.8x) and between key frames every angle is
pulled to the straight line between its key-frame values with a sigma that widens only for changes above
`temporal_motion_deadband_deg` (24 deg). A nod or a turn of 5-20 deg therefore never opened the temporal term, and
the head followed the key frames: amplitude 13-40 % of the detected motion.

This stage keeps the body as solved and refits only the three head angles:
1. per frame (`measure`): the face landmarks (nose, eyes, ears) against a face template rigidly attached to the
   head, with a pixel sigma proportional to the PROJECTED HEAD SIZE (not the body), each point weighted by its
   detection weight; a weak pull to the body solution's head angles; joint limits as bounds; two starts (the body
   solution and the previous measurement), the lower cost wins. Result: angles, their local standard deviations
   and the number of points used.
2. over the span (`smooth_track`): per axis, a non-causal robust smoother. Minimises
       sum_f  m_f * rho((h_f - meas_f) / sd_f)  +  sum_f rho((h_{f-1} - 2 h_f + h_{f+1}) / accel_sigma)
       +  sum_f  (h_f - body_f)^2 / prior_sigma^2
   (rho = Huber, by iteratively reweighted least squares on a banded system). The acceleration penalty with a
   Huber knee lets a fast turn through as a kink instead of spreading it (a squared penalty would), and being
   non-causal it adds no delay. Frames without face evidence follow their neighbours and the body solution.
3. status per frame: `measured` (nose and both eyes used), `estimated` (at least `head_min_points` points),
   `assumed` (fewer: the angles come from the neighbours / the body solution). No gaze is inferred: the head's
   orientation only.

The face template (`head_landmark_model`):
  "anthropometric" (default of the stage): nose tip, pupils and ear points at approximate adult offsets from the
      centre of the head (metres for a 1.70 m figure, scaled with the figure). Approximations, not measurements.
      The L2 head sphere is larger than a real head (r = 0.129 m), so these points lie inside the sphere: they are
      observation proxies only; the L2 mesh, its eye band and chest band are not changed.
  "l2": the model's own sphere proxies (kinematics.Model.landmarks), whose nose lies only 0.1 r in front of the
      eyes (a real nose tip about 2 cm), so a yaw or pitch moves the image nose-eye offset about half as much.
Stdlib only."""
from __future__ import annotations

import math

from . import kinematics as K
from . import posefit as PF

FACE = ("nose", "left_eye", "right_eye", "left_ear", "right_ear")
L2_HEAD_RADIUS = 0.128689                      # the L2 head radius at the spec's reference size (m)
ANTHROPOMETRIC = {                             # (x = the figure's left, y = up, z = front) from the head centre, m
    "nose": (0.0, -0.025, 0.105),
    "left_eye": (0.031, 0.015, 0.085), "right_eye": (-0.031, 0.015, 0.085),
    "left_ear": (0.072, -0.010, -0.010), "right_ear": (-0.072, -0.010, -0.010),
}
HEAD_IDX = [PF.INDEX["head.x"], PF.INDEX["head.y"], PF.INDEX["head.z"]]


def template(model: K.Model, kind: str) -> dict:
    if kind == "l2":
        return {n: model.landmarks[n][1] for n in FACE}
    if kind != "anthropometric":
        raise ValueError(f"unknown head_landmark_model {kind!r}")
    s = model.head_radius / L2_HEAD_RADIUS
    return {n: tuple(s * c for c in p) for n, p in ANTHROPOMETRIC.items()}


class HeadFrame:
    """One frame: residuals of the face landmarks as a function of the three head angles (the body fixed)."""

    def __init__(self, prob, x_body, face_obs: dict, tpl: dict, *, sigma_fraction: float, prior_sigma: float,
                 loss_scale: float, position_free: bool = True):
        self.prob, self.x = prob, list(x_body)
        self.position_free = position_free
        self.obs = [(n, u, v, w) for n, (u, v, w) in face_obs.items() if w > 0 and n in tpl]
        self.tpl = tpl
        self.prior = [x_body[i] for i in HEAD_IDX]
        self.prior_sigma, self.k = prior_sigma, loss_scale
        w = prob.world(self.x)
        c = K.apply(w["head"], (0.0, 0.0, 0.0))
        u0, v0, d0 = prob.project(c)
        u1, v1, _ = prob.project((c[0], c[1], c[2] + prob.model.head_radius))
        self.head_px = math.hypot(u1 - u0, v1 - v0) if d0 > 0 else None
        self.sigma = max(2.0, sigma_fraction * (self.head_px or 50.0))

    def points(self, h):
        x = list(self.x)
        for i, a in zip(HEAD_IDX, h):
            x[i] = a
        w = self.prob.world(x)
        return {n: self.prob.project(K.apply(w["head"], p)) for n, p in self.tpl.items()}

    def offset(self, pts):
        """(position_free) The weighted mean image offset between the observed and the projected face points: the
        L2 head centre comes from the body (neck and torso) and is not exactly where her head is, so a common shift
        of all face points says where the head is, not how it is turned; it is removed before the rotation is fitted
        (closed-form elimination of a per-frame 2D translation)."""
        if not self.position_free or len(self.obs) < 3:
            return 0.0, 0.0
        sw = sum(wt for *_, wt in self.obs)
        return (sum(wt * (pts[n][0] - u) for n, u, v, wt in self.obs) / sw,
                sum(wt * (pts[n][1] - v) for n, u, v, wt in self.obs) / sw)

    def residuals(self, h):
        pts = self.points(h)
        ou, ov = self.offset(pts)
        out = []
        for n, u, v, wt in self.obs:
            pu, pv, _ = pts[n]
            du, dv = (pu - ou - u) / self.sigma, (pv - ov - v) / self.sigma
            f = PF._rho(math.hypot(du, dv), "huber", self.k) * math.sqrt(wt)
            out += [du * f, dv * f]
        return out

    def errors_px(self, h) -> dict:
        """Face point errors after the common offset is removed (the shape fit); `offset_px` = that offset."""
        pts = self.points(h)
        ou, ov = self.offset(pts)
        return {n: round(math.hypot(pts[n][0] - ou - u, pts[n][1] - ov - v), 2) for n, u, v, _ in self.obs}


def measure(prob, x_body, face_obs, bounds, tpl, *, sigma_fraction=0.10, prior_sigma=40.0, loss_scale=1.5,
            starts=(), position_free=True) -> dict | None:
    """Per-frame head measurement; None without face points. `starts` = extra initial head angles."""
    hf = HeadFrame(prob, x_body, face_obs, tpl, sigma_fraction=sigma_fraction, prior_sigma=prior_sigma,
                   loss_scale=loss_scale, position_free=position_free)
    if not hf.obs:
        return None
    lo, hi = list(bounds[0]), list(bounds[1])
    diag = [(j, hf.prior[j], 1.0 / prior_sigma) for j in range(3)]
    best = None
    for s in [hf.prior] + [list(s) for s in starts if s is not None]:
        r = PF.lm(hf.residuals, list(s), lo, hi, max_iter=30, diag=diag)
        if best is None or r["cost"] < best["cost"] - 1e-9:
            best = r
    sd = [None, None, None]
    inv = PF._invert(best["hessian"]) if best.get("hessian") else None
    if inv is not None:
        sd = [math.sqrt(max(inv[j][j], 1e-12)) for j in range(3)]
    names = {n for n, *_ in hf.obs}
    ou, ov = hf.offset(hf.points(best["x"]))
    return {"h": list(best["x"]), "sd": sd, "offset_px": [round(ou, 1), round(ov, 1)], "cost": best["cost"], "points": sorted(names), "n": len(names),
            "head_px": round(hf.head_px, 1) if hf.head_px else None, "sigma_px": round(hf.sigma, 2),
            "errors_px": hf.errors_px(best["x"]), "full": {"nose", "left_eye", "right_eye"} <= names}


def _band_solve(diag, off1, off2, rhs):
    """Symmetric positive definite pentadiagonal system (bandwidth 2): LDL^T without pivoting."""
    n = len(diag)
    a0, a1, a2 = list(diag), list(off1) + [0.0], list(off2) + [0.0, 0.0]
    d = [0.0] * n
    l1 = [0.0] * n                               # L[i+1][i]
    l2 = [0.0] * n                               # L[i+2][i]
    for i in range(n):
        di = a0[i] - (l1[i - 1] ** 2 * d[i - 1] if i >= 1 else 0.0) - (l2[i - 2] ** 2 * d[i - 2] if i >= 2 else 0.0)
        d[i] = di if abs(di) > 1e-15 else 1e-15
        if i + 1 < n:
            v = a1[i] - (l2[i - 1] * l1[i - 1] * d[i - 1] if i >= 1 else 0.0)
            l1[i] = v / d[i]
        if i + 2 < n:
            l2[i] = a2[i] / d[i]
    y = list(rhs)
    for i in range(n):
        if i >= 1:
            y[i] -= l1[i - 1] * y[i - 1]
        if i >= 2:
            y[i] -= l2[i - 2] * y[i - 2]
    z = [y[i] / d[i] for i in range(n)]
    for i in range(n - 1, -1, -1):
        if i + 1 < n:
            z[i] -= l1[i] * z[i + 1]
        if i + 2 < n:
            z[i] -= l2[i] * z[i + 2]
    return z


def _running_median(meas, body, half=2):
    """Start values of the smoother: the median of the measurements within +-half frames (body value where there is
    none), so that a single wrong measurement cannot anchor the robust iterations."""
    out = []
    for i in range(len(body)):
        vs = sorted(m[0] for m in meas[max(0, i - half):i + half + 1] if m)
        out.append(vs[len(vs) // 2] if vs else body[i])
    return out


def smooth_track(meas, body, *, accel_sigma=3.0, prior_sigma=40.0, knee=1.5, iterations=8, measure_loss="huber",
                 measure_knee=None):
    """One axis. meas = [(value, sd) or None] per frame (consecutive frames), body = [value]. Returns the values.

    Minimises sum m_f rho_m((h_f - meas_f) / sd_f) + sum rho_a(accel_f / accel_sigma) + sum ((h_f - body_f) /
    prior_sigma)^2 by iteratively reweighted least squares on the banded system. rho_a = Huber with `knee`;
    rho_m = Huber or Cauchy (redescending) with `measure_knee` (default `knee`). With "cauchy" a measurement far from
    its neighbours (an isolated outlier) loses its weight, while a turn that the following frames confirm is kept;
    the iterations start from a running median of the measurements."""
    n = len(body)
    if n == 0:
        return []
    mk = knee if measure_knee is None else measure_knee
    if measure_loss == "cauchy":
        h = _running_median(meas, body)
    else:
        h = [m[0] if m else b for m, b in zip(meas, body)]
    if n == 1:
        return [meas[0][0]] if meas[0] else list(body)
    for _ in range(iterations):
        dg, o1, o2, rhs = [0.0] * n, [0.0] * (n - 1), [0.0] * (n - 2), [0.0] * n
        for i in range(n):
            wp = 1.0 / prior_sigma ** 2
            dg[i] += wp
            rhs[i] += wp * body[i]
            if meas[i]:
                v, sd = meas[i]
                e = abs(h[i] - v) / sd
                if measure_loss == "cauchy":
                    w = 1.0 / (1.0 + (e / mk) ** 2) / sd ** 2
                else:
                    w = (1.0 if e <= mk else mk / e) / sd ** 2
                dg[i] += w
                rhs[i] += w * v
        for i in range(1, n - 1):                    # acceleration term on (i-1, i, i+1): coefficients (1, -2, 1)
            a = (h[i - 1] - 2 * h[i] + h[i + 1]) / accel_sigma
            w = (1.0 if abs(a) <= knee else knee / abs(a)) / accel_sigma ** 2
            c = (1.0, -2.0, 1.0)
            idx = (i - 1, i, i + 1)
            for p in range(3):
                for q in range(p, 3):
                    r, s_ = idx[p], idx[q]
                    val = w * c[p] * c[q]
                    if r == s_:
                        dg[r] += val
                    elif s_ - r == 1:
                        o1[r] += val
                    else:
                        o2[r] += val
        new = _band_solve(dg, o1, o2, rhs)
        done = max(abs(a - b) for a, b in zip(new, h)) < 1e-4
        h = new
        if done:
            break
    return h


def track(cs, sol, span, inputs) -> dict:
    """Apply the head track to a CharacterSolver's solution over `span` (in place). Returns the summary doc."""
    s = cs.solver
    tpl = template(cs.model, s.get("head_landmark_model", "anthropometric"))
    min_pts = int(s.get("head_min_points", 2))
    per, prev = {}, None
    hb = ([cs.lo[i] for i in HEAD_IDX], [cs.hi[i] for i in HEAD_IDX])
    frames = [f for f in span if f in sol]
    for f in frames:
        inp = inputs.get(f)
        x = sol[f]["x"]
        if not inp or not inp.get("kps"):
            per[f] = None
            continue
        face = {n: (v[0], v[1], v[2]) for n, v in inp["kps"].items() if n in FACE}
        # undo the body fit's face_weight: here the face points are the only evidence
        fw = float(s.get("face_weight", 0.5)) or 1.0
        face = {n: (u, v, min(1.0, w / fw)) for n, (u, v, w) in face.items()}
        if len([1 for *_, w in face.values() if w > 0]) < min_pts:
            per[f] = None
            continue
        prob = cs.problem(f, inp)
        m = measure(prob, x, face, hb, tpl, sigma_fraction=float(s.get("head_sigma_fraction", 0.10)),
                    prior_sigma=float(s.get("head_prior_sigma_deg", 40.0)), loss_scale=float(s.get("loss_scale", 1.5)),
                    starts=[prev], position_free=bool(s.get("head_position_free", True)))
        if m and m["n"] >= min_pts:
            per[f] = m
            prev = m["h"]
        else:
            per[f] = None
    body = {f: [sol[f]["x"][i] for i in HEAD_IDX] for f in frames}
    out = {f: list(body[f]) for f in frames}
    sd_floor = float(s.get("head_measure_sd_floor_deg", 1.0))
    for a in range(3):
        meas = []
        for f in frames:
            m = per.get(f)
            if m:
                sd = m["sd"][a] if m["sd"][a] is not None else 10.0
                meas.append((m["h"][a], max(sd_floor, sd)))
            else:
                meas.append(None)
        vals = smooth_track(meas, [body[f][a] for f in frames], accel_sigma=float(s.get("head_accel_sigma_deg", 4.0)),
                            prior_sigma=float(s.get("head_prior_sigma_deg", 40.0)),
                            knee=float(s.get("head_huber", 0.5)), iterations=int(s.get("head_iterations", 8)),
                            measure_loss=s.get("head_measure_loss", "huber"),
                            measure_knee=s.get("head_measure_knee"))
        lo, hi = hb[0][a], hb[1][a]
        for f, v in zip(frames, vals):
            out[f][a] = min(max(v, lo), hi)
    status = {}
    for f in frames:
        m = per.get(f)
        st = "measured" if m and m["full"] else ("estimated" if m else "assumed")
        status[st] = status.get(st, 0) + 1
        x = list(sol[f]["x"])
        for i, v in zip(HEAD_IDX, out[f]):
            x[i] = v
        sol[f]["x"] = x
        sol[f]["head"] = {"status": st, "measured_deg": [round(v, 2) for v in m["h"]] if m else None,
                          "sd_deg": [round(v, 2) if v is not None else None for v in m["sd"]] if m else None,
                          "points": m["points"] if m else [], "body_deg": [round(v, 2) for v in body[f]],
                          "final_deg": [round(v, 2) for v in out[f]]}
    errs = [e for f in frames if per.get(f) for e in per[f]["errors_px"].values()]
    errs.sort()
    return {"rule": "head angles refitted after the body: face landmarks against a head-fixed face template "
                    "(per-frame measurement), then a robust non-causal smoother per axis ("
                    f"{s.get('head_measure_loss', 'huber').capitalize()} on the measurement, Huber on the acceleration); "
                    "frames without face evidence follow the neighbours and the body",
            "template": s.get("head_landmark_model", "anthropometric"), "frames": len(frames), "status": status,
            "measurement_error_px_median": errs[len(errs) // 2] if errs else None}
