"""Staged reconstruction solver (v0.5): v0.4 observations + constraints -> per-frame 3D poses and a camera track.

Pure function of its inputs (no files, no Blender, no vision inference):
    solve(observations, constraints, spec, raster=..., masks=...) -> result
Stages (docs/RECONSTRUCTION_SPEC.md §6):
     1 validate observations           6 refine roots (neighbour-averaged temporal targets)
     2 select tracks (constraints)     7 refine silhouettes (occlusion-aware IoU, pattern search on the root)
     3 initialise camera/environment   8 densify to every frame, temporal + contact constraints, smoothing, foot slide
     4 initialise characters           9 validate motion (limits, flips, swaps, speed, penetration)
     5 fit reliable 2D landmarks      10 (caller) generate the scene plan
Coarse-to-fine: key frames every `key_interval` observed frames, then interpolation and per-frame refinement.
"""
from __future__ import annotations

import copy
import math
import os
import time

from . import armevidence as AE
from . import elbowstart as ES
from . import kinematics as K
from . import observations as obs
from . import posefit as PF
from . import headtrack as HT
from . import bodycontact as BC
from . import heading as HD
from . import headpose as HP
from . import landmarkmap as LMAP
from . import walkground as WG
from . import selfcollision as SC
from . import poseprior as PP
from . import reconfacing as FC
from . import reconplace as PL
from . import reconreliab as RL
from . import silhouette as SIL
from .basemodel import PARTS
from .projection import Camera, Raster, intrinsics, project, ray
from .reconcamera import base_camera, camera_track
from .reconschema import CONFIRMED_STATUSES, HINGES

NEAR_FRAMES = 2            # v0.6: a part seen this close in time is not "unobserved" for the posture prior
NEAR_FACTOR = 0.1
SOLVER_VERSION = "yb.recon-solver/5"           # v0.7 R4.1 (R4: /4; v0.6.1: /3 orientation basins, evidence cues; v0.6: /2)
LIMB_JOINTS = {"upper_arm": ("shoulder", "elbow", "wrist"), "thigh": ("hip", "knee", "ankle")}
LIMB_PARTS = frozenset(p for p in PARTS if p not in ("torso", "head"))
LIMB_FLIPS = (("left_upper_arm", "left_forearm"), ("right_upper_arm", "right_forearm"),
              ("left_thigh", "left_shin"), ("right_thigh", "right_shin"))


def peak_rss_mb():
    """Peak working set of this process in MB (Windows) or ru_maxrss elsewhere; None if unavailable."""
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                            ("PeakPagefileUsage", ctypes.c_size_t)]
            pmc = PMC()
            pmc.cb = ctypes.sizeof(PMC)
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
                return round(pmc.PeakWorkingSetSize / 2 ** 20, 1)
            return None
        import resource
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    except Exception:  # noqa: BLE001
        return None


class SolverError(Exception):
    pass


def _in(frames, f):
    return frames is None or frames[0] <= f <= frames[1]


def _unwrap(seq):
    out = []
    for v in seq:
        if out:
            while v - out[-1] > 180:
                v -= 360
            while v - out[-1] < -180:
                v += 360
        out.append(v)
    return out


def _r4(v):
    return None if v is None else round(v, 4)


def _lerp_x(xa, xb, u):
    xb = list(xb)
    while xb[2] - xa[2] > 180:
        xb[2] -= 360
    while xb[2] - xa[2] < -180:
        xb[2] += 360
    return [a + (b - a) * u for a, b in zip(xa, xb)]


class Stats:
    def __init__(self):
        self.fits = 0
        self.status = {}
        self.iterations = 0
        self.nfev = 0
        self.time = 0.0

    def add(self, r, t):
        self.fits += 1
        self.status[r["status"]] = self.status.get(r["status"], 0) + 1
        self.iterations += r["iterations"]
        self.nfev += r["nfev"]
        self.time += t

    def doc(self):
        return {"fits": self.fits, "status": self.status, "iterations": self.iterations,
                "function_evaluations": self.nfev, "seconds": round(self.time, 3),
                "convergence_rate": round(self.status.get("converged", 0) / self.fits, 4) if self.fits else None,
                "failure_rate": round(self.status.get("failed", 0) / self.fits, 4) if self.fits else None}


LEG_CHAINS = 2                             # (v0.8 R4A) other whole-shot chains tried for the depth of the legs
LEG_GAIN = 0.05                            # a run of another chain replaces the solved one when it is cheaper by this share
LEG_JOIN = 2.0                             # chains may be joined where legs and body differ by no more than this many sigma


class CharacterSolver:
    def __init__(self, sel: dict, ch: dict, track: dict, ctx: dict, *, posture: str | None = None):
        self.sel, self.ch, self.track, self.ctx = sel, ch, track, ctx
        self.solver = ctx["solver"]
        self.model = K.model_for(ctx["spec"], sel)
        if self.solver.get("landmark_mapping") == "detector":      # (v0.7 R4.1-D) experimental, not the default
            self.model.landmarks = K.detector_landmarks(self.model)
        if float(self.solver.get("shoulder_width_factor", 1.0)) != 1.0:     # (v0.7 R12-E) experimental
            self.model.landmarks = K.shoulder_landmarks(self.model, float(self.solver["shoulder_width_factor"]))
        self.leg_doc, self.walk, self.planted = None, {}, {}            # (v0.8 R4C) legs, way and standing feet from the walk (walkground.py)
        fps = ctx.get("fps") or 24.0
        known = (ctx.get("walk_ground") or {}).get("status") in ("consistent", "corrected")
        if self.solver.get("leg_mapping") and known:           # under a wrong tilt or floor short legs are no measurement (A27: 0 -> 45 questionable frames)
            self.leg_doc = WG.leg_shares(track, ctx["cameras"], ctx["raster"], self.model, fps)
            self.model.landmarks = WG.apply_legs(self.model.landmarks, self.model, self.leg_doc)
        # (v0.8 R2-A) where the detected joints are compared on L2: one mapping per track (landmarkmap.py)
        self.mapping_doc, self._mapping_mode = None, self.solver.get("subject_mapping", "off")
        self._spec_landmarks = self.model.landmarks
        if self._mapping_mode == "fixed":
            w = LMAP.anatomical_wrist_share(self.model)
            self.set_mapping({"version": LMAP.VERSION, "mode": "fixed", "wrist_share": round(w, 4), "shoulder_width": 1.0,
                              "status": "fixed", "reason": "anthropometric elbow - wrist length", "findings": []})
        # (v0.7 R4-D) `posture` = the posture selected from evidence for a character declared "unknown"
        self.posture = posture or ch["posture"]["value"]
        self.floor = ctx["floor_z"]
        if self.posture in ("standing", "walking") and self.solver.get("walk_motion"):
            self.walk = WG.path(track, ctx["cameras"], ctx["raster"], self.model, fps)
            if known:
                self.planted = WG.holds(WG.planted(track, ctx["cameras"], ctx["raster"], self.model, self.floor, self.walk, fps), fps)
        # seat height is a world z in the constraints; the solver works relative to the floor
        self.seat = None
        if ch.get("seat"):
            st = ch["seat"]
            self.seat = {"height": st["height"]["value"] - self.floor,
                         "location": st["location"]["value"] if st.get("location") else None,
                         "orientation_deg": st["orientation_deg"]["value"] if st.get("orientation_deg") else None}
        self.lo, self.hi = PF.bounds(ch["limits"], self.posture, self.model, self.seat)
        self.prior = PF.neutral(self.posture, self.model)
        if self.seat:
            lo_, hi_ = self.model.bbox["left_thigh"]
            self.prior[3] = self.seat["height"] + (hi_[2] - lo_[2]) / 2
        self.self_collision = bool(self.solver.get("self_collision"))      # (v0.8 R2-C)
        self.arms_on = False                                               # (v0.8 R3A) see _finish
        if self.self_collision:                          # a resting arm that is itself a penetration is no prior
            self.rest_abduction = SC.clear_rest_abduction(self.model)
            self._clear_rest(self.prior)
        self.truncation_added = {}
        if self.solver.get("edge_truncation"):            # (v0.7 R11-D) edges that cut the person, from the detection
            src = ctx["observations"]["source"]
            track, self.truncation_added = RL.derive_truncation(
                track, src["width"], src["height"],
                box_fraction=float(self.solver.get("edge_truncation_box_fraction", 0.02)),
                keypoint_px=float(self.solver.get("edge_truncation_keypoint_px", 6.0)))
            self.track = track
        self.rows = {r["frame"]: r for r in track["observations"] if _in(sel["frames"], r["frame"])}
        self.few_frames = bool(self.solver.get("single_frame_upright")) and sum(       # (v0.8 R3B-E) no motion to learn from
            1 for r in track["observations"] if not r["predicted"]) <= 2
        self.stats = Stats()
        self.frames: dict = {}            # source frame -> entry
        self.flags: list = []
        self.hypotheses: list = []
        self.yaw_gap_log: list = []          # (v0.6.1) _key_yaw_gap decisions
        self.yaw_relaxed: set = set()
        # ---- v0.6
        self.templates_on = bool(self.solver.get("posture_templates"))
        self.template = None
        self.template_fixed = bool(ch.get("template"))
        self.prior_sigma, self.pelvis = None, None
        if self.templates_on:
            self.set_template((ch.get("template") or {}).get("value") or PP.template_for(self.posture))
        self.reliab, self.reliab_doc = {}, None
        if self.solver.get("reliability"):
            self.reliab_doc = RL.assess_track(track, ctx["observations"], character=ch, posture=self.posture,
                                              occluder_boxes=ctx.get("occluder_boxes"),
                                              params={"cues": bool(self.solver.get("reliability_cues")),
                                                      "box_clamp": bool(self.solver.get("box_clamp_cue")),
                                                      "edge_flicker": bool(self.solver.get("edge_flicker")),
                                                      "edge_flicker_band": float(self.solver.get(
                                                          "edge_flicker_band", 0.035)),
                                                      "edge_flicker_window": int(self.solver.get(
                                                          "edge_flicker_window", 4)),
                                                      "edge_flicker_min": int(self.solver.get("edge_flicker_min", 2))},
                                              masks=ctx.get("masks") if self.solver.get("reliability_cues") else None)
            self.reliab = {fr["frame"]: fr for fr in self.reliab_doc["frames"]}
        cw, tw = float(self.solver.get("comfort_weight", 0.0)), float(self.solver.get("twist_weight", 0.0))
        self.comfort = None
        if cw > 0 or tw > 0:
            clo, chi = PP.comfort_bounds(self.lo, self.hi)
            self.comfort = (clo, chi, cw, float(self.solver.get("comfort_sigma_deg", 5.0)), tw)
        self.manual_frames = {c["frame"] for c in ch["corrections_3d"]}
        # ---- v0.7 R4
        self.limb_relaxed: dict = {}         # key frame -> {parameter index: temporal sigma} (limb recovery)
        self.limb_log: list = []

    def set_mapping(self, doc: dict):
        """(v0.8 R2-A) Compare the keypoints with the mapped points of this track. The model's geometry is untouched."""
        self.mapping_doc = doc
        self.model.landmarks = dict(self._spec_landmarks)
        up = 1.0 + float(self.solver.get("elbow_mapping_share", 1.0)) * (doc.get("upper_arm_share", 1.0) - 1.0) if self.solver.get("elbow_mapping") else 1.0             # (v0.8 R3B-0)
        if doc["wrist_share"] != 1.0 or doc.get("shoulder_width", 1.0) != 1.0 or up != 1.0 or doc.get("hip_width", 1.0) != 1.0:
            fore, upper = self.model.bbox["left_forearm"][1][1], math.dist((0, 0, 0), self.model.offsets["left_forearm"])
            wrist = min(1.0, doc["wrist_share"] + float(self.solver.get("elbow_mapping_wrist", 1.0)) * (up - 1.0) * upper / fore)
            self.model.landmarks = LMAP.apply(self.model, wrist, doc.get("shoulder_width", 1.0), upper_share=up,
                                              hip_width=doc.get("hip_width", 1.0))

    def estimate_mapping(self, prev_x: dict | None = None):
        """(v0.8 R2-A) The track's mapping from its own reliable frames: depths from a coarse key-frame pass with the
        existing mapping (or from the previous solution), then landmarkmap.estimate. Once per track."""
        if self._mapping_mode != "estimated" or self.mapping_doc is not None:
            return
        inputs = {f: self.frame_inputs(f) for f in sorted(self.rows) if not self.rows[f]["predicted"]}
        if prev_x is not None:
            xs = {f: prev_x[f] for f in inputs if f in prev_x}
        else:
            keep = self.solver, self.flags, self.hypotheses, self.stats
            self.solver = dict(self.solver, key_interval=3 * max(1, int(self.solver["key_interval"])))
            self.flags, self.hypotheses, self.stats = [], [], Stats()
            try:
                sol, keys, *_ = self._keys_pass()
                self._pre_pass = {"key_frames": len(keys), "fits": self.stats.doc().get("fits"),
                                  "seconds": self.stats.doc().get("seconds")}
            finally:
                self.solver, self.flags, self.hypotheses, self.stats = keep
            xs = {}
            for f in inputs:
                a = max((k for k in keys if k <= f), default=keys[0])
                b = min((k for k in keys if k >= f), default=keys[-1])
                xs[f] = sol[a]["x"] if a >= b else _lerp_x(sol[a]["x"], sol[b]["x"], (f - a) / (b - a))
        depth = {}
        for f, x in xs.items():
            cam = self.ctx["cameras"][f]
            inv = K.inverse(PF.camera_transform(cam))
            w = self.model.world_transforms(*PF.to_pose(x, self.floor))
            depth[f] = (intrinsics(cam, self.ctx["raster"])["fx"],
                        {n: -K.apply(inv, K.apply(w[p], q))[2] for n, (p, q) in self._spec_landmarks.items()
                         if n.split("_")[-1] in ("shoulder", "elbow", "wrist")})

        cu, base = HD.cues(self, inputs, depth) if (self.solver.get("heading_evidence") or
                                                    self.solver.get("shoulder_mapping") == "estimated") else ({}, {})       # (v0.8 R3B-A/B)

        def scale(f, a, b):
            d = depth.get(f)
            z = (d[1][a] + d[1][b]) / 2 if d else 0.0
            return d[0] / z * (cu.get(f) or {}).get("scale", 1.0) if z > 0.1 else None
        ob_ = LMAP.samples(inputs, scale, self.model, 0.45)
        px = sorted(self.solver["pixel_sigma_fraction"] * i["scale"] for i in inputs.values() if i)
        sc = [s for s in (scale(f, "left_elbow", "left_wrist") for f in xs) if s]
        share = px[len(px) // 2] / (sorted(sc)[len(sc) // 2] * self.model.bbox["left_forearm"][1][1]) if px and sc else 0.1
        doc = LMAP.estimate(ob_, self.model, share)
        if cu:
            head = HD.track(cu, base, self.ctx["fps"], momentum=bool(self.solver.get("heading_momentum")))
            if head:
                doc["heading"] = {**head, "frames": {str(f): e for f, e in head["frames"].items()}}
                if self.solver.get("shoulder_mapping") == "estimated":
                    hip, n = HD.hip_width(cu, head["width"])
                    doc.update(shoulder_width=round(head["width"], 4), hip_width=round(hip, 4))
                    doc["shoulder"] = {"used": True, "width": round(head["width"], 4), "sd": round(head["width_sd"], 4), "hip_frames": n,
                                       "reason": "estimated together with the body direction (heading.py); the spread says how far they could be told apart"}
                    if head["width_sd"] < 0.5 * HD.W_SD:
                        doc["findings"] = [k for k in doc["findings"] if k != "shoulder_width_not_separable_from_heading"]
        if self.solver.get("body_contact") in ("propose", "supported"):      # (v0.8 R3B-D) hands on the own body
            self.body_contacts = BC.detect(self, inputs, xs, doc)
        if getattr(self, "_pre_pass", None):
            doc["first_pass"] = self._pre_pass
        self.set_mapping(doc)

    def mapping_flags(self):
        for k in (self.mapping_doc or {}).get("findings") or []:
            self.flags.append({"frame": None, "flag": k, "detail": (self.mapping_doc.get("reason") if not k.startswith(
                "shoulder") else self.mapping_doc["shoulder"]["reason"])})
        head = (self.mapping_doc or {}).get("heading") or {}                    # (v0.8 R3B) what the cues of the shot leave open
        per = {int(f): e for f, e in (head.get("frames") or {}).items()}
        if per and head["ambiguous_frames"]:
            a = next((per[f]["alternative"] for f in head["ambiguous_frames"] if "alternative" in per[f]), None)
            self.flags.append({"frame": None, "frames": head["ambiguous_frames"], "flag": "body_direction_unresolved",
                               "detail": "the picture allows two directions of the body" + (f"; the other one is {a['heading']} deg" if a else "")})
        wide = [f for f, e in per.items() if e["sd"] > 20.0]
        if len(wide) > len(per) / 2:
            self.flags.append({"frame": None, "frames": wide, "flag": "body_direction_uncertain",
                               "detail": f"direction of the body known to about {round(sorted(per[f]['sd'] for f in wide)[len(wide) // 2])} deg"})
        far = [f for f, e in per.items() if not 0.75 <= e.get("scale", 1.0) <= 1.33]
        if len(far) > 0.2 * len(per):
            self.flags.append({"frame": None, "frames": far, "flag": "person_distance_unresolved",
                               "detail": f"the size of the face or trunk asks for a distance up to {max(max(per[f]['scale'], 1 / per[f]['scale']) for f in far):.1f} x different"})
        for c in (getattr(self, "body_contacts", None) or {}).get("intervals") or []:
            name = {"possible": "hand_on_body_possible", "supported": "hand_on_body_applied", "confirmed": "hand_on_body_applied"}.get(c["state"])
            if name:
                self.flags.append({"frame": None, "frames": list(range(c["frames"][0], c["frames"][1] + 1)), "flag": f"{name}:{c['side']}_hand",
                                   "detail": f"{c['side']} hand still over the {c.get('region', 'torso')}, source frames {c['frames'][0]}-{c['frames'][1]}"
                                             + (f"; reach fits a contact with p = {c['probability']}" if "probability" in c else "")
                                             + ("; not applied, a person must decide" if name.endswith("possible") else "")})
        for c in (getattr(self, "body_contacts", None) or {}).get("needs_review") or []:      # (v0.8 R4A) an answer nobody can be found for
            self.flags.append({"frame": None, "frames": list(range(c["frames"][0], c["frames"][1] + 1)), "flag": f"contact_statement_unplaced:{c['side']}_hand",
                               "detail": f"a stated contact of the {c['side']} hand was not applied: {c['why']}"})
        if self.few_frames:
            self.flags.append({"frame": None, "flag": "single_frame_pose", "detail": "seen on one or two frames: depth, lean and hidden "
                               "legs come from an upright prior, not from motion"})

    def _clear_rest(self, x: list):
        """(v0.8 R2-C) Raise the resting arms of a prior to the smallest sideways angle that clears the torso."""
        i, j = PF.INDEX["left_upper_arm.z"], PF.INDEX["right_upper_arm.z"]
        x[i], x[j] = max(x[i], self.rest_abduction), min(x[j], -self.rest_abduction)

    def own_depths(self, x) -> dict:
        """(v0.8 R2-B) {(part, part): depth m} of this pose against itself, joint regions left out."""
        return SC.depths(self.model, self.model.world_transforms(*PF.to_pose(x, self.floor)))

    def stage_collisions(self, stage: str, sol: dict, frames):
        """(v0.8 R2-D) Count the self-penetrations after one stage of the solve (a clean start can become invalid later)."""
        if not self.self_collision:
            return
        per = {f: max(self.own_depths(sol[f]["x"]).values(), default=0.0) for f in frames if f in sol}
        bad = sorted(f for f, d in per.items() if d > SC.TOLERANCE_M)
        self.__dict__.setdefault("self_stages", []).append(
            {"stage": stage, "frames": len(per), "penetrating": len(bad), "max_depth_m": round(max(per.values(), default=0), 4),
             "worst_frames": sorted(bad, key=lambda f: -per[f])[:5]})

    def repair_self_collision(self, sol, span, inputs):
        """(v0.8 R2-C4) Frames whose dense pose still penetrates itself: only the limbs of the touching pairs are free,
        the term is made stiffer (sigma / 3, then / 9), the frame is held to its neighbours and the change of every
        angle is bounded. Kept only if the depth falls by a millimetre or more. What remains is flagged."""
        if not self.self_collision:
            return
        s, tol, log, was = self.solver, SC.TOLERANCE_M, [], {}
        bound = float(s.get("self_collision_max_change_deg", 45.0))
        for f in span:
            e = sol.get(f)
            if not e:
                continue
            ds = self.own_depths(e["x"])
            d0 = max(ds.values(), default=0.0)
            if d0 <= tol:
                continue
            inp = inputs.get(f)
            entry = {"frame": f, "depth_before_m": round(d0, 4), "pairs": [list(q) for q, d in ds.items() if d > tol]}
            log.append(entry)
            if not inp:
                entry["accepted"] = None
                continue
            parts = {p for q, d in ds.items() if d > tol for p in q if p not in ("torso", "head")}
            parts |= {p.replace("forearm", "upper_arm").replace("shin", "thigh") for p in parts}
            parts |= {p.replace("upper_arm", "forearm").replace("thigh", "shin") for p in parts}
            free = [i for i in range(4, PF.N) if PF.NAMES[i].split(".")[0] in parts and i not in inp["fixed"]]
            nb = [sol[g]["x"] for g in (f - 1, f + 1) if g in sol]
            tgt = (nb[0] if len(nb) == 1 else _lerp_x(nb[0], nb[1], 0.5)) if nb else None
            best, x0 = None, list(e["x"])
            plain = self.problem(f, inp)
            c0 = plain.data_cost(x0)
            for k in (3.0, 9.0):
                prob = self.problem(f, inp, temporal=tgt, tw=s["temporal_weight"] if tgt else 0.0)
                prob.set_self_collision(tolerance=tol / 2, sigma=float(s["self_collision_sigma_m"]) / k,
                                        weight=float(s["self_collision_weight"]))
                lo, hi = self.frame_bounds(f, x0)
                lo = [max(a, v - bound) if i >= 4 else a for i, (a, v) in enumerate(zip(lo, x0))]
                hi = [min(a, v + bound) if i >= 4 else a for i, (a, v) in enumerate(zip(hi, x0))]
                r = prob.solve(best[1] if best else x0, lo, hi, max_iter=25, free=free)
                self.stats.add(r, 0.0)
                d1 = max(self.own_depths(r["x"]).values(), default=0.0)
                if best is None or d1 < best[0]:
                    best = (d1, r["x"])
                if d1 <= tol:
                    break
            ok = best[0] < d0 - 0.001
            entry.update(depth_after_m=round(best[0], 4), accepted=ok,
                         observation_cost=[round(c0, 3), round(plain.data_cost(best[1]), 3)])
            if ok:
                was[f] = e["x"]
                sol[f] = {**e, "x": list(best[1])}
        self.self_repair = log
        if s.get("self_repair_spread") and log:
            for entry in log:
                self.smallest_repair(was.setdefault(entry["frame"], sol[entry["frame"]]["x"]), sol, entry)
            self.spread_self_repair(sol, was, span, inputs)

    def smallest_repair(self, x0, sol, entry):
        """(v0.8 R3A.1) The repair fits the whole limb again and may take it much farther than out of the body. Enough is the smallest
        change of the pose before it that leaves every pair within the tolerance: a small turn of the whole arm about the shoulder
        (selfguard.py: along the line to the hand, or a swing about one of twelve axes; not with a declared contact), or a part of
        the repair's own turn. Measured by how far elbow and arm end move."""
        from . import selfguard as SG
        f, x1 = entry["frame"], sol[entry["frame"]]["x"]
        lim, m = SC.TOLERANCE_M - 0.0002, self.model                # (also where the fit gained less than a millimetre, or nothing)
        if entry.get("accepted"):
            lim = max(lim, entry["depth_after_m"])
        limbs = [(u, lo) for u, lo in LIMB_FLIPS if any(p in (u, lo) for q in entry["pairs"] for p in q)]
        found, ends = [], lambda x, u, lo: (lambda w: (w[lo][1], K.apply(w[lo], (0.0, m.bbox[lo][1][1], 0.0))))(
            m.world_transforms(*PF.to_pose(x, self.floor)))

        def moved(x):
            return max(math.dist(a[0], b[0]) + 2 * math.dist(a[1], b[1]) for u, lo in limbs for a, b in ((ends(x0, u, lo), ends(x, u, lo)),))

        def offer(how, x):
            d = max(self.own_depths(x).values(), default=0.0)
            if d <= lim:
                found.append((moved(x), how, x, d))
            return d <= lim
        arms = [(u, lo) for u, lo in limbs if u.endswith("upper_arm")]
        if len(limbs) == 1 and arms:
            side = arms[0][0].split("_")[0]
            only = [q for q in SC.pairs() if any(p in arms[0] for p in q)]
            to_end, to_elbow, _ = SG._axes_at(m, x0, side)
            held = any(_in(c["frames"], f) and (c.get("landmark", "").startswith(side) or c["type"] == "surface" and
                                                c["surface_contact"]["proxy"]["part"] in arms[0]) for c in self.ch["contacts"])
            axes = [("swivel", tuple(q * c for c in to_end)) for q in (1.0, -1.0)] if to_end else []
            if to_elbow and not held:
                u = SG._unit([to_elbow[1], -to_elbow[0], 0.0]) or (1.0, 0.0, 0.0)
                v = (to_elbow[1] * u[2] - to_elbow[2] * u[1], to_elbow[2] * u[0] - to_elbow[0] * u[2], to_elbow[0] * u[1] - to_elbow[1] * u[0])
                axes += [("swing", SG._unit([math.cos(math.pi * k / 6) * a + math.sin(math.pi * k / 6) * b for a, b in zip(u, v)])) for k in range(12)]
            for how, ax in axes:
                g = SG._need(m, x0, side, ax, only)
                if g is not None:
                    offer(f"{how} {g:.1f} deg", SG._turned(x0, side, ax, g))
        turns = [([PF.INDEX[f"{u}.{a}"] for a in "xyz"], PF.INDEX[f"{lo}.x"]) for u, lo in limbs]
        for k in range(1, 11):
            x = list(x1)
            for idx, ih in turns:
                y = self._turned(x0, [c * k / 10 for c in self._turn(x0, x1, idx)], idx)
                for i in idx:
                    x[i] = y[i]
                x[ih] = x0[ih] + (x1[ih] - x0[ih]) * k / 10
            if offer(f"{k}/10 of the repair", x):
                break
        for _, how, x, d in sorted(found, key=lambda c: c[0]):
            lo, hi = self.frame_bounds(f, x)
            if all(min(a, v0) - 1e-6 <= v <= max(b, v0) + 1e-6 for v, v0, a, b in zip(x, x0, lo, hi)):
                sol[f] = {**sol[f], "x": list(x)}
                entry.update(depth_after_m=round(d, 4), smallest=how, accepted=True)
                return

    def limb_step(self, a, b, pair) -> float:
        """Largest turn (deg) of a limb's two parts between two poses, in space."""
        wa, wb = (self.model.world_transforms(*PF.to_pose(x, self.floor)) for x in (a, b))
        return max(self.rot_angle(wa[p][0], wb[p][0]) for p in pair)

    def spread_self_repair(self, sol, was, span, inputs):
        """(v0.8 R3A.1) `repair_self_collision` mends every frame on its own: next to a frame that needed nothing, and between two
        frames mended differently, the limb jumps. Here the same turn of the limb is spread over the neighbouring frames (up to
        `self_repair_spread_s` on each side, raised cosine), and taken only if no frame of the interval is deeper inside the body than
        the repair left it (or than the tolerance), the observation cost and the joint limits hold, frames with a declared contact
        stay as they are, and the largest turn between neighbouring frames gets smaller. Otherwise the per-frame repair stays and an
        added jump without support in the video is flagged for a person: the penetration is never put back."""
        reach, tol, out = max(1, round(float(self.solver["self_repair_spread_s"]) * self.ctx["fps"])), SC.TOLERANCE_M, []
        order = [f for f in span if f in sol]
        at = {f: i for i, f in enumerate(order)}
        for upper, lower in LIMB_FLIPS:
            idx, ih = [PF.INDEX[f"{upper}.{a}"] for a in "xyz"], PF.INDEX[f"{lower}.x"]
            fs = [f for f in sorted(was) if any(abs(was[f][i] - sol[f]["x"][i]) > 1e-6 for i in (*idx, ih))]
            runs = []
            for f in fs:
                if runs and at[f] - at[runs[-1][-1]] <= reach:
                    runs[-1].append(f)
                else:
                    runs.append([f])
            for run in runs:
                win = order[max(0, at[run[0]] - reach - 1):at[run[-1]] + reach + 2]
                held = {f for f in win if any(_in(c["frames"], f) and c.get("landmark", "").startswith(upper.split("_")[0]) or
                                              c["type"] == "surface" and _in(c["frames"], f) and
                                              c["surface_contact"]["proxy"]["part"] in (upper, lower) for c in self.ch["contacts"])}
                now = {f: sol[f]["x"] for f in win}
                old = {f: [was[f][i] if f in run and i in (*idx, ih) else v for i, v in enumerate(now[f])] for f in win}
                turn = {f: self._turn(old[f], now[f], idx) + [now[f][ih] - old[f][ih]] for f in run}
                steps = lambda xs: [self.limb_step(xs[a], xs[b], (upper, lower)) for a, b in zip(win, win[1:])]
                s_old, s_now, best = steps(old), steps(now), None
                deep = {f: max(self.own_depths(now[f]).values(), default=0.0) for f in win}
                cost = {f: self.problem(f, inputs[f]).data_cost(now[f]) for f in win if inputs.get(f)}
                for gain in (1.0, 1.25, 1.5):
                    xs = {}
                    for f in win:
                        ws = [(0.5 + 0.5 * math.cos(math.pi * abs(at[f] - at[g]) / (reach + 1)), turn[g]) for g in run
                              if abs(at[f] - at[g]) <= reach]
                        if not ws or f in held:
                            xs[f] = now[f] if f in held else old[f]
                            continue
                        # weighted mean of the turns nearby, times how close the nearest repaired frame is
                        t = [max(w for w, _ in ws) * gain * sum(w * v[i] for w, v in ws) / sum(w for w, _ in ws) for i in range(4)]
                        x = self._turned(old[f], t[:3], idx)
                        x[ih] = old[f][ih] + t[3]
                        lo, hi = self.frame_bounds(f, x)
                        xs[f] = [v if i not in (*idx, ih) else max(min(a, now[f][i]), min(max(b, now[f][i]), v))
                                 for i, (v, a, b) in enumerate(zip(x, lo, hi))]
                    bad = next((f for f in win if max(self.own_depths(xs[f]).values(), default=0.0) > max(tol, deep[f]) + 1e-6), None)
                    if bad is not None:
                        why = f"frame {bad} would stay inside the body"
                        continue
                    c1 = {f: self.problem(f, inputs[f]).data_cost(xs[f]) for f in cost}
                    lim = 1.0 + self.solver["repair_max_cost_increase"]
                    if sum(c1.values()) > lim * sum(cost.values()) or any(c1[f] > 2.0 * max(cost[f], 1.0) for f in c1):
                        why = "it would leave the detected points"
                        break
                    if max(steps(xs)) >= max(s_now) - 0.5:
                        why = "the largest turn would not get smaller"
                        continue
                    best = xs
                    break
                doc = {"limb": upper, "frames": [run[0], run[-1]], "largest_turn_deg": {"before_repair": round(max(s_old), 1),
                       "per_frame_repair": round(max(s_now), 1)}, "accepted": best is not None}
                if best:
                    doc["largest_turn_deg"]["spread"], doc["gain"] = round(max(steps(best)), 1), gain
                    for f in win:
                        sol[f] = {**sol[f], "x": list(best[f])}
                else:
                    doc["why"] = why
                xs = best or now
                for k, (a, b) in enumerate(zip(win, win[1:])):
                    v = self.limb_step(xs[a], xs[b], (upper, lower))
                    m = self.limb_motion(a, b, upper, inputs, xs[a]) if inputs.get(a) and inputs.get(b) else None
                    if v > 15.0 and v > s_old[k] + 1.0 and (m is None or v > 2.0 * max(m)):
                        doc.setdefault("jumps", []).append([a, b, round(v, 1)])
                        self.flags.append({"frame": b, "flag": f"collision_repair_jump:{upper}", "detail": f"the limb turns {v:.0f} deg from "
                                           f"frame {a} to {b} because a part inside the body was moved out ({s_old[k]:.0f} deg before); the video does not show it"})
                out.append(doc)
        self.self_spread = out

    def _turn(self, a, b, idx) -> list:
        """Rotation vector (deg) that takes a limb from pose a to pose b, in its parent's frame."""
        m = K.mat3_mul(K.euler_xyz(tuple(b[i] for i in idx)), K.mat3_t(K.euler_xyz(tuple(a[i] for i in idx))))
        ang = math.acos(max(-1.0, min(1.0, (m[0] + m[4] + m[8] - 1.0) / 2.0)))
        v = (m[7] - m[5], m[2] - m[6], m[3] - m[1])
        n = math.sqrt(sum(c * c for c in v))
        return [0.0, 0.0, 0.0] if n < 1e-9 else [math.degrees(ang) * c / n for c in v]

    def _turned(self, x, vec, idx) -> list:
        from .selfguard import _rot
        from .stabilize import _euler_near
        out, ang = list(x), math.sqrt(sum(c * c for c in vec))
        if ang > 1e-9:
            ref = [x[i] for i in idx]
            r = K.mat3_mul(_rot(tuple(c / ang for c in vec), ang), K.euler_xyz(tuple(ref)))
            for i, v in zip(idx, _euler_near(r, ref)):
                out[i] = v
        return out

    def self_collision_doc(self, frames_all) -> dict | None:
        """Final state of the solve, and a flag for what could not be resolved."""
        if not self.self_collision:
            return None
        self.stage_collisions("final", self.solution, frames_all)
        bad = {f: max(self.own_depths(self.solution[f]["x"]).values(), default=0.0) for f in frames_all}
        bad = {f: d for f, d in bad.items() if d > SC.TOLERANCE_M}
        if bad:
            self.flags.append({"frame": None, "flag": "self_penetration_unresolved", "frames": sorted(bad),
                               "detail": f"{len(bad)} frame(s) with a part inside the own body, up to "
                                         f"{1000 * max(bad.values()):.1f} mm (tolerance {1000 * SC.TOLERANCE_M:.0f} mm)"})
        return {"stages": getattr(self, "self_stages", []), "repairs": getattr(self, "self_repair", []),
                **({"spread": self.self_spread} if hasattr(self, "self_spread") else {}),
                "rest_abduction_deg": self.rest_abduction}

    def set_template(self, name):
        """The template supplies means/sigmas for inferred parts only; `self.prior` stays the v0.5 neutral pose, which
        is what parts with visible evidence (and the stage-A start) are pulled towards."""
        self.template = name
        seat_h = self.seat["height"] if self.seat else None
        self.tpl_mean, self.prior_sigma, self.pelvis = PP.prior(name, self.model, seat_height=seat_h)
        if self.self_collision:
            self._clear_rest(self.tpl_mean)
        if self.posture != "seated" and PP.TEMPLATES[name]["posture"] == "seated":
            self.tpl_mean[3] = min(max(self.tpl_mean[3], self.lo[3]), self.hi[3])
        self.pelvis_assumed = (self.posture == "seated" and not self.seat)
        if self.pelvis_assumed and not self.solver.get("seated_pelvis_prior"):
            self.pelvis = None

    def prior_terms(self, inp):
        """v0.6 prior: parts with visible evidence keep exactly the v0.5 prior (neutral pose, 30 deg,
        pose_prior_weight), so a fully visible person is fitted as before; inferred parts are pulled to the template
        mean with the template sigma (inferred_prior_weight); a shoulders-only torso uses the template at
        partial_torso_prior_weight."""
        if not self.templates_on:
            return None
        pw, iw = self.solver["pose_prior_weight"], self.solver["inferred_prior_weight"]
        tw = self.solver["partial_torso_prior_weight"]
        inferred = set(inp["inferred"]) | set(inp["hidden"])
        f = inp["row"]["frame"]
        near = self.seen_near(f) if inferred else set()
        out = []
        for i in range(4, PF.N):
            part = PF.NAMES[i].split(".")[0]
            sg = self.prior_sigma[i]
            if part in inferred:
                # temporal evidence: a part seen within +-NEAR frames is carried by the temporal term; the template
                # only keeps it from drifting (weight x NEAR_FACTOR)
                w = iw * (NEAR_FACTOR if part in near and part not in inp["hidden"] else 1.0)
                out.append((i, self.tpl_mean[i], math.sqrt(w) / sg))
            elif part == "torso" and inp["torso_estimate"] != "reliable":
                out.append((i, self.tpl_mean[i], math.sqrt(tw) / sg))
            else:
                out.append((i, self.prior[i], math.sqrt(pw) / PF.PRIOR_SCALE[i]))
        if self.solver.get("arm_rest_prior"):              # (v0.7 R11-D) hanging arm seen in the picture
            rest = self.arm_rest(inp)
            if rest:
                rw = math.sqrt(float(self.solver.get("arm_rest_weight", 1.0))) / float(
                    self.solver.get("arm_rest_sigma_deg", 25.0))
                mean = float(self.solver.get("arm_rest_flex_deg", 15.0))
                idx = {PF.INDEX[f"{side}_forearm.x"] for side in rest}
                # the upper arm's forward swing too: with the wrist beyond the bottom edge, a straight arm swung
                # toward the camera projects like a hanging one (depth not observed); gravity resting is preferred
                up = {PF.INDEX[f"{side}_upper_arm.x"] for side in rest}
                um = float(self.solver.get("arm_rest_upper_deg", 0.0))
                out = [t for t in out if t[0] not in idx | up] + [(i, mean, rw) for i in sorted(idx)] + [
                    (i, um, rw) for i in sorted(up)]
        legs_hidden = {"left_thigh", "right_thigh"} <= inferred
        if self.pelvis is not None and self.lo[3] < self.hi[3] and (legs_hidden or self.pelvis_assumed):
            out.append((3, self.pelvis[0], math.sqrt(iw) / self.pelvis[1]))
        elif self.posture == "seated" and not self.seat:
            out.append((3, self.prior[3], math.sqrt(pw) / 0.15))          # v0.5 behaviour
        return out

    def arm_rest(self, inp) -> list:
        """(v0.7 R11-D) Arms whose picture shows them hanging: the wrist is out of frame at a truncated BOTTOM edge
        (not used), and the elbow and shoulder are visible with the elbow below the shoulder. The forearm's depth is
        then not observed (its projected length is only bounded by the edge), and its flexion is left to priors."""
        rel = inp.get("reliability") or {}
        kp = rel.get("keypoints") or {}
        if "bottom" not in (rel.get("truncated") or []):
            return []
        row = (inp.get("row") or {}).get("keypoints") or {}
        out = []
        for side in ("left", "right"):
            w, e, sh = f"{side}_wrist", f"{side}_elbow", f"{side}_shoulder"
            if w in inp["used"] or (kp.get(w) or {}).get("state") != "out_of_frame":
                continue
            if e not in inp["used"] or sh not in inp["used"]:
                continue
            pe, ps = (row.get(e) or {}).get("px"), (row.get(sh) or {}).get("px")
            if pe and ps and pe[1] > ps[1]:
                out.append(side)
        return out

    def seen_near(self, f) -> set:
        """Parts whose region has visible evidence (visible / partial / manual) within +-NEAR_FRAMES frames."""
        out = set()
        for g in range(f - NEAR_FRAMES, f + NEAR_FRAMES + 1):
            fr = self.reliab.get(g) if g != f else None
            if fr:
                for r, st_ in fr["regions"].items():
                    if not st_.startswith("hidden"):
                        out |= set(RL.REGION_PARTS[r])
        return out

    def comfort_for(self, inp, scope=None):
        """In-fit comfort barrier. Default scope "evidence": only where evidence is missing - inferred/hidden parts,
        plus torso and head when the torso estimate is not reliable - so a fully visible person is fitted exactly as
        in v0.5. Measured on synthetic scenes: a barrier on visible parts changes the optimiser's path even where it
        is zero at the solution (arm_motion: visible arm flipped in depth; noise: thigh twisted to its limit).
        Implausible results on visible parts are handled afterwards by `repair_plausibility` (scope "all")."""
        if not self.comfort:
            return None
        if (scope or self.solver.get("comfort_scope", "evidence")) == "all":
            return self.comfort
        parts = set(inp["inferred"]) | set(inp["hidden"])
        if inp["torso_estimate"] != "reliable":
            parts |= {"torso", "head"}
        return self.comfort + ([i for i in range(4, PF.N) if PF.NAMES[i].split(".")[0] in parts],)

    def frame_bounds(self, f, x0=None):
        """Per-frame bounds: joint limits narrowed by pose constraints; root yaw bounded by facing ranges."""
        lo, hi = list(self.lo), list(self.hi)
        for pc in self.ch.get("pose_constraints") or []:
            if not _in(pc["frames"], f):
                continue
            for p, axes in pc["parts"].items():
                for a, pair in zip(PF.AXES[p], axes):
                    if pair is None:
                        continue
                    i = PF.INDEX[f"{p}.{a}"]
                    lo[i], hi[i] = max(lo[i], pair[0]), min(hi[i], pair[1])
                    if lo[i] > hi[i]:
                        lo[i] = hi[i] = (pair[0] + pair[1]) / 2
            if pc.get("torso_z"):
                lo[3], hi[3] = max(lo[3], pc["torso_z"][0]), min(hi[3], pc["torso_z"][1])
                if lo[3] > hi[3]:
                    lo[3] = hi[3] = sum(pc["torso_z"]) / 2
        for fr in self.ch.get("facing_ranges") or []:
            if _in(fr["frames"], f):
                t = self.facing_yaw(fr["value"], f)
                ref = x0[2] if x0 is not None else t
                while t - ref > 180:
                    t -= 360
                while t - ref < -180:
                    t += 360
                tol = float(fr.get("tolerance_deg") or self.solver.get("facing_tolerance_deg", 30.0))
                lo[2], hi[2] = t - tol, t + tol
        return lo, hi

    def facing_yaw(self, value, f):
        if isinstance(value, (int, float)):
            return float(value)
        base = PF.camera_yaw(self.ctx["cameras"][f])
        return {"toward_camera": base, "away_from_camera": base + 180.0, "left": base - 90.0,
                "right": base + 90.0}[value]

    # ---------------------------------------------------------- per-frame observation

    def edge_keypoints(self, row, rel, kps):
        """(v0.7 R10) Half-plane evidence: keypoints the reliability step marked out_of_frame whose DETECTED (or low
        confidence) coordinate lies within clamp_edge_px of an image edge. -> [(name, u, v, weight, edge,
        along_factor)]; the weight is the detection weight before the reliability factor. Collapsed predictions
        (several joints on one pixel, e.g. unseen legs) give no evidence: R10 found them pushing hidden legs into
        furniture."""
        if not rel:
            return []
        W, H = self.ctx["raster"].width, self.ctx["raster"].height
        ep = self.solver.get("clamp_edge_px", 6.0)
        dmin, sat = self.solver["detected_min_weight"], max(self.solver["keypoint_score_saturation"], 1e-6)
        out = []
        for name, k in (row.get("keypoints") or {}).items():
            st = (rel["keypoints"].get(name) or {})
            if st.get("state") != "out_of_frame" or not k.get("px") or k.get("status") not in ("detected",
                                                                                                "low_confidence"):
                continue
            if name in kps and kps[name][2] > 0:
                continue
            u, v = k["px"]
            edge = ("bottom" if v >= H - ep else "top" if v <= ep else "right" if u >= W - ep else
                    "left" if u <= ep else None)
            if edge is None:
                continue
            if k["status"] == "detected":
                w = dmin + (1.0 - dmin) * min(max((k["score"] - self.ctx["score_floor"]) / sat, 0.0), 1.0)
            else:
                w = dmin
            if name in PF.FACE:
                w *= self.solver["face_weight"]
            if any("collapsed" in r for r in st.get("reasons") or []):
                continue                    # several joints on one pixel: no position, not even one-sided
            out.append((name, u, v, w, edge, self.solver.get("clamp_along_factor", 0.5)))
        return out

    def frame_inputs(self, f):
        row = self.rows.get(f)
        if not row or row["predicted"]:
            return None
        rel = self.reliab.get(f)
        kps, notes = PF.keypoint_weights(row, self.solver, score_floor=self.ctx["score_floor"], frame=f,
                                         character=self.ch, interpolated=self.track.get("interpolated_keypoints"),
                                         reliability=rel)
        swf = float(self.solver.get("shoulder_weight_factor", 1.0))
        if swf != 1.0:                                  # (v0.7 R12-E) experimental: shoulder keypoint weight
            kps = {n: ([v[0], v[1], v[2] * swf, *v[3:]] if n in ("left_shoulder", "right_shoulder") else v)
                   for n, v in kps.items()}
        used = {n: v for n, v in kps.items() if v[2] > 0}
        edge_kps = self.edge_keypoints(row, rel, kps) if self.solver.get("clamp_half_plane") else []
        det = self.ctx["detections"].get(row["detection"]) or {}
        seg = det.get("segmentation") or {}
        box = seg.get("bbox_px") or row["box_px"]
        occl = row.get("occlusion") or []
        edges = {"left", "top", "right", "bottom"}
        occluded = any(o.startswith(("overlaps:", "possibly_occluded_by:")) for o in occl)
        cut_edges = set()
        for o in occl:
            if o.startswith("truncated:"):
                cut_edges |= set(o.split(":", 1)[1].split(","))
        edges -= cut_edges
        # (v0.7 R12-D) truncated edges keep a one-sided bound: the body reaches at least that far
        reach = sorted(cut_edges & {"left", "top", "right", "bottom"}) if self.solver.get("truncation_reach") else []
        if occluded:
            edges = set()
        hidden = set()
        for v in self.ch["visibility"]:
            if _in(v["frames"], f) and v["state"] == "hidden":
                hidden |= set(v["parts"])
        if hidden:
            edges = set()           # the declared hidden parts would make the extent wrong
        fixed = {}
        for c in self.ch["corrections_3d"]:
            if c["frame"] == f:
                if c.get("root_location"):
                    fixed[0], fixed[1] = c["root_location"][0], c["root_location"][1]
                if c.get("root_yaw_deg") is not None:
                    fixed[2] = c["root_yaw_deg"]
                if c.get("torso_location"):
                    fixed[3] = c["torso_location"][2]
                for p, rot in c.get("parts", {}).items():
                    for i, a in enumerate(PF.AXES[p]):
                        fixed[PF.INDEX[f"{p}.{a}"]] = rot[i]
        contacts = [c["type"] for c in self.ch["contacts"] if _in(c["frames"], f)
                    and c["type"] not in ("none", "point", "surface")]
        # (v0.7 R10) surface contacts: a part proxy kept inside a tolerance box on an environment surface
        surfaces = [c["surface_contact"] for c in self.ch["contacts"] if _in(c["frames"], f) and c["type"] == "surface"]
        points = [(c["landmark"], tuple(c["target"]), self.solver.get("point_contact_sigma_m", 0.03))
                  for c in self.ch["contacts"] if _in(c["frames"], f) and c["type"] == "point"]
        inferred = sorted(set(RL.hidden_parts(rel)) - hidden) if rel else []
        # Inferred parts are missing from the observed OUTLINE only when the person is cut by the frame or covered
        # (or the part's own cause says so); a keypoint the detector failed on, on a fully seen and uncovered person,
        # is still inside the mask, and its box extent stays valid evidence.
        cut = any(o.startswith(("truncated:", "overlaps:", "possibly_occluded_by:")) for o in occl)
        outside = sorted(p for r, st_ in ((rel or {}).get("regions") or {}).items()
                         if st_ in ("hidden:out_of_frame", "hidden:occluded") for p in RL.REGION_PARTS[r])
        excluded = sorted((set(inferred) if cut else set(outside) & set(inferred)))
        if excluded:
            # an excluded part may stick out of the observed outline: keep only the top edge (only with a seen head)
            edges &= set() if "head" in excluded else {"top"}
        return {"row": row, "kps": kps, "used": used, "notes": notes, "box": box, "edges": sorted(edges), "reach": reach,
                "hidden": sorted(hidden), "fixed": fixed, "contacts": contacts, "points": points, "surfaces": surfaces, "edge_kps": edge_kps,
                "inferred": inferred, "outline_excluded": excluded,
                "torso_estimate": rel["torso_estimate"] if rel else "reliable",
                "reliability": rel, "arm_visibility": self.arm_evidence(f)[0], "arm_hanging": self.arm_evidence(f)[1],
                "scale": max(row["box_px"][3] - row["box_px"][1], 1.0), "detection": row["detection"]}

    def problem(self, f, inp, temporal=None, tw=0.0, comfort_scope=None):
        prob = PF.FrameProblem(self.model, self.ctx["cameras"][f], self.ctx["raster"], keypoints=inp["kps"],
                               scale_px=inp["scale"], solver=self.solver, posture=self.posture, floor_z=self.floor,
                               box=inp["box"], box_edges=inp["edges"], prior=self.prior, temporal=temporal,
                               temporal_weight=tw, seat=self.seat, contacts=inp["contacts"],
                               hidden_parts=inp["hidden"], fixed=inp["fixed"], prior_terms=self.prior_terms(inp),
                               comfort=self.comfort_for(inp, comfort_scope), inferred_parts=inp["outline_excluded"],
                               point_contacts=inp["points"], surface_contacts=inp.get("surfaces", ()),
                               edge_keypoints=inp.get("edge_kps", ()), reach_edges=inp.get("reach", ()))
        prob.frame = f
        if self.self_collision:                       # (v0.8 R2-C) every fit of every stage
            prob.set_self_collision(tolerance=SC.TOLERANCE_M / 2, sigma=float(self.solver["self_collision_sigma_m"]),
                                    weight=float(self.solver["self_collision_weight"]))
        if self.solver.get("heading_evidence") and "steady" not in inp:      # (v0.8 R3B-A) direction of the torso from all cues of the shot
            h = (((self.mapping_doc or {}).get("heading") or {}).get("frames") or {}).get(str(f))
            if h and h["share"] >= 0.75:
                prob.set_heading(h["heading"], float(self.solver["heading_sigma_factor"]) * h["sd"])
        if f in self.planted:                         # (v0.8 R4C)
            prob.set_planted(self.planted[f])
        if self.few_frames:                           # (v0.8 R3B-E)
            prob.set_upright(float(self.solver["single_frame_sigma_deg"]))
        palm = self.palms(f) if self.arms_on else {}
        if palm:                                      # (v0.8 R3B-D)
            prob.set_body_contact(palm)
        if self.arms_on and (inp.get("arm_visibility") or inp.get("arm_hanging")):   # (v0.8 R3A) see _finish
            s = self.solver
            prob.set_arm_evidence(visibility=inp["arm_visibility"], hanging={k: v for k, v in inp["arm_hanging"].items() if k not in palm}, sigma=float(s["arm_visibility_sigma"]),
                                  weight=float(s["arm_visibility_weight"]), hang_sigma=float(s["arm_hanging_sigma"]),
                                  hang_weight=float(s["arm_hanging_weight"]), rest_flex=float(s["elbow_rest_flex_deg"]))
        return prob

    def carry(self, x, fa, fb):
        """(v0.8 R4C) The state x of frame fa as the target for frame fb: moved by the way the person's size shows between them, else unchanged."""
        a, b = self.walk.get(fa), self.walk.get(fb)
        return [x[0] + b[0] - a[0], x[1] + b[1] - a[1], *x[2:]] if a and b else x

    def palms(self, f) -> dict:
        """(v0.8 R3B-D) {side: (sigma m, place)}: hands that rest on the own torso on this frame, applied only when supported."""
        doc = getattr(self, "body_contacts", None)
        if not doc or self.solver.get("body_contact") != "supported":
            return {}
        return {s: (per[f], doc["places"].get(s) if per[f] <= BC.TOUCH_SD else None) for s, per in doc["frames"].items() if f in per}

    def arm_evidence(self, f) -> tuple:
        """(v0.8 R3A) ({segment: evidence of the picture}, {side: hanging arm}) of one frame; {} where nothing is known."""
        if "_arm_ev" not in self.__dict__:
            s, src = self.solver, self.ctx["observations"]["source"]
            doc = self.ctx.get("arm_evidence") if s.get("arm_visibility") else None
            if doc and s.get("arm_visible_width"):                    # (v0.8 R3A.1)
                doc = doc.get("measured") or {}
            tr = ((doc or {}).get("tracks") or {}).get(self.sel["track_id"]) or {}
            vis = {}
            for part, per in tr.items():
                for g, e in per.items():
                    if e.get("confidence", 0.0) > 0 and e["state"] in ("visible", "hidden"):
                        vis.setdefault(int(g), {})[part] = e
            hang = {}
            if s.get("arm_hanging") and self.posture != "seated":
                def down(g, uv):
                    cam = self.ctx["cameras"].get(g)
                    if cam is None:
                        return None
                    o, d = ray(cam, self.ctx["raster"], uv[0], uv[1])
                    p = tuple(o[i] + 5.0 * d[i] for i in range(3))
                    a, b = project(cam, self.ctx["raster"], [p, (p[0], p[1], p[2] - 0.3)])
                    n = math.dist(a[:2], b[:2]) if a and b else 0.0
                    return ((b[0] - a[0]) / n, (b[1] - a[1]) / n) if n > 1.0 else None

                def held(side, g):
                    arm = {f"{side}_upper_arm", f"{side}_forearm"}
                    for c in self.ch["contacts"]:
                        if _in(c["frames"], g) and (c.get("landmark", "").startswith(side) or (
                                c["type"] == "surface" and c["surface_contact"]["proxy"]["part"] in arm)):
                            return "the arm has a declared contact"
                    if any(c["frame"] == g and arm & set(c.get("parts", {})) for c in self.ch["corrections_3d"]):
                        return "the arm is corrected by hand"
                    return None
                rows = {g: r for g, r in self.rows.items() if not r["predicted"]}
                states = bool(s.get("arm_rest_states"))               # (v0.8 R3A.1)
                self.arm_hang_doc = (AE.rest_states if states else AE.hanging)(rows, src["width"], src["height"], down, self.ctx["fps"],
                                                                              excluded=held)
                for side, per in self.arm_hang_doc.items():
                    for g, e in per.items():
                        if e["confidence"] > (0.05 if states else 0):
                            hang.setdefault(g, {})[side] = e
            self._arm_ev = (vis, hang)
        vis, hang = self._arm_ev
        return vis.get(f) or {}, hang.get(f) or {}

    def arm_evidence_doc(self) -> dict | None:
        """(v0.8 R3A) What the arms were solved with, and which depths only the posture prior decided."""
        s = self.solver
        if not (s.get("arm_visibility") or s.get("arm_hanging")):
            return None
        self.arm_evidence(-1)
        vis, _ = self._arm_ev
        parts = {}
        for d in vis.values():
            for p, e in d.items():
                parts.setdefault(p, {}).setdefault(e["state"], 0)
                parts[p][e["state"]] += 1
        hang = {}
        for side, per in (getattr(self, "arm_hang_doc", None) or {}).items():
            for st in ("resting", "hanging", "uncertain"):
                fr = sorted(g for g, e in per.items() if e["state"] == st)
                if fr:
                    hang.setdefault(side, {})[st] = _spans(fr)
            if s.get("arm_rest_states"):                              # (v0.8 R3A.1)
                hang.setdefault(side, {})["phases"] = {ph: _spans(fr) for ph in AE.PHASES if (fr := sorted(
                    g for g, e in per.items() if e["phase"] == ph))}
        if s.get("arm_visibility") and not self.ctx.get("arm_evidence"):
            self.flags.append({"frame": None, "flag": "arm_evidence_unavailable",
                               "detail": "the profile asks for picture evidence of the arms (yb vision arm-evidence), none was given"})
        return {"picture_frames": parts, "hanging": hang, "prior_only": getattr(self, "_prior_only", {})}

    def _fit_body_then_arms(self, prob, x0, max_iter, repair=False):
        """(v0.8 R3A.1) The arm evidence does not touch root and torso directly, but an arm that follows it leaves its keypoints, and
        a fit of everything then turns the body after the arm (A27: 18 deg in one frame). So: the whole pose without the arm
        evidence, then only the arms with it, starting from the arms the limb path chose."""
        if not (self.solver.get("arm_body_first") and (prob._armv or prob._hang or prob._palm)):
            return self._fit(prob, x0, max_iter=max_iter)
        if self.solver.get("arm_body_first_scope") == "repairs" and not repair:            # (v0.8 R3B-0) tested, see the R3B report
            return self.bent_starts(prob, self._fit(prob, x0, max_iter=max_iter))
        keep, idx = (prob._armv, prob._hang, prob._palm), [i for i, n in enumerate(PF.NAMES) if "arm" in n]
        prob._armv = prob._hang = prob._palm = None
        x = list(self._fit(prob, x0, max_iter=max_iter)["x"])
        prob._armv, prob._hang, prob._palm = keep
        for i in idx:
            x[i] = x0[i]
        return self.bent_starts(prob, self._fit(prob, x, free=idx, max_iter=max_iter))

    def bent_starts(self, prob, best):
        """(v0.8 R3B-0) After a fit of the arms alone: an elbow left at its straight limit is tried again slightly bent (elbowstart.py),
        with the complete objective of this frame. The cheapest stays, so a straight arm stays straight."""
        if not self.solver.get("elbow_starts"):
            return best
        for upper, lower in LIMB_FLIPS:
            if not upper.endswith("upper_arm") or upper in prob.hidden:
                continue
            idx = [PF.INDEX[f"{upper}.{a}"] for a in "xyz"] + [PF.INDEX[f"{lower}.x"]]
            if any(i in prob.fixed for i in idx):
                continue
            lo, hi = self.frame_bounds(prob.frame, best["x"])
            for how, x0 in ES.starts(prob, best["x"], upper, lower, lo, hi):
                r = self._fit(prob, x0, free=idx, max_iter=20)
                log = self.__dict__.setdefault("elbow_log", {"tried": 0, "taken": 0, "frames": []})
                log["tried"] += 1
                if r["cost"] < (1.0 - ES.MIN_GAIN) * best["cost"]:
                    log["taken"] += 1
                    log["frames"].append([prob.frame, lower, how, round(r["x"][idx[-1]], 1), round(best["cost"], 3), round(r["cost"], 3)])
                    best = r
        return best

    def arm_differs(self, prob, xa, xb, upper, lower) -> bool:
        """Two arm poses that are not the same up to a turn about a straight arm: elbow or arm end more than 1 cm apart."""
        e = [(w[lower][1], K.apply(w[lower], (0.0, self.model.bbox[lower][1][1], 0.0))) for w in (prob.world(xa), prob.world(xb))]
        return max(math.dist(e[0][k], e[1][k]) for k in (0, 1)) > 0.01

    def _fit(self, prob, x0, *, free=None, max_iter=None):
        t = time.perf_counter()
        lo, hi = self.frame_bounds(prob.frame, x0) if prob.frame is not None else (self.lo, self.hi)
        r = prob.solve(x0, lo, hi, max_iter=max_iter or self.solver["max_iterations"], free=free)
        self.stats.add(r, time.perf_counter() - t)
        return r

    # ---------------------------------------------------------- stage 4/5: first key frame with hypotheses

    def initialise(self, f, inp):
        cam = self.ctx["cameras"][f]
        facing = (self.ch.get("facing") or {}).get("value")
        yaws = PF.facing_yaws(cam, inp["used"], facing)
        ini = self.ch.get("initial")
        bottom_visible = not any(o.startswith("truncated:") and "bottom" in o
                                 for o in inp["row"].get("occlusion") or [])
        (rx, ry), how = PF.initial_root(self.model, cam, self.ctx["raster"], inp["used"], inp["box"],
                                        floor_z=self.floor, posture=self.posture, bottom_visible=bottom_visible)
        if ini and ini.get("location"):
            rx, ry, how = ini["location"][0], ini["location"][1], f"constraints.initial ({ini['status']})"
        if ini and ini.get("yaw_deg") is not None:
            yaws = [ini["yaw_deg"]]
        prob = self.problem(f, inp)
        free_a = [0, 1, 2, 3] + [PF.INDEX[f"torso.{a}"] for a in "xyz"]
        if self.solver.get("facing_search", "legacy") == "basins" and self.solver["hypotheses"] and len(yaws) > 1:
            return self._initialise_basins(f, inp, prob, cam, yaws, rx, ry, how, free_a)
        stage_a = []
        for yaw in (yaws if self.solver["hypotheses"] else yaws[:1]):
            x = list(self.prior)
            x[0], x[1], x[2] = rx, ry, yaw
            r = self._fit(prob, x, free=free_a, max_iter=self.solver["coarse_iterations"] // 2)
            stage_a.append((yaw, r))
        stage_a.sort(key=lambda t: t[1]["cost"])
        finals = []
        seen = []
        for yaw, ra in stage_a:
            y = ra["x"][2]
            if any(abs(((y - s + 180) % 360) - 180) < 20 for s in seen):
                continue
            seen.append(y)
            if len(finals) >= 2:
                break
            rb = self._fit(prob, ra["x"], max_iter=self.solver["coarse_iterations"])
            finals.append({"start_yaw": round(yaw, 2), "yaw": round(rb["x"][2], 2), "cost": rb["cost"], "r": rb})
        finals.sort(key=lambda h: h["cost"])
        best = finals[0]["r"]
        if self.templates_on and self.solver.get("posture_hypotheses") and not self.template_fixed:
            best, prob = self.template_hypotheses(f, inp, best)
        best = self.limb_flips(prob, best, lift=True)
        best = self.limb_recovery(f, inp, prob, best)
        hyp = [{"start_yaw": h["start_yaw"], "yaw": h["yaw"], "cost": round(h["cost"], 4)} for h in finals]
        ratio = finals[1]["cost"] / max(best["cost"], 1e-9) if len(finals) > 1 else None
        self.hypotheses.append({"frame": f, "kind": "facing", "candidates": hyp, "chosen_yaw": round(best["x"][2], 2),
                                "second_best_ratio": round(ratio, 3) if ratio else None,
                                "ambiguous": bool(ratio is not None and ratio < self.solver["ambiguity_ratio"]),
                                "initial_root": [round(rx, 3), round(ry, 3)], "initial_root_method": how})
        return best

    def _initialise_basins(self, f, inp, prob, cam, yaws, rx, ry, how, free_a):
        """(v0.6.1) Orientation search over distinct converged basins (reconfacing; spec §14.1)."""
        t0 = time.perf_counter()
        s = self.solver
        starts = FC.start_headings(PF.camera_yaw(cam), s["facing_starts"], first=yaws)   # the v0.6 starts exactly
        coarse = []
        for yaw in starts:
            x = list(self.prior)
            x[0], x[1], x[2] = rx, ry, yaw
            r = self._fit(prob, x, free=free_a, max_iter=s["coarse_iterations"] // 2)
            coarse.append({"start": yaw, "yaw": r["x"][2], "cost": r["cost"], "r": r})
        basins = FC.cluster(coarse, yaw=lambda c: c["yaw"], cost=lambda c: c["cost"], tol=s["facing_basin_deg"])
        chosen = FC.finalists(basins, n=int(s["facing_finalists"]), coarse_ratio=s["facing_coarse_ratio"],
                              max_n=int(s["facing_max_finalists"]))
        n_full = 0
        full = []
        for b in chosen[:max(1, int(s["facing_max_full_fits"]))]:
            # one full fit per basin. The extra starts exist to DISCOVER other orientations, not to re-roll limb-depth
            # configurations within one heading (limb_flips explores those): a basin containing an evidence-based
            # start (PF.facing_yaws, the v0.5/v0.6 starts) is represented by the cheapest of those, exactly as the
            # legacy search did; any other basin by its cheapest coarse member.
            legacy = [m for m in b["members"] if any(FC.circ(m["start"], y) < 1.0 for y in yaws)]
            rep = min(legacy or b["members"], key=lambda c: c["cost"])
            rb = self._fit(prob, list(rep["r"]["x"]), max_iter=s["coarse_iterations"])
            n_full += 1
            full.append({"start": rep["start"], "coarse_yaw": rep["yaw"], "coarse_cost": rep["cost"],
                         "yaw": rb["x"][2], "cost": rb["cost"], "data_cost": prob.data_cost(rb["x"]), "r": rb,
                         "basin_starts": [m["start"] for m in b["members"]],
                         "representative": "evidence-based start" if legacy else "cheapest coarse member"})
        final = FC.cluster(full, yaw=lambda c: c["yaw"], cost=lambda c: c["cost"], tol=s["facing_basin_deg"])
        amb = FC.ambiguity(final, s["ambiguity_ratio"])
        best = final[0]["members"][0]["r"]
        if self.templates_on and s.get("posture_hypotheses") and not self.template_fixed:
            best, prob = self.template_hypotheses(f, inp, best)
        best = self.limb_flips(prob, best, lift=True)
        best = self.limb_recovery(f, inp, prob, best)
        self.facing_alternatives = [{"yaw": round(FC.wrap(b["members"][0]["yaw"]), 2),
                                     "cost": round(b["cost"], 4),
                                     "data_cost": round(b["members"][0]["data_cost"], 4),
                                     "cost_ratio": round(b["cost"] / max(final[0]["cost"], 1e-12), 3),
                                     "x": list(b["members"][0]["r"]["x"])} for b in final[1:]]
        self.hypotheses.append({
            "frame": f, "kind": "facing", "search": "basins",
            "rule": "coarse fit from every start; converged yaws clustered into basins (circular distance < "
                    f"{s['facing_basin_deg']} deg); the best {int(s['facing_finalists'])} basins plus any within "
                    f"{s['facing_coarse_ratio']} x the best coarse cost fully optimised (at most "
                    f"{int(s['facing_max_finalists'])}), one full fit per basin from its evidence-based start (the v0.6 starts) "
                    "or else its cheapest coarse member; results clustered again; ambiguity between distinct final "
                    "basins only",
            "starts": [round(y, 2) for y in starts],
            "coarse_basins": [{"yaw": round(FC.wrap(b["yaw"]), 2), "cost": round(b["cost"], 4),
                               "starts": [round(m["start"], 2) for m in b["members"]],
                               "fully_optimised": b in chosen} for b in basins],
            "candidates": [{"start_yaw": round(c["start"], 2), "yaw": round(FC.wrap(c["yaw"]), 2),
                            "cost": round(c["cost"], 4), "data_cost": round(c["data_cost"], 4),
                            "coarse_cost": round(c["coarse_cost"], 4),
                            "coarse_basin_starts": [round(y, 2) for y in c["basin_starts"]],
                            "representative": c["representative"]} for c in full],
            "final_basins": [{"yaw": round(FC.wrap(b["yaw"]), 2), "cost": round(b["cost"], 4),
                              "converged_from": sorted({round(y, 2) for m in b["members"] for y in m["basin_starts"]})}
                             for b in final],
            "chosen_yaw": round(best["x"][2], 2), "second_best_ratio": amb["second_best_ratio"],
            "distinct_solutions": amb["distinct_solutions"], "ambiguous": amb["ambiguous"],
            "alternatives": [{k: v for k, v in a.items() if k != "x"} for a in self.facing_alternatives],
            "search_cost": {"coarse_fits": len(coarse), "full_fits": n_full,
                            "seconds": round(time.perf_counter() - t0, 3)},
            "initial_root": [round(rx, 3), round(ry, 3)], "initial_root_method": how})
        return best

    def template_hypotheses(self, f, inp, best):
        """v0.6: the posture's template variants as initialisation hypotheses at the first key frame. Each starts from
        the chosen facing with the variant's mean for the inferred parts (and its pelvis height when seated), is fitted
        fully, and is ranked by plausibility label first, then by the observation cost only (keypoints, extent,
        contacts), so a prior cannot win by being a prior. Everything is recorded."""
        names = PP.VARIANTS.get(self.posture, (self.template,))
        cands = []
        inferred = set(inp["inferred"]) | set(inp["hidden"])
        if not inferred and inp["torso_estimate"] == "reliable" and not self.pelvis_assumed:
            # every variant gives the same objective when nothing is inferred: nothing to choose
            self.hypotheses.append({"frame": f, "kind": "posture_template", "chosen": self.template,
                                    "rule": "skipped: no inferred part at the first key frame",
                                    "ambiguous": False, "candidates": []})
            return best, self.problem(f, inp)
        for name in names:
            self.set_template(name)
            prob = self.problem(f, inp)
            x = list(best["x"])
            for i in range(4, PF.N):
                if PF.NAMES[i].split(".")[0] in inferred or (PF.NAMES[i].startswith("torso.")
                                                            and inp["torso_estimate"] != "reliable"):
                    x[i] = self.tpl_mean[i]
            if self.pelvis is not None and self.posture == "seated" and self.pelvis_assumed:
                x[3] = min(max(self.pelvis[0], self.lo[3]), self.hi[3])
            r = self._fit(prob, x, max_iter=self.solver["coarse_iterations"])
            lo, hi = self.frame_bounds(f, r["x"])
            pl = PP.assess(r["x"], self.model, lo, hi, posture=self.posture, floor_z=self.floor,
                           seat_height=self.seat["height"] if self.seat else None)
            cands.append({"template": name, "r": r, "prob": prob, "data_cost": prob.data_cost(r["x"]),
                          "plausibility": pl})
        rank = {"plausible": 0, "questionable": 1, "implausible": 2}
        cands.sort(key=lambda c: (rank[c["plausibility"]["label"]], c["data_cost"]))
        win = cands[0]
        base = next((c for c in cands if c["template"] == PP.template_for(self.posture)), None)
        kept_base = False
        if base is not None and win is not base and \
                rank[base["plausibility"]["label"]] == rank[win["plausibility"]["label"]] and \
                base["data_cost"] <= self.solver["ambiguity_ratio"] * max(win["data_cost"], 1e-9):
            # an alternative variant must explain the observations clearly better to replace the posture's base
            # template; otherwise the choice would follow noise
            win, kept_base = base, True
        self.set_template(win["template"])
        amb = any(c is not win and rank[c["plausibility"]["label"]] == rank[win["plausibility"]["label"]]
                  and c["data_cost"] < self.solver["ambiguity_ratio"] * max(win["data_cost"], 1e-9) for c in cands)
        self.hypotheses.append({"frame": f, "kind": "posture_template", "chosen": win["template"],
                                "rule": "plausibility label first, then observation cost (priors excluded); the "
                                        "posture's base template is kept unless another is better by more than "
                                        "ambiguity_ratio",
                                "kept_base_template": kept_base,
                                "ambiguous": amb,
                                "candidates": [{"template": c["template"], "data_cost": round(c["data_cost"], 4),
                                                "plausibility": c["plausibility"]["label"],
                                                "plausibility_score": c["plausibility"]["score"],
                                                "issues": [i["kind"] for i in c["plausibility"]["issues"]]}
                                               for c in cands]})
        return win["r"], win["prob"]

    def limb_flips(self, prob, best, iters=None, lift=False):
        """Front/back depth ambiguity of each limb: mirror the limb's swing (kept when cheaper) and, with `lift`
        (first key frame only), try the geometric ray-sphere initialisations. A lifted candidate replaces the current
        solution only when its cost is below `lift_accept_ratio` x the current cost: near-equal costs are a genuine
        depth ambiguity (recorded as such) and the smoother/prior-closer original is kept."""
        if not self.solver["hypotheses"]:
            return best
        idx = {p: [PF.INDEX[f"{p}.{a}"] for a in PF.AXES[p]] for p in PARTS}
        for upper, lower in LIMB_FLIPS:
            i = PF.INDEX[f"{upper}.x"]
            alts = []
            if abs(best["x"][i] - self.prior[i]) >= 10:           # mirror the swing (front <-> back)
                x = list(best["x"])
                x[i] = 2 * self.prior[i] - x[i]
                alts.append(("mirrored swing", x))
            for how, x in (self.lifted(prob, best["x"], upper, lower) if lift else []):
                if any(abs(x[j] - best["x"][j]) > 10 for j in idx[upper] + idx[lower]):
                    alts.append((how, x))
            for how, x in alts:
                margin = 1.0 if how == "mirrored swing" else float(self.solver["lift_accept_ratio"])
                r = self._fit(prob, x, max_iter=iters or max(10, self.solver["max_iterations"] // 2))
                ratio = r["cost"] / max(best["cost"], 1e-9)
                # an alternative that converged back to (nearly) the same limb pose is not a second solution
                distinct = any(abs(r["x"][j] - best["x"][j]) > 10 for j in idx[upper] + idx[lower])
                self.hypotheses.append({"frame": prob_frame(prob), "kind": f"limb_depth:{upper}", "alternative": how,
                                        "alternative_cost_ratio": round(ratio, 3), "distinct_solution": distinct,
                                        "ambiguous": distinct and abs(1 - ratio) < self.solver["ambiguity_ratio"] - 1,
                                        "chosen": "alternative" if r["cost"] < margin * best["cost"] else "original"})
                if r["cost"] < margin * best["cost"]:
                    best = r
        return best

    def lifted(self, prob, x, upper, lower):
        """Geometric limb initialisations: from the fitted proximal joint, intersect the camera ray of the observed
        middle joint (elbow/knee) with a sphere of the model's segment length (front and back solutions), then the
        same for the end joint (wrist/ankle); converted to swing angles with zero twist. Up to 4 candidates."""
        side = upper.split("_")[0]
        names = {"upper_arm": ("shoulder", "elbow", "wrist"), "thigh": ("hip", "knee", "ankle")}[upper.split("_", 1)[1]]
        a_n, b_n, c_n = (f"{side}_{n}" for n in names)
        kp = {n: (u, v) for n, u, v, w in prob.observed_kp}
        if b_n not in kp:
            return []
        m = self.model
        w = m.world_transforms(*PF.to_pose(x, self.floor))
        l1 = math.sqrt(sum(c * c for c in m.offsets[lower])) * (self.leg_doc["knee_share"] if self.leg_doc and "thigh" in upper else 1.0)
        l2 = m.landmarks[c_n][1][1]
        cam, raster = prob.cam, prob.raster

        def sphere_hits(centre, length, uv):
            o, d = ray(cam, raster, uv[0], uv[1], prob.k)
            oc = [o[i] - centre[i] for i in range(3)]
            b = sum(d[i] * oc[i] for i in range(3))
            c = sum(v * v for v in oc) - length * length
            disc = b * b - c
            ts = [-b] if disc < 0 else [-b - math.sqrt(disc), -b + math.sqrt(disc)]
            return [[o[i] + d[i] * t for i in range(3)] for t in ts if t > 0]

        def swing(base_rot, direction):
            v = K.mat3_vec(K.mat3_t(base_rot), direction)
            n = math.sqrt(sum(c * c for c in v)) or 1.0
            v = [c / n for c in v]
            ax = math.degrees(math.asin(max(-1.0, min(1.0, v[2]))))
            az = math.degrees(math.atan2(-v[0], v[1]))
            return ax, az

        s_pt = K.apply(w[upper], (0.0, 0.0, 0.0))
        r_up = w[upper][0]
        cur_up = K.euler_xyz(tuple(x[PF.INDEX[f"{upper}.{a}"]] for a in "xyz"))
        base_up = K.mat3_mul(r_up, K.mat3_t(cur_up))          # world rotation of the limb's rest frame
        out = []
        for i, e in enumerate(sphere_hits(s_pt, l1, kp[b_n])):
            d1 = [e[j] - s_pt[j] for j in range(3)]
            ax, az = swing(base_up, d1)
            xn = list(x)
            xn[PF.INDEX[f"{upper}.x"]], xn[PF.INDEX[f"{upper}.y"]], xn[PF.INDEX[f"{upper}.z"]] = ax, 0.0, az
            if c_n in kp:
                w2 = m.world_transforms(*PF.to_pose(xn, self.floor))
                e2 = K.apply(w2[lower], (0.0, 0.0, 0.0))
                for jj, wpt in enumerate(sphere_hits(e2, l2, kp[c_n])):
                    v = K.mat3_vec(K.mat3_t(w2[lower][0]), [wpt[k] - e2[k] for k in range(3)])
                    cur_lo = K.rot_x(math.radians(xn[PF.INDEX[f"{lower}.x"]]))
                    v = K.mat3_vec(cur_lo, v)                  # into the hinge's rest frame
                    hinge = math.degrees(math.atan2(v[2], v[1]))
                    xh = list(xn)
                    xh[PF.INDEX[f"{lower}.x"]] = hinge
                    out.append((f"lifted {'near' if i == 0 else 'far'}/{'near' if jj == 0 else 'far'}",
                                PF.clip(xh, self.lo, self.hi)))
            else:
                out.append((f"lifted {'near' if i == 0 else 'far'}", PF.clip(xn, self.lo, self.hi)))
        return out

    # ---------------------------------------------------------- v0.7 R4-A: limb recovery

    def limb_keypoints(self, prob, upper):
        """(shoulder, elbow, wrist) or (hip, knee, ankle) names of a limb, and the middle / end joints that have a
        usable keypoint in this problem: {name: (u, v, sigma_px, weight)}."""
        side = upper.split("_")[0]
        a_n, b_n, c_n = (f"{side}_{n}" for n in LIMB_JOINTS[upper.split("_", 1)[1]])
        seen = {n: (u, v, prob.sigma * PF.PROXY_TOLERANCE.get(n, 1.0), w) for n, u, v, w in prob.observed_kp if n in (b_n, c_n)}
        return (a_n, b_n, c_n), seen

    def limb_evidence(self, prob, x, upper):
        """How far the fitted limb is from its own keypoints: the largest distance of the middle and end joint from
        their keypoints in sigma units, and their robust cost (the two keypoints' share of the data cost)."""
        _, seen = self.limb_keypoints(prob, upper)
        if not seen:
            return None
        lm2d, _ = prob.landmarks_2d(x)
        worst, cost = 0.0, 0.0
        for n, (u, v, sg, w) in seen.items():
            e = math.hypot(lm2d[n][0] - u, lm2d[n][1] - v) / sg
            worst = max(worst, e)
            cost += 0.5 * w * (e * PF._rho(e, prob.loss, prob.kloss)) ** 2
        return {"worst_sigma": worst, "cost": cost, "keypoints": sorted(seen)}

    def ik_candidates(self, prob, x, upper, lower, lo, hi):
        """Two-bone ray solutions of one limb: from the fitted proximal joint, the camera ray of the middle joint's
        keypoint is cut with a sphere of the upper segment's length (nearer and farther point), and the ray of the
        end joint's keypoint with a sphere of the lower segment's length around each of them. For every pair the
        limb's four angles follow in closed form: the upper segment points at the middle joint and is twisted so
        that its hinge axis is normal to the plane of the two segments, and the hinge takes the angle between them
        in its own bending direction (never a hyperextension). Clipped to the joint limits. At most 4 candidates;
        none without both keypoints."""
        (a_n, b_n, c_n), seen = self.limb_keypoints(prob, upper)
        if b_n not in seen or c_n not in seen:
            return []
        m = self.model
        w = m.world_transforms(*PF.to_pose(x, self.floor))
        l1 = math.sqrt(sum(c * c for c in m.offsets[lower]))
        lm = l1 * self.leg_doc["knee_share"] if self.leg_doc and "thigh" in upper else l1           # (v0.8 R4C) where the detected joint lies
        l2 = abs(m.landmarks[c_n][1][1])
        cam, raster = prob.cam, prob.raster
        hinge = PF.INDEX[f"{lower}.x"]
        sign = 1.0 if self.hi[hinge] > 0 else -1.0            # elbows bend positive, knees negative

        def sphere_hits(centre, length, uv):
            o, d = ray(cam, raster, uv[0], uv[1], prob.k)
            oc = [o[i] - centre[i] for i in range(3)]
            b = sum(d[i] * oc[i] for i in range(3))
            c = sum(v * v for v in oc) - length * length
            disc = b * b - c
            ts = [-b] if disc <= 0 else [-b - math.sqrt(disc), -b + math.sqrt(disc)]
            return [[o[i] + d[i] * t for i in range(3)] for t in ts if t > 0]

        def unit(v):
            n = math.sqrt(sum(c * c for c in v))
            return ([c / n for c in v], n) if n > 1e-9 else (None, 0.0)

        s_pt = K.apply(w[upper], (0.0, 0.0, 0.0))
        cur_up = K.euler_xyz(tuple(x[PF.INDEX[f"{upper}.{a}"]] for a in "xyz"))
        base_up = K.mat3_mul(w[upper][0], K.mat3_t(cur_up))    # world rotation of the limb's rest frame
        z_now = (w[upper][0][2], w[upper][0][5], w[upper][0][8])
        out = []
        for i, e in enumerate(sphere_hits(s_pt, lm, seen[b_n][:2])):
            y, n1 = unit([e[j] - s_pt[j] for j in range(3)])
            if y is None:
                continue
            e_at = [s_pt[j] + y[j] * l1 for j in range(3)]     # the elbow / knee the model can actually reach
            for jj, wpt in enumerate(sphere_hits(e_at, l2, seen[c_n][:2])):
                d2, n2 = unit([wpt[j] - e_at[j] for j in range(3)])
                if d2 is None:
                    continue
                c = sum(a * b for a, b in zip(d2, y))
                perp, n = unit([d2[j] - c * y[j] for j in range(3)])
                if perp is None:                                # straight limb: keep the present bending plane
                    zc = sum(a * b for a, b in zip(z_now, y))
                    perp, _ = unit([z_now[j] - zc * y[j] for j in range(3)])
                    if perp is None:
                        continue
                    z, theta = perp, 0.0
                else:
                    z = [sign * v for v in perp]
                    theta = sign * math.degrees(math.atan2(n, c))
                xa = (y[1] * z[2] - y[2] * z[1], y[2] * z[0] - y[0] * z[2], y[0] * z[1] - y[1] * z[0])
                r_world = (xa[0], y[0], z[0], xa[1], y[1], z[1], xa[2], y[2], z[2])
                ex, ey, ez = K.matrix_to_euler_xyz(K.mat3_mul(K.mat3_t(base_up), r_world))
                xn = list(x)
                xn[PF.INDEX[f"{upper}.x"]], xn[PF.INDEX[f"{upper}.y"]], xn[PF.INDEX[f"{upper}.z"]] = ex, ey, ez
                xn[hinge] = theta
                out.append((f"rays {'near' if i == 0 else 'far'}/{'near' if jj == 0 else 'far'}", PF.clip(xn, lo, hi)))
        return out

    def limb_recovery(self, f, inp, prob, best, prev=None, x_prev=None, gap=1.0):
        """(v0.7 R4-A) A limb whose elbow / wrist (knee / ankle) lies more than `limb_residual_trigger` sigma from its
        keypoint after the ordinary fit is contradicted by the picture. This happens when the fit sits in a local
        minimum: a hinge held on its limit because the first-order evidence points to the mirrored, hyperextended
        bend; a limb warm-started from another pose (a cut, a wrong first frame); or a temporal term that makes the
        old pose cheaper than the observed one. Such a limb is started again from its two-bone ray solutions
        (`ik_candidates`). On a later key frame the limb's own temporal sigma is widened to the frame distance for
        these fits (sigma x frames since the previous key: the per-frame sigma is a speed, and key frames are
        several frames apart). The cheapest fit replaces the ordinary one only if the limb's keypoint cost falls by
        the solver's `ambiguity_ratio` and the whole observation cost does not rise. Joint limits are untouched.
        Every test is recorded."""
        if not self.solver.get("limb_recovery"):
            return best
        trig = float(self.solver["limb_residual_trigger"])
        lo, hi = self.frame_bounds(f, best["x"])
        for upper, lower in LIMB_FLIPS:
            ev = self.limb_evidence(prob, best["x"], upper)
            if not ev or ev["worst_sigma"] <= trig:
                continue
            idx = [PF.INDEX[f"{upper}.{a}"] for a in PF.AXES[upper]] + [PF.INDEX[f"{lower}.x"]]
            if any(i in inp["fixed"] for i in idx):
                continue
            relaxed = None
            if x_prev is not None:
                sigma = self.solver["temporal_angle_sigma_deg"] * max(1, f - prev)
                relaxed = {i: sigma for i in idx}

            def fresh():
                if x_prev is None:
                    return self.problem(f, inp)
                pr = self.problem(f, inp, temporal=x_prev, tw=self.solver["temporal_weight"] / gap)
                pr.tscale_over = {**(getattr(prob, "tscale_over", None) or {}), **relaxed}
                return pr
            cands = [("ordinary fit, limb sigma widened", list(best["x"]))] if x_prev is not None else []
            cands += self.ik_candidates(prob, best["x"], upper, lower, lo, hi)
            tried = []
            for how, x0 in cands:
                pr = fresh()
                r = self._fit(pr, x0, max_iter=self.solver["max_iterations"])
                e1 = self.limb_evidence(prob, r["x"], upper)
                tried.append({"start": how, "cost": r["cost"], "limb_cost": e1["cost"],
                              "worst_sigma": e1["worst_sigma"], "data_cost": prob.data_cost(r["x"]), "r": r, "pr": pr})
            doc = {"frame": f, "limb": upper, "trigger_sigma": round(ev["worst_sigma"], 2),
                   "keypoints": ev["keypoints"], "limb_cost": round(ev["cost"], 4),
                   "candidates": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in t.items()
                                   if k not in ("r", "pr")} for t in tried], "accepted": False}
            if tried:
                win = min(tried, key=lambda t: t["cost"])
                d0 = prob.data_cost(best["x"])
                ok = win["limb_cost"] * self.solver["ambiguity_ratio"] < ev["cost"] and win["data_cost"] <= d0
                doc.update(chosen=win["start"], accepted=ok, limb_cost_after=round(win["limb_cost"], 4),
                           data_cost_ratio=round(win["data_cost"] / max(d0, 1e-12), 4),
                           hinge_before=round(best["x"][idx[-1]], 2), hinge_after=round(win["r"]["x"][idx[-1]], 2))
                # (v0.7 R4.1-A) the outcome that is NOT kept here stays a candidate for the decision over the shot
                keep_alt = win["r"]["x"] if not ok else best["x"]
                self.__dict__.setdefault("limb_alt", {}).setdefault(f, {}).setdefault(upper, []).append(
                    ("ordinary fit (recovery accepted on this key frame)" if ok else
                     f"recovery not accepted on this key frame ({win['start']})", [keep_alt[i] for i in idx]))
                if ok:
                    best = win["r"]
                    if relaxed:
                        self.limb_relaxed.setdefault(f, {}).update(relaxed)
                    lo, hi = self.frame_bounds(f, best["x"])
            self.limb_log.append(doc)
        return best

    # ---------------------------------------------------------- v0.7 R4-E: arm depth along the segment

    def mask_field(self, f, inp):
        """Distance (px) of a picture point from this person's own mask: 0 inside, growing outside. None without a
        mask. Grid of `silhouette_downscale`; cached per frame."""
        cache = self.__dict__.setdefault("_mask_fields", {})
        if f in cache:
            return cache[f]
        masks = self.ctx.get("masks")
        rle = masks(f, inp["detection"]) if masks and inp.get("detection") else None
        field = None
        if rle is not None:
            fac = int(self.solver["silhouette_downscale"])
            cells = SIL.decode_grid(rle, fac)
            if cells:
                gw, gh = self.ctx["raster"].width // fac, self.ctx["raster"].height // fac
                dist = {c: 0 for c in cells}
                ring, d = list(cells), 0
                while ring and d < 24:
                    d += 1
                    nxt = []
                    for r, c in ring:
                        for q in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                            if q not in dist and 0 <= q[0] < gh and 0 <= q[1] < gw:
                                dist[q] = d
                                nxt.append(q)
                    ring = nxt

                def field(u, v, dist=dist, fac=fac, far=d + 1):
                    return fac * dist.get((int(v // fac), int(u // fac)), far)
        cache[f] = field
        return field

    def mask_cost(self, prob, x, upper, lower, field) -> float:
        """Cost of the parts of an arm that have NO usable keypoint lying outside the person's mask: the wrist and the
        middle of the forearm when the wrist keypoint is weak, the elbow when the elbow keypoint is weak. Where a
        keypoint is usable it decides, and the mask is not consulted."""
        if field is None:
            return 0.0
        (a_n, b_n, c_n), seen = self.limb_keypoints(prob, upper)
        if b_n in seen and c_n in seen:
            return 0.0
        lm, w = prob.landmarks_2d(x)
        pts = []
        # (v0.7 R4.1-B) a joint outside the picture cannot lie under the mask; costing it folded the forearm of a
        # person cut off at the elbows back into the picture. Only where the solved joint is outside the picture
        # too: a joint whose keypoint is out of frame but that the solution draws inside the picture must still lie
        # on the person (else a forearm swung onto the background costs nothing; t001 shot B, wrist on the bottom row)
        gone = set()
        if self.solver.get("limb_segment"):
            inp = (self.__dict__.get("_cur_inputs") or {}).get(prob.frame) or {}
            rs = self.ctx["raster"]
            gone = {n for n in (b_n, c_n) if self.out_of_frame(inp, n)
                    and not (0.0 <= lm[n][0] < rs.width and 0.0 <= lm[n][1] < rs.height)}
        if b_n not in seen and b_n not in gone:
            pts.append(lm[b_n])
        if c_n not in seen and c_n not in gone:
            pts.append(lm[c_n])
            pts.append(tuple((lm[b_n][i] + lm[c_n][i]) / 2 for i in range(3)))
        sg = 2.0 * prob.sigma
        wt = float(self.solver.get("limb_mask_weight", 1.0))
        return 0.5 * wt * sum((field(u, v) / sg) ** 2 for u, v, d in pts if d > 0)

    def limb_paths(self, sol, keys, inputs):
        """(v0.7 R4-E) The depth of an arm is ambiguous in one picture: the mirrored elbow explains the same
        keypoints. Chosen per key frame, the two solutions alternate. Here every key frame gets its candidates (the
        solved pose, the two-bone ray solutions fitted with only the arm free, and, where the wrist keypoint is weak,
        a grid of elbow angles), each with its observation and prior cost plus the mask cost of parts without a
        usable keypoint. One path through all key frames is chosen that minimises the summed cost and the change of
        the arm's angles between key frames (the solver's temporal weight, sigma x frames between the keys). Key
        frames where another depth costs about the same are counted, and an arm undecided on half of them is
        flagged."""
        if not self.solver.get("limb_paths") or len(keys) < 2:
            return
        s = self.solver
        tw, sig, ratio = s["temporal_weight"], s["temporal_angle_sigma_deg"], s["ambiguity_ratio"]
        docs = []
        for upper, lower in LIMB_FLIPS:
            if not upper.endswith("upper_arm"):
                continue
            idx = [PF.INDEX[f"{upper}.{a}"] for a in PF.AXES[upper]] + [PF.INDEX[f"{lower}.x"]]
            nodes = []
            for f in keys:
                inp, x = inputs[f], sol[f]["x"]
                prob = self.problem(f, inp)
                field = self.mask_field(f, inp)
                cands = [{"how": "solved", "x": list(x)}]
                if not any(i in inp["fixed"] for i in idx) and upper not in inp["hidden"]:
                    lo, hi = self.frame_bounds(f, x)
                    starts = self.ik_candidates(prob, x, upper, lower, lo, hi)
                    fit = bool(starts)
                    if not starts:
                        (_, b_n, c_n), seen = self.limb_keypoints(prob, upper)
                        if field is not None and c_n not in seen:
                            for fa in (0.0, 30.0, 60.0, 90.0, 120.0):
                                for tw_ in (0.0, -45.0, 45.0):
                                    xn = list(x)
                                    xn[idx[-1]] = fa
                                    xn[idx[1]] = x[idx[1]] + tw_
                                    starts.append((f"grid elbow {fa:.0f} twist {tw_:+.0f}", PF.clip(xn, lo, hi)))
                    for how, x0 in starts:
                        xc = self._fit(prob, x0, free=idx, max_iter=15)["x"] if fit else x0
                        if any(max(abs(xc[i] - c["x"][i]) for i in idx) < 10.0 for c in cands):
                            continue
                        cands.append({"how": how, "x": list(xc)})
                for c in cands:
                    c["mask"] = self.mask_cost(prob, c["x"], upper, lower, field)
                    c["raw"] = 0.5 * sum(v * v for v in prob.residuals(c["x"])) + c["mask"]
                    # the solved pose carries the temporal evidence of the fit; an alternative must explain this
                    # frame better by the ambiguity ratio to stand level with it (measured: without this margin the
                    # path followed priors on frames with missing keypoints)
                    c["cost"] = c["raw"] * (1.0 if c["how"] == "solved" else ratio)
                nodes.append(cands)
            if all(len(c) == 1 for c in nodes):
                continue
            # dynamic programme over the key frames
            best = [[c["cost"] for c in nodes[0]]]
            back = []
            for k in range(1, len(keys)):
                gapf = max(1, keys[k] - keys[k - 1])
                row, brow = [], []
                for c in nodes[k]:
                    opts = [best[-1][j] + 0.5 * tw * sum(((c["x"][i] - p["x"][i]) / (sig * gapf)) ** 2 for i in idx)
                            for j, p in enumerate(nodes[k - 1])]
                    j = min(range(len(opts)), key=opts.__getitem__)
                    row.append(opts[j] + c["cost"])
                    brow.append(j)
                best.append(row)
                back.append(brow)
            j = min(range(len(best[-1])), key=best[-1].__getitem__)
            path = [j]
            for brow in reversed(back):
                j = brow[j]
                path.append(j)
            path.reverse()
            changed, undecided = [], []
            for k, f in enumerate(keys):
                c = nodes[k][path[k]]
                alt = min((o["raw"] for o in nodes[k] if o is not c and
                           max(abs(o["x"][i] - c["x"][i]) for i in idx) > 25.0), default=None)
                if alt is not None and alt <= ratio * max(c["raw"], 1e-9):
                    undecided.append(f)
                if path[k] != 0:
                    x = list(sol[f]["x"])
                    for i in idx:
                        x[i] = c["x"][i]
                    sol[f] = {**sol[f], "x": x, "source": "key_fit"}
                    changed.append({"frame": f, "candidate": c["how"], "mask_cost": round(c["mask"], 4),
                                    "cost": round(c["cost"], 4), "solved_cost": round(nodes[k][0]["cost"], 4)})
            amb = len(undecided) * 2 >= len(keys)
            docs.append({"limb": upper, "key_frames": len(keys), "candidates_per_key_max": max(len(c) for c in nodes),
                         "changed": changed, "undecided_key_frames": undecided, "ambiguous": amb})
            if amb:
                self.flags.append({"frame": None, "flag": f"limb_depth_unresolved:{upper}",
                                   "detail": f"on {len(undecided)} of {len(keys)} key frames another depth of the "
                                             "arm explains the picture about as well; the smoothest path was taken"})
        self.hypotheses = [h for h in self.hypotheses if h.get("kind") != "limb_depth_path"]
        if docs:
            self.hypotheses.append({
                "frame": keys[0], "kind": "limb_depth_path", "ambiguous": any(d["ambiguous"] for d in docs),
                "rule": "per arm: candidates on every key frame (solved pose; two-bone ray solutions fitted with only "
                        "the arm free; a grid of elbow angles where the wrist keypoint is weak), cost = observations "
                        "and priors + mask cost of parts without a usable keypoint; one path over the segment "
                        "minimising cost + change of the arm's angles between key frames; undecided = another depth "
                        f"within ambiguity_ratio {ratio}", "limbs": docs})

    # ---------------------------------------------------------- v0.7 R4.1-A: limbs decided over the shot

    def limb_rot(self, x, upper):
        return K.euler_xyz(tuple(x[PF.INDEX[f"{upper}.{a}"]] for a in "xyz"))

    @staticmethod
    def rot_angle(ra, rb) -> float:
        """Angle (deg, 0..180) of the rotation that takes ra to rb: no Euler triple, no wrapping."""
        m = K.mat3_mul(K.mat3_t(ra), rb)
        return math.degrees(math.acos(max(-1.0, min(1.0, (m[0] + m[4] + m[8] - 1.0) / 2.0))))

    def limb_motion(self, fa, fb, upper, inputs, xa):
        """(v0.7 R4.1-A) Angle change (deg) of a limb that its own 2D keypoints show between two frames: the middle
        joint's keypoint relative to the proximal one, and the end joint's relative to the middle one, are compared
        between the frames; a displacement of d px of a segment that is L px long in the picture is a turn of about
        d / L rad. Two measures, the larger counts: segment vectors as medians over five frames centred on each frame,
        less two keypoint sigma (noise is not motion, a ramp is); and medians over each frame and the four frames
        beyond it, away from the other frame, less six keypoint sigma (a large change within one frame, a cut or a
        snap, that centred medians would split). Returns
        (upper segment, hinge) or None when a needed keypoint is not a detected, usable one on both frames: without
        evidence nothing is said about motion. Only detected keypoints count (weight >= detected_min_weight)."""
        cache = self.__dict__.setdefault("_limb_motion", {})
        key = (fa, fb, upper)
        if key in cache:
            return cache[key]
        out = None
        ia, ib = inputs.get(fa), inputs.get(fb)
        if ia and ib:
            side = upper.split("_")[0]
            a_n, b_n, c_n = (f"{side}_{n}" for n in LIMB_JOINTS[upper.split("_", 1)[1]])
            wmin = float(self.solver["detected_min_weight"])

            def raw(inp):
                got = {n: inp["kps"][n] for n in (a_n, b_n, c_n) if n in inp["kps"] and inp["kps"][n][2] >= wmin}
                return got if len(got) == 3 else None

            def med(vals):
                vals = sorted(vals)
                return vals[len(vals) // 2]

            def pts(frames):
                # the segment vectors (proximal -> middle, middle -> end) as medians over `frames`
                got = [r for r in (raw(inputs[g]) for g in frames if inputs.get(g)) if r]
                if not got:
                    return None
                return (tuple(med([r[b_n][i] - r[a_n][i] for r in got]) for i in (0, 1)),
                        tuple(med([r[c_n][i] - r[b_n][i] for r in got]) for i in (0, 1)))
            lo_f, hi_f = min(fa, fb), max(fa, fb)
            if raw(ia) and raw(ib):
                # centred: the frame and two on either side (overlapping windows: noise is not motion, a ramp is);
                # outward: the frame and four beyond it, away from the other frame (a change that happens between
                # the two frames, even within one frame - a cut, a snap - is kept whole)
                c_lo, c_hi = pts(range(lo_f - 2, lo_f + 3)), pts(range(hi_f - 2, hi_f + 3))
                o_lo, o_hi = pts(range(lo_f - 4, lo_f + 1)), pts(range(hi_f, hi_f + 5))
                prob = self.problem(fa, ia)
                lm, _ = prob.landmarks_2d(xa)
                depth = lm[a_n][2]
                if depth > 0 and c_lo and c_hi and o_lo and o_hi:
                    lower = upper.replace("upper_arm", "forearm").replace("thigh", "shin")
                    ppm = intrinsics(prob.cam, prob.raster)["fx"] / depth
                    l1 = math.sqrt(sum(c * c for c in self.model.offsets[lower])) * ppm
                    l2 = abs(self.model.landmarks[c_n][1][1]) * ppm
                    sg = prob.sigma

                    def turn(k, length):
                        dc = math.hypot(c_hi[k][0] - c_lo[k][0], c_hi[k][1] - c_lo[k][1]) - 2.0 * sg
                        do = math.hypot(o_hi[k][0] - o_lo[k][0], o_hi[k][1] - o_lo[k][1]) - 6.0 * sg
                        return min(180.0, math.degrees(max(0.0, dc, do) / max(length, 1e-6)))
                    e_up = turn(0, l1)
                    out = (e_up, min(180.0, e_up + turn(1, l2)))
        cache[key] = out
        return out

    def evidence_sigma(self, frames, f, inputs, x, base=None, fallback=None):
        """(v0.7 R4.1-A) Temporal sigma of the LIMB angles of frame f: sqrt(sigma^2 + (factor x e)^2), e = the largest
        angle change the limb's keypoints show between any two of `frames` (the frame itself and the frames its
        temporal target is made from). A limb the picture shows at rest keeps the plain sigma, however far the
        candidate solutions lie apart, so a change of solution that the picture does not show is not made cheaper by
        its own size. A limb without evidence keeps the plain sigma (it follows its key frames). Torso and head take
        `fallback` (the R4 rule: widened by the change of the solution)."""
        out = dict(base or {})
        s0, kf = self.solver["temporal_angle_sigma_deg"], float(self.solver.get("temporal_evidence_factor", 1.0))
        dead = float(self.solver.get("temporal_motion_deadband_deg", 0.0))
        fb = fallback or {}
        limb_idx = set()
        for upper, lower in LIMB_FLIPS:
            idx_u = [PF.INDEX[f"{upper}.{a}"] for a in PF.AXES[upper]]
            ih = PF.INDEX[f"{lower}.x"]
            limb_idx.update(idx_u + [ih])
            ev, seen = (0.0, 0.0), False
            for i, fa in enumerate(frames):
                for fb_ in frames[i + 1:]:
                    m = self.limb_motion(fa, fb_, upper, inputs, x)
                    if m is not None:
                        seen = True
                        ev = (max(ev[0], m[0]), max(ev[1], m[1]))
            if not seen:
                # no keypoint evidence of this limb's motion on these frames (joints missing, weak, or outside the
                # picture): the plain sigma, so the frame follows the interpolation between its key frames. Widening
                # by the change of the solution itself (the R4 rule) let such a limb snap within one frame.
                continue
            # the R4 dead band (temporal_motion_deadband_deg): a change below it is what keypoint noise produces
            # between two fits of a part at rest, and widening for it removed the smoothing exactly where it is
            # needed (synthetic "noise" scene: mean yaw error 17.5 deg without it, test bound 16)
            ev = tuple(max(0.0, v - dead) for v in ev)
            for i in idx_u:
                out[i] = math.sqrt(s0 * s0 + (kf * ev[0]) ** 2)
            out[ih] = math.sqrt(s0 * s0 + (kf * ev[1]) ** 2)
        for i, v in fb.items():
            if i not in limb_idx:
                out[i] = max(out.get(i, 0.0), v)
        return out

    @staticmethod
    def out_of_frame(inp, name) -> bool:
        """(v0.7 R4.1-B) The joint lies outside the picture (reliability state out_of_frame)."""
        k = ((inp.get("reliability") or {}).get("keypoints") or {}).get(name)
        return bool(k and k.get("state") == "out_of_frame")

    def limb_tracks(self, sol, keys, inputs):
        """(v0.7 R4.1-A) One decision per limb over the shot. R4 accepted or rejected a recovered limb on each key
        frame on its own, and chose the depth of the arms only; where neighbouring key frames ended in different
        solutions, the limb jumped between them. Here every limb (both arms, both legs) gets, on every key frame,
        the candidates
            solved      the limb as the key-frame pass left it (ordinary fit, or the recovery it accepted there),
            other       the limb before / after the recovery test of that key frame (whichever was not kept),
            rays        the two-bone ray solutions, fitted with only the limb free,
            grid        (arms, weak wrist, mask) a grid of elbow angles,
            carried     every candidate of the neighbouring key frames that is a different solution, fitted here
                        with only the limb free, so that a solution can persist from key frame to key frame,
        each with its observation and prior cost (plus the mask cost of parts without a usable keypoint). One path
        through all key frames is chosen by dynamic programming: summed candidate cost + cost of the change between
        neighbouring key frames. The change is measured on rotations (angle between the upper segment's rotations,
        and the hinge difference) against sigma_step = sqrt(sigma^2 x frames + (factor x e)^2) (setting limb_step_gap), e = the angle change
        the limb's 2D keypoints show between the two key frames (`limb_motion`). A fast gesture that the keypoints
        show is therefore free; a change of solution that they do not show has to pay for itself in observation
        cost, once on the way in and once on the way out. Joint limits are untouched (candidates are clipped)."""
        bnd = getattr(self, "_bounds", None) or {}
        inner = list(keys)
        out_sol = sol
        if bnd:                       # (v0.7 R11-A) unchanged neighbours outside a refit window: fixed path ends
            keys = ([bnd["start"][0]] if "start" in bnd else []) + inner + ([bnd["end"][0]] if "end" in bnd else [])
            sol = {**sol, **{bf: {"x": list(bx_), "source": "boundary"} for bf, bx_ in bnd.values()}}
        if len(keys) < 2:
            return
        fixed_k = {k for k, f in enumerate(keys) if f not in inner}
        s = self.solver
        tw, sig, ratio = s["temporal_weight"], s["temporal_angle_sigma_deg"], s["ambiguity_ratio"]
        kf = float(s.get("temporal_evidence_factor", 1.0))
        alts = self.__dict__.get("limb_alt", {})
        self._cur_inputs = inputs
        docs = []
        for upper, lower in LIMB_FLIPS:
            arm = upper.endswith("upper_arm")
            idx = [PF.INDEX[f"{upper}.{a}"] for a in PF.AXES[upper]] + [PF.INDEX[f"{lower}.x"]]
            ih = idx[-1]

            def differs(xa, xb, deg):
                return (self.rot_angle(self.limb_rot(xa, upper), self.limb_rot(xb, upper)) > deg or
                        abs(xa[ih] - xb[ih]) > deg)
            probs, fields, free, nodes, told = [], [], [], [], []
            for f in keys:
                inp, x = inputs[f], sol[f]["x"]
                prob = self.problem(f, inp)
                field = self.mask_field(f, inp) if arm else None
                told.append(arm and bool({upper, lower} & set(inp.get("arm_visibility") or ()) or
                                         upper.split("_")[0] in (inp.get("arm_hanging") or ()) or upper.split("_")[0] in self.palms(f)))
                cands = [{"how": "solved", "x": list(x), "margin": False}]
                # an arm with a weak wrist is decided with the mask (R4-E); a leg without usable keypoints is
                # left to its prior: off-screen legs are not fitted to anything
                ok = (not any(i in inp["fixed"] for i in idx) and upper not in inp["hidden"]
                      and (arm or upper not in inp["inferred"]) and f in inner)
                if ok:
                    lo, hi = self.frame_bounds(f, x)
                    for how, xl in (alts.get(f) or {}).get(upper, []):
                        xn = list(x)
                        for i, v in zip(idx, xl):
                            xn[i] = v
                        if not any(not differs(xn, c["x"], 10.0) for c in cands):
                            cands.append({"how": how, "x": PF.clip(xn, lo, hi), "margin": False})
                    if arm and (inp.get("arm_visibility") or inp.get("arm_hanging") or self.palms(f)):      # (v0.8 R3A) the key-frame pass did not
                        xn = self._fit(prob, x, free=idx, max_iter=15)["x"]                # know the arm evidence
                        cands.append({"how": "solved, fitted with the arm evidence", "x": list(xn), "margin": False})
                    if arm and s.get("elbow_starts"):         # (v0.8 R3B-0) a straight elbow that cannot leave its limit
                        for how, x0 in ES.starts(prob, cands[-1]["x"], upper, lower, lo, hi):
                            xn = self._fit(prob, x0, free=idx, max_iter=20)["x"]
                            if all(self.arm_differs(prob, xn, c["x"], upper, lower) for c in cands):
                                cands.append({"how": how, "x": list(xn), "margin": False})
                    starts = self.ik_candidates(prob, x, upper, lower, lo, hi)
                    fit = bool(starts)
                    if not starts and arm:
                        (_, b_n, c_n), seen = self.limb_keypoints(prob, upper)
                        # (R4.1-B) also for a wrist outside the picture: mask_cost does not cost a joint the
                        # solution puts beyond the edge, and does cost one it draws inside the picture off the person
                        if field is not None and c_n not in seen:
                            for fa in (0.0, 30.0, 60.0, 90.0, 120.0):
                                for tw_ in (0.0, -45.0, 45.0):
                                    xn = list(x)
                                    xn[ih] = fa
                                    xn[idx[1]] = x[idx[1]] + tw_
                                    starts.append((f"grid elbow {fa:.0f} twist {tw_:+.0f}", PF.clip(xn, lo, hi)))
                    for how, x0 in starts:
                        xc = self._fit(prob, x0, free=idx, max_iter=15)["x"] if fit else x0
                        if any(not differs(xc, c["x"], 10.0) for c in cands):
                            continue
                        cands.append({"how": how, "x": list(xc), "margin": True})
                probs.append(prob)
                fields.append(field)
                free.append(ok)
                nodes.append(cands)
            if all(len(c) == 1 for c in nodes):
                continue
            # carried candidates: a different solution of a neighbouring key frame, fitted here
            own = [list(c) for c in nodes]
            for k, f in enumerate(keys):
                if not free[k]:
                    continue
                for j in (k - 1, k + 1):
                    if not 0 <= j < len(keys):
                        continue
                    for c in own[j]:
                        x0 = list(sol[f]["x"])
                        for i in idx:
                            x0[i] = c["x"][i]
                        if any(not differs(x0, o["x"], 25.0) for o in nodes[k]):
                            continue
                        lo, hi = self.frame_bounds(f, x0)
                        xc = self._fit(probs[k], PF.clip(x0, lo, hi), free=idx, max_iter=8)["x"]
                        if any(not differs(xc, o["x"], 10.0) for o in nodes[k]):
                            continue
                        nodes[k].append({"how": f"carried from the {'previous' if j < k else 'next'} key frame ({c['how']})",
                                         "x": list(xc),
                                         "margin": c["margin"]})
            for k in range(len(keys)):
                for c in nodes[k]:
                    c["mask"] = self.mask_cost(probs[k], c["x"], upper, lower, fields[k]) if arm else 0.0
                    c["raw"] = 0.5 * sum(v * v for v in probs[k].residuals(c["x"])) + c["mask"]
                    # (v0.8 R3A) without the hanging-arm prior: whether the PICTURE decides is judged on this alone
                    c["seen"] = c["raw"] - (probs[k].prior_only_cost(c["x"]) if arm else 0.0)
                    # a candidate that neither the key-frame pass nor its recovery test produced must explain the
                    # frame better by the ambiguity ratio to stand level (R4: without it the path follows priors)
                    # (v0.8 R3A) not where the picture or the hanging-arm test says something of this arm: the key-frame
                    # pass did not know that, so its solution has no claim of its own there
                    c["cost"] = c["raw"] * (ratio if c["margin"] and not told[k] else 1.0)
                    c["rot"] = self.limb_rot(c["x"], upper)

            def step(k, p, c):
                gapf = max(1, keys[k] - keys[k - 1])
                m = self.limb_motion(keys[k - 1], keys[k], upper, inputs, sol[keys[k - 1]]["x"]) or (0.0, 0.0)
                # "sqrt": sigma^2 x frames (a random walk); "linear": (sigma x frames)^2 (a constant speed, as the
                # R4 arm path); "arms_linear" (default): linear for arms, sqrt for legs. Measured in the R4.1 report
                # §3: linear keeps the R4 accuracy on a bent arm that straightens in depth, sqrt keeps the knees of
                # a small walking figure from switching between bent and straight
                mode = self.solver.get("limb_step_gap", "arms_linear")
                g2 = gapf * gapf if mode == "linear" or (mode == "arms_linear" and arm) else gapf
                su = math.sqrt(sig * sig * g2 + (kf * m[0]) ** 2)
                sh = math.sqrt(sig * sig * g2 + (kf * m[1]) ** 2)
                du, dh = self.rot_angle(p["rot"], c["rot"]), abs(c["x"][ih] - p["x"][ih])
                return 0.5 * tw * ((du / su) ** 2 + (dh / sh) ** 2), max(du / su, dh / sh)
            best, back = [[c["cost"] for c in nodes[0]]], []
            for k in range(1, len(keys)):
                row, brow = [], []
                for c in nodes[k]:
                    opts = [best[-1][j] + step(k, p, c)[0] for j, p in enumerate(nodes[k - 1])]
                    j = min(range(len(opts)), key=opts.__getitem__)
                    row.append(opts[j] + c["cost"])
                    brow.append(j)
                best.append(row)
                back.append(brow)
            j = min(range(len(best[-1])), key=best[-1].__getitem__)
            path = [j]
            for brow in reversed(back):
                j = brow[j]
                path.append(j)
            path.reverse()
            excursions = self.limb_excursions(keys, nodes, path, upper, ih, inputs, sol, differs, ratio) \
                if s.get("limb_excursion") else []
            changed, undecided, switches, by_prior = [], [], [], []
            for k, f in enumerate(keys):
                if k in fixed_k:
                    continue
                c = nodes[k][path[k]]
                alt = min((o["seen"] for o in nodes[k] if o is not c and differs(o["x"], c["x"], 25.0)), default=None)
                if alt is not None and alt <= ratio * max(c["seen"], 1e-9):
                    undecided.append(f)
                    alt = min(o["raw"] for o in nodes[k] if o is not c and differs(o["x"], c["x"], 25.0))
                    if alt > ratio * max(c["raw"], 1e-9):
                        by_prior.append(f)
                if k and step(k, nodes[k - 1][path[k - 1]], c)[1] > 3.0:
                    switches.append(f)
                if path[k] != 0:
                    x = list(sol[f]["x"])
                    for i in idx:
                        x[i] = c["x"][i]
                    sol[f] = {**sol[f], "x": x, "source": "key_fit"}
                    out_sol[f] = sol[f]
                    changed.append({"frame": f, "candidate": c["how"], "mask_cost": round(c["mask"], 4),
                                    "cost": round(c["cost"], 4), "solved_cost": round(nodes[k][0]["cost"], 4)})
            if by_prior:
                self.__dict__.setdefault("_prior_only", {})[upper] = list(by_prior)
            amb = arm and len(undecided) * 2 >= len(inner)
            docs.append({"limb": upper, "key_frames": len(inner), "candidates_per_key_max": max(len(c) for c in nodes),
                         "changed": changed, "undecided_key_frames": undecided, "ambiguous": amb,
                         "unsupported_changes": [{"frame": f} for f in switches],
                         **({"excursions": excursions} if s.get("limb_excursion") else {})})
            if amb:
                self.flags.append({"frame": None, "flag": f"limb_depth_unresolved:{upper}", "frames": list(undecided),
                                   "detail": f"on {len(undecided)} of {len(keys)} key frames another depth of the "
                                             "arm explains the picture about as well; the smoothest path was taken"
                                             + (f" ({len(by_prior)} of them decided by the hanging-arm prior, not by the picture)"
                                                if by_prior else "")})
            for f in switches:
                self.flags.append({"frame": f, "flag": f"limb_solution_change:{upper}",
                                   "detail": "the limb changes by more than 3 sigma of what its keypoints show "
                                             "between this key frame and the one before; the observations demanded it"})
        self.hypotheses = [h for h in self.hypotheses if h.get("kind") not in ("limb_depth_path", "limb_track")]
        if docs:
            self.hypotheses.append({
                "frame": keys[0], "kind": "limb_track", "ambiguous": any(d["ambiguous"] for d in docs),
                "rule": "per limb (arms and legs): candidates on every key frame (solved; the other outcome of that "
                        "key frame's recovery test; two-bone ray solutions; elbow grid where the wrist keypoint is "
                        "weak; different solutions carried from the neighbouring key frames), cost = observations "
                        "and priors + mask cost; one path over the shot minimising cost + change between key frames, "
                        "the change measured on rotations against sqrt(sigma^2 x gap + (keypoint motion)^2), gap = frames "
                        "(legs) or frames^2 (arms; setting limb_step_gap); "
                        f"undecided = another solution within ambiguity_ratio {ratio}", "limbs": docs})

    TORSO_KP = ("left_shoulder", "right_shoulder", "left_hip", "right_hip")

    # ---------------------------------------------------------- v0.8 R4A: depth of the legs over the shot

    LEGS = ("left_thigh", "right_thigh")

    def leg_states(self, f, inp, x) -> list:
        """(v0.8 R4A) Whole-body solutions of one key frame that differ in the depth of a leg. Starts: the solved pose with a thigh swung to
        the other side of the body, with the two-bone ray solutions of its knee and ankle, and with both legs hanging; every start is
        refitted with ALL parameters free (body and legs trade depth: with the body held, S01's right leg solution cost more than the wrong
        one). A leg that is hidden, fixed by a correction or without a detected knee gets no alternative."""
        prob = self.problem(f, inp)
        lo, hi = self.frame_bounds(f, x)
        out = [{"how": "solved", "x": list(x)}]
        starts, free = [], []
        for upper in self.LEGS:
            lower = upper.replace("thigh", "shin")
            idx = [PF.INDEX[f"{upper}.{a}"] for a in "xyz"] + [PF.INDEX[f"{lower}.x"]]
            (_, b_n, _), seen = self.limb_keypoints(prob, upper)
            if b_n not in seen or upper in inp["hidden"] or upper in inp["inferred"] or any(i in inp["fixed"] for i in idx):
                continue
            free.append((upper, lower))
            m = list(x)
            m[idx[0]] = 2.0 * self.prior[idx[0]] - m[idx[0]]
            starts.append((f"{upper} swung to the other side", m))
            starts += [(f"{upper} {how}", xl) for how, xl in self.lifted(prob, x, upper, lower)]
        if free:
            m = list(x)
            for upper, lower in free:
                for a in "xyz":
                    m[PF.INDEX[f"{upper}.{a}"]] = self.prior[PF.INDEX[f"{upper}.{a}"]]
                m[PF.INDEX[f"{lower}.x"]] = -5.0
            starts.append(("legs hanging", m))
        tried = []
        for how, x0 in starts:
            x0 = PF.clip(x0, lo, hi)
            if any(self.same_legs(x0, o, 8.0) for o in tried) or self.same_legs(x0, x, 8.0):
                continue
            tried.append(x0)
            xc = self._fit(prob, x0, max_iter=20)["x"]
            if not any(self.same_legs(xc, o["x"], 10.0) for o in out):
                out.append({"how": how, "x": list(xc)})
        return out

    def same_legs(self, xa, xb, deg) -> bool:
        return all(self.rot_angle(self.limb_rot(xa, u), self.limb_rot(xb, u)) <= deg
                   and abs(xa[PF.INDEX[u.replace("thigh", "shin") + ".x"]] - xb[PF.INDEX[u.replace("thigh", "shin") + ".x"]]) <= deg for u in self.LEGS)

    def leg_branches(self, sol, keys, inputs):
        """(v0.8 R4A) The key-frame pass grows one chain from the first key frame; a leg that lands in the wrong depth there stays in it as long
        as its keypoints fit, because no later stage offers another one. Here up to `LEG_CHAINS` other chains over the shot are grown, each from
        the key frame where another whole-body solution (`leg_states`) wins most clearly over the chains so far, with the temporal term of the
        key-frame pass; body direction, torso and legs are free in all of them. Every chain is scored on every key frame by the same cost: the
        fit's own objective (keypoints, extent, body direction, priors) with the comfort barrier on every part, + the change of legs and body
        between neighbouring key frames, widened by the motion the leg's own keypoints show. One path takes the cheapest; it changes chains
        only between key frames where both agree within that motion (elsewhere a change of chain is a flip that no person makes). A run of another
        chain is taken when it beats the solved chain on the same key frames by `LEG_GAIN`, shows the legs in another place on at least half of them
        (otherwise it is no question of the legs) and has no larger unsupported step than the solved chain has (A27: a cheaper chain threw a leg
        by 58 deg in one frame). Nothing is locked: a leg that moves pays nothing for it."""
        s = self.solver
        pes = [self.problem(f, inputs[f], comfort_scope="all") for f in keys]
        obs = [self.problem(f, inputs[f]) for f in keys]
        cost = lambda k, x: 0.5 * sum(v * v for v in pes[k].residuals(x))
        chains = [{"how": "solved", "x": [list(sol[f]["x"]) for f in keys]}]
        doc = {"frame": keys[0], "kind": "leg_depth", "ambiguous": False, "key_frame_count": len(keys), "rule": "one path over whole-shot chains, see leg_branches"}
        self.hypotheses = [h for h in self.hypotheses if h.get("kind") != "leg_depth"] + [doc]
        states = {k: self.leg_states(keys[k], inputs[keys[k]], chains[0]["x"][k])[1:] for k in sorted({*range(0, len(keys), 2), len(keys) - 1})}
        base = [[cost(k, x)] for k, x in enumerate(chains[0]["x"])]
        for _ in range(LEG_CHAINS):
            best = None
            for k, cands in states.items():
                for c in cands:
                    if any(self.same_legs(c["x"], ch["x"][k], 25.0) for ch in chains):
                        continue
                    gain = min(base[k]) - cost(k, c["x"])
                    if best is None or gain > best[0]:
                        best = (gain, k, c)
            if best is None or best[0] <= 0.0:
                break
            grown = self.torso_chain(keys, inputs, best[1], best[2]["x"])
            chains.append({"how": f"grown from key frame {keys[best[1]]}: {best[2]['how']}", "x": [grown[f] for f in keys], "seed_gain": round(best[0], 3)})
            for k in range(len(keys)):
                base[k].append(cost(k, chains[-1]["x"][k]))
        doc["chains"] = [{k: v for k, v in c.items() if k != "x"} for c in chains]
        if len(chains) == 1:
            return
        tw, sig = s["temporal_weight"], s["temporal_angle_sigma_deg"]

        def step(k, xa, xb):
            """(cost, largest change in units of its sigma) of going from xa on key frame k - 1 to xb on key frame k."""
            gap, e, worst = max(1, keys[k] - keys[k - 1]), 0.0, 0.0
            for u in self.LEGS:
                h = PF.INDEX[u.replace("thigh", "shin") + ".x"]
                m = self.limb_motion(keys[k - 1], keys[k], u, inputs, sol[keys[k - 1]]["x"]) or (0.0, 0.0)
                for d, mm in ((self.rot_angle(self.limb_rot(xa, u), self.limb_rot(xb, u)), m[0]), (xb[h] - xa[h], m[1])):
                    q = d * d / (sig * sig * gap + mm * mm)
                    e, worst = e + q, max(worst, q)
            for d in ((xb[2] - xa[2] + 180.0) % 360.0 - 180.0, xb[PF.INDEX["torso.x"]] - xa[PF.INDEX["torso.x"]]):
                e, worst = e + d * d / (sig * sig * gap), max(worst, d * d / (sig * sig * gap))
            return 0.5 * tw * e, math.sqrt(worst)
        n, INF = len(chains), float("inf")

        def move(k, a, b):
            c, w = step(k, chains[a]["x"][k - 1], chains[b]["x"][k])
            return c if a == b or w <= LEG_JOIN else INF
        row, back = list(base[0]), []
        for k in range(1, len(keys)):
            opts = [[row[a] + move(k, a, b) for a in range(n)] for b in range(n)]
            back.append([min(range(n), key=o.__getitem__) for o in opts])
            row = [min(o) + base[k][b] for b, o in enumerate(opts)]
        path = [min(range(n), key=row.__getitem__)]
        for b in reversed(back):
            path.append(b[path[-1]])
        path.reverse()
        runs, k = [], 0
        while k < len(keys):
            j = k
            while j + 1 < len(keys) and path[j + 1] == path[k]:
                j += 1
            if path[k]:
                c0, c1 = (sum(base[i][c] + (step(i, chains[c]["x"][i - 1], chains[c]["x"][i])[0] if i > k else 0.0) for i in range(k, j + 1)) for c in (0, path[k]))
                d0, d1 = (sum(obs[i].data_cost(chains[c]["x"][i]) for i in range(k, j + 1)) for c in (0, path[k]))
                run = {"key_frames": [keys[k], keys[j]], "chain": path[k], "cost_solved": round(c0, 3), "cost": round(c1, 3), "data_solved": round(d0, 3), "data": round(d1, 3),
                       "legs_differ": sum(not self.same_legs(chains[0]["x"][i], chains[path[k]]["x"][i], 25.0) for i in range(k, j + 1))}
                w0, w1 = (max((step(i, chains[c]["x"][i - 1], chains[c]["x"][i])[1] for i in range(max(1, k + 1), j + 1)), default=0.0) for c in (0, path[k]))
                run.update({"largest_step_solved": round(w0, 2), "largest_step": round(w1, 2)})
                run["taken"] = (c1 < (1.0 - LEG_GAIN) * c0 and 2 * run["legs_differ"] >= j - k + 1 and w1 <= max(w0, LEG_JOIN))
                runs.append(run)
            k = j + 1
        # a run that is not taken falls back to the solved chain; its neighbours only join there where the path allowed it, so the whole path falls back
        if any(not r["taken"] for r in runs):
            path = [0 if any(r["key_frames"][0] <= f <= r["key_frames"][1] and not r["taken"] for r in runs) else p for f, p in zip(keys, path)]
            if any(path[k] != path[k - 1] and move(k, path[k - 1], path[k]) == INF for k in range(1, len(keys))):
                path = [0] * len(keys)
        open_, per = [], []
        for k, f in enumerate(keys):
            x = chains[path[k]]["x"][k]
            other = min([base[k][c] for c in range(n) if not self.same_legs(chains[c]["x"][k], x, 25.0)] +
                        [cost(k, c["x"]) for c in states.get(k, ()) if not self.same_legs(c["x"], x, 25.0)], default=None)
            if other is not None and other <= s["ambiguity_ratio"] * max(base[k][path[k]], 1e-9):
                open_.append(f)
            if path[k]:
                sol[f] = {**sol[f], "x": list(x), "source": "key_fit"}
            per.append({"frame": f, "chain": path[k], "costs": [round(v, 3) for v in base[k]], "other": _r4(other),
                        "legs": [[round(c["x"][k][PF.INDEX[q]], 1) for q in ("left_thigh.x", "left_shin.x", "right_thigh.x", "right_shin.x")] for c in chains]})
        doc.update({"runs": runs, "per_key_frame": per, "unresolved": open_, "ambiguous": bool(open_)})
        if open_:
            self.flags.append({"frame": open_[0], "frames": open_, "flag": "leg_depth_unresolved",
                               "detail": "another depth of a leg explains these key frames about equally well (hypotheses: leg_depth)"})

    def torso_candidates(self, f, inp, x):
        """(v0.7 R6-A) Depth alternatives of the body's pitch on one key frame. The pitch `torso.x` is swept over its
        bounds with everything else fixed and the shoulder / hip keypoint cost is taken along the sweep; a torso seen
        nearly along the camera's line of sight projects almost the same leaning toward the camera as leaning away
        (the mirror about the plane across the ray), so the sweep has a second minimum there. Every other local
        minimum more than 20 deg from the solved pitch seeds a full fit (all parameters free, no temporal term:
        independent evidence); a fit that stays more than 15 deg from the solved pitch is a candidate."""
        it = PF.INDEX["torso.x"]
        prob = self.problem(f, inp)
        lo, hi = self.frame_bounds(f, x)
        wmin = float(self.solver["detected_min_weight"])
        obs = {n: inp["kps"][n] for n in self.TORSO_KP if n in inp["kps"] and inp["kps"][n][2] >= wmin}
        ev = self.__dict__.setdefault("_torso_ev", {})
        ev[f] = {"keypoints": sorted(obs), "solved_pitch": round(x[it], 2), "bounds": [lo[it], hi[it]]}
        if len(obs) < 3:
            ev[f]["note"] = "fewer than 3 detected shoulder / hip keypoints"
            return []
        sg2 = prob.sigma ** 2
        grid, costs = [], []
        for i in range(41):
            g = lo[it] + i * (hi[it] - lo[it]) / 40.0
            xg = list(x)
            xg[it] = g
            lm, _ = prob.landmarks_2d(xg)
            costs.append(sum(w * ((lm[n][0] - u) ** 2 + (lm[n][1] - v) ** 2) / sg2 for n, (u, v, w, *_) in obs.items()))
            grid.append(g)
        seeds = [grid[i] for i in range(len(grid))
                 if (i == 0 or costs[i] <= costs[i - 1]) and (i == len(grid) - 1 or costs[i] <= costs[i + 1])
                 and abs(grid[i] - x[it]) > 20.0]
        # the depth alternative may also move the pelvis (root and height), which the sweep holds fixed: starts
        # 35 deg either side of the solved pitch, refitted with every parameter free, cover that
        for d in (-35.0, 35.0):
            g = min(max(x[it] + d, lo[it]), hi[it])
            if abs(g - x[it]) > 20.0 and all(abs(g - s) > 10.0 for s in seeds):
                seeds.append(g)
        out = []
        ev[f]["sweep_minima"] = [round(grid[i], 1) for i in range(len(grid))
                                 if (i == 0 or costs[i] <= costs[i - 1]) and (i == len(grid) - 1 or costs[i] <= costs[i + 1])]
        ev[f]["refits"] = []
        for g in seeds:
            x0 = list(x)
            x0[it] = g
            xc = self._fit(prob, PF.clip(x0, lo, hi), max_iter=max(15, self.solver["max_iterations"] // 2))["x"]
            ev[f]["refits"].append([round(g, 1), round(xc[it], 2)])
            if abs(xc[it] - x[it]) > 15.0 and all(abs(xc[it] - o[it]) > 10.0 for o in out):
                out.append(xc)
        return out

    def torso_chain(self, keys, inputs, k0, x0) -> dict:
        """(v0.7 R6-A) A temporally continuous key-frame chain grown from key frame k0's state x0, forward and backward
        (each key frame fitted from its neighbour's state with the temporal term, limb depth flips tested), as the
        key-frame pass grows the solved chain from the first key frame."""
        n = max(1, int(self.solver["key_interval"]))
        xs = {keys[k0]: list(x0)}
        for direction in (1, -1):
            prev_f, prev_x, k = keys[k0], list(x0), k0 + direction
            while 0 <= k < len(keys):
                f = keys[k]
                gap, prev_x = max(1, abs(f - prev_f) / n), self.carry(prev_x, prev_f, f)
                prob = self.problem(f, inputs[f], temporal=prev_x, tw=self.solver["temporal_weight"] / gap)
                r = self._fit(prob, prev_x)
                if self.solver["hypotheses"]:
                    r = self.limb_flips(prob, r, iters=12)
                xs[f] = r["x"]
                prev_f, prev_x, k = f, r["x"], k + direction
        return xs

    def torso_depth(self, sol, keys, inputs):
        """(v0.7 R6-A) The forward / backward pitch of the body is decided once over the shot, from the pose's own
        evidence, not from the camera. Two hypotheses of the whole shot are compared:
            H0  the solved key-frame chain;
            H1  a chain grown (`torso_chain`) from the key frame where the depth alternative of the body's pitch
                (`torso_candidates`) wins most clearly over the solved state.
        Both are scored on every key frame by the same evidence: observations (keypoints, extent) + priors + the
        comfort barrier on EVERY part (scope "all": anatomical plausibility; a body bent 30 deg backwards over a
        counter costs what the barrier says), without temporal terms. A two-state path over the key frames takes the
        lower summed score, and may change between H0 and H1 only where the two chains have converged (pitch within
        `torso_depth_switch_deg`, heading within 15 deg); elsewhere they are a mirror pair (on t001 they differ by
        65-90 deg of heading as well as in pitch) and changing between them would flip the body. A run of 3 or more key
        frames that the hypothesis not taken explains better by the ambiguity ratio is a conflict: the depth is
        reported unresolved and the solved chain H0 is kept (evidence that contradicts itself within the shot does not
        replace it; measured on S01 against its approved scene). Every run of H1 must
        beat H0 on the same key frames by the ambiguity ratio, on the score AND on the observations alone (keypoints
        and extent: the picture decides, plausibility does not flip the depth by itself); otherwise the depth is
        reported unresolved (flag
        `torso_depth_unresolved`), the solved chain is kept and the other one's pitch per key frame stays in the
        record. Free choice per key frame instead lets the body flip between the two depths from one key frame to
        the next (tried on t001: -30, +18, ..., -20, +2 deg), which no body does in 4 frames; one whole-shot choice
        (tried first) lost the early forward lean whenever H1 explained the end of the shot worse."""
        if len(keys) < 1:
            return
        s = self.solver
        it = PF.INDEX["torso.x"]
        ratio = s["ambiguity_ratio"]
        pes = {f: self.problem(f, inputs[f], comfort_scope="all") for f in keys}

        def score(f, x):
            return 0.5 * sum(v * v for v in pes[f].residuals(x))
        h0 = {f: list(sol[f]["x"]) for f in keys}
        s0 = {f: score(f, h0[f]) for f in keys}
        pobs = {f: self.problem(f, inputs[f]) for f in keys}

        def obs_only(f, x):
            # the picture alone: keypoints and extent, no prior, no comfort barrier
            return pobs[f].data_cost(x)
        best = None
        for k, f in enumerate(keys):
            for xc in self.torso_candidates(f, inputs[f], h0[f]):
                gain = s0[f] - score(f, xc)
                if best is None or gain > best[0]:
                    best = (gain, k, xc)
        self.hypotheses = [h for h in self.hypotheses if h.get("kind") != "torso_depth"]
        ev = self.__dict__.get("_torso_ev", {})
        doc = {"frame": keys[0], "kind": "torso_depth", "ambiguous": False,
               "rule": "two hypotheses of the shot: H0 = the solved key-frame chain, H1 = a temporally continuous chain "
                       "grown from the key frame where a depth alternative of the body's pitch (torso.x sweep on the "
                       "shoulder / hip keypoints and starts 35 deg either side, refitted with every parameter free) "
                       "scores best against the solved state; score per key frame = observations + priors + comfort "
                       "barrier on every part, no temporal term; data = observations only; switching only between "
                       "joinable key frames; a run of H1 is taken when it is lower by the ambiguity ratio "
                       f"{ratio} in score and in data; a run of 3+ key frames where the hypothesis not taken is "
                       "better is a conflict: H0 is kept and the depth is unresolved",
               "key_frame_count": len(keys),
               "evidence": [{"frame": f, **(ev.get(f) or {})} for f in keys]}
        if best is None:
            doc.update({"alternatives": 0, "chosen": "H0", "note": "no key frame has a depth alternative"})
            self.hypotheses.append(doc)
            return
        gain, k0, x0 = best
        h1 = self.torso_chain(keys, inputs, k0, x0)
        s1 = {f: score(f, h1[f]) for f in keys}
        dat0 = {f: obs_only(f, h0[f]) for f in keys}
        dat1 = {f: obs_only(f, h1[f]) for f in keys}
        iy = PF.INDEX["root_yaw"]
        sw = float(s.get("torso_depth_switch_deg", 10.0))

        def dyaw(f):
            return abs((h0[f][iy] - h1[f][iy] + 180.0) % 360.0 - 180.0)

        def joinable(f):
            return abs(h0[f][it] - h1[f][it]) <= sw and dyaw(f) <= 15.0
        # two states per key frame (H0, H1); the path may change state only between two key frames on which the
        # chains agree (pitch within torso_depth_switch_deg, heading within 15 deg): there a change of chain is not a
        # change of pose. Elsewhere the two are a mirror pair (t001: 65-90 deg of heading and 40-50 deg of pitch
        # apart; A27: 67 deg of pitch), and a change between them is a flip of the body, which no person makes
        # between two key frames: tried with the chain's own temporal cost as the price of a change, A27 flipped
        # from 40 deg forward to 25 deg backward and back again.
        INF = float("inf")

        def switch_cost(k):
            return 0.0 if joinable(keys[k]) and joinable(keys[k - 1]) else INF
        best_c = [[s0[keys[0]], s1[keys[0]]]]
        back = []
        for k in range(1, len(keys)):
            f = keys[k]
            sc_ = switch_cost(k)
            row, brow = [], []
            for st, sc in ((0, s0[f]), (1, s1[f])):
                opts = [best_c[-1][st], best_c[-1][1 - st] + sc_]
                j = st if opts[0] <= opts[1] else 1 - st
                row.append(min(opts) + sc)
                brow.append(j)
            best_c.append(row)
            back.append(brow)
        st = 0 if best_c[-1][0] <= best_c[-1][1] else 1
        path = [st]
        for brow in reversed(back):
            st = brow[st]
            path.append(st)
        path.reverse()
        # every run of H1 must beat H0 over the same key frames by the ambiguity ratio; within the ratio the run is
        # unresolved and the lower-scoring hypothesis is kept
        runs, k = [], 0
        while k < len(keys):
            if path[k] == 1:
                j = k
                while j + 1 < len(keys) and path[j + 1] == 1:
                    j += 1
                a0 = sum(s0[keys[i]] for i in range(k, j + 1))
                a1 = sum(s1[keys[i]] for i in range(k, j + 1))
                # the picture must decide, not the priors: H1 has to win on the observations alone (keypoints and
                # extent) by the ratio too. On the synthetic camera_pan scene H1 won the total by 1.6x on priors and
                # comfort while its observations were level (4.21 against 4.66) and it was the wrong depth (error
                # 0.082 -> 0.122 m of joint position)
                d0 = sum(dat0[keys[i]] for i in range(k, j + 1))
                d1 = sum(dat1[keys[i]] for i in range(k, j + 1))
                runs.append({"key_frames": [keys[k], keys[j]], "score_H0": round(a0, 4), "score_H1": round(a1, 4),
                             "data_H0": round(d0, 4), "data_H1": round(d1, 4),
                             "decided": a1 * ratio < a0 and d1 * ratio < d0})
                k = j + 1
            else:
                k += 1
        t0 = sum(s0.values())
        t1 = sum(s1.values())
        tp = sum((s1 if path[k] else s0)[f] for k, f in enumerate(keys))
        doc["ambiguous"] = any(not r["decided"] for r in runs)
        # conflicts: a run of at least 3 key frames on which the hypothesis NOT taken explains each key frame better
        # by the ambiguity ratio and the run as a whole too. The shot's total decided against it, but the evidence
        # disagrees within the shot (t001 under the assumed camera: frames 1-65 prefer H1 by 2.1x, 69-134 prefer H0
        # by 4.4x): the depth there is reported unresolved, both hypotheses stay in the record
        conflicts, k = [], 0
        while k < len(keys):
            other = 1 - path[k]
            sc_o, sc_c = (s1, s0) if other else (s0, s1)
            if sc_o[keys[k]] * ratio < sc_c[keys[k]]:
                j = k
                while (j + 1 < len(keys) and path[j + 1] == path[k]
                       and sc_o[keys[j + 1]] * ratio < sc_c[keys[j + 1]]):
                    j += 1
                ao = sum(sc_o[keys[i]] for i in range(k, j + 1))
                ac = sum(sc_c[keys[i]] for i in range(k, j + 1))
                if j - k + 1 >= 3 and ao * ratio < ac:
                    conflicts.append({"key_frames": [keys[k], keys[j]], "preferred": "H1" if other else "H0",
                                      "score_taken": round(ac, 4), "score_preferred": round(ao, 4)})
                k = j + 1
            else:
                k += 1
        doc["conflicts"] = conflicts
        if conflicts:
            doc["ambiguous"] = True
            if any(path):
                # evidence that contradicts itself within the shot does not replace the solved chain: on S01 the
                # observations under the calibrated camera preferred H1 over the shot (data 343 against 471) while
                # key frames 0-36 preferred H0, and the approved scene agrees with H0 (joint error 0.071 -> 0.085 of
                # the height when H1 was taken). The solved chain stays; both hypotheses are in the record.
                doc["preferred_by_total"] = "H1" if all(path) else "H0/H1"
                path = [0] * len(keys)
                runs = []
        for r in runs:                  # a run within the ratio is not decided: the solved chain stays there
            if not r["decided"]:
                for k in range(len(keys)):
                    if r["key_frames"][0] <= keys[k] <= r["key_frames"][1]:
                        path[k] = 0
        doc["switches"] = [{"key_frames": [keys[k - 1], keys[k]], "to": "H1" if path[k] else "H0"}
                           for k in range(1, len(keys)) if path[k] != path[k - 1]]
        n1 = sum(path)
        chosen = "H0" if not n1 else ("H1" if n1 == len(keys) else "H0/H1")
        for k, f in enumerate(keys):
            if path[k]:
                sol[f] = {**sol[f], "x": list(h1[f]), "source": "key_fit"}
        doc.update({"alternatives": 1, "seed_key_frame": keys[k0], "seed_gain": round(gain, 4), "chosen": chosen,
                    "score_H0": round(t0, 4), "score_H1": round(t1, 4), "score_path": round(tp, 4),
                    "switch_deg": sw, "runs_H1": runs,
                    "per_key_frame": [{"frame": f, "pitch_H0": round(h0[f][it], 2), "score_H0": round(s0[f], 4),
                                       "pitch_H1": round(h1[f][it], 2), "score_H1": round(s1[f], 4),
                                       "yaw_H0": round(h0[f][iy], 2), "yaw_H1": round(h1[f][iy], 2),
                                       "data_H0": _r4(dat0[f]), "data_H1": _r4(dat1[f]),
                                       "joinable": joinable(f), "chosen": "H1" if path[k] else "H0"}
                                      for k, f in enumerate(keys)]})
        self.hypotheses.append(doc)
        if doc["ambiguous"]:
            bad = [r["key_frames"] for r in runs if not r["decided"]]
            con = [c["key_frames"] for c in conflicts]
            self.flags.append({"frame": (bad or con)[0][0], "flag": "torso_depth_unresolved",
                               "detail": (f"on key frames {bad} the body pitched the other way in depth scores within "
                                          f"the ambiguity ratio {ratio}; " if bad else "") +
                                         (f"on key frames {con} the hypothesis not taken explains every key frame "
                                          f"better by more than the ratio {ratio}; " if con else "") +
                                         f"{chosen} is kept (the solved chain H0 wherever the evidence is not "
                                         "decided or contradicts itself); both are in the record (hypotheses: "
                                         "torso_depth)"})

    def limb_excursions(self, keys, nodes, path, upper, ih, inputs, sol, differs, ratio) -> list:
        """(v0.7 R6-D) An isolated excursion of the limb path: on key frame k the chosen solution differs (by more
        than 25 deg) from the solutions on both neighbouring key frames, while those two agree with each other. The
        step cost of the path is sized for real motion (sigma x frames for arms), so a one-key-frame change of depth
        costs little to enter and leave; R5 showed such flips (t001 key frame 37: 6.12 against 6.99, ratio 1.14,
        within the ambiguity ratio). The excursion is kept when
            supported  the limb's own 2D keypoints show a change of at least half its size on both sides
                       (`limb_motion`, upper segment + hinge), i.e. genuine rapid movement; or
            decided    it explains key frame k better than the best candidate that agrees with the neighbours by
                       the ambiguity ratio (raw cost x ratio < that candidate's raw cost).
        Otherwise key frame k takes that neighbour-consistent candidate. Nothing is smoothed and no other key frame is
        touched; a change that runs over two or more key frames is not an isolated excursion and is left to the path.
        Returns the log of the tests (modifies `path` in place)."""
        log = []
        for k in range(1, len(keys) - 1):
            p, c, n = nodes[k - 1][path[k - 1]], nodes[k][path[k]], nodes[k + 1][path[k + 1]]
            if differs(p["x"], n["x"], 25.0) or not differs(c["x"], p["x"], 25.0) or not differs(c["x"], n["x"], 25.0):
                continue
            shown = []
            for fa, fb, a, b in ((keys[k - 1], keys[k], p, c), (keys[k], keys[k + 1], c, n)):
                m = self.limb_motion(fa, fb, upper, inputs, sol[fa]["x"])
                size = self.rot_angle(a["rot"], b["rot"]) + abs(a["x"][ih] - b["x"][ih])
                shown.append(None if m is None else round((m[0] + m[1]) / max(size, 1e-6), 3))
            supported = all(v is not None and v >= 0.5 for v in shown)
            alts = [(j, o) for j, o in enumerate(nodes[k]) if o is not c and
                    not differs(o["x"], p["x"], 25.0) and not differs(o["x"], n["x"], 25.0)]
            j_alt, alt = min(alts, key=lambda t: t[1]["raw"], default=(None, None))
            decided = alt is None or c["raw"] * ratio < alt["raw"]
            entry = {"frame": keys[k], "chosen": c["how"], "chosen_raw": round(c["raw"], 4),
                     "keypoint_motion_shown": shown, "supported": supported,
                     "neighbour_consistent": None if alt is None else alt["how"],
                     "neighbour_consistent_raw": None if alt is None else round(alt["raw"], 4), "decided": decided}
            if not supported and not decided:
                path[k] = j_alt
                entry["replaced_by"] = alt["how"]
            log.append(entry)
        return log

    def dense_transitions(self, sol, keys, inputs):
        """(v0.7 R6-D) A limb change between two key frames concentrated in one frame that the keypoints do not show.
        The frames between key frames a and b are fitted with the limb's temporal sigma widened by the motion its
        keypoints show between a and b (`evidence_sigma`), so a limb that changes between the two key frames is
        free on every frame between them, and each frame settles in whichever solution is nearer: the whole change
        lands on one frame (t001 frame 36: left upper arm 35 deg in one frame; A27 frame 69: right thigh 40 deg). A
        run a..b is tested when, for a limb, the largest one-frame step inside it is more than 15 deg, more than
        twice its even share of the change from a to b, and more than twice what the limb's own keypoints show
        between those two frames (`limb_motion`; none = nothing shown). The frames strictly between a and b are then
        replaced, for that limb only, by a candidate near the interpolation between a and b: the interpolation itself,
        or a fit with only the limb free held to it (a quarter of the temporal sigma); the candidate with the lower
        observation cost (keypoints, extent, priors, no temporal term, summed over the run) is kept when that cost
        does not rise beyond the ambiguity ratio and the largest step gets smaller by more than 1 deg. A change the keypoints show,
        however fast, is not tested; key frames are not touched. Logged as hypothesis kind `dense_transition`."""
        s = self.solver
        ratio, s0, tw = s["ambiguity_ratio"], s["temporal_angle_sigma_deg"], s["temporal_weight"]
        log = []

        def obs_cost(g, x):
            return 0.5 * sum(v * v for v in self.problem(g, inputs[g]).residuals(x))
        for i in range(1, len(keys)):
            a, b = keys[i - 1], keys[i]
            run = list(range(a + 1, b))
            if not run or any(sol.get(g, {}).get("source") != "refined" for g in run):
                continue
            for upper, lower in LIMB_FLIPS:
                idx = [PF.INDEX[f"{upper}.{ax}"] for ax in PF.AXES[upper]] + [PF.INDEX[f"{lower}.x"]]
                ih = idx[-1]

                def size(xa, xb):
                    return max(self.rot_angle(self.limb_rot(xa, upper), self.limb_rot(xb, upper)), abs(xa[ih] - xb[ih]))
                frames = [a] + run + [b]
                steps = [size(sol[frames[j - 1]]["x"], sol[frames[j]]["x"]) for j in range(1, len(frames))]
                j = max(range(len(steps)), key=steps.__getitem__)
                smax, total = steps[j], size(sol[a]["x"], sol[b]["x"])
                fa, fb = frames[j], frames[j + 1]
                m = self.limb_motion(fa, fb, upper, inputs, sol[fa]["x"])
                shown = 0.0 if m is None else max(m)
                if smax <= 15.0 or smax <= 2.0 * total / (b - a) or smax <= 2.0 * shown:
                    continue
                # two candidates near the interpolation: the interpolation itself, and a fit held to it (sigma / 4:
                # with the plain sigma the frame falls back into the solution it left, measured on t001 and A27)
                cands = {"interpolation": {}, "held fit": {}}
                for g in run:
                    u = (g - a) / (b - a)
                    lerp = _lerp_x(sol[a]["x"], sol[b]["x"], u)
                    x0 = list(sol[g]["x"])
                    for k in idx:
                        x0[k] = lerp[k]
                    lo, hi = self.frame_bounds(g, x0)
                    x0 = PF.clip(x0, lo, hi)
                    cands["interpolation"][g] = x0
                    prob = self.problem(g, inputs[g], temporal=x0, tw=tw)
                    prob.tscale_over = {k: 0.25 * s0 for k in idx}
                    cands["held fit"][g] = self._fit(prob, x0, free=idx, max_iter=max(8, s["max_iterations"] // 2))["x"]
                c_old = sum(obs_cost(g, sol[g]["x"]) for g in run)
                tried = {}
                for how, xs_ in cands.items():
                    xs = [sol[a]["x"]] + [xs_[g] for g in run] + [sol[b]["x"]]
                    tried[how] = (sum(obs_cost(g, xs_[g]) for g in run),
                                  max(size(xs[k - 1], xs[k]) for k in range(1, len(xs))))
                ok = [h for h, (c, st) in tried.items() if c <= ratio * c_old and st < smax - 1.0]
                how = min(ok, key=lambda h: tried[h][0]) if ok else min(tried, key=lambda h: tried[h][0])
                new = cands[how]
                c_new, smax_new = tried[how]
                keep = bool(ok)
                log.append({"limb": upper, "key_frames": [a, b], "frame": fb, "step_deg": round(smax, 2),
                            "key_change_deg": round(total, 2), "keypoint_motion_shown_deg": None if m is None else round(shown, 2),
                            "observation_cost_before": round(c_old, 4),
                            "candidates": {h: {"observation_cost": round(c, 4), "max_step_deg": round(st, 2)}
                                           for h, (c, st) in tried.items()},
                            "candidate": how, "applied": keep})
                if keep:
                    for g in run:
                        x = list(sol[g]["x"])
                        for k in idx:
                            x[k] = new[g][k]
                        sol[g] = {**sol[g], "x": x, "source": "refined"}
        self.hypotheses = [h for h in self.hypotheses if h.get("kind") != "dense_transition"]
        if log:
            self.hypotheses.append({"frame": keys[0], "kind": "dense_transition", "ambiguous": False,
                                    "rule": "between two key frames, a limb step > 15 deg, > 2 x its even share of the "
                                            "key-frame change and > 2 x the change its keypoints show is replaced by "
                                            "the interpolation or a fit held to it (sigma / 4); kept when the "
                                            f"observation cost rises by at most the ambiguity ratio {ratio} and the "
                                            "largest step gets smaller", "tested": log})

    def weak_wrist_flags(self, sol, span, inputs):
        """(v0.7 R4-E) A wrist that stays more than 3 sigma from a WEAK wrist keypoint for 6 or more frames in a row is
        flagged: the keypoint was not used, the solved arm does not go where the detector guessed, and nothing else
        decided it."""
        for side in ("left", "right"):
            run = []
            for f in list(span) + [None]:
                far = False
                if f is not None and inputs.get(f):
                    inp = inputs[f]
                    k = (inp["row"].get("keypoints") or {}).get(f"{side}_wrist")
                    used = inp["used"].get(f"{side}_wrist")
                    if k and k.get("px") and not used:
                        prob = self.problem(f, inp)
                        lm, _ = prob.landmarks_2d(sol[f]["x"])
                        u, v, d = lm[f"{side}_wrist"]
                        far = d > 0 and math.hypot(u - k["px"][0], v - k["px"][1]) > 3.0 * prob.sigma
                if far:
                    run.append(f)
                    continue
                if len(run) >= 6:
                    self.flags.append({"frame": run[0], "flag": f"wrist_far_from_weak_keypoint:{side}",
                                       "detail": f"frames {run[0]}..{run[-1]}: the solved wrist is more than 3 sigma "
                                                 "from the weak wrist keypoint"})
                run = []

    def key_sigma(self, f, prev) -> dict:
        """(v0.7 R4-A) Temporal sigma of the LIMB angles (upper arms, forearms, thighs, shins) on a key frame that
        follows the key frame `prev`: the per-frame sigma times the frames between them. `temporal_angle_sigma_deg`
        is a speed (degrees per frame); used unscaled between key frames several frames apart it held every joint to
        a quarter of that speed, so a limb moving in depth lagged behind its motion. Torso and head keep the plain
        sigma: measured on the older synthetic scenes, widening them let the heading of a turning or occluded figure
        drift (turning: heading error 21 -> 36 deg), and the root yaw has its own rule (`_key_yaw_gap`)."""
        if not self.solver.get("key_temporal_frame_gap") or f - prev <= 1:
            return {}
        sigma = self.solver["temporal_angle_sigma_deg"] * (f - prev)
        return {i: sigma for i in range(4, PF.N) if PF.NAMES[i].split(".")[0] in LIMB_PARTS}

    def motion_sigma(self, xs, base=None):
        """(v0.7 R4-A) Temporal sigma per angle, widened by the motion the neighbouring solved frames show:
        sqrt(sigma^2 + (temporal_motion_factor x largest change of that angle between them)^2). A part that the
        key frames show moving fast is not held to the straight line between them; a part at rest keeps the plain
        sigma. `xs` = the neighbouring solutions (and the frame's own); root position and heading are not widened."""
        if not self.solver.get("adaptive_temporal") or len(xs) < 2:
            return dict(base or {})
        s0, k = self.solver["temporal_angle_sigma_deg"], float(self.solver["temporal_motion_factor"])
        dead = float(self.solver.get("temporal_motion_deadband_deg", 0.0))
        out = dict(base or {})
        for i in range(4, PF.N):
            # changes below the deadband are what keypoint noise produces between two fits of a part at rest;
            # widening for them removed the smoothing exactly where it is needed (synthetic "noise" scene)
            m = max(abs(a[i] - b[i]) for a in xs for b in xs) - dead
            if m > 1e-6:
                out[i] = max(out.get(i, 0.0), math.sqrt(s0 * s0 + (k * m) ** 2))
        return out

    # ---------------------------------------------------------- sequence

    def run_keys_only(self, init: dict | None = None):
        """Stages 4-5 only (used by the camera fit objective); `init` = {frame: x} warm starts (no hypotheses)."""
        self._keys_pass(init)
        self.solution = self._sol

    def run(self, frames_all: list[int]):
        self.estimate_mapping()                             # (v0.8 R2-A)
        sol, keys, usable, inputs, observed = self._keys_pass()
        self._finish(sol, keys, usable, inputs, observed, frames_all)
        self.mapping_flags()
        return sol

    def adopt(self, frames_all: list[int], prev_x: dict):
        """v0.6 partial refit: keep this character's previous solution unchanged (diagnostics are recomputed)."""
        observed = [f for f in sorted(self.rows) if not self.rows[f]["predicted"]]
        self.inputs = {f: self.frame_inputs(f) for f in observed}
        self.usable = [f for f in observed if self.inputs[f] and len(self.inputs[f]["used"]) >= 4]
        self.keys = []
        self.solution = {f: {"x": list(prev_x[f]), "r": None, "source": "inherited (previous record)"}
                         for f in frames_all}

    def key_grid(self, usable, n, rng=None) -> list:
        """(v0.7 R11-A) Key frames on a grid anchored at the character's first observed frame of the shot, so that a
        refit window gets the key frames a whole-shot solve has there: grid frame g, or the first usable frame after
        it within the next n frames; plus the last usable frame of the track (only if the window reaches it)."""
        obs = sorted(f for f in self.rows if not self.rows[f]["predicted"])
        origin = obs[0]
        us = set(usable)
        keys = set()
        g = origin
        while g <= usable[-1]:
            pick = next((h for h in range(g, g + n) if h in us), None)
            if pick is not None and pick >= usable[0]:
                keys.add(pick)
            g += n
        if rng is None or not any(f > rng[1] for f in obs):
            keys.add(usable[-1])
        return sorted(keys) or [usable[0]]

    def boundary_states(self, keys, prev_x, rng, n) -> dict:
        """(v0.7 R11-A) The unchanged frames just outside a refit window that a whole-shot solve would have as
        neighbouring key frames (grid frames before the first / after the last key), as fixed states."""
        if not (self.solver.get("refit_boundary") and prev_x and rng and keys):
            return {}
        obs = sorted(f for f in self.rows if not self.rows[f]["predicted"])
        out = {}
        before = [f for f in obs if f < rng[0] and f in prev_x]
        after = [f for f in obs if f > rng[1] and f in prev_x]
        if before:
            fl = keys[0] - n if keys[0] - n in before else before[-1]
            out["start"] = (fl, list(prev_x[fl]))
        if after:
            fr = keys[-1] + n if keys[-1] + n in after else after[0]
            out["end"] = (fr, list(prev_x[fr]))
        return out

    def refit_context(self, rng) -> tuple:
        """(v0.7 R12-C) The optimisation context of a refit window [a, b]: `refit_context_keys` key intervals on each
        side (clamped to the character's observed frames of the shot); with `refit_context_contact`, a contact of this
        character that starts or ends within that margin of a window edge moves the context edge to the same margin
        beyond the contact change (a window that ends just after a release sees the frames that settle the limb).
        Only [a, b] is written; the context frames outside it keep the previous solution."""
        k = int(self.solver.get("refit_context_keys", 0) or 0)
        if k <= 0 or rng is None:
            return tuple(rng) if rng else rng
        n = max(1, int(self.solver["key_interval"]))
        obs = sorted(f for f in self.rows if not self.rows[f]["predicted"])
        a, b = rng
        m = k * n
        lo, hi = a - m, b + m
        if self.solver.get("refit_context_contact"):
            for c in self.ch["contacts"]:
                fr = c.get("frames")
                if not fr:
                    continue
                for edge in (fr[0], fr[1] + 1):           # contact onset, first frame after the release
                    if abs(edge - b) <= m:
                        hi = max(hi, edge + m)
                    if abs(edge - a) <= m:
                        lo = min(lo, edge - m)
        return (max(lo, obs[0]) if obs else lo, min(hi, obs[-1]) if obs else hi)

    def run_range(self, frames_all: list[int], prev_x: dict, rng, *, reinit: bool = False):
        """v0.6 partial refit of source frames rng = [a, b]: key frames warm-started from the previous solution (or
        re-initialised with hypotheses), temporally anchored to the unchanged neighbours a-1 / b+1; every frame
        outside the range keeps the previous solution. (v0.7 R12-C) With `refit_context_keys` the solve runs over a
        wider context (refit_context) and only [a, b] is written."""
        ctx = self.refit_context(rng)
        a, b = ctx
        init = None if reinit else {f: prev_x[f] for f in frames_all if a <= f <= b}
        anchor = prev_x.get(a - 1)
        self._prev_x = prev_x
        self.estimate_mapping(prev_x)                       # (v0.8 R2-A) unless the previous record brought one
        sol, keys, usable, inputs, observed = self._keys_pass(init, rng=list(ctx), anchor=anchor)
        self._finish(sol, keys, usable, inputs, observed, frames_all, rng=list(ctx), prev_x=prev_x)
        if tuple(ctx) != tuple(rng):
            self.context_doc = self._write_window(rng, ctx, prev_x)
        self.mapping_flags()
        return self.solution

    def _write_window(self, rng, ctx, prev_x) -> dict:
        """(v0.7 R12-C) Keep the previous solution on the context frames outside the window; report the pose step
        at each write boundary (largest absolute Euler parameter change of any part, deg) next to the step the
        context solution itself makes there."""
        a, b = rng
        ctx_x = {f: list(self.solution[f]["x"]) for f in range(ctx[0], ctx[1] + 1) if f in self.solution}
        for f in ctx_x:
            if not a <= f <= b and f in prev_x:
                self.solution[f] = {"x": list(prev_x[f]), "r": None, "source": "inherited (previous record)"}
        self.keys = [k for k in self.keys if a <= k <= b]

        def step(x0, x1):
            return round(max(abs(p - q) for p, q in zip(x0[4:], x1[4:])), 2)
        junction = {}
        if a - 1 in prev_x and a - 1 in ctx_x:
            junction["start"] = {"frames": [a - 1, a], "written_step_deg": step(prev_x[a - 1], ctx_x[a]),
                                 "context_step_deg": step(ctx_x[a - 1], ctx_x[a])}
        if b + 1 in prev_x and b + 1 in ctx_x:
            junction["end"] = {"frames": [b, b + 1], "written_step_deg": step(ctx_x[b], prev_x[b + 1]),
                               "context_step_deg": step(ctx_x[b], ctx_x[b + 1])}
        return {"window": [a, b], "context": [ctx[0], ctx[1]], "junction": junction,
                "rule": "solved over the context, written on the window only; frames outside the window keep the "
                        "previous solution (a junction step larger than the context step = the previous solution "
                        "differs from the new one there)"}

    def _keys_pass(self, init: dict | None = None, rng=None, anchor=None):
        self.arms_on = False                  # (v0.8 R3A) the body is decided without the arm evidence, see _finish
        self.yaw_gap_log, self.yaw_relaxed = [], set()
        self.limb_relaxed, self.limb_log = {}, []
        self.limb_alt, self._limb_motion = {}, {}
        observed = [f for f in sorted(self.rows) if not self.rows[f]["predicted"] and
                    (rng is None or rng[0] <= f <= rng[1])]
        inputs = {f: self.frame_inputs(f) for f in observed}
        usable = [f for f in observed if inputs[f] and len(inputs[f]["used"]) >= 4]
        for f in observed:
            if f not in usable:
                self.flags.append({"frame": f, "flag": "too_few_keypoints",
                                   "detail": f"{len(inputs[f]['used']) if inputs[f] else 0} usable keypoints"})
        if not usable:
            raise SolverError(f"{self.sel['character']} ({self.sel['track_id']}): no frame has >= 4 usable keypoints"
                              + (f" in frames {rng[0]}..{rng[1]}" if rng else ""))
        n = max(1, int(self.solver["key_interval"]))
        if self.solver.get("refit_boundary"):
            keys = self.key_grid(usable, n, rng)
        else:
            keys = sorted(set(usable[::n]) | {usable[-1]})
        keys = sorted(set(keys) | {c["frame"] for c in self.ch["corrections_3d"] if c["frame"] in usable})
        sol = {}
        prev = None
        bstart = self.boundary_states(keys, getattr(self, "_prev_x", None), rng, n).get("start")
        for f in keys:
            inp = inputs[f]
            if init and f in init:
                tgt = sol[prev]["x"] if prev is not None else anchor
                twk = self.solver["temporal_weight"] if tgt is not None else 0.0
                if prev is None and bstart is not None:       # (R11-A) the grid key before the window, unchanged
                    tgt = bstart[1]
                    twk = self.solver["temporal_weight"] / max(1, (f - bstart[0]) / n)
                elif prev is not None and self.solver.get("refit_boundary"):
                    twk = self.solver["temporal_weight"] / max(1, (f - prev) / n)
                prob = self.problem(f, inp, temporal=tgt, tw=twk)
                r = self._fit(prob, init[f])
            elif prev is None:
                r = self.initialise(f, inp)
            else:
                gap, xp = max(1, (f - prev) / n), self.carry(sol[prev]["x"], prev, f)
                prob = self.problem(f, inp, temporal=xp, tw=self.solver["temporal_weight"] / gap)
                over = self.key_sigma(f, prev)
                if over:
                    prob.tscale_over = over
                r = self._fit(prob, xp)
                if self.solver["hypotheses"]:
                    r = self.limb_flips(prob, r, iters=12)
                if self.solver.get("key_yaw_frame_gap") and f - prev > 1:
                    r = self._key_yaw_gap(f, inp, prev, xp, gap, prob, r)
                r = self.limb_recovery(f, inp, prob, r, prev=prev, x_prev=xp, gap=gap)
            sol[f] = {"x": r["x"], "r": r, "source": "key_fit"}
            prev = f
        self.hypotheses = [h for h in self.hypotheses if h.get("kind") != "key_yaw_continuity"]
        if self.yaw_gap_log:
            self.hypotheses.append({
                "frame": keys[0], "kind": "key_yaw_continuity", "ambiguous": False,
                "rule": "each key frame fitted as in v0.6, then refitted with the root-yaw continuity sigma x "
                        "sqrt(frame distance); the refit is kept only if its data cost is lower by the ambiguity "
                        f"ratio {self.solver['ambiguity_ratio']}",
                "tested": len(self.yaw_gap_log), "relaxed_frames": sorted(self.yaw_relaxed),
                "frames": self.yaw_gap_log})
        self.hypotheses = [h for h in self.hypotheses if h.get("kind") != "limb_recovery"]
        if self.limb_log:
            self.hypotheses.append({
                "frame": keys[0], "kind": "limb_recovery", "ambiguous": False,
                "rule": "a limb whose elbow / wrist (knee / ankle) is more than "
                        f"{self.solver['limb_residual_trigger']} sigma from its keypoint is started again from its "
                        "two-bone ray solutions (on later key frames with the limb's temporal sigma widened to the "
                        "frame distance); kept only if the limb's keypoint cost falls by the ambiguity ratio "
                        f"{self.solver['ambiguity_ratio']} and the observation cost does not rise",
                "tested": len(self.limb_log), "accepted": sum(1 for d in self.limb_log if d["accepted"]),
                "tests": self.limb_log})
        self._sol, self.keys = sol, keys
        return sol, keys, usable, inputs, observed

    def _key_yaw_gap(self, f, inp, prev, x_prev, gap, prob, r):
        """(v0.6.1) Key frames are several frames apart, so the per-frame root-yaw continuity sigma can hold a turning
        person at the previous key frame's heading. The key frame is fitted as in v0.6 first; it is then refitted with
        the root-yaw sigma scaled by sqrt(frame distance) (random-walk heading), and that fit is kept only if it
        explains the observations clearly better: data cost lower by the solver's `ambiguity_ratio`, the same rule
        the template hypotheses use. Otherwise the v0.6 fit stands unchanged. Spec §14.1."""
        sigma = self.solver["temporal_angle_sigma_deg"] * math.sqrt(max(1, f - prev))
        pg = self.problem(f, inp, temporal=x_prev, tw=self.solver["temporal_weight"] / gap)
        pg.tscale_over = {**self.key_sigma(f, prev), 2: sigma}
        rg = self._fit(pg, r["x"])
        d0, d1 = prob.data_cost(r["x"]), pg.data_cost(rg["x"])
        keep = d1 * self.solver["ambiguity_ratio"] < d0
        self.yaw_gap_log.append({"frame": f, "previous_key": prev, "sigma_deg": round(sigma, 3),
                                 "yaw_strict": round(r["x"][2], 2), "yaw_relaxed": round(rg["x"][2], 2),
                                 "data_cost_ratio": round(d1 / max(d0, 1e-12), 4), "relaxed": keep})
        if keep:
            self.yaw_relaxed.add(f)
            return rg
        return r

    def _finish(self, sol, keys, usable, inputs, observed, frames_all, rng=None, prev_x=None):
        ev = bool(self.solver.get("temporal_evidence"))
        n_key = max(1, int(self.solver["key_interval"]))
        self._bounds = self.boundary_states(keys, prev_x, rng, n_key)     # (v0.7 R11-A) {} unless refit_boundary
        inp_ext = dict(inputs)
        for _, (bf, _bx) in self._bounds.items():
            if bf not in inp_ext:
                inp_ext[bf] = self.frame_inputs(bf)
        self._bounds = {k: v for k, v in self._bounds.items() if inp_ext.get(v[0])}
        self.stage_collisions("key frames", sol, keys)
        if self.solver.get("torso_depth"):
            self.torso_depth(sol, keys, inputs)            # (v0.7 R6-A) the body's pitch decided over the shot
        if self.solver.get("leg_branches") and prev_x is None:
            self.leg_branches(sol, keys, inputs)           # (v0.8 R4A) the legs' depth decided over the shot
            self.stage_collisions("leg depth path", sol, keys)
        # (v0.8 R3A) what the picture shows of the arms counts from here on. Heading, posture and torso depth are decided
        # without it: turning the body is not a way to bring an arm into view (measured on A27: 45 deg wrong heading)
        self.arms_on = True
        if self.solver.get("limb_segment"):
            self.limb_tracks(sol, keys, inp_ext)           # (v0.7 R4.1-A) every limb decided over the shot
        else:
            self.limb_paths(sol, keys, inputs)             # (v0.7 R4-E) arm depth along the segment
        self.stage_collisions("limb depth path", sol, keys)
        # stage 6: refine roots and poses with neighbour-averaged temporal targets
        bx = {bf: x_ for bf, x_ in self._bounds.values()}
        kx = ([self._bounds["start"][0]] if "start" in self._bounds else []) + list(keys) + (
            [self._bounds["end"][0]] if "end" in self._bounds else [])
        for i, f in enumerate(keys):
            ie = kx.index(f)
            nbf = [kx[j] for j in (ie - 1, ie + 1) if 0 <= j < len(kx)]
            nb = [bx[g] if g in bx else sol[g]["x"] for g in nbf]
            if not nb:
                continue
            nb = [self.carry(x_, g, f) for x_, g in zip(nb, nbf)]
            target = nb[0] if len(nb) == 1 else _lerp_x(nb[0], nb[1], 0.5)
            prob = self.problem(f, inputs[f], temporal=target, tw=self.solver["temporal_weight"])
            if ev:                                        # (v0.7 R4.1-A) limbs: what the keypoints show
                near = nbf
                over = self.evidence_sigma(sorted(near + [f]), f, inp_ext, sol[f]["x"],
                                           fallback=self.motion_sigma(nb + [sol[f]["x"]]))
            else:
                over = dict(self.limb_relaxed.get(f) or {})   # (v0.7 R4-A) see limb_recovery
                over = self.motion_sigma(nb + [sol[f]["x"]], over)
            if f in self.yaw_relaxed:                     # (v0.6.1) see _key_yaw_gap
                gaps = [abs(keys[j] - f) for j in (i - 1, i + 1) if 0 <= j < len(keys)]
                over[2] = self.solver["temporal_angle_sigma_deg"] * math.sqrt(max(1, min(gaps)))
            if over:
                prob.tscale_over = over
            r = self._fit_body_then_arms(prob, sol[f]["x"], max(10, self.solver["max_iterations"] // 2))
            sol[f] = {"x": r["x"], "r": r, "source": "key_refined"}
        self.stage_collisions("key frames refined", sol, keys)
        # stage 7: silhouettes
        if self.solver["silhouette"] and self.ctx.get("masks"):
            for f in keys:
                sol[f]["silhouette"] = self.refine_silhouette(f, inputs[f], sol[f])
        # stage 8: densify
        span = list(range(min(observed), max(observed) + 1))
        if rng is not None:
            span = list(range(rng[0], rng[1] + 1))
        for f in span:
            if f in sol:
                continue
            a = max((k for k in keys if k < f), default=None)
            b = min((k for k in keys if k > f), default=None)
            edge = None
            if prev_x is not None and (a is None or b is None):
                edge = rng[0] - 1 if a is None else rng[1] + 1
                if edge not in prev_x or b is None and a is None:
                    edge = None
            if edge is not None:
                # between the unchanged neighbour just outside the range and the nearest new key
                k = b if a is None else a
                base = _lerp_x(prev_x[edge], sol[k]["x"], (f - edge) / (k - edge))
            elif a is None or b is None:
                base = sol[a if a is not None else b]["x"]
            else:
                base = _lerp_x(sol[a]["x"], sol[b]["x"], (f - a) / (b - a))
            if f in usable and self.solver["refine_all_frames"]:
                prob = self.problem(f, inputs[f], temporal=base, tw=self.solver["temporal_weight"])
                if a is not None and b is not None and edge is None:
                    over = self.motion_sigma([sol[a]["x"], sol[b]["x"]])      # (v0.7 R4-A)
                    if ev:                                                    # (v0.7 R4.1-A)
                        over = self.evidence_sigma(sorted({a, f, b}), f, inputs, base, fallback=over)
                    if over:
                        prob.tscale_over = over
                r = self._fit_body_then_arms(prob, base, max(8, self.solver["max_iterations"] // 2))
                sol[f] = {"x": r["x"], "r": r, "source": "refined"}
            else:
                why = "interpolated (not observed)" if f not in observed else (
                    "interpolated (too few keypoints)" if f not in usable else "interpolated")
                sol[f] = {"x": base, "r": None, "source": why}
        if self.solver.get("dense_transition"):
            self.dense_transitions(sol, keys, inputs)       # (v0.7 R6-D) unsupported one-frame limb snaps
        self.stage_collisions("dense frames", sol, span)
        self.repair_plausibility(sol, span, inputs)
        self.repair_self_collision(sol, span, inputs)       # (v0.8 R2-C4)
        if self.solver.get("limb_paths") or self.solver.get("limb_segment"):
            self.weak_wrist_flags(sol, span, inputs)
        self.smooth(sol, span)
        self.foot_slide(sol, span, inputs)
        if self.solver.get("head_track"):                # (v0.7 R12-A) head angles from the face, own smoother
            self.head_doc = HT.track(self, sol, span, inputs)
        if self.solver.get("head_evidence"):             # (v0.8 R3B-C) the head's direction judged on its own
            self.head_stage = lambda: HP.track(self, self.solution, span, inputs)
            self.head_direction = HP.track(self, sol, span, inputs)
            for name, st in (("head_direction_unresolved", "ambiguous"), ("head_direction_assumed", "assumed")):
                fr = [int(f) for f, e in self.head_direction["frames"].items() if e["status"] == st]
                if fr:
                    self.flags.append({"frame": None, "frames": fr, "flag": name, "detail": "the face points allow another direction" if st == "ambiguous"
                                       else "no usable face points: head in line with the body"})
        for f in frames_all:
            if f not in sol:
                if prev_x is not None:
                    sol[f] = {"x": list(prev_x[f]), "r": None, "source": "inherited (previous record)"}
                    continue
                src = span[0] if f < span[0] else span[-1]
                sol[f] = {"x": list(sol[src]["x"]), "r": None, "source": "held (outside the track)"}
        self.solution = sol
        self.keys, self.usable, self.inputs = keys, usable, inputs

    def repair_plausibility(self, sol, span, inputs):
        """(v0.6) Frames whose fitted pose is flagged (severe twist, joint-limit saturation, beyond comfort,
        hyperflexion) are refitted with the comfort barrier on EVERY part, anchored to their neighbours. The repair is
        accepted only if the plausibility score improves and the observation cost (keypoints, extent, contacts)
        rises by at most `repair_max_cost_increase`; it is recorded per frame either way."""
        if not (self.solver.get("plausibility_repair") and self.comfort):
            return
        seat_h = self.seat["height"] if self.seat else None
        kinds, kept = {"severe_twist", "limit_saturation", "beyond_comfort", "hyperflexion"}, {}
        for f in span:
            e = sol.get(f)
            if not e or not e.get("r") or f not in inputs or not inputs[f]:
                continue
            lo, hi = self.frame_bounds(f, e["x"])
            before = PP.assess(e["x"], self.model, lo, hi, posture=self.posture, floor_z=self.floor, seat_height=seat_h)
            if not kinds & {i["kind"] for i in before["issues"]}:
                continue
            nb = [sol[g]["x"] for g in (f - 1, f + 1) if g in sol]
            target = (nb[0] if len(nb) == 1 else _lerp_x(nb[0], nb[1], 0.5)) if nb else None
            prob = self.problem(f, inputs[f], temporal=target, tw=self.solver["temporal_weight"] if nb else 0.0,
                                comfort_scope="all")
            over = self.motion_sigma(nb) if nb else None                      # (v0.7 R4-A)
            if self.solver.get("temporal_evidence") and nb:                   # (v0.7 R4.1-A)
                over = self.evidence_sigma([g for g in (f - 1, f, f + 1) if g in sol and g in inputs], f, inputs,
                                           e["x"], fallback=over)
            if over:
                prob.tscale_over = over
            r = self._fit_body_then_arms(prob, e["x"], max(10, self.solver["max_iterations"] // 2), repair=True)
            plain = self.problem(f, inputs[f])
            c0, c1 = plain.data_cost(e["x"]), plain.data_cost(r["x"])
            lo, hi = self.frame_bounds(f, r["x"])
            after = PP.assess(r["x"], self.model, lo, hi, posture=self.posture, floor_z=self.floor, seat_height=seat_h)
            ok = after["score"] > before["score"] and c1 <= (1 + self.solver["repair_max_cost_increase"]) * max(c0, 1e-9)
            doc = {"accepted": ok, "score_before": before["score"], "score_after": after["score"],
                   "data_cost_ratio": round(c1 / max(c0, 1e-9), 3),
                   "issues_before": sorted({i["kind"] for i in before["issues"]})}
            if ok:
                sol[f] = {**e, "x": r["x"], "r": r}
                kept[f] = e
            sol[f]["repair"] = doc
        if not self.solver.get("repair_keeps_steps"):
            return
        # (v0.8 R3A) one or two repaired frames between unrepaired ones that now stand apart from them: two jumps for one
        # flagged frame, so the repair is taken back. A longer run keeps it (one change at each end of the run)
        for f in [g for g in sorted(kept) if g - 1 not in kept]:
            run = [f] + ([f + 1] if f + 1 in kept else [])
            if run[-1] + 1 in kept:
                continue
            snaps = {g: self.repair_snap(g, kept[g]["x"], sol[g]["x"], sol, inputs) for g in run}
            if any(snaps.values()):
                for g in run:
                    sol[g] = {**kept[g], "repair": {**sol[g]["repair"], "accepted": False,
                                                    "taken_back": next(v for v in snaps.values() if v)}}

    def repair_snap(self, f, x0, x1, sol, inputs) -> dict | None:
        """(v0.8 R3A) A repaired frame may not stand apart from its neighbours: a part whose step to a neighbouring frame
        would become larger than 15 deg, larger than before and larger than twice what the limb's keypoints show."""
        def rots(x):
            w = self.model.world_transforms(*PF.to_pose(x, self.floor))
            return {p: w[p][0] for p in ("head", "torso", *(q for pair in LIMB_FLIPS for q in pair))}
        a, b = rots(x0), rots(x1)
        for g in (f - 1, f + 1):
            if g not in sol:
                continue
            n = rots(sol[g]["x"])
            for p in a:
                new, old = self.rot_angle(b[p], n[p]), self.rot_angle(a[p], n[p])
                if new > 15.0 and new > old + 1.0:
                    up = next((u for u, lo in LIMB_FLIPS if p in (u, lo)), None)
                    m = self.limb_motion(min(f, g), max(f, g), up, inputs, sol[g]["x"]) if up and g in inputs else None
                    if m is None or new > 2.0 * max(m):
                        return {"part": p, "neighbour": g, "step_deg": round(new, 1), "before_deg": round(old, 1)}
        return None

    def refine_silhouette(self, f, inp, entry):
        """Pattern search on (root x, root y, yaw, torso_z) for silhouette agreement; poses unchanged. Accepted only if
        the landmark cost rises by at most `silhouette_max_keypoint_cost_increase`."""
        masks = self.ctx["masks"]
        fac = int(self.solver["silhouette_downscale"])
        rle = masks(f, inp["detection"])
        if rle is None:
            return {"status": "no mask"}
        mask = SIL.decode_grid(rle, fac)
        ignore = set()
        for other in self.ctx["frame_detections"].get(f, []):
            if other != inp["detection"]:
                o = masks(f, other)
                if o is not None:
                    ignore |= SIL.decode_grid(o, fac)
        occ = self.ctx.get("occluder_cells")
        if occ:
            ignore |= occ(f, fac)
        ignore -= mask
        prob = self.problem(f, inp)
        not_drawn = set(inp["hidden"]) | set(inp["outline_excluded"])
        base_cost = 0.5 * sum(v * v for v in prob.residuals(entry["x"]))
        sw = self.solver["silhouette_weight"] * max(len(prob.kp), 1)

        hair = float(self.solver.get("silhouette_hair_allowance", 0.0))

        def score(x):
            c = 0.5 * sum(v * v for v in prob.residuals(x))
            mc = SIL.model_grid(prob, x, fac, hidden=not_drawn)
            ig = ignore
            if hair > 0 and "head" not in not_drawn:      # (v0.7 R11-C) hair around the head: no miss, no pull
                ig = ignore | ((SIL.head_band(prob, x, fac, hair) & mask) - mc)
            s = SIL.compare(mc, mask, ig)
            return c + sw * (1 - (s["iou"] or 0)), c, s
        x = list(entry["x"])
        best = score(x)
        before = best[2]
        steps = {0: 0.04, 1: 0.04, 2: 4.0, 3: 0.03}
        fixed = inp["fixed"]
        flo, fhi = self.frame_bounds(f, x)
        for _ in range(3):
            improved = True
            while improved:
                improved = False
                for i, st in steps.items():
                    if i in fixed:
                        continue
                    for sgn in (1, -1):
                        xn = list(x)
                        xn[i] = min(max(xn[i] + sgn * st, flo[i]), fhi[i])
                        sc = score(xn)
                        if sc[0] < best[0] - 1e-9 and sc[1] <= base_cost * (
                                1 + self.solver["silhouette_max_keypoint_cost_increase"]) + 1e-9:
                            x, best, improved = xn, sc, True
            steps = {k: v / 2 for k, v in steps.items()}
        moved = [round(a - b, 4) for a, b in zip(x[:4], entry["x"][:4])]
        entry["x"] = x
        return {"status": "evaluated", "downscale": fac, "before": before, "after": best[2],
                **({"hair_allowance": hair} if hair > 0 else {}),
                "root_change": moved, "ignored_other_person_cells": len(ignore),
                "parts_not_drawn": sorted(not_drawn), "region": "visible parts only" if not_drawn else "whole model"}

    def smooth(self, sol, span):
        win = int(self.solver["smoothing_window"])
        if win <= 1:
            return
        xs = [sol[f]["x"] for f in span]
        yaws = _unwrap([x[2] for x in xs])
        for i, f in enumerate(span):
            lo, hi = max(0, i - win // 2), min(len(span), i + win // 2 + 1)
            if f in [c["frame"] for c in self.ch["corrections_3d"]]:
                continue
            x = list(sol[f]["x"])
            x[0] = sum(xs[j][0] for j in range(lo, hi)) / (hi - lo)
            x[1] = sum(xs[j][1] for j in range(lo, hi)) / (hi - lo)
            x[2] = sum(yaws[j] for j in range(lo, hi)) / (hi - lo)
            sol[f]["smoothed_x"] = x
        for f in span:
            if "smoothed_x" in sol[f]:
                sol[f]["x"] = sol[f].pop("smoothed_x")

    def foot_slide(self, sol, span, inputs=None):
        """Stance-foot pinning for standing/walking characters: while the lowest foot touches the floor and moves less
        than the threshold per frame, the root is shifted so the foot stays put (each shift <= 5 cm, recorded).
        (v0.7 R11-A) With `foot_slide_evidence`, a foot is pinned only on frames where its ankle or knee keypoint is
        used: an unseen foot is placed by priors alone, and pinning it moves the whole visible body off its keypoints
        after the fit (t001 shot B: the legs are hidden on every frame, yet the root was shifted on 100 of 134)."""
        if self.posture not in ("standing", "walking"):
            return
        thr = self.solver["foot_slide_threshold_m"]
        need = bool(self.solver.get("foot_slide_evidence"))
        anchor = None
        shifts = []
        skipped = 0
        for f in span:
            x = sol[f]["x"]
            w = self.model.world_transforms(*PF.to_pose(x, self.floor))
            feet = {s: self.model.box_corners(w, f"{s}_shin") for s in ("left", "right")}
            low = {s: min(c[2] for c in cs) for s, cs in feet.items()}
            side = min(low, key=low.get)
            if need:
                used = ((inputs or {}).get(f) or {}).get("used") or {}
                if f"{side}_ankle" not in used and f"{side}_knee" not in used:
                    anchor = None
                    skipped += 1
                    continue
            pos = [sum(c[i] for c in feet[side]) / 8 for i in (0, 1)]
            if low[side] - self.floor > 0.03:
                anchor = None
                continue
            if anchor and anchor[0] == side and math.dist(anchor[1], pos) < thr * 3:
                dx, dy = anchor[1][0] - pos[0], anchor[1][1] - pos[1]
                d = math.hypot(dx, dy)
                if d > 0.05:
                    dx, dy = dx * 0.05 / d, dy * 0.05 / d
                x = list(x)
                x[0] += dx
                x[1] += dy
                sol[f]["x"] = x
                shifts.append(math.hypot(dx, dy))
            else:
                anchor = (side, pos)
        if shifts:
            self.foot_slide_doc = {"frames_adjusted": len(shifts), "mean_shift_m": round(sum(shifts) / len(shifts), 4),
                                   "max_shift_m": round(max(shifts), 4)}
        if need:
            self.foot_slide_doc = {**(getattr(self, "foot_slide_doc", None) or {"frames_adjusted": 0}),
                                   "evidence_required": True, "frames_without_foot_evidence": skipped}

    # ---------------------------------------------------------- stage 9: validation and diagnostics

    def diagnostics(self, frames_all):
        out = []
        fps = self.ctx["fps"]
        prev = None
        side_of = {}
        for f in frames_all:
            e = self.solution[f]
            x = e["x"]
            d = {"frame": f, "source": e["source"], "x": pose_doc(x),
                 "status": e["r"]["status"] if e.get("r") else None,
                 "iterations": e["r"]["iterations"] if e.get("r") else 0, "flags": []}
            if e.get("repair"):
                d["plausibility_repair"] = e["repair"]
            inp = self.inputs.get(f) if hasattr(self, "inputs") else None
            flo, fhi = self.frame_bounds(f, x)
            if self.solver.get("profile") in ("v0.6", "v0.7r3", "v0.6.0"):
                d["plausibility"] = PP.assess(x, self.model, flo, fhi, posture=self.posture, floor_z=self.floor,
                                              seat_height=self.seat["height"] if self.seat else None)
                d["pose_source"] = self.pose_source(f, e, inp)
                if inp and inp.get("reliability"):
                    rel = inp["reliability"]
                    d["reliability"] = {"regions": rel["regions"], "torso_estimate": rel["torso_estimate"],
                                        "flags": rel["flags"]}
                    if inp["inferred"]:
                        d["inferred_parts"] = inp["inferred"]
            if inp:
                prob = self.problem(f, inp)
                d.update(prob.diagnostics(x))
                d["keypoint_notes"] = inp["notes"]
                d["keypoint_weights"] = {n: [round(v[2], 3), v[3]] for n, v in inp["kps"].items()}
                d["bbox_edges_used"] = inp["edges"]
                if e.get("r") and f in self.keys:
                    cov = PF.covariance(e["r"])
                    if cov:
                        d["uncertainty"] = self.uncertainty(cov, f, x)
                ls, rs = inp["used"].get("left_shoulder"), inp["used"].get("right_shoulder")
                if ls and rs and abs(ls[0] - rs[0]) > 0.02 * inp["scale"]:
                    lm2d, _ = prob.landmarks_2d(x)
                    model_order = lm2d["left_shoulder"][0] > lm2d["right_shoulder"][0]
                    side_of[f] = model_order == (ls[0] > rs[0])
                    if not side_of[f]:
                        d["flags"].append("left_right_inconsistent_with_observation")
            else:
                w = self.model.world_transforms(*PF.to_pose(x, self.floor))
                low = min(min(c[2] for c in self.model.box_corners(w, p)) for p in ("left_shin", "right_shin"))
                d["penetration_m"] = round(max(0.0, self.floor - low), 4)
            if "silhouette" in e:
                d["silhouette"] = e["silhouette"]
            if e.get("head"):
                d["head_track"] = e["head"]
            for i, name in enumerate(PF.NAMES):
                # a straight elbow/knee is the hinge's natural stop, not a limit violation
                if i < 4 or flo[i] >= fhi[i] or (name.split(".")[0] in HINGES and abs(x[i]) < 0.5):
                    continue
                if x[i] - flo[i] < 0.5 or fhi[i] - x[i] < 0.5:
                    d["flags"].append(f"at_limit:{name}")
            if prev is not None:
                dt = (f - prev[0]) / fps
                speed = math.hypot(x[0] - prev[1][0], x[1] - prev[1][1]) / dt if dt > 0 else 0.0
                dyaw = abs(((x[2] - prev[1][2] + 180) % 360) - 180)
                astep = max(abs(a - b) for a, b in zip(x[4:], prev[1][4:]))
                d["temporal"] = {"root_speed_m_per_s": round(speed, 3), "yaw_step_deg": round(dyaw, 2),
                                 "max_angle_step_deg": round(astep, 2)}
                if speed > self.solver["max_root_speed_m_per_s"]:
                    d["flags"].append("root_speed_exceeds_limit")
                if dyaw > self.solver["max_yaw_step_deg"]:
                    d["flags"].append("sudden_flip")
            if d.get("penetration_m", 0) > 0.01:
                d["flags"].append("floor_penetration")
            for ev in self.ctx["events"]:
                if ev.get("event") == "switch_risk" and ev.get("frame") == f and self.sel["track_id"] in (
                        ev.get("track_ids") or [ev.get("track_id")]):
                    d["flags"].append("tracker_switch_risk")
            out.append(d)
            prev = (f, x)
        return out

    def pose_source(self, f, e, inp) -> dict:
        """Where each body region's pose comes from on this frame: visible (fitted to observed evidence), inferred
        (posture / temporal priors: no visible evidence), manually_constrained (3D correction or confirmed pose
        constraint), unavailable (frame not observed: interpolated, held or inherited)."""
        regions = list(RL.REGION_PARTS)
        if inp is None or e["source"].startswith(("interpolated", "held")):
            src = "unavailable (" + e["source"] + ")"
            return {r: src for r in regions}
        out = {}
        manual_parts = set()
        for c in self.ch["corrections_3d"]:
            if c["frame"] == f:
                manual_parts |= set(c.get("parts", {})) | ({"torso"} if c.get("torso_location") else set())
        for pc in self.ch.get("pose_constraints") or []:
            if _in(pc["frames"], f) and pc["status"] in CONFIRMED_STATUSES:
                manual_parts |= set(pc["parts"])
        inferred = set(inp["inferred"]) | set(inp["hidden"])
        for r, parts in RL.REGION_PARTS.items():
            if manual_parts & set(parts):
                out[r] = "manually_constrained"
            elif set(parts) <= inferred:
                out[r] = "inferred"
            else:
                out[r] = "visible"
        return out

    def uncertainty(self, cov, f, x):
        std = cov["std"]
        cam = self.ctx["cameras"][f]
        o = cam.location
        dvec = [x[0] - o[0], x[1] - o[1]]
        n = math.hypot(*dvec) or 1.0
        ux, uy = dvec[0] / n, dvec[1] / n
        m = cov["matrix"]
        idx = {PF.NAMES[i]: j for j, i in enumerate(self.solution[f]["r"]["free"])} if self.solution[f].get("r") else {}
        depth_std = None
        if "root_x" in idx and "root_y" in idx:
            a, b = idx["root_x"], idx["root_y"]
            var = (ux * ux * m[a][a] + uy * uy * m[b][b] + 2 * ux * uy * m[a][b]) * cov["s2"]
            depth_std = math.sqrt(max(var, 0.0))
        return {"std": {k: round(v, 4) for k, v in std.items() if k in PF.ROOT_PARAMS},
                "depth_along_view_std_m": round(depth_std, 4) if depth_std is not None else None,
                "camera_distance_m": round(n, 3),
                "note": "local linearised estimate, conditional on the assumed camera; depth also scales with the "
                        "assumed focal length"}


def _spans(frames: list) -> list:
    out = []
    for f in frames:
        if out and f == out[-1][1] + 1:
            out[-1][1] = f
        else:
            out.append([f, f])
    return out


def prob_frame(prob):
    return getattr(prob, "frame", None)


def pose_doc(x):
    rl, rr, pr, tl = PF.to_pose(x)
    return {"root_xy": [round(x[0], 5), round(x[1], 5)], "root_yaw_deg": round(x[2], 4), "torso_z": round(x[3], 5),
            "parts": {p: [round(v, 4) for v in pr[p]] for p in PARTS}}


# ---------------------------------------------------------------- entry point

CAMERA_FIT_RANGES = {"tilt": (-12.0, 12.0), "height": (0.6, 2.4), "lens": (18.0, 100.0)}


def _with_camera(constraints: dict, raster, name: str, value: float) -> dict:
    c = copy.deepcopy(constraints)
    cam = c["camera"]
    if name == "tilt":
        if not cam.get("rotation_deg"):
            base, _ = base_camera(c, raster)
            cam["rotation_deg"] = {"value": list(base.rotation_deg), "status": "assumed"}
            cam["look_at"] = None
        r = list(cam["rotation_deg"]["value"])
        r[0] = cam["_tilt_base"] + value if "_tilt_base" in cam else r[0] + value
        cam["_tilt_base"] = cam.get("_tilt_base", r[0] - value)
        cam["rotation_deg"] = {"value": r, "status": "estimated", "method": "camera fit (key-frame cost search)"}
    elif name == "height":
        loc = list(cam["location"]["value"])
        loc[2] = value
        cam["location"] = {"value": loc, "status": "estimated", "method": "camera fit (key-frame cost search)"}
    else:
        cam["lens"] = {"value": value, "status": "estimated", "method": "camera fit (key-frame cost search)"}
    return c


CAMERA_STEP = {"tilt": 2.5, "height": 0.2, "lens": 0.15}      # one search unit: deg, m, log(lens)


def _jacobi_eigen(a, sweeps=50):
    """Eigenvalues and eigenvectors of a small symmetric matrix (cyclic Jacobi)."""
    n = len(a)
    a = [row[:] for row in a]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(sweeps):
        off = sum(a[i][j] ** 2 for i in range(n) for j in range(n) if i != j)
        if off < 1e-18:
            break
        for p in range(n):
            for q in range(p + 1, n):
                if abs(a[p][q]) < 1e-15:
                    continue
                th = 0.5 * math.atan2(2 * a[p][q], a[q][q] - a[p][p])
                c, s = math.cos(th), math.sin(th)
                for k in range(n):
                    akp, akq = a[k][p], a[k][q]
                    a[k][p], a[k][q] = c * akp - s * akq, s * akp + c * akq
                for k in range(n):
                    apk, aqk = a[p][k], a[q][k]
                    a[p][k], a[q][k] = c * apk - s * aqk, s * apk + c * aqk
                for k in range(n):
                    vkp, vkq = v[k][p], v[k][q]
                    v[k][p], v[k][q] = c * vkp - s * vkq, s * vkp + c * vkq
    return [a[i][i] for i in range(n)], [[v[k][i] for k in range(n)] for i in range(n)]


def _quadratic_fit(points, centre):
    """Least-squares quadratic model around `centre` from (u, cost) samples; returns (c0, gradient, hessian)."""
    n = len(centre)
    feats = []
    for u, y in points:
        d = [a - b for a, b in zip(u, centre)]
        row = [1.0] + d + [d[i] * d[j] * (0.5 if i == j else 1.0) for i in range(n) for j in range(i, n)]
        feats.append((row, y))
    m = len(feats[0][0])
    ata = [[sum(r[i] * r[j] for r, _ in feats) + (1e-9 if i == j else 0.0) for j in range(m)] for i in range(m)]
    aty = [sum(r[i] * y for r, y in feats) for i in range(m)]
    from .posefit import _solve as solve_lin
    coef = solve_lin(ata, aty)
    if coef is None:
        return None
    hess = [[0.0] * n for _ in range(n)]
    k = 1 + n
    for i in range(n):
        for j in range(i, n):
            hess[i][j] = hess[j][i] = coef[k]
            k += 1
    return coef[0], coef[1:1 + n], hess


def fit_camera(observations: dict, constraints: dict, spec: dict, raster, progress=None) -> tuple[dict, dict]:
    """Camera refinement (stage 3) for the parameters in `camera.fit` (tilt, height, lens), jointly: Nelder-Mead on
    the summed key-frame cost of a cheap, fresh pass per evaluation (about 6 key frames with hypotheses, no
    silhouettes, no densification). Units: tilt 2.5 deg, height 0.2 m, lens 0.15 in log(lens).
    Diagnostics: every evaluation, and a local quadratic model of the cost around the estimate; its eigenvectors
    give the best and worst constrained parameter combinations. A combination whose cost rises by < 2 % one unit
    away is UNDERCONSTRAINED (e.g. height and tilt trading off against each other)."""
    names = list(constraints["camera"]["fit"])
    c = copy.deepcopy(constraints)
    c["camera"]["fit"] = []
    n_obs = len([f for f in observations["frames"] if f["status"] == "analyzed"])
    c["solver"].update(key_interval=max(1, n_obs // max(1, int(c["solver"]["camera_fit_key_frames"]))),
                       refine_all_frames=False, silhouette=False, max_iterations=30, coarse_iterations=50,
                       smoothing_window=1)
    base, _ = base_camera(c, raster)
    start = {"tilt": 0.0, "height": base.location[2], "lens": base.lens}
    t0 = time.perf_counter()
    cache = {}
    evals = []

    def decode(u):
        vals = {}
        for name, x in zip(names, u):
            if name == "lens":
                vals[name] = start["lens"] * math.exp(x * CAMERA_STEP["lens"])
            else:
                vals[name] = start[name] + x * CAMERA_STEP[name]
            lo, hi = CAMERA_FIT_RANGES[name]
            vals[name] = min(max(vals[name], lo), hi)
        return vals

    def constrained(vals):
        cc = c
        for name in names:
            cc = _with_camera(cc, raster, name, vals[name])
        return cc

    def cost(u):
        key = tuple(round(x, 4) for x in u)
        if key not in cache:
            vals = decode(u)
            cache[key], _ = solve(observations, constrained(vals), spec, raster=raster, _cost_only=True)
            evals.append({"values": {k: round(v, 4) for k, v in vals.items()}, "cost": round(cache[key], 4)})
            if progress and len(evals) % 5 == 0:
                progress(f"camera fit: {len(evals)} evaluations, best cost {min(e['cost'] for e in evals):.3f}")
        return cache[key]
    n = len(names)
    simplex = [[0.0] * n] + [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    vals = [cost(u) for u in simplex]
    for _ in range(12 * n + 10):
        order = sorted(range(n + 1), key=lambda i: vals[i])
        simplex, vals = [simplex[i] for i in order], [vals[i] for i in order]
        if max(abs(a - b) for u in simplex for a, b in zip(u, simplex[0])) < 0.1:
            break
        cen = [sum(u[k] for u in simplex[:-1]) / n for k in range(n)]
        refl = [cen[k] + (cen[k] - simplex[-1][k]) for k in range(n)]
        fr = cost(refl)
        if fr < vals[0]:
            exp = [cen[k] + 2 * (cen[k] - simplex[-1][k]) for k in range(n)]
            fe = cost(exp)
            simplex[-1], vals[-1] = (exp, fe) if fe < fr else (refl, fr)
        elif fr < vals[-2]:
            simplex[-1], vals[-1] = refl, fr
        else:
            con = [cen[k] + 0.5 * (simplex[-1][k] - cen[k]) for k in range(n)]
            fc = cost(con)
            if fc < vals[-1]:
                simplex[-1], vals[-1] = con, fc
            else:
                for i in range(1, n + 1):
                    simplex[i] = [simplex[0][k] + 0.5 * (simplex[i][k] - simplex[0][k]) for k in range(n)]
                    vals[i] = cost(simplex[i])
    i = min(range(n + 1), key=lambda j: vals[j])
    best_u, best_cost = simplex[i], vals[i]
    # local model from samples within 2.5 units (add axis probes when there are too few)
    need = (n + 1) * (n + 2) // 2 + 1
    for k in range(n):
        for sgn in (1, -1):
            u = list(best_u)
            u[k] += sgn
            cost(u)
    if n > 1:
        for a in range(n):
            for b in range(a + 1, n):
                u = list(best_u)
                u[a] += 1
                u[b] += 1
                cost(u)
    near = []
    for key, y in cache.items():
        if max(abs(x - y0) for x, y0 in zip(key, best_u)) <= 2.5:
            near.append((list(key), y))
    analysis = None
    if len(near) >= need - 1:
        q = _quadratic_fit(near, best_u)
        if q:
            ev, vec = _jacobi_eigen(q[2])
            comps = []
            for lam, v in sorted(zip(ev, vec), key=lambda t: t[0]):
                rel = 0.5 * lam / max(abs(best_cost), 1e-9)
                comps.append({"direction": {nm: round(x, 3) for nm, x in zip(names, v)},
                              "curvature": round(lam, 4), "relative_cost_change_one_unit": round(rel, 4),
                              "underconstrained": rel < 0.02})
            analysis = {"units": {nm: CAMERA_STEP[nm] for nm in names}, "components": comps}
    vals_best = decode(best_u)
    if progress:
        progress(f"camera fit: {', '.join(f'{k}={v:.3f}' for k, v in vals_best.items())} (cost {best_cost:.3f}, "
                 f"{len(evals)} evaluations)")
    doc = {"parameters": names, "initial": {k: round(start[k], 4) for k in names},
           "estimate": {k: round(v, 4) for k, v in vals_best.items()}, "cost": round(best_cost, 4),
           "evaluations": evals, "local_analysis": analysis,
           "underconstrained": None if analysis is None else any(x["underconstrained"] for x in analysis["components"]),
           "at_search_edge": any(vals_best[k] in CAMERA_FIT_RANGES[k] for k in names),
           "seconds": round(time.perf_counter() - t0, 2),
           "note": ("estimates are conditional on every other camera assumption and on the postures; camera height, "
                    "tilt and distance trade off for people at a single depth; lens and distance trade off for a "
                    "body of known size")}
    out = copy.deepcopy(constraints)
    c_best = constrained(vals_best)
    for k in ("rotation_deg", "look_at", "location", "lens"):
        out["camera"][k] = c_best["camera"].get(k)
    out["camera"]["fit"] = []
    return out, doc


def occluder_geometry(constraints: dict, cameras: dict, raster: Raster, frames: list) -> tuple[dict, list]:
    """Projected environment occluders (role 'occluder', box objects): per frame the 2D bounding boxes and the
    convex outlines (pixel polygons). Boxes are centred on their location (the builder's convention)."""
    occ = [e["object"] for e in constraints.get("environment") or []
           if e.get("role") == "occluder" and (e.get("object") or {}).get("type") == "box"]
    boxes, polys = {}, {}
    for f in frames:
        for o in occ:
            sx, sy, sz = (v / 2.0 for v in o["size"])
            r = K.euler_xyz(o.get("rotation_deg", [0, 0, 0]))
            loc = o.get("location", [0, 0, 0])
            pts = []
            for cx in (-sx, sx):
                for cy in (-sy, sy):
                    for cz in (-sz, sz):
                        v = K.mat3_vec(r, (cx, cy, cz))
                        pts.append((v[0] + loc[0], v[1] + loc[1], v[2] + loc[2]))
            uv = [(u, v) for u, v, d in project(cameras[f], raster, pts) if d > 0]
            if len(uv) < 3:
                continue
            boxes.setdefault(f, []).append([min(u for u, _ in uv), min(v for _, v in uv),
                                            max(u for u, _ in uv), max(v for _, v in uv)])
            polys.setdefault(f, []).append(SIL._hull(uv))
    return boxes, polys, len(occ)


def correspondence_errors(constraints: dict, cameras: dict, raster: Raster) -> list:
    out = []
    for c in constraints["camera"].get("correspondences") or []:
        if c["frame"] not in cameras:
            continue
        u, v, d = project(cameras[c["frame"]], raster, [c["world"]])[0]
        out.append({"frame": c["frame"], "name": c.get("name"), "status": c["status"],
                    "error_px": round(math.hypot(u - c["px"][0], v - c["px"][1]), 2) if d > 0 else None,
                    "behind_camera": d <= 0})
    return out


def solve(observations: dict, constraints: dict, spec: dict, *, raster: Raster | None = None, masks=None,
          progress=None, _cost_only: bool = False, _init: dict | None = None, previous: dict | None = None,
          refit: dict | None = None, reinit: bool = False, arm_evidence: dict | None = None) -> dict:
    """`masks(frame, detection_id) -> RLE | None` (optional; silhouettes are skipped without it).
    v0.6 partial refit: `previous` = {"cameras": {frame: Camera}, "x": {character: {frame: x}}} of an earlier
    record and `refit` = {character: [first, last] source frames}. The camera and every character / frame outside
    `refit` are inherited unchanged; the camera is never refitted in a partial refit."""
    t0 = time.perf_counter()
    problems = obs.validate(observations)
    if problems:
        raise SolverError("observations are not valid: " + "; ".join(problems[:5]))
    src = observations["source"]
    raster = raster or Raster(src["width"], src["height"])
    analysed = [f["frame"] for f in observations["frames"] if f["status"] == "analyzed"]
    if not analysed:
        raise SolverError("no analysed frames")
    frames_all = list(range(min(analysed), max(analysed) + 1))
    tracks = {t["track_id"]: t for t in observations["tracks"]}
    camera_fit = None
    if previous is not None:
        cam = {"cameras": {f: previous["cameras"][f] for f in frames_all},
               "status": {f: "inherited (previous record)" for f in frames_all},
               "diagnostics": {"mode": constraints["camera"]["mode"],
                               "note": "partial refit: camera track inherited unchanged from the previous record"},
               "base": previous["cameras"][frames_all[0]]}
    else:
        if constraints["camera"].get("fit") and not _cost_only:
            if progress:
                progress(f"camera fit: {constraints['camera']['fit']}")
            constraints, camera_fit = fit_camera(observations, constraints, spec, raster, progress)
        cam = camera_track(constraints, observations, raster, frames_all)
    floor_z = constraints["floor"]["z"]["value"] if constraints.get("floor") else 0.0
    free_floor = not constraints.get("floor") or constraints["floor"]["z"]["status"] == "assumed"
    walk = None
    if constraints["solver"].get("ground_from_walk") and not _cost_only:              # (v0.8 R4C) the ground a walking person shows
        who = [s for s in constraints["tracks"]["selected"] if constraints["characters"][s["character"]]["posture"]["value"] != "seated"]
        walk = WG.for_shot([tracks[s["track_id"]] for s in who], cam["cameras"], raster, [K.model_for(spec, s) for s in who], src["fps"]["num"] / src["fps"]["den"])
        turn = constraints["camera"].get("rotation_deg") or {}
        if previous is None and walk["status"] == "corrected" and free_floor and turn.get("status") != "confirmed" and not constraints["camera"].get("correspondences"):
            cam["cameras"] = WG.tilted(cam["cameras"], walk["tilt_deg"])
            cam["base"] = cam["cameras"][frames_all[0]]
            cam["diagnostics"] = {**cam["diagnostics"], "tilt_from_walk": {k: walk[k] for k in ("track_id", "tilt_deg", "tilt_sd_deg", "camera_height_m", "spread_m", "spread_best_m", "frames")}}
            walk["applied"] = True
        elif walk["status"] == "corrected":
            walk.update(status="inconsistent", applied=False, why="the camera or the floor is fixed by a person, by picks or by the record before, and the walk asks for another tilt")
    corr = correspondence_errors(constraints, cam["cameras"], raster)
    floor_z = constraints["floor"]["z"]["value"] if constraints.get("floor") else 0.0
    score_floor = constraints["solver"]["keypoint_score_floor"]
    if score_floor is None:
        score_floor = float(observations["config"]["keypoint_min_score"])
    frame_dets = {}
    for d in observations["detections"]:
        frame_dets.setdefault(d["frame"], []).append(d["id"])
    occ_boxes, occ_polys, n_occ = occluder_geometry(constraints, cam["cameras"], raster, frames_all)
    occ_cache = {}

    def occluder_cells(f, fac):
        if (f, fac) not in occ_cache:
            cells = set()
            for poly in occ_polys.get(f, []):
                SIL._fill_polygon(poly, fac, raster.width // fac, raster.height // fac, cells)
            occ_cache[(f, fac)] = cells
        return occ_cache[(f, fac)]
    ctx = {"solver": constraints["solver"], "spec": spec, "cameras": cam["cameras"], "raster": raster,
           "observations": observations, "selected": [s["character"] for s in constraints["tracks"]["selected"]],
           "occluder_boxes": occ_boxes if n_occ else None,
           "occluder_cells": occluder_cells if n_occ else None,
           "floor_z": floor_z, "score_floor": score_floor, "masks": masks, "arm_evidence": arm_evidence,
           "detections": {d["id"]: d for d in observations["detections"]}, "frame_detections": frame_dets,
           "fps": src["fps"]["num"] / src["fps"]["den"], "events": observations.get("events", []), "walk_ground": walk}
    known = bool(walk) and walk["status"] in ("consistent", "corrected") and free_floor and previous is None
    if known:
        floor_z = ctx["floor_z"] = round(cam["cameras"][frames_all[0]].location[2] - walk["camera_height_m"], 4)
    # (v0.7 R4-C / R4-D) floor height under an assumed camera and posture of "unknown" characters, from evidence
    placement, postures = None, {}
    if previous is not None:
        # a partial refit keeps the previous record's floor and postures: it must not move unchanged frames
        if previous.get("floor_z") is not None and (
                not constraints.get("floor") or constraints["floor"]["z"]["status"] == "assumed"):
            floor_z = ctx["floor_z"] = previous["floor_z"]
        postures = dict(previous.get("postures") or {})
        placement = previous.get("placement")
    elif constraints["solver"].get("placement") and not _cost_only:
        tp = time.perf_counter()
        placed = PL.place(constraints["tracks"]["selected"], constraints["characters"], tracks, ctx,
                          lambda s_, c_, t_, x_, p_: CharacterSolver(s_, c_, t_, x_, posture=p_),
                          floor_status="estimated from the walk" if known else (constraints["floor"]["z"]["status"] if constraints.get("floor") else "assumed"),
                          progress=progress)
        floor_z = ctx["floor_z"] = placed["floor_z"]
        postures, placement = placed["postures"], placed["doc"]
        placement["seconds"] = round(time.perf_counter() - tp, 3)
        if walk:
            placement["walk_ground"] = walk
    init_s = time.perf_counter() - t0
    chars = []
    fitted = []
    for sel in constraints["tracks"]["selected"]:
        tc = time.perf_counter()
        cs = CharacterSolver(sel, constraints["characters"][sel["character"]], tracks[sel["track_id"]], ctx,
                             posture=postures.get(sel["character"]))
        if progress and not _cost_only:
            progress(f"fitting {sel['character']} ({sel['track_id']})")
        if _cost_only:
            cs.run_keys_only((_init or {}).get(sel["character"]))
            chars.append((sel["character"], sum(cs.solution[f]["r"]["cost"] for f in cs.keys),
                          {f: cs.solution[f]["x"] for f in cs.keys}))
            continue
        partial = None
        if previous is not None:
            prev_x = previous["x"].get(sel["character"])
            if cs._mapping_mode == "estimated" and (previous.get("mapping") or {}).get(sel["character"]):
                cs.set_mapping(previous["mapping"][sel["character"]])     # (v0.8 R2-A) one mapping per track
                if cs.solver.get("body_contact") in ("propose", "supported") and (previous.get("body_contacts") or {}).get(sel["character"]):
                    cs.body_contacts = BC.again(cs, previous["body_contacts"][sel["character"]])     # (v0.8 R3B-D) and one decision on contacts
            if prev_x is None or any(f not in prev_x for f in frames_all):
                raise SolverError(f"partial refit: the previous record has no complete solution for {sel['character']}")
            if sel["character"] in (refit or {}):
                rng = refit[sel["character"]] or [frames_all[0], frames_all[-1]]
                partial = {"frames": rng, "mode": "re-initialised" if reinit else "warm-started"}
                cs.run_range(frames_all, prev_x, rng, reinit=reinit)
                if getattr(cs, "context_doc", None):
                    partial["context"] = cs.context_doc          # (v0.7 R12-C)
            else:
                partial = {"frames": None, "mode": "inherited unchanged"}
                cs.adopt(frames_all, prev_x)
        else:
            cs.run(frames_all)
        movable = (set(frames_all) if previous is None else
                   set(range(partial["frames"][0], partial["frames"][1] + 1)) if partial["frames"] else set())
        fitted.append((sel, cs, partial, tc, movable))
    separation = None
    if ctx["solver"].get("character_separation") and len(fitted) > 1 and not _cost_only:
        ts = time.perf_counter()
        separation = separate_characters([(sel["character"], cs, mv) for sel, cs, _, _, mv in fitted], frames_all,
                                         ctx["solver"])
        separation["seconds"] = round(time.perf_counter() - ts, 3)
        for sel, cs, _, _, mv in fitted:                          # (v0.8 R3B-C) a moved torso must not take the head's direction with it
            if mv and getattr(cs, "head_direction", None):
                cs.head_stage()
    for sel, cs, partial, tc, _mv in fitted:
        self_doc = cs.self_collision_doc(frames_all)            # (v0.8 R2-D)
        arm_doc = cs.arm_evidence_doc()                         # (v0.8 R3A)
        retired = []
        if previous is not None:                                # (v0.8 R2-E) no unresolved finding is dropped
            retired = carry_flags(cs, (previous.get("flags") or {}).get(sel["character"]) or [],
                                  partial["frames"] if partial else None)
        per = cs.diagnostics(frames_all)
        chars.append({"character": sel["character"], "track_id": sel["track_id"],
                      "mapping_status": sel["mapping_status"], "template_actor": sel["template_actor"],
                      **({"height_m": sel["height_m"]} if sel.get("height_m") is not None else {}),
                      "posture": constraints["characters"][sel["character"]]["posture"],
                      **({"posture_selection": placement["characters"].get(sel["character"])}
                         if placement and placement.get("characters") else {}),
                      "solver_posture": cs.posture,
                      "observed_frames": [min(cs.rows), max(cs.rows)] if cs.rows else None,
                      "key_frames": cs.keys, "usable_frames": len(cs.usable), "hypotheses": cs.hypotheses,
                      **({"landmark_mapping": cs.mapping_doc} if cs.mapping_doc else {}),
                      **({"leg_mapping": {**cs.leg_doc, "planted": {s: sorted(f for f, p in cs.planted.items() if s in p and p[s][3]) for s in ("left", "right")}}} if cs.leg_doc else {}),
                      **({"self_collision": self_doc} if self_doc else {}),
                      **({"arm_evidence": arm_doc} if arm_doc else {}),
                      **({"retired_flags": retired} if retired else {}),
                      "flags": cs.flags, "foot_slide": getattr(cs, "foot_slide_doc", None), "head_track": getattr(cs, "head_doc", None),
                      **({"body_contacts": {**cs.body_contacts, "contacts": BC.contacts(cs, {f: cs.solution[f]["x"] for f in frames_all}), "frames": {s: _spans(sorted(f for f, v in p.items() if v <= BC.TOUCH_SD)) for s, p in cs.body_contacts["frames"].items() if p}}}
                         if getattr(cs, "body_contacts", None) else {}),
                      **({"head_direction": cs.head_direction} if getattr(cs, "head_direction", None) else {}),
                      "convergence": cs.stats.doc(), "seconds": round(time.perf_counter() - tc, 3),
                      "summary": summarise(per), "per_frame": per, "template": cs.template,
                      "partial_refit": partial,
                      "reliability": cs.reliab_doc["summary"] if cs.reliab_doc else None,
                      "_x": {f: cs.solution[f]["x"] for f in frames_all}, "_model": cs.model,
                      "_bounds": (cs.lo, cs.hi), "_floor": cs.floor,
                      "_seat_h": cs.seat["height"] if cs.seat else None})
    if _cost_only:
        cc = sum((e["error_px"] / (0.01 * raster.height)) ** 2 for e in corr if e["error_px"] is not None)
        return sum(c[1] for c in chars) + 0.5 * cc, {c[0]: c[2] for c in chars}
    total = time.perf_counter() - t0
    opt = sum(c["convergence"]["seconds"] for c in chars)
    fits = sum(c["convergence"]["fits"] for c in chars)
    conv = sum(c["convergence"]["status"].get("converged", 0) for c in chars)
    failed = sum(c["convergence"]["status"].get("failed", 0) for c in chars)
    for c in chars:
        _upright_flag(c, cam["cameras"])
    return {"solver_version": SOLVER_VERSION, "frames": frames_all, "floor_z": floor_z,
            **({"placement": placement} if placement else {}),
            **({"character_separation": separation} if separation else {}),
            "camera": {"mode": constraints["camera"]["mode"], "diagnostics": cam["diagnostics"], "fit": camera_fit,
                       **({"calibration": constraints["camera"]["calibration"]}
                          if constraints["camera"].get("calibration") else {}),
                       "correspondences": corr, "occluders": n_occ,
                       "used": {k: constraints["camera"].get(k) for k in ("lens", "location", "rotation_deg",
                                                                          "look_at")},
                       "per_frame": [{"frame": f, "location": list(cam["cameras"][f].location),
                                      "rotation_deg": [round(v, 5) for v in cam["cameras"][f].rotation_deg],
                                      "lens": cam["cameras"][f].lens, "status": cam["status"][f]} for f in frames_all],
                       "_cameras": cam["cameras"], "_base": cam["base"]},
            "characters": chars, "score_floor": score_floor,
            "performance": {"initialisation_s": round(init_s, 3), "optimisation_s": round(opt, 3),
                            "total_s": round(total, 3), "frames": len(frames_all), "characters": len(chars),
                            "seconds_per_character_frame": round(total / max(1, len(frames_all) * len(chars)), 4),
                            "fits": fits, "iterations": sum(c["convergence"]["iterations"] for c in chars),
                            "convergence_rate": round(conv / fits, 4) if fits else None,
                            "failure_rate": round(failed / fits, 4) if fits else None,
                            "peak_memory_mb": peak_rss_mb()}}


def carry_flags(cs, old: list, window) -> list:
    """(v0.8 R2-E) Findings of the previous record in a partial refit. A finding stays open unless the refit looked at
    all of its frames again: then the new solve's own findings replace it. Frames on which a correction fixed the limb
    are decided by that correction. Carried findings are marked; retired ones are returned with the reason."""
    new = {(q.get("flag"), q.get("frame")) for q in cs.flags}
    span = sorted(f for f in cs.rows if not cs.rows[f]["predicted"])
    a, b = window if window else (None, None)
    retired = []
    for q in old:
        q = {k: v for k, v in q.items()}
        name, fr = str(q.get("flag")), q.get("frame")
        if name == "self_penetration_unresolved" and cs.self_collision:
            retired.append({**q, "reason": "measured again on every frame"})
            continue
        if name == "posture_may_compensate_depth":              # measured again on every solve (_upright_flag)
            continue
        frames = [fr] if fr is not None else list(q.get("frames") or span)
        if window:
            limb = name.split(":", 1)[1] if name.startswith("limb_") and ":" in name else None
            idx = [PF.INDEX[f"{limb}.{x}"] for x in PF.AXES[limb]] if limb in PF.AXES else None
            fixed = {f for f in frames if idx and set(idx) <= set(((getattr(cs, "inputs", None) or {}).get(f) or {}).get(
                "fixed") or {})}
            left = [f for f in frames if not a <= f <= b]
            if not left:
                retired.append({**q, "reason": "its frames were set by a correction" if fixed == set(frames) else
                                "its frames were solved again; the new solve reports its own findings"})
                continue
            if fr is None:
                q["frames"] = left
        if (name, fr) in new and fr is not None:
            continue
        q.setdefault("carried_from", "previous record")
        cs.flags.append(q)
    return retired


def _pair_depth(a, xa, b, xb):
    """(v0.7 R11-B) Deepest interpenetration (m) between two solved characters on one frame, and the part pairs."""
    from .collisions import sample_points, _part_volume, _depth_in_part
    wa = a.model.world_transforms(*PF.to_pose(xa, a.floor))
    wb = b.model.world_transforms(*PF.to_pose(xb, b.floor))
    best, pairs = 0.0, []
    for p, tp in wa.items():
        lo, hi = a.model.bbox[p]
        cp, rp = K.apply(tp, tuple((u + v) / 2 for u, v in zip(lo, hi))), math.dist(lo, hi) / 2
        for q, tq in wb.items():
            lo2, hi2 = b.model.bbox[q]
            cq, rq = K.apply(tq, tuple((u + v) / 2 for u, v in zip(lo2, hi2))), math.dist(lo2, hi2) / 2
            if math.dist(cp, cq) > rp + rq:
                continue
            ab = K.compose(K.inverse(tq), tp)             # a's part frame -> b's part frame
            ba = K.compose(K.inverse(tp), tq)
            vb, va = _part_volume(b.model, q), _part_volume(a.model, p)
            d = max(max(_depth_in_part(vb, K.apply(ab, v)) for v in sample_points(a.model, p, 0.03)),
                    max(_depth_in_part(va, K.apply(ba, v)) for v in sample_points(b.model, q, 0.03)))
            if d > 0:
                pairs.append((round(d, 4), p, q))
                best = max(best, d)
    return best, sorted(pairs, reverse=True)


def _depth_shift(a, f, x0, b, xb, tol, max_m, step=0.01):
    """(v0.7 R12-F) The smallest shift of character a's root along the camera's horizontal line of sight through its
    pelvis (toward or away from the camera, pelvis height kept: the feet stay on the floor) that brings the pair's
    interpenetration within the tolerance; None if no shift up to max_m does. Such a shift changes a's picture only
    by its scale (a few px), unlike a sideways move of the whole body."""
    cam = a.ctx["cameras"][f]
    dx, dy = x0[0] - cam.location[0], x0[1] - cam.location[1]
    nrm = math.hypot(dx, dy)
    if nrm < 1e-6:
        return None
    ux, uy = dx / nrm, dy / nrm
    k = 1
    while k * step <= max_m + 1e-9:
        best = None
        for sgn in (1.0, -1.0):
            xt = list(x0)
            xt[0] += sgn * k * step * ux
            xt[1] += sgn * k * step * uy
            d1, _ = _pair_depth(a, xt, b, xb)
            if d1 <= tol and (best is None or d1 < best[0]):
                best = (d1, xt)
        if best:
            return best[1]
        k += 1
    return None


def separate_characters(items, frames_all, solver) -> dict:
    """(v0.7 R11-B) Character-character separation after the per-character fits of one shot. items = [(name,
    CharacterSolver, movable frames)]. On every frame, the deepest interpenetrating pair beyond the tolerance is
    separated by refitting ONE of the two with the other's parts as fixed solids (posefit.set_obstacles), held to
    its own current pose by the temporal term (it may not slide away freely). First only the parameters of the
    penetrating limbs are free, then the whole pose if the limbs cannot resolve it. Of the two options the one whose
    observation cost rises less is taken, and only if that rise is at most separation_max_cost_increase and the
    depth falls. Frames a partial refit does not change, and inherited characters, are never moved."""
    tol = float(solver.get("separation_tolerance_m", 0.005))
    sig = float(solver.get("separation_sigma_m", 0.01))
    lim = float(solver.get("separation_max_cost_increase", 0.25))
    doc = {"rule": "per frame, the deepest pair beyond the tolerance: refit one of the two against the other's parts "
                   "(limbs first, then the whole pose), held to its own pose by the temporal term; an option is "
                   "allowed if the character's observation cost stays within separation_max_cost_increase of its "
                   "cost before the separation; a resolving option with the lowest rise is taken, otherwise the "
                   "largest depth reduction; when a round gains less than 1 mm the separation term is made stiffer "
                   "(sigma / 4, at most twice) before the frame is given up; up to 8 rounds per frame",
           "tolerance_m": tol, "frames": []}
    for f in frames_all:
        base_cost = {}
        lvl = 0                                     # stiffness escalation: sigma / 4 ** lvl
        for _round in range(8):
            worst = None
            for i in range(len(items)):
                for j in range(i + 1, len(items)):
                    (na, a, _), (nb, b, _) = items[i], items[j]
                    if f not in a.solution or f not in b.solution:
                        continue
                    d, pairs = _pair_depth(a, a.solution[f]["x"], b, b.solution[f]["x"])
                    if d > tol and (worst is None or d > worst[0]):
                        worst = (d, i, j, pairs)
            if worst is None:
                break
            d0, i, j, pairs = worst
            opts = []
            for ia, ib in ((i, j), (j, i)):
                na, a, mv = items[ia]
                nb, b, _ = items[ib]
                inp = (getattr(a, "inputs", None) or {}).get(f)
                if f not in mv or not inp:
                    continue
                x0 = list(a.solution[f]["x"])
                tfs = b.model.world_transforms(*PF.to_pose(b.solution[f]["x"], b.floor))
                own = {p for _, p, q in pairs} if ia == i else {q for _, p, q in pairs}
                scopes = ("depth", "limbs", "body") if solver.get("separation_depth") else ("limbs", "body")
                for scope in scopes:
                    if scope == "depth":                # (v0.7 R12-F) a shift along the line of sight, on the floor
                        xs = _depth_shift(a, f, x0, b, b.solution[f]["x"], tol,
                                          float(solver.get("separation_depth_max_m", 0.15)))
                        if xs is None:
                            continue
                        prob = a.problem(f, inp)
                        d1, _ = _pair_depth(a, xs, b, b.solution[f]["x"])
                        c0 = base_cost.setdefault(na, prob.data_cost(x0))
                        rise = (prob.data_cost(xs) - c0) / max(c0, 1e-9)
                        opts.append({"move": na, "against": nb, "scope": scope, "x": xs, "depth_m": round(d1, 4),
                                     "cost_rise": round(rise, 4), "sigma_m": None,
                                     "root_shift_cm": round(100 * math.hypot(xs[0] - x0[0], xs[1] - x0[1]), 2)})
                        if d1 <= tol and rise <= lim:          # acceptable: no need for the costlier refits
                            break
                        continue
                    prob = a.problem(f, inp, temporal=x0, tw=solver["temporal_weight"])
                    # same outline sampling as the check (_pair_depth, 3 cm) and half the tolerance as the
                    # penalty's target, so the fit does not stop where a coarser sampling reads "within tolerance"
                    prob.set_obstacles([(nb, tfs, b.model)], x0, tolerance=tol / 2, sigma=sig / 4 ** lvl,
                                       spacing=0.03)
                    if scope == "limbs":
                        free = [k for k, nm in enumerate(PF.NAMES) if nm.split(".")[0] in own and
                                nm.split(".")[0] not in ("torso", "head") and k >= 4]
                        if not free:
                            continue
                    else:
                        free = None
                    r = a._fit(prob, x0, free=free)
                    d1, _ = _pair_depth(a, r["x"], b, b.solution[f]["x"])
                    c0 = base_cost.setdefault(na, prob.data_cost(x0))     # cost before any separation of this frame
                    c1 = prob.data_cost(r["x"])
                    rise = (c1 - c0) / max(c0, 1e-9)
                    opts.append({"move": na, "against": nb, "scope": scope, "x": r["x"], "depth_m": round(d1, 4),
                                 "cost_rise": round(rise, 4), "sigma_m": round(sig / 4 ** lvl, 5),
                                 "root_shift_cm": round(100 * math.hypot(r["x"][0] - x0[0], r["x"][1] - x0[1]), 2)})
                    if d1 <= tol:
                        break
            ok = [o for o in opts if o["depth_m"] < d0 - 1e-4 and o["cost_rise"] <= lim]
            ok.sort(key=lambda o: (o["depth_m"] > tol, o["cost_rise"] if o["depth_m"] <= tol else o["depth_m"]))
            entry = {"frame": f, "pair": [items[i][0], items[j][0]], "depth_before_m": round(d0, 4),
                     "parts": [list(p) for p in pairs[:6]],
                     "options": [{k: v for k, v in o.items() if k != "x"} for o in opts]}
            if not ok:
                entry["accepted"] = None
                doc["frames"].append(entry)
                if lvl < 2 and any(o["depth_m"] < d0 - 1e-4 or o["cost_rise"] <= lim for o in opts):
                    lvl += 1
                    entry["escalated_to_sigma_m"] = round(sig / 4 ** lvl, 5)
                    continue
                break
            o = ok[0]
            if o["depth_m"] > tol and d0 - o["depth_m"] < 0.001:    # less than 1 mm gained
                entry["accepted"] = None
                if lvl < 2:                                         # stiffer separation term, same round budget
                    lvl += 1
                    entry["escalated_to_sigma_m"] = round(sig / 4 ** lvl, 5)
                    doc["frames"].append(entry)
                    continue
                entry["stopped"] = "less than 1 mm gained"
                doc["frames"].append(entry)
                break
            cs = next(c for n, c, _ in items if n == o["move"])
            cs.solution[f] = {**cs.solution[f], "x": o["x"], "source": cs.solution[f]["source"] + " + separated"}
            entry["accepted"] = {k: v for k, v in o.items() if k != "x"}
            doc["frames"].append(entry)
            if o["depth_m"] <= tol:
                continue
    return doc


def _upright_flag(c: dict, cameras: dict):
    """(v0.7 R4-C) Median torso pitch (90 = upright) and camera distance of the pelvis. A standing or walking figure
    whose torso is pitched more than 25 deg from upright over the shot is flagged: the posture may be compensating a
    depth or floor error (the pattern R3 measured on S01)."""
    pit, dist = [], []
    for f, x in c["_x"].items():
        w = c["_model"].world_transforms(*PF.to_pose(x, c["_floor"]))
        pit.append(math.degrees(math.asin(max(-1.0, min(1.0, w["torso"][0][7])))))
        dist.append(math.dist(cameras[f].location, (x[0], x[1], c["_floor"] + x[3])))
    pit.sort()
    dist.sort()
    c["placement"] = {"torso_pitch_deg_median": round(pit[len(pit) // 2], 2),
                      "camera_distance_m_median": round(dist[len(dist) // 2], 3),
                      "height_m": round(c["_model"].height, 4) if hasattr(c["_model"], "height") else None}
    if c["solver_posture"] in ("standing", "walking") and pit[len(pit) // 2] < PL.UPRIGHT_FLAG_DEG:
        c["flags"].append({"frame": None, "flag": "posture_may_compensate_depth",
                           "detail": f"median torso pitch {pit[len(pit) // 2]:.1f} deg for a {c['solver_posture']} "
                                     "figure: check the camera, the floor height and the character height"})


def summarise(per: list) -> dict:
    rep = [d["reprojection_px"]["weighted_mean"] for d in per if d.get("reprojection_px") and
           d["reprojection_px"]["weighted_mean"] is not None]
    rel = [d["reprojection_rel_box"] for d in per if d.get("reprojection_rel_box") is not None]
    ious = [d["silhouette"]["after"]["iou"] for d in per if d.get("silhouette", {}).get("status") == "evaluated"
            and d["silhouette"]["after"]["iou"] is not None]
    flags = {}
    for d in per:
        for fl in d["flags"]:
            k = fl.split(":")[0]
            flags[k] = flags.get(k, 0) + 1
    src = {}
    for d in per:
        src[d["source"]] = src.get(d["source"], 0) + 1
    srt = sorted(rep)
    extra = {}
    if any("plausibility" in d for d in per):
        extra["plausibility"] = PP.sequence_summary(per)
        ps = {}
        for d in per:
            for r, v in (d.get("pose_source") or {}).items():
                key = v.split(" (")[0]
                ps.setdefault(r, {}).setdefault(key, 0)
                ps[r][key] += 1
        extra["pose_sources"] = ps
        steps = sorted(d["temporal"]["max_angle_step_deg"] for d in per if (d.get("temporal") or {}).get(
            "max_angle_step_deg") is not None)
        extra["temporal_max_angle_step_deg_p95"] = steps[int(0.95 * (len(steps) - 1))] if steps else None
        extra["contact_violation_frames"] = sum(1 for d in per if any(
            i["kind"] == "contact" for i in (d.get("plausibility") or {}).get("issues", [])))
        vis = [d["silhouette"]["after"]["iou"] for d in per if d.get("silhouette", {}).get("status") == "evaluated"
               and d["silhouette"].get("parts_not_drawn") and d["silhouette"]["after"]["iou"] is not None]
        extra["silhouette_iou_visible_region_frames"] = len(vis)
    return {**extra, "frames": len(per), "sources": src,
            "reprojection_px_mean": round(sum(rep) / len(rep), 2) if rep else None,
            "reprojection_px_median": round(srt[len(srt) // 2], 2) if srt else None,
            "reprojection_px_p90": round(srt[int(0.9 * (len(srt) - 1))], 2) if srt else None,
            "reprojection_rel_box_mean": round(sum(rel) / len(rel), 4) if rel else None,
            "silhouette_iou_mean": round(sum(ious) / len(ious), 4) if ious else None,
            "silhouette_frames": len(ious), "flags": flags,
            "max_penetration_m": max((d.get("penetration_m", 0) for d in per), default=0)}
