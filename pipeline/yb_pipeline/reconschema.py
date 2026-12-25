"""Reconstruction constraints (`yb.reconstruction-constraints/1`) and the reconstruction record (`yb.reconstruction/1`).

Data only (json; no code). Every physical quantity the solver depends on carries an explicit status:
    confirmed  - stated by a person who checked it (e.g. a measured floor height)
    estimated  - derived from evidence by a tool (a value with a stated method)
    assumed    - a working assumption without evidence (e.g. a 35 mm lens); reported as such everywhere
Track -> character mappings have their own status: `proposed` (default) or `confirmed` (needs `confirmed_by`).
A v0.4 track ID (T001...) is a temporary tracker label, never an actor identity: a character is named by its
scene-plan root (P01_root...), and the link between both is only as good as its mapping status.
Documentation: docs/RECONSTRUCTION_SPEC.md.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re

from . import contactscope
from .basemodel import MAX_HEIGHT_M, MIN_HEIGHT_M, PARTS, reference_height
from .errors import ValidationError
from .observations import COCO_KEYPOINTS

CONSTRAINTS_SCHEMA = "yb.reconstruction-constraints/1"
SHOT_CONSTRAINTS_SCHEMA = "yb.reconstruction-shot-constraints/1"      # (v0.7 R3) one constraints block per shot
RECORD_SCHEMA = "yb.reconstruction/1"
CORRECTIONS_SCHEMA = "yb.reconstruction-corrections/1"
# v0.6: `measured` (taken from a measurement) and `user_confirmed` (checked by a person) are the confirmed statuses;
# `confirmed` is kept as the v0.5 spelling of user_confirmed.
VALUE_STATUSES = ("measured", "user_confirmed", "confirmed", "estimated", "assumed")
CONFIRMED_STATUSES = ("measured", "user_confirmed", "confirmed")
MAPPING_STATUSES = ("proposed", "confirmed")
POSTURES = ("standing", "walking", "seated", "unknown")
CAMERA_MODES = ("static", "pan", "keys")
CONTACT_TYPES = ("feet_floor", "left_foot_floor", "right_foot_floor", "pelvis_seat", "point", "none",
                 "surface")     # (v0.7 R10) "surface": a part proxy on an environment surface (contacts.py)
# v0.6 = the current solver (v0.6.1 terms and, since v0.7 R4, the R4 terms); v0.7r3 = the solver as it was up to
# v0.7 R3 (every R4 term off); v0.6.0 = accepted v0.6; v0.5 = the v0.5 solver
SOLVER_PROFILES = ("v0.6", "v0.8r4c", "v0.8r4a", "v0.8r3b", "v0.8r3a1", "v0.8r3a", "v0.8r2", "v0.7r12", "v0.7r11", "v0.7r5", "v0.7r41", "v0.7r4", "v0.7r3", "v0.6.0", "v0.5")
VISIBILITY_STATES = ("hidden", "visible")
FACING = ("toward_camera", "away_from_camera", "left", "right")
ROOT_RE = re.compile(r"^P\d{2}_root$")
TRACK_RE = re.compile(r"^T\d{3,}$")
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
SEGMENT_RE = re.compile(r"^[A-Z]{1,3}$")             # (v0.7 R4) a shot segment id, as shots.segment_id makes it

# Joint limits (degrees, XYZ Euler in the part's rest frame; docs/RECONSTRUCTION_SPEC.md §5). Working assumptions
# for plausible human motion of the 10-part model, configurable per constraints file - NOT official requirements.
# Hinges (forearms, shins) have only an X channel.
DEFAULT_LIMITS = {
    "torso": [[-30, 75], [-60, 60], [-35, 35]],
    "head": [[-45, 60], [-80, 80], [-40, 40]],
    "left_upper_arm": [[-70, 180], [-90, 90], [-45, 175]],
    "right_upper_arm": [[-70, 180], [-90, 90], [-175, 45]],
    "left_forearm": [[0, 150]],
    "right_forearm": [[0, 150]],
    "left_thigh": [[-45, 125], [-45, 45], [-30, 60]],
    "right_thigh": [[-45, 125], [-45, 45], [-60, 30]],
    "left_shin": [[-150, 0]],
    "right_shin": [[-150, 0]],
}
HINGES = ("left_forearm", "right_forearm", "left_shin", "right_shin")

DEFAULT_SOLVER = {
    "key_interval": 4,                 # coarse pass every N analysed frames, then densify
    "refine_all_frames": True,         # warm-started refinement on every frame after interpolation
    "max_iterations": 40,              # Levenberg-Marquardt iterations per frame fit
    "coarse_iterations": 60,           # first key frame / hypothesis fits
    "tolerance": 1e-4,                 # relative cost change for convergence
    "loss": "huber",                   # huber | cauchy | linear
    "loss_scale": 1.5,                 # robust-loss knee in normalised residual units
    "pixel_sigma_fraction": 0.02,      # 1 sigma of a keypoint = this fraction of the person's box height
    "keypoint_score_floor": None,      # raw logit giving weight 0 (null = observations' keypoint_min_score)
    "keypoint_score_saturation": 8.0,  # logit above the floor giving full weight
    "detected_min_weight": 0.2,        # weight of a detected keypoint at the floor score
    "low_confidence_weight": 0.0,      # weight of low_confidence keypoints (must stay < detected_min_weight)
    "interpolated_weight": 0.0,        # v0.4 interpolated keypoints (derived data) - off by default
    "collapsed_keypoints": 3,          # >= this many keypoints on one pixel = collapsed prediction (weight 0)
    "face_weight": 0.5,                # nose/eyes/ears are sphere approximations of a face
    "pose_prior_weight": 0.05,         # pull toward the neutral pose (regularisation only)
    "temporal_weight": 0.6,            # pull toward the neighbouring solved frame
    "temporal_root_sigma_m": 0.05,
    "temporal_angle_sigma_deg": 12.0,
    "contact_weight": 4.0,
    "contact_sigma_m": 0.02,
    "bbox_weight": 0.5,                # projected model extent vs observed mask/box extent (untruncated edges)
    "silhouette": True,
    "silhouette_downscale": 8,
    "silhouette_weight": 2.0,
    "silhouette_max_keypoint_cost_increase": 0.1,
    "hypotheses": True,                # facing (yaw) and limb depth (front/back) alternatives
    "ambiguity_ratio": 1.15,           # second-best / best cost below this = ambiguous
    "lift_accept_ratio": 0.8,           # a lifted limb candidate must beat the current cost by this factor
    "max_root_speed_m_per_s": 3.0,
    "max_yaw_step_deg": 45.0,
    "foot_slide_threshold_m": 0.03,
    "smoothing_window": 3,              # root trajectory smoothing (frames, odd; 1 = off)
    "camera_fit_key_frames": 6,         # key frames per evaluation of the camera fit objective
    # v0.6 (docs/RECONSTRUCTION_SPEC.md §11-13); profile "v0.5" switches all of them off (reproduces v0.5)
    "profile": "v0.6",                  # v0.6 (current, incl. v0.6.1) | v0.6.0 (accepted v0.6 baseline) | v0.5
    "reliability": True,                # observation reliability assessment drives keypoint weights / inferred parts
    "posture_templates": True,          # template priors (per-parameter mean and sigma) instead of one neutral pose
    "posture_hypotheses": True,         # try the posture's template variants at the first key frame
    "inferred_prior_weight": 1.0,       # template prior weight for parts with no visible evidence
    "partial_torso_prior_weight": 0.3,  # template prior weight for the torso when only the shoulders are seen
    "seated_pelvis_prior": True,        # seated without a known seat: assumed seat-like pelvis prior (0.50 +- 0.10 m)
    "comfort_weight": 2.0,              # soft barrier outside the comfortable joint ranges
    "comfort_sigma_deg": 5.0,
    "comfort_scope": "evidence",        # evidence (inferred parts; torso/head when the torso is unreliable) | all
    "plausibility_repair": True,        # refit flagged frames with the barrier on every part (accepted if better)
    "repair_max_cost_increase": 0.1,    # ... and the observation cost rises by at most this fraction
    "twist_weight": 2.0,                # combined neck + spine twist beyond 70 deg
    "facing_tolerance_deg": 30.0,       # root yaw bound around a facing constraint with frames
    "seat_location_sigma_m": 0.08,      # pelvis pulled to a known seat location
    "point_contact_sigma_m": 0.03,      # landmark pulled to a point contact target
    # v0.6.1 (docs/RECONSTRUCTION_SPEC.md §14); profiles "v0.6.0" and "v0.5" switch them off
    "facing_search": "basins",          # basins (cluster converged yaws, fully fit several) | legacy (v0.5/v0.6)
    "facing_starts": 8,                 # evenly spaced initial headings
    "facing_basin_deg": 25.0,           # converged yaws closer than this (circular) are one solution basin
    "facing_finalists": 3,              # distinct basins always fully optimised (best coarse cost first)
    "facing_coarse_ratio": 1.5,         # ... plus any basin whose coarse cost is within this x the best
    "facing_max_finalists": 5,          # hard bound on fully optimised basins
    "facing_max_full_fits": 12,         # hard bound on full fits of the orientation search (one per basin)
    "reliability_cues": True,           # combined evidence cues for limb keypoints (weak, unsupported, off-mask, ...)
    "key_yaw_frame_gap": True,          # key-frame root-yaw continuity sigma grows with the frames between keys
    # v0.7 R4 (docs/RECONSTRUCTION_SPEC.md §15); profiles "v0.7r3", "v0.6.0" and "v0.5" switch them off
    "limb_recovery": True,              # R4-A: a limb whose keypoints contradict the fit is started again from the
                                        # ray solutions of its joints (two-bone inverse kinematics), on any key frame
    "limb_residual_trigger": 2.0,       # ... when its elbow/wrist (knee/ankle) is this many sigma from its keypoint
    "adaptive_temporal": True,          # R4-A: the temporal sigma of an angle widens with the motion the key frames show
    "temporal_motion_factor": 1.0, "temporal_motion_deadband_deg": 24.0,      # ... sigma^2 + (factor x change between the neighbouring solved frames)^2
    "key_temporal_frame_gap": False, "placement": True, "limb_paths": True, "limb_mask_weight": 1.0, "outline_geometry": "hull",     # R4-A: on key frames the angle sigma is per frame x frames since the last key
    # v0.7 R4.1 (docs/RECONSTRUCTION_SPEC.md §16); profiles "v0.7r4" and older switch them off
    "limb_segment": True,               # R4.1-A: each limb (arms and legs) is decided once over the shot: one path
                                        # through the candidates of all key frames, not one decision per key frame
    "temporal_evidence": True,          # R4.1-A: the temporal sigma of a limb widens with the motion its 2D keypoints
                                        # show between the frames, not with the change of the solution itself
    "box_clamp_cue": False,             # R4.1-B (EXPERIMENTAL, off): joints the detector clamped to the border of the
                                        # person's box (two or more on one row / column at a box edge) are out of
                                        # frame, not evidence. Off by default: it also drops the coordinate along the
                                        # border, which is valid (ablation in docs/PIPELINE_v0.7_R4_1_REPORT.md)
    "limb_step_gap": "arms_linear",     # R4.1-A: step sigma per frame gap: arms linear (constant speed, as the R4
                                        # arm path), legs sqrt (random walk); "sqrt" / "linear" for all limbs
    "landmark_mapping": "spec",         # R4.1-D: "spec" = the specification's landmarks; "detector" = hips, knees and
                                        # ankles where a keypoint detector marks them on people (EXPERIMENTAL)
    "temporal_evidence_factor": 1.0,    # ... sigma^2 + (factor x angle change the keypoint motion implies)^2
    # v0.7 R6 (docs/RECONSTRUCTION_SPEC.md §18); profiles "v0.7r5" and older switch them off
    "torso_depth": True,                # R6-A: the forward / backward pitch of the body decided once over the shot from
                                        # the pose's own evidence (depth alternatives, plausibility on every part)
    "torso_depth_switch_deg": 10.0,     # R6-A: the two depth chains may be joined only where their pitch agrees
                                        # within this angle
    "limb_excursion": True,             # R6-D: an isolated one-key-frame change of a limb's solution that the
                                        # keypoints do not show and that is not decided by the ambiguity ratio is
                                        # replaced by the neighbour-consistent candidate
    "dense_transition": True,           # R6-D: a limb change between two key frames that lands on one frame without
                                        # keypoint support is refitted toward the interpolation (kept only if the
                                        # observations do not decide against it)
    # v0.7 R10 (docs/RECONSTRUCTION_SPEC.md §19); off in every profile unless a constraints file turns it on
    "clamp_half_plane": False,          # R10-E: a keypoint marked out_of_frame whose detected coordinate lies on a
                                        # truncated image edge is half-plane evidence: the projected joint must lie on
                                        # or beyond that edge (one-sided), its coordinate along the edge is kept with
                                        # clamp_along_factor (0 for collapsed predictions). Replaces "no evidence"
    "clamp_edge_px": 6.0,               # R10-E: a coordinate within this distance of the image edge is "on the edge"
    "clamp_margin_px": 8.0,             # R10-E: the projected joint may lie this far inside the edge without cost
    "clamp_along_factor": 0.5,          # R10-E: weight factor of the coordinate along the edge
    "edge_flicker": False,              # R10-E: a detected keypoint just inside a truncated image edge (within
                                        # edge_flicker_band x the larger image side) whose own detections sit AT that
                                        # edge on >= edge_flicker_min frames within +-edge_flicker_window frames, at
                                        # least one before and one after it (a joint that leaves the edge and stays
                                        # inside is a real motion and keeps its evidence), is
                                        # out_of_frame too: the detector alternates between clamping it to the edge and
                                        # placing it inside, and the fit would follow that switch (whole-body jumps)
    "edge_flicker_band": 0.035,         # R10-E: fraction of the larger image side (1920 px -> 67 px)
    "edge_flicker_window": 4,           # R10-E: frames before and after
    "edge_flicker_min": 2,              # R10-E: at-edge detections needed in that window
    # v0.7 R11 (docs/RECONSTRUCTION_SPEC.md §20); off in every profile except "v0.7r11" (= "v0.7r5" + these on),
    # unless a constraints file sets them
    "foot_slide_evidence": False,       # R11-A: stance-foot pinning only while that foot's ankle (or knee) keypoint
                                        # is used on the frame: a foot the picture does not show is not pinned (the
                                        # pinning moves the whole body after the fit, away from its keypoints)
    "edge_truncation": False,           # R11-D: an image edge also cuts the person when the box comes within
    "edge_truncation_box_fraction": 0.02,   # this fraction of the image side of it, or a keypoint lies within
    "edge_truncation_keypoint_px": 6.0,     # this many px of it (reconreliab.derive_truncation)
    "arm_rest_prior": False,            # R11-D: where the picture shows a hanging arm (wrist out of frame at the
                                        # bottom edge, elbow below the shoulder), the forearm flexion is pulled to a
                                        # relaxed value instead of being left to the depth ambiguity
    "arm_rest_flex_deg": 15.0,
    "arm_rest_upper_deg": 0.0,      # (v0.7 R11-D) the same arms: upper arm forward swing (x) toward hanging
    "arm_rest_sigma_deg": 25.0,
    "arm_rest_weight": 1.0,
    "refit_boundary": False,            # R11-A: a partial refit uses the shot's key-frame grid (not one that starts at
                                        # the window) and the unchanged frames just outside the window as fixed
                                        # boundary states (key pass, limb paths, key refinement)
    "character_separation": False,      # R11-B: after all characters of a shot are fitted, two characters whose
                                        # parts interpenetrate by more than separation_tolerance_m on a frame are
                                        # separated by refitting one of them with the other's parts as fixed solids
                                        # (the one whose observations suffer less; limbs first, whole body only if
                                        # needed), accepted only if its observation cost rises by at most
                                        # separation_max_cost_increase
    "separation_tolerance_m": 0.005,    # R11-B: the collision report's provisional 5 mm (not an official rule)
    "separation_sigma_m": 0.01,
    "separation_max_cost_increase": 0.25,
    "separation_depth": False,          # R12-F: before limbs / whole pose, try a shift of one character along the
    "separation_depth_max_m": 0.15,     # camera's horizontal line of sight (feet on the floor), up to this far
    "silhouette_hair_allowance": 0.0,   # R11-C: observed mask cells within (1 + this) x the projected head radius that
                                        # the model does not cover are left out of the silhouette comparison (hair);
                                        # 0 = off; profile "v0.7r11" uses 0.5 unless set
    # v0.7 R12 (docs/RECONSTRUCTION_SPEC.md §21); off by default; profile "v0.7r12" = "v0.7r11" + R12_SWITCHES +
    # R12_VALUES (truncation_reach and separation_depth stay opt-in in every profile)
    "head_track": False,                # R12-A: head angles refitted after the body from the face landmarks
                                        # (headtrack.py): per-frame measurement + robust non-causal smoother
    "head_landmark_model": "anthropometric",    # face template of the head track: anthropometric | l2
    "head_sigma_fraction": 0.10,        # face pixel sigma = this x the projected head radius
    "head_min_points": 2,               # fewer usable face points: the frame's head is `assumed`
    "head_accel_sigma_deg": 4.0,        # smoother: head acceleration scale (deg/frame^2), Huber knee head_huber
    "head_huber": 0.5,                  # smoother: Huber knee of the acceleration term (x head_accel_sigma_deg)
    "head_measure_loss": "cauchy",      # smoother: loss of the measurement term, cauchy (redescending: an isolated
                                        # wrong measurement loses its weight) | huber
    "head_measure_knee": 2.0,           # smoother: knee of the measurement loss (x the measurement's sd)
    "head_iterations": 8,               # smoother: reweighting iterations
    "head_prior_sigma_deg": 40.0,       # weak pull to the body solution's head angles
    "head_measure_sd_floor_deg": 1.0,   # lower bound of a measurement's standard deviation in the smoother
    "head_position_free": True,         # the head measurement ignores a common image shift of the face points
                                        # (where the head is comes from the body; only the face's shape turns it)
    "truncation_reach": False,          # R12-D: on an image edge that cuts the person (detection or edge_truncation)
                                        # the whole projected body must reach at least the observed box edge; going
                                        # beyond it costs nothing (one-sided; replaces the two-sided box bound that a
                                        # truncated edge loses, without pinning hidden keypoints like clamp_half_plane)
    "truncation_reach_weight": 1.0,     # R12-D: x bbox_weight
    "shoulder_width_factor": 1.0,       # R12-E (experimental): shoulder keypoints compared with a torso point at
                                        # the upper-arm pivot, its sideways offset x this (1.0 = the spec landmark)
    "shoulder_weight_factor": 1.0,      # R12-E (experimental): x the shoulder keypoints' weight
    "refit_context_keys": 0,            # R12-C: a partial refit is solved over its window +- this many key intervals
                                        # (the optimisation context) and writes the window only; 0 = off
    "refit_context_contact": False,     # R12-C: a contact onset / release within that margin of a window edge moves
                                        # the context edge the same margin beyond it
    # v0.8 R2 (docs/RECONSTRUCTION_SPEC.md §23); off in every profile except "v0.8r2" (= "v0.7r11" + refit context +
    # these on), unless a constraints file sets them
    "self_collision": False,            # R2-C: the character's own parts are solid to each other in every fit
                                        # (selfcollision.py: 45 pairs, local joint regions left out), so of two arm depths
                                        # with the same picture the valid one is cheaper; resting priors clear the torso
    "self_collision_sigma_m": 0.005,    # R2-C: depth beyond half the report's 5 mm tolerance / this = one unit
    "self_collision_weight": 1.0,
    "self_collision_max_change_deg": 45.0,  # R2-C: bound of every angle's change in the last per-frame repair
    "subject_mapping": "off",           # R2-A: where a detected wrist is compared on L2's forearm: off (its end) |
                                        # fixed (anthropometric share) | estimated (once per track, landmarkmap.py)
    # v0.8 R3A (docs/RECONSTRUCTION_SPEC.md §25); off in every profile except "v0.8r3a" (= "v0.8r2" + these + dense_transition)
    "arm_visibility": False,            # R3A-A/B: the arm may not be hidden by the own torso where the picture shows it, nor lie
                                        # on it where the picture does not (armevidence.py, armvis.py); needs `yb vision arm-evidence`
    "arm_visibility_sigma": 0.25,       # share of the arm's width
    "arm_visibility_weight": 1.0,
    "arm_hanging": False,               # R3A-D: a hanging or resting arm (from keypoints, gravity and time) keeps the hand under the
    "arm_hanging_sigma": 0.25,          # shoulder along the view axis (share of the arm's length); soft; never with a declared contact
    "arm_hanging_weight": 1.0,
    "repair_keeps_steps": False,        # R3A-C: a plausibility repair may not leave a new step > 15 deg to a neighbouring frame
    # v0.8 R3A.1 (docs/RECONSTRUCTION_SPEC.md §25.6); on only in profile "v0.8r3a1" (= "v0.8r3a" + these)
    "arm_visible_width": False,         # the visible share of the sleeve per place along the arm, against this person's own sleeve width
    "arm_rest_states": False,           # resting arms as a state over time (minimum duration, gradual start, release at movement)
    "arm_body_first": False,            # refining fits: the body without the arm evidence, then only the arms with it
    "self_repair_spread": False,        # a collision repair that would jump is spread over the neighbouring frames, tested again on each
    "self_repair_spread_s": 0.17,       # how far (seconds) on each side
    # v0.8 R3B (docs/RECONSTRUCTION_SPEC.md §26); on only in profile "v0.8r3b" (= "v0.8r3a1" + these)
    "elbow_starts": False,              # an elbow at its straight limit is also tried slightly bent (elbowstart.py)
    "elbow_rest_flex_deg": 0.0,         # a resting elbow bent less than this costs a little (0 = off); a straight one stays possible
    "elbow_mapping": False,             # the detected elbow is compared at the length of upper arm the picture shows (landmarkmap.py)
    "elbow_mapping_share": 1.0,         # ... this share of the difference
    "elbow_mapping_wrist": 1.0,         # ... and the wrist moves out with it, so that shoulder - wrist keeps this person's length
    "arm_body_first_scope": "all",      # all | repairs: which refining fits decide the body before the arms
    "heading_evidence": False,          # the torso's direction from shoulders, hips, head place and face over the shot (heading.py)
    "heading_sigma_factor": 0.5,        # x its own spread (chosen on S01 with hidden hips and on synthetic people, not on the task)
    "shoulder_mapping": "off",          # off | estimated: the detected shoulder width of this person, once per track (landmarkmap.py)
    "single_frame_upright": False,      # people seen on one or two frames: upright body and level head where nothing says otherwise
    "single_frame_sigma_deg": 8.0,
    "body_contact_confirmed": [],       # a person's answers to proposals, each naming character, shot, hand, target, frames, source, status (contactscope.py)
    "body_contact": "off",              # off | propose | supported: hand on the own body (bodycontact.py); proposals never change the pose
    "head_evidence": False,             # yaw, pitch and roll of the head judged apart after the solve, with their uncertainty (headpose.py)
    # v0.8 R4A (docs/RECONSTRUCTION_SPEC.md §27); on only in profile "v0.8r4a" (= "v0.8r3b" + this)
    "leg_branches": False,              # depth of the legs: several whole-body solutions per key frame, one path over the shot
    # v0.8 R4B (docs/RECONSTRUCTION_SPEC.md §28); in no profile
    "heading_momentum": False,          # a turning body keeps turning: the side of its direction from the course of the turn (heading._momentum)
    # v0.8 R4C (docs/RECONSTRUCTION_SPEC.md §29); on only in profile "v0.8r4c" (= "v0.8r4a" + these)
    "ground_from_walk": False,          # tilt and floor height from a person who walks towards or away from the camera (walkground.py); only
                                        # while floor.z is assumed and the camera's rotation is not confirmed by a person
    "leg_mapping": False,               # the detected knee and ankle are compared at this person's place on L2's thigh and shin, once per track
    "walk_motion": False,               # the pull to the key frame before carries the way the person's size shows
}
R3A1_VALUES = {"arm_visible_width": True, "arm_rest_states": True, "arm_body_first": True, "self_repair_spread": True}     # (v0.8 R3A.1) profile "v0.8r3a1"
R3B_VALUES = {"heading_evidence": True, "elbow_rest_flex_deg": 8.0, "shoulder_mapping": "estimated", "single_frame_upright": True,
              "body_contact": "supported", "head_evidence": True}                                   # (v0.8 R3B) profile "v0.8r3b"
R4A_VALUES = {"leg_branches": True}                                                              # (v0.8 R4A) profile "v0.8r4a"
R3A_VALUES = {"arm_visibility": True, "arm_hanging": True, "repair_keeps_steps": True}             # (v0.8 R3A) profile "v0.8r3a"
R4C_VALUES = {"ground_from_walk": True, "leg_mapping": True, "walk_motion": True}                  # (v0.8 R4C) profile "v0.8r4c"
EXPERIMENTAL_PROFILES = ("v0.8r3a", "v0.8r3a1", "v0.8r3b", "v0.8r4a", "v0.8r4c")    # refused in the production workspace (isolation.py)
R2_VALUES = {"self_collision": True, "subject_mapping": "estimated"}      # (v0.8 R2) profile "v0.8r2"
V06_SWITCHES = ("reliability", "posture_templates", "posture_hypotheses", "seated_pelvis_prior",
                "plausibility_repair")
V061_SWITCHES = ("reliability_cues", "key_yaw_frame_gap")   # plus facing_search = "legacy"
R4_SWITCHES = ("limb_recovery", "adaptive_temporal", "key_temporal_frame_gap", "placement", "limb_paths")
R41_SWITCHES = ("limb_segment", "temporal_evidence", "box_clamp_cue")
R6_SWITCHES = ("torso_depth", "limb_excursion", "dense_transition")
R11_SWITCHES = ("foot_slide_evidence", "edge_truncation", "arm_rest_prior", "refit_boundary", "character_separation")
# (v0.7 R12) profile "v0.7r12" = "v0.7r11" + these switches on + these values (unless set explicitly)
# truncation_reach is NOT in the profile: no effect on A27, worse on A21 (R12 report §6); it stays opt-in
R12_SWITCHES = ("head_track", "refit_context_contact")
R12_VALUES = {"refit_context_keys": 4}
# (v0.7 R5) profile "v0.7r41": the R4.1 solver settings, pinned so that later default changes do not alter it.
# (v0.7 R6) profile "v0.7r5": the R5 solver = the R4.1 solver (R5 changed the camera, not the solver) + R6 terms off
R41_PINNED = {"limb_segment": True, "temporal_evidence": True, "box_clamp_cue": False, "limb_step_gap": "arms_linear",
              "landmark_mapping": "spec", "temporal_evidence_factor": 1.0, "temporal_motion_deadband_deg": 24.0}


def canonical_sha(data) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
                          .encode("ascii")).hexdigest()


class _Ctx:
    def __init__(self):
        self.problems: list[str] = []

    def err(self, where, msg):
        self.problems.append(f"{where}: {msg}")


def _keys(ctx, where, obj, required=(), optional=()) -> bool:
    if not isinstance(obj, dict):
        ctx.err(where, "must be an object")
        return False
    for k in required:
        if k not in obj:
            ctx.err(where, f"missing {k!r}")
    for k in obj:
        if k not in required and k not in optional:
            ctx.err(where, f"unknown field {k!r}")
    return True


def _num(ctx, where, v, lo=-1e6, hi=1e6, *, integer=False):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        ctx.err(where, f"{v!r} is not a finite number")
        return None
    if integer and int(v) != v:
        ctx.err(where, f"{v!r} is not an integer")
        return None
    if not lo <= v <= hi:
        ctx.err(where, f"{v} is outside [{lo}, {hi}]")
        return None
    return int(v) if integer else float(v)


def _vec(ctx, where, v, n, lo=-1e4, hi=1e4):
    if not isinstance(v, (list, tuple)) or len(v) != n:
        ctx.err(where, f"must be a list of {n} numbers")
        return None
    out = [_num(ctx, f"{where}[{i}]", x, lo, hi) for i, x in enumerate(v)]
    return None if None in out else out


def _frames(ctx, where, v, frame_count):
    """[first, last] source frame range (0-based, inclusive)."""
    r = _vec(ctx, where, v, 2, 0, max(frame_count - 1, 0))
    if r is None:
        return None
    a, b = int(r[0]), int(r[1])
    if a != r[0] or b != r[1] or a > b:
        ctx.err(where, "must be [first, last] integer source frames with first <= last")
        return None
    return [a, b]


def _valued(ctx, where, v, check, *, allow=VALUE_STATUSES):
    """{"value": ..., "status": confirmed|estimated|assumed, "note"?, "method"?}"""
    if not _keys(ctx, where, v, ("value", "status"), ("note", "method", "source")):
        return None
    if v.get("status") not in allow:
        ctx.err(f"{where}.status", f"must be one of {allow}")
    if v.get("status") == "estimated" and not v.get("method"):
        ctx.err(where, "an estimated value must state its method")
    val = check(ctx, f"{where}.value", v.get("value"))
    if val is None or "status" not in v:
        return None
    return {"value": val, "status": v["status"], **{k: v[k] for k in ("note", "method", "source") if k in v}}


def _text(v):
    return isinstance(v, str) and 0 < len(v) <= 500


def validate_constraints(doc, *, observations: dict | None = None, spec: dict | None = None,
                         allow_empty: bool = False) -> dict:
    """Validate and normalise a constraints document. `observations`: the v0.4 document it refers to (track IDs,
    frame range and fingerprint are checked against it). Raises ValidationError listing every problem.
    `allow_empty` (v0.7 R4): accept a document without any selected track - one shot of a multi-shot clip in which
    no person is reconstructed (it still has its camera, floor and environment)."""
    ctx = _Ctx()
    top_req = ("schema", "task_id", "observations", "tracks")
    top_opt = ("description", "camera", "floor", "environment", "characters", "solver")
    if not _keys(ctx, "constraints", doc, top_req, top_opt):
        raise ValidationError("Invalid reconstruction constraints: " + "; ".join(ctx.problems), code="invalid_constraints")
    if doc.get("schema") != CONSTRAINTS_SCHEMA:
        ctx.err("schema", f"must be {CONSTRAINTS_SCHEMA!r}")
    out = {"schema": CONSTRAINTS_SCHEMA, "task_id": doc.get("task_id"), "description": doc.get("description")}
    frame_count = int((observations or {}).get("source", {}).get("frame_count") or 10 ** 6)
    track_ids = {t["track_id"]: t for t in (observations or {}).get("tracks", [])} if observations else None

    # -- observations reference
    ob = doc.get("observations")
    if _keys(ctx, "observations", ob, ("sha256",), ("run_id", "path")):
        if not isinstance(ob.get("sha256"), str) or not SHA_RE.match(ob["sha256"]):
            ctx.err("observations.sha256", "must be the SHA-256 of the observations.json file")
        out["observations"] = {k: ob[k] for k in ("sha256", "run_id", "path") if k in ob}
    if observations and doc.get("task_id") != observations.get("task_id"):
        ctx.err("task_id", f"{doc.get('task_id')!r} differs from the observations' task {observations.get('task_id')!r}")

    # -- tracks
    tr = doc.get("tracks")
    out["tracks"] = {"selected": [], "excluded": []}
    if _keys(ctx, "tracks", tr, ("selected",), ("excluded",)):
        seen_tracks, seen_roots = set(), set()
        for i, s in enumerate(tr.get("selected") or []):
            w = f"tracks.selected[{i}]"
            if not _keys(ctx, w, s, ("track_id", "character", "mapping_status"),
                         ("template_actor", "frames", "confirmed_by", "confirmed_at", "note", "label", "height_m")):
                continue
            tid, root = s.get("track_id"), s.get("character")
            if not isinstance(tid, str) or not TRACK_RE.match(tid):
                ctx.err(f"{w}.track_id", f"{tid!r} is not a v0.4 track ID")
            elif track_ids is not None and tid not in track_ids:
                ctx.err(f"{w}.track_id", f"{tid} is not a track of these observations")
            if not isinstance(root, str) or not ROOT_RE.match(root):
                ctx.err(f"{w}.character", f"{root!r} must be a scene-plan root name like P01_root")
            if tid in seen_tracks:
                ctx.err(w, f"track {tid} is selected twice")
            if root in seen_roots:
                ctx.err(w, f"character {root} is mapped twice")
            seen_tracks.add(tid)
            seen_roots.add(root)
            st = s.get("mapping_status")
            if st not in MAPPING_STATUSES:
                ctx.err(f"{w}.mapping_status", f"must be one of {MAPPING_STATUSES}")
            if st == "confirmed" and not _text(s.get("confirmed_by")):
                ctx.err(w, "a confirmed mapping must name who confirmed it (confirmed_by)")
            actor = s.get("template_actor", "actor01")
            if spec is not None and actor not in spec.get("actors", {}):
                ctx.err(f"{w}.template_actor", f"{actor!r} is not a template actor of the base-model spec")
            frames = None
            if "frames" in s:
                frames = _frames(ctx, f"{w}.frames", s["frames"], frame_count)
            extra = {}
            if "height_m" in s:        # v0.7: this person's figure height (base models of settable size only)
                h = s["height_m"]
                if isinstance(h, bool) or not isinstance(h, (int, float)) or not MIN_HEIGHT_M <= h <= MAX_HEIGHT_M:
                    ctx.err(f"{w}.height_m", f"must be a number {MIN_HEIGHT_M}..{MAX_HEIGHT_M} (metres)")
                elif spec is not None and reference_height(spec) is None:
                    ctx.err(f"{w}.height_m", "the base model has a fixed size; height_m needs a model of settable height")
                else:
                    extra["height_m"] = float(h)
            out["tracks"]["selected"].append({
                "track_id": tid, "character": root, "mapping_status": st, "template_actor": actor,
                "frames": frames, "label": s.get("label"), "note": s.get("note"),
                "confirmed_by": s.get("confirmed_by"), "confirmed_at": s.get("confirmed_at"), **extra})
        for i, s in enumerate(tr.get("excluded") or []):
            w = f"tracks.excluded[{i}]"
            if not _keys(ctx, w, s, ("track_id", "reason"), ("status", "frames")):
                continue
            tid = s.get("track_id")
            if tid in seen_tracks:
                ctx.err(w, f"track {tid} is both selected and excluded")
            if track_ids is not None and tid not in track_ids:
                ctx.err(f"{w}.track_id", f"{tid} is not a track of these observations")
            if not _text(s.get("reason")):
                ctx.err(f"{w}.reason", "must explain why the track is excluded")
            status = s.get("status", "proposed")
            if status not in MAPPING_STATUSES:
                ctx.err(f"{w}.status", f"must be one of {MAPPING_STATUSES}")
            out["tracks"]["excluded"].append({"track_id": tid, "reason": s.get("reason"), "status": status})
        if not out["tracks"]["selected"] and not allow_empty:
            ctx.err("tracks.selected", "select at least one track")
        if track_ids is not None:
            listed = seen_tracks | {e["track_id"] for e in out["tracks"]["excluded"]}
            out["tracks"]["unlisted"] = sorted(set(track_ids) - listed)

    # -- camera
    cam = doc.get("camera", {})
    c_out = {"mode": "static", "lens": {"value": 35.0, "status": "assumed", "note": "default; no lens evidence"},
             "sensor_width": {"value": 36.0, "status": "assumed", "note": "Blender default"},
             "location": {"value": [0.0, -4.0, 1.4], "status": "assumed", "note": "default; origin is arbitrary"},
             "rotation_deg": None, "look_at": None, "pan": None, "keys": [], "fit": [], "sensor_fit": "AUTO"}
    c_out["correspondences"] = []
    if _keys(ctx, "camera", cam, (), ("mode", "lens", "sensor_width", "sensor_fit", "location", "rotation_deg",
                                     "look_at", "pan", "keys", "fit", "note", "correspondences", "calibration")):
        if "calibration" in cam:
            # (v0.7 R5) the camera calibration the keys come from (yb camera apply): reference and what was applied
            cal = cam["calibration"]
            if _keys(ctx, "camera.calibration", cal, ("file", "sha256", "shot"),
                     ("version", "motion_model", "hypothesis", "applied", "note")):
                if not (isinstance(cal.get("sha256"), str) and len(cal["sha256"]) == 64):
                    ctx.err("camera.calibration.sha256", "must be a SHA-256 hex digest")
                c_out["calibration"] = {k: cal.get(k) for k in ("file", "sha256", "shot", "version", "motion_model",
                                                               "hypothesis", "applied", "note")}
        if "mode" in cam:
            if cam["mode"] not in CAMERA_MODES:
                ctx.err("camera.mode", f"must be one of {CAMERA_MODES}")
            c_out["mode"] = cam["mode"]
        c_out["correspondences"] = []
        for i, k in enumerate(cam.get("correspondences") or []):
            w = f"camera.correspondences[{i}]"
            if _keys(ctx, w, k, ("frame", "px", "world", "status"), ("note", "name")):
                if k.get("status") not in VALUE_STATUSES:
                    ctx.err(f"{w}.status", f"must be one of {VALUE_STATUSES}")
                c_out["correspondences"].append({
                    "frame": _num(ctx, f"{w}.frame", k.get("frame"), 0, frame_count - 1, integer=True),
                    "px": _vec(ctx, f"{w}.px", k.get("px"), 2, -1e5, 1e5),
                    "world": _vec(ctx, f"{w}.world", k.get("world"), 3), "status": k.get("status"),
                    "name": k.get("name"), "note": k.get("note")})
        if "lens" in cam:
            c_out["lens"] = _valued(ctx, "camera.lens", cam["lens"], lambda c, w, v: _num(c, w, v, 1, 5000))
        if "sensor_width" in cam:
            c_out["sensor_width"] = _valued(ctx, "camera.sensor_width", cam["sensor_width"],
                                            lambda c, w, v: _num(c, w, v, 1, 100))
        if "sensor_fit" in cam:
            if cam["sensor_fit"] not in ("AUTO", "HORIZONTAL", "VERTICAL"):
                ctx.err("camera.sensor_fit", "must be AUTO, HORIZONTAL or VERTICAL")
            c_out["sensor_fit"] = cam["sensor_fit"]
        if "location" in cam:
            c_out["location"] = _valued(ctx, "camera.location", cam["location"], lambda c, w, v: _vec(c, w, v, 3))
        if "rotation_deg" in cam:
            c_out["rotation_deg"] = _valued(ctx, "camera.rotation_deg", cam["rotation_deg"],
                                            lambda c, w, v: _vec(c, w, v, 3, -720, 720))
        if "look_at" in cam:
            c_out["look_at"] = _valued(ctx, "camera.look_at", cam["look_at"], lambda c, w, v: _vec(c, w, v, 3))
        if c_out["rotation_deg"] and c_out["look_at"]:
            ctx.err("camera", "give rotation_deg or look_at, not both")
        if "pan" in cam:
            p = cam["pan"]
            if _keys(ctx, "camera.pan", p, ("source",), ("status", "tilt", "smooth_frames", "note")):
                if p.get("source") != "background_motion":
                    ctx.err("camera.pan.source", "only 'background_motion' (v0.4 image-plane measurement) is supported")
                if p.get("status", "assumed") not in VALUE_STATUSES:
                    ctx.err("camera.pan.status", f"must be one of {VALUE_STATUSES}")
                c_out["pan"] = {"source": "background_motion", "status": p.get("status", "assumed"),
                                "tilt": bool(p.get("tilt", True)), "smooth_frames": int(p.get("smooth_frames", 1)),
                                "model": "pure rotation about the optical centre (assumption)", "note": p.get("note")}
        if c_out["mode"] == "pan" and not c_out["pan"]:
            ctx.err("camera", "mode 'pan' needs camera.pan {source: background_motion}")
        for i, k in enumerate(cam.get("keys") or []):
            w = f"camera.keys[{i}]"
            if not _keys(ctx, w, k, ("frame", "status"), ("location", "rotation_deg", "lens", "note")):
                continue
            key = {"frame": _num(ctx, f"{w}.frame", k.get("frame"), 0, frame_count - 1, integer=True),
                   "status": k.get("status")}
            if k.get("status") not in VALUE_STATUSES:
                ctx.err(f"{w}.status", f"must be one of {VALUE_STATUSES}")
            if "location" in k:
                key["location"] = _vec(ctx, f"{w}.location", k["location"], 3)
            if "rotation_deg" in k:
                key["rotation_deg"] = _vec(ctx, f"{w}.rotation_deg", k["rotation_deg"], 3, -720, 720)
            if "lens" in k:
                key["lens"] = _num(ctx, f"{w}.lens", k["lens"], 1, 5000)
            c_out["keys"].append(key)
        if c_out["mode"] == "keys" and not c_out["keys"]:
            ctx.err("camera", "mode 'keys' needs camera.keys")
        for f in cam.get("fit") or []:
            if f not in ("tilt", "height", "lens"):
                ctx.err("camera.fit", f"{f!r} is not tilt, height or lens")
        c_out["fit"] = list(cam.get("fit") or [])
    out["camera"] = c_out

    # -- floor and environment
    out["floor"] = None
    if "floor" in doc:
        fl = doc["floor"]
        if _keys(ctx, "floor", fl, ("z",), ("note", "build")):
            out["floor"] = {"z": _valued(ctx, "floor.z", fl["z"], lambda c, w, v: _num(c, w, v, -100, 100)),
                            "build": bool(fl.get("build", False)), "note": fl.get("note")}
    out["environment"] = []
    for i, e in enumerate(doc.get("environment") or []):
        w = f"environment[{i}]"
        if not _keys(ctx, w, e, ("object", "status"), ("note", "role", "seat_height")):
            continue
        if e.get("status") not in VALUE_STATUSES:
            ctx.err(f"{w}.status", f"must be one of {VALUE_STATUSES}")
        if not isinstance(e.get("object"), dict):
            ctx.err(f"{w}.object", "must be a scene-plan environment object (validated with the plan)")
        if e.get("role") not in (None, "seat", "occluder", "context"):
            ctx.err(f"{w}.role", "must be seat, occluder or context")
        item = {"object": e.get("object"), "status": e.get("status"), "role": e.get("role"), "note": e.get("note")}
        if "seat_height" in e:
            item["seat_height"] = _num(ctx, f"{w}.seat_height", e["seat_height"], 0, 3)
        out["environment"].append(item)

    # -- characters
    roots = {s["character"] for s in out["tracks"]["selected"]}
    out["characters"] = {}
    for root, c in (doc.get("characters") or {}).items():
        w = f"characters.{root}"
        if root not in roots:
            ctx.err(w, "is not a selected character")
        if not _keys(ctx, w, c, (), ("posture", "seat", "contacts", "unreliable_keypoints", "visibility",
                                     "corrections_2d", "corrections_3d", "facing", "initial", "limits", "note",
                                     "template", "facing_ranges", "pose_constraints")):
            continue
        co = {"posture": {"value": "unknown", "status": "assumed"}, "seat": None, "contacts": [],
              "unreliable_keypoints": [], "visibility": [], "corrections_2d": [], "corrections_3d": [],
              "facing": None, "initial": None, "limits": copy.deepcopy(DEFAULT_LIMITS), "note": c.get("note"),
              "template": None, "facing_ranges": [], "pose_constraints": []}
        if "posture" in c:
            co["posture"] = _valued(ctx, f"{w}.posture", c["posture"],
                                    lambda cx, ww, v: v if v in POSTURES else cx.err(ww, f"must be one of {POSTURES}"))
        if "template" in c:
            from .poseprior import TEMPLATE_NAMES
            co["template"] = _valued(ctx, f"{w}.template", c["template"],
                                     lambda cx, ww, v: v if v in TEMPLATE_NAMES else
                                     cx.err(ww, f"must be one of {TEMPLATE_NAMES}"))
        if "seat" in c:
            s = c["seat"]
            if _keys(ctx, f"{w}.seat", s, ("height",), ("location", "note", "orientation_deg", "size")):
                co["seat"] = {"height": _valued(ctx, f"{w}.seat.height", s["height"],
                                                lambda cx, ww, v: _num(cx, ww, v, 0.0, 2.0)),
                              "location": _valued(ctx, f"{w}.seat.location", s["location"],
                                                  lambda cx, ww, v: _vec(cx, ww, v, 2)) if "location" in s else None,
                              "orientation_deg": _valued(ctx, f"{w}.seat.orientation_deg", s["orientation_deg"],
                                                         lambda cx, ww, v: _num(cx, ww, v, -720, 720))
                              if "orientation_deg" in s else None,
                              "size": _valued(ctx, f"{w}.seat.size", s["size"],
                                              lambda cx, ww, v: _vec(cx, ww, v, 2, 0.05, 10)) if "size" in s else None,
                              "note": s.get("note")}
        for i, k in enumerate(c.get("contacts") or []):
            ww = f"{w}.contacts[{i}]"
            if _keys(ctx, ww, k, ("type", "frames", "status"), ("note", "landmark", "target", "surface_contact")):
                if k.get("type") not in CONTACT_TYPES:
                    ctx.err(f"{ww}.type", f"must be one of {CONTACT_TYPES}")
                if k.get("status") not in VALUE_STATUSES:
                    ctx.err(f"{ww}.status", f"must be one of {VALUE_STATUSES}")
                item = {"type": k.get("type"), "frames": _frames(ctx, f"{ww}.frames", k.get("frames"), frame_count),
                        "status": k.get("status"), "note": k.get("note")}
                if k.get("type") == "point":
                    if k.get("landmark") not in COCO_KEYPOINTS:
                        ctx.err(f"{ww}.landmark", "a point contact needs a COCO landmark name")
                    item["landmark"] = k.get("landmark")
                    item["target"] = _vec(ctx, f"{ww}.target", k.get("target"), 3)
                elif "landmark" in k or "target" in k:
                    ctx.err(ww, "landmark/target only apply to a 'point' contact")
                if k.get("type") == "surface":        # (v0.7 R10) resolved world-space surface contact
                    from .contacts import validate_surface_contact
                    probs = []
                    validate_surface_contact(probs, f"{ww}.surface_contact", k.get("surface_contact"))
                    for pr in probs:
                        ctx.err(pr.split(":")[0], pr.split(": ", 1)[-1])
                    item["surface_contact"] = k.get("surface_contact")
                elif "surface_contact" in k:
                    ctx.err(ww, "surface_contact only applies to a 'surface' contact")
                co["contacts"].append(item)
        for i, k in enumerate(c.get("facing_ranges") or []):
            ww = f"{w}.facing_ranges[{i}]"
            if _keys(ctx, ww, k, ("frames", "value", "status"), ("note", "tolerance_deg")):
                v = k.get("value")
                if not (v in FACING or (isinstance(v, (int, float)) and not isinstance(v, bool)
                                        and math.isfinite(v) and -720 <= v <= 720)):
                    ctx.err(f"{ww}.value", f"must be one of {FACING} or a yaw in degrees")
                if k.get("status") not in VALUE_STATUSES:
                    ctx.err(f"{ww}.status", f"must be one of {VALUE_STATUSES}")
                co["facing_ranges"].append({"frames": _frames(ctx, f"{ww}.frames", k.get("frames"), frame_count),
                                            "value": v, "status": k.get("status"), "note": k.get("note"),
                                            "tolerance_deg": _num(ctx, f"{ww}.tolerance_deg",
                                                                  k.get("tolerance_deg", 30.0), 1, 180)})
        for i, k in enumerate(c.get("pose_constraints") or []):
            ww = f"{w}.pose_constraints[{i}]"
            if _keys(ctx, ww, k, ("frames", "parts", "status"), ("note", "torso_z")):
                if k.get("status") not in VALUE_STATUSES:
                    ctx.err(f"{ww}.status", f"must be one of {VALUE_STATUSES}")
                parts = {}
                for p, axes in (k.get("parts") or {}).items():
                    n = 1 if p in HINGES else 3
                    if p not in DEFAULT_LIMITS:
                        ctx.err(f"{ww}.parts", f"unknown part {p!r}")
                    elif not isinstance(axes, list) or len(axes) != n:
                        ctx.err(f"{ww}.parts.{p}", f"must be {n} [min, max] pairs or null")
                    else:
                        out_axes = []
                        for j, pair in enumerate(axes):
                            if pair is None:
                                out_axes.append(None)
                                continue
                            v = _vec(ctx, f"{ww}.parts.{p}[{j}]", pair, 2, -360, 360)
                            if v and v[0] > v[1]:
                                ctx.err(f"{ww}.parts.{p}[{j}]", "min > max")
                            out_axes.append(v)
                        parts[p] = out_axes
                tz = None
                if "torso_z" in k:
                    tz = _vec(ctx, f"{ww}.torso_z", k["torso_z"], 2, 0.0, 3.0)
                    if tz and tz[0] > tz[1]:
                        ctx.err(f"{ww}.torso_z", "min > max")
                co["pose_constraints"].append({"frames": _frames(ctx, f"{ww}.frames", k.get("frames"), frame_count),
                                               "parts": parts, "torso_z": tz, "status": k.get("status"),
                                               "note": k.get("note")})
        for i, k in enumerate(c.get("unreliable_keypoints") or []):
            ww = f"{w}.unreliable_keypoints[{i}]"
            if _keys(ctx, ww, k, ("keypoints", "reason"), ("frames", "weight")):
                bad = [x for x in (k.get("keypoints") or []) if x not in COCO_KEYPOINTS]
                if bad or not k.get("keypoints"):
                    ctx.err(f"{ww}.keypoints", f"unknown COCO keypoints {bad}")
                co["unreliable_keypoints"].append({
                    "keypoints": list(k.get("keypoints") or []), "reason": k.get("reason"),
                    "frames": _frames(ctx, f"{ww}.frames", k["frames"], frame_count) if "frames" in k else None,
                    "weight": _num(ctx, f"{ww}.weight", k.get("weight", 0.0), 0.0, 1.0)})
        for i, k in enumerate(c.get("visibility") or []):
            ww = f"{w}.visibility[{i}]"
            if _keys(ctx, ww, k, ("parts", "state", "status"), ("frames", "reason")):
                bad = [x for x in (k.get("parts") or []) if x not in PARTS]
                if bad or not k.get("parts"):
                    ctx.err(f"{ww}.parts", f"unknown parts {bad}")
                if k.get("state") not in VISIBILITY_STATES:
                    ctx.err(f"{ww}.state", f"must be one of {VISIBILITY_STATES}")
                if k.get("status") not in VALUE_STATUSES:
                    ctx.err(f"{ww}.status", f"must be one of {VALUE_STATUSES}")
                co["visibility"].append({
                    "parts": list(k.get("parts") or []), "state": k.get("state"), "status": k.get("status"),
                    "frames": _frames(ctx, f"{ww}.frames", k["frames"], frame_count) if "frames" in k else None,
                    "reason": k.get("reason")})
        for i, k in enumerate(c.get("corrections_2d") or []):
            ww = f"{w}.corrections_2d[{i}]"
            if _keys(ctx, ww, k, ("frame", "keypoint", "px", "status"), ("note",)):
                if k.get("keypoint") not in COCO_KEYPOINTS:
                    ctx.err(f"{ww}.keypoint", "unknown COCO keypoint")
                if k.get("status") not in VALUE_STATUSES:
                    ctx.err(f"{ww}.status", f"must be one of {VALUE_STATUSES}")
                px = None if k.get("px") is None else _vec(ctx, f"{ww}.px", k["px"], 2, -1e5, 1e5)
                co["corrections_2d"].append({"frame": _num(ctx, f"{ww}.frame", k.get("frame"), 0, frame_count - 1,
                                                           integer=True),
                                             "keypoint": k.get("keypoint"), "px": px, "status": k.get("status"),
                                             "note": k.get("note")})
        for i, k in enumerate(c.get("corrections_3d") or []):
            ww = f"{w}.corrections_3d[{i}]"
            if _keys(ctx, ww, k, ("frame", "status"), ("root_location", "root_yaw_deg", "torso_location", "parts",
                                                       "note")):
                if k.get("status") not in VALUE_STATUSES:
                    ctx.err(f"{ww}.status", f"must be one of {VALUE_STATUSES}")
                item = {"frame": _num(ctx, f"{ww}.frame", k.get("frame"), 0, frame_count - 1, integer=True),
                        "status": k.get("status"), "note": k.get("note")}
                if "root_location" in k:
                    item["root_location"] = _vec(ctx, f"{ww}.root_location", k["root_location"], 3)
                if "root_yaw_deg" in k:
                    item["root_yaw_deg"] = _num(ctx, f"{ww}.root_yaw_deg", k["root_yaw_deg"], -720, 720)
                if "torso_location" in k:
                    item["torso_location"] = _vec(ctx, f"{ww}.torso_location", k["torso_location"], 3)
                parts = {}
                for p, rot in (k.get("parts") or {}).items():
                    if p not in PARTS:
                        ctx.err(f"{ww}.parts", f"unknown part {p!r}")
                    else:
                        parts[p] = _vec(ctx, f"{ww}.parts.{p}", rot, 3, -720, 720)
                item["parts"] = parts
                co["corrections_3d"].append(item)
        if "facing" in c:
            co["facing"] = _valued(ctx, f"{w}.facing", c["facing"],
                                   lambda cx, ww, v: v if v in FACING else cx.err(ww, f"must be one of {FACING}"),
                                   allow=VALUE_STATUSES + ("proposed",))
        if "initial" in c:
            ini = c["initial"]
            if _keys(ctx, f"{w}.initial", ini, ("status",), ("location", "yaw_deg", "frame")):
                co["initial"] = {"status": ini.get("status"),
                                 "location": _vec(ctx, f"{w}.initial.location", ini["location"], 2)
                                 if "location" in ini else None,
                                 "yaw_deg": _num(ctx, f"{w}.initial.yaw_deg", ini["yaw_deg"], -720, 720)
                                 if "yaw_deg" in ini else None}
                if ini.get("status") not in VALUE_STATUSES:
                    ctx.err(f"{w}.initial.status", f"must be one of {VALUE_STATUSES}")
        for p, lim in (c.get("limits") or {}).items():
            n = 1 if p in HINGES else 3
            if p not in DEFAULT_LIMITS:
                ctx.err(f"{w}.limits", f"unknown part {p!r}")
            elif not isinstance(lim, list) or len(lim) != n:
                ctx.err(f"{w}.limits.{p}", f"must be {n} [min, max] pairs")
            else:
                for j, pair in enumerate(lim):
                    v = _vec(ctx, f"{w}.limits.{p}[{j}]", pair, 2, -360, 360)
                    if v and v[0] > v[1]:
                        ctx.err(f"{w}.limits.{p}[{j}]", "min > max")
                co["limits"][p] = lim
        out["characters"][root] = co
    for root in roots - set(out["characters"]):
        out["characters"][root] = {"posture": {"value": "unknown", "status": "assumed"}, "seat": None,
                                   "contacts": [], "unreliable_keypoints": [], "visibility": [], "corrections_2d": [],
                                   "corrections_3d": [], "facing": None, "initial": None,
                                   "limits": copy.deepcopy(DEFAULT_LIMITS), "note": None, "template": None,
                                   "facing_ranges": [], "pose_constraints": []}

    # -- solver
    solver = dict(DEFAULT_SOLVER)
    sv = doc.get("solver") or {}
    if not isinstance(sv, dict):
        ctx.err("solver", "must be an object")
        sv = {}
    for k, v in sv.items():
        if k not in DEFAULT_SOLVER:
            ctx.err("solver", f"unknown parameter {k!r}")
            continue
        d = DEFAULT_SOLVER[k]
        if isinstance(d, bool):
            if not isinstance(v, bool):
                ctx.err(f"solver.{k}", "must be true or false")
        elif k == "loss":
            if v not in ("huber", "cauchy", "linear"):
                ctx.err("solver.loss", "must be huber, cauchy or linear")
        elif k == "facing_search":
            if v not in ("basins", "legacy"):
                ctx.err("solver.facing_search", "must be basins or legacy")
        elif k == "comfort_scope":
            if v not in ("evidence", "all"):
                ctx.err("solver.comfort_scope", "must be evidence or all")
        elif k == "limb_step_gap":
            if v not in ("sqrt", "linear", "arms_linear"):
                ctx.err("solver.limb_step_gap", "must be sqrt, linear or arms_linear")
        elif k == "subject_mapping":
            if v not in ("off", "fixed", "estimated"):
                ctx.err("solver.subject_mapping", "must be off, fixed or estimated")
        elif k == "arm_body_first_scope":
            if v not in ("all", "repairs"):
                ctx.err("solver.arm_body_first_scope", "must be all or repairs")
        elif k == "shoulder_mapping":
            if v not in ("off", "estimated"):
                ctx.err("solver.shoulder_mapping", "must be off or estimated")
        elif k == "body_contact_confirmed":
            bad = ["must be a list of contact statements"] if not isinstance(v, list) else [f"[{i}] {p}" for i, p in enumerate(map(contactscope.problem, v)) if p]
            for p in bad:                          # (v0.8 R4A) one statement = one person, shot, hand, target, stretch, source, status
                ctx.err("solver.body_contact_confirmed", p)
            if bad:
                continue
        elif k == "body_contact":
            if v not in ("off", "propose", "supported"):
                ctx.err("solver.body_contact", "must be off, propose or supported")
        elif k == "landmark_mapping":
            if v not in ("spec", "detector"):
                ctx.err("solver.landmark_mapping", "must be spec or detector")
        elif k == "head_landmark_model":
            if v not in ("anthropometric", "l2"):
                ctx.err("solver.head_landmark_model", "must be anthropometric or l2")
        elif k == "head_measure_loss":
            if v not in ("cauchy", "huber"):
                ctx.err("solver.head_measure_loss", "must be cauchy or huber")
        elif k == "outline_geometry":
            if v not in ("hull", "bbox"):
                ctx.err("solver.outline_geometry", "must be hull or bbox")
        elif k == "profile":
            if v not in SOLVER_PROFILES:
                ctx.err("solver.profile", f"must be one of {SOLVER_PROFILES}")
        elif k == "keypoint_score_floor" and v is None:
            pass
        elif _num(ctx, f"solver.{k}", v, -1e6, 1e6, integer=isinstance(d, int)) is None:
            continue
        elif isinstance(d, (int, float)) and v < 0 and k != "keypoint_score_floor":
            ctx.err(f"solver.{k}", "must not be negative")
        solver[k] = v
    if solver["low_confidence_weight"] >= solver["detected_min_weight"]:
        ctx.err("solver.low_confidence_weight", "must stay below detected_min_weight (low-confidence keypoints must "
                                                 "never outweigh detected ones)")
    if solver["interpolated_weight"] >= solver["detected_min_weight"] and solver["interpolated_weight"] > 0:
        ctx.err("solver.interpolated_weight", "must stay below detected_min_weight")
    if int(solver["key_interval"]) < 1 or int(solver["max_iterations"]) < 1:
        ctx.err("solver", "key_interval and max_iterations must be >= 1")
    if solver["profile"] in ("v0.7r5", "v0.7r41", "v0.7r11", "v0.7r12", "v0.8r2", "v0.8r3a", "v0.8r3a1", "v0.8r3b", "v0.8r4a", "v0.8r4c"):    # (v0.7 R5/R6) the accepted R4.1 solver
        solver.update(R41_PINNED)
    if solver["profile"] in ("v0.8r3a", "v0.8r3a1", "v0.8r3b", "v0.8r4a", "v0.8r4c"):  # (v0.8 R3A) = v0.8r2 + picture evidence of the arms + hanging arms
        for k, v in {**R3A_VALUES, **(R3A1_VALUES if solver["profile"] != "v0.8r3a" else {}),
                     **(R3B_VALUES if solver["profile"] in ("v0.8r3b", "v0.8r4a", "v0.8r4c") else {}),
                     **(R4A_VALUES if solver["profile"] in ("v0.8r4a", "v0.8r4c") else {}),
                     **(R4C_VALUES if solver["profile"] == "v0.8r4c" else {})}.items():
            if k not in sv:
                solver[k] = v
    if solver["profile"] in ("v0.8r2", "v0.8r3a", "v0.8r3a1", "v0.8r3b", "v0.8r4a", "v0.8r4c"):    # (v0.8 R2) the R11 solver + refit context + R2 (no head track)
        for k, v in {**R2_VALUES, **R12_VALUES, "refit_context_contact": True}.items():
            if k not in sv:
                solver[k] = v
    if solver["profile"] == "v0.7r12":                # (v0.7 R12) the R11 solver + the R12 terms (unless set explicitly)
        for k in R12_SWITCHES:
            if k not in sv:
                solver[k] = True
        for k, v in R12_VALUES.items():
            if k not in sv:
                solver[k] = v
    if solver["profile"] in ("v0.7r11", "v0.7r12", "v0.8r2", "v0.8r3a", "v0.8r3a1", "v0.8r3b", "v0.8r4a", "v0.8r4c"):   # (v0.7 R11) the R5 solver + the R11 terms (unless set explicitly)
        for k in R11_SWITCHES:
            if k not in sv:
                solver[k] = True
        if "silhouette_hair_allowance" not in sv:
            solver["silhouette_hair_allowance"] = 0.5
    if solver["profile"] != "v0.6":                   # (v0.7 R6) every profile but the current one: R6 terms off
        for k in R6_SWITCHES:
            solver[k] = False
        if solver["profile"] in ("v0.8r3a", "v0.8r3a1", "v0.8r3b", "v0.8r4a", "v0.8r4c"):    # (v0.8 R3A) a limb change is not concentrated on one unsupported frame
            solver["dense_transition"] = bool(sv.get("dense_transition", True))
    if solver["profile"] in ("v0.5", "v0.6.0", "v0.7r3", "v0.7r4"):    # the solver of v0.7 R4 and before: R4.1 terms off
        for k in R41_SWITCHES:
            solver[k] = False
        solver["landmark_mapping"] = "spec"
    if solver["profile"] in ("v0.5", "v0.6.0", "v0.7r3"):    # the solver before v0.7 R4: every R4 term off
        for k in R4_SWITCHES:
            solver[k] = False
        solver["outline_geometry"] = "bbox"
    if solver["profile"] in ("v0.5", "v0.6.0"):     # the accepted v0.6 (and v0.5) solver: every v0.6.1 term off
        for k in V061_SWITCHES:
            solver[k] = False
        solver["facing_search"] = "legacy"
    if solver["profile"] == "v0.5":                  # the v0.5 solver exactly: every v0.6 term off
        for k in V06_SWITCHES:
            solver[k] = False
        solver["comfort_weight"] = 0.0
        solver["twist_weight"] = 0.0
    out["solver"] = solver

    if ctx.problems:
        raise ValidationError("Invalid reconstruction constraints: " + "; ".join(ctx.problems),
                              code="invalid_constraints", detail={"problems": ctx.problems})
    # v0.5.1: mapping confirmation is its own fact. It never makes a reconstruction non-experimental: only a
    # recorded visual-review approval could (there is no such record yet), see reconstruct.assessment().
    out["mappings_confirmed"] = all(s["mapping_status"] == "confirmed" for s in out["tracks"]["selected"])
    out["experimental"] = True
    return out


def is_shot_constraints(doc) -> bool:
    return isinstance(doc, dict) and doc.get("schema") == SHOT_CONSTRAINTS_SCHEMA


def split_shot_constraints(doc: dict, segments: list[dict]) -> list[tuple[str, dict]]:
    """(v0.7 R3) A `yb.reconstruction-shot-constraints/1` document -> [(segment id, single-shot constraints)].

        {"schema", "task_id", "observations": {"sha256", ...}, "description"?, "solver"?: {shared settings},
         "shots": [{"segment": "A", "tracks": {...}, "camera"?, "floor"?, "environment"?, "characters"?,
                    "solver"?, "description"?}, ...]}

    Every segment of the observations is listed exactly once, in order. Each shot block is an ordinary constraints
    document for its segment and is validated as one (`validate_constraints` with the segment's view of the
    observations), so a track can only be mapped inside its own segment. A character root is used in one shot only:
    the same person in two shots is two characters, each with its own mapping status."""
    ctx = _Ctx()
    if not _keys(ctx, "constraints", doc, ("schema", "task_id", "observations", "shots"), ("description", "solver")):
        raise ValidationError("Invalid shot constraints: " + "; ".join(ctx.problems), code="invalid_constraints")
    if doc.get("schema") != SHOT_CONSTRAINTS_SCHEMA:
        ctx.err("schema", f"must be {SHOT_CONSTRAINTS_SCHEMA!r}")
    shots = doc.get("shots")
    if not isinstance(shots, list) or not shots:
        ctx.err("shots", "must be a non-empty list, one entry per shot segment")
        shots = []
    shared = doc.get("solver") or {}
    if not isinstance(shared, dict):
        ctx.err("solver", "must be an object")
        shared = {}
    want = [s["id"] for s in segments]
    out, got, roots = [], [], {}
    for i, sh in enumerate(shots):
        w = f"shots[{i}]"
        if not _keys(ctx, w, sh, ("segment", "tracks"), ("camera", "floor", "environment", "characters", "solver",
                                                         "description")):
            continue
        sid = sh.get("segment")
        got.append(sid)
        for s in ((sh.get("tracks") or {}).get("selected") or []) if isinstance(sh.get("tracks"), dict) else []:
            root = s.get("character") if isinstance(s, dict) else None
            if isinstance(root, str):
                if root in roots and roots[root] != sid:
                    ctx.err(f"{w}.tracks.selected", f"character {root} is already used in shot {roots[root]}: a "
                                                    "character belongs to one shot (use another root)")
                roots.setdefault(root, sid)
        part = {"schema": CONSTRAINTS_SCHEMA, "task_id": doc.get("task_id"), "observations": doc.get("observations"),
                "tracks": sh.get("tracks")}
        if sh.get("description") or doc.get("description"):
            part["description"] = sh.get("description") or doc.get("description")
        for k in ("camera", "floor", "environment", "characters"):
            if k in sh:
                part[k] = sh[k]
        solver = {**shared, **(sh.get("solver") or {})} if isinstance(sh.get("solver") or {}, dict) else None
        if solver is None:
            ctx.err(f"{w}.solver", "must be an object")
        elif solver:
            part["solver"] = solver
        out.append((sid, part))
    if got != want:
        ctx.err("shots", f"segments {got} do not match the observations' shot segments {want} (each exactly once, "
                         "in order)")
    if ctx.problems:
        raise ValidationError("Invalid shot constraints: " + "; ".join(ctx.problems), code="invalid_constraints",
                              detail={"problems": ctx.problems})
    return out


def assumptions(constraints: dict) -> list[dict]:
    """Every value the reconstruction rests on that nobody confirmed (for the record and the report)."""
    out = []

    def add(where, item):
        if isinstance(item, dict) and item.get("status") in ("assumed", "estimated", "proposed"):
            out.append({"where": where, "value": item.get("value"), "status": item["status"],
                        "note": item.get("note") or item.get("method")})
    cam = constraints["camera"]
    for k in ("lens", "sensor_width", "location", "rotation_deg", "look_at"):
        add(f"camera.{k}", cam.get(k))
    if cam.get("pan"):
        out.append({"where": "camera.pan", "value": cam["pan"]["model"], "status": cam["pan"]["status"],
                    "note": "image-plane background motion converted to rotation with the assumed focal length"})
    if constraints.get("floor"):
        add("floor.z", constraints["floor"]["z"])
    else:
        out.append({"where": "floor.z", "value": 0.0, "status": "assumed", "note": "no floor given; z = 0"})
    for s in constraints["tracks"]["selected"]:
        if s["mapping_status"] != "confirmed":
            out.append({"where": f"tracks.{s['track_id']}", "value": s["character"], "status": "proposed",
                        "note": "temporary track -> character mapping not confirmed"})
    for e in constraints["tracks"]["excluded"]:
        if e["status"] != "confirmed":
            out.append({"where": f"tracks.excluded.{e['track_id']}", "value": e["reason"], "status": "proposed",
                        "note": "exclusion not confirmed"})
    v06 = constraints["solver"].get("profile", "v0.5") in ("v0.6", "v0.8r4a", "v0.8r3b", "v0.8r3a1", "v0.8r3a", "v0.8r2", "v0.7r12", "v0.7r11", "v0.7r5", "v0.7r41", "v0.7r4", "v0.7r3", "v0.6.0")
    for root, c in constraints["characters"].items():
        add(f"characters.{root}.posture", c["posture"])
        add(f"characters.{root}.facing", c.get("facing"))
        ini = c.get("initial")
        if ini and ini.get("status") not in CONFIRMED_STATUSES:
            out.append({"where": f"characters.{root}.initial", "value": {k: ini.get(k) for k in ("yaw_deg", "location")
                                                                          if ini.get(k) is not None},
                        "status": ini.get("status"), "note": "initialisation of the first key frame"})
        if c.get("seat"):
            add(f"characters.{root}.seat.height", c["seat"]["height"])
            for k in ("location", "orientation_deg", "size"):
                add(f"characters.{root}.seat.{k}", c["seat"].get(k))
        if v06 and constraints["solver"].get("posture_templates"):
            if c.get("template"):
                add(f"characters.{root}.template", c["template"])
            else:
                out.append({"where": f"characters.{root}.template", "value": "chosen by the solver",
                            "status": "assumed", "note": "posture template prior (variant hypotheses at the first "
                                                         "key frame); decides only what the image does not show"})
        if v06 and constraints["solver"].get("seated_pelvis_prior") and c["posture"]["value"] == "seated" \
                and not c.get("seat"):
            out.append({"where": f"characters.{root}.pelvis_prior", "value": "0.50 +- 0.10 m (template; seated.reclined 0.47)",
                        "status": "assumed", "note": "no seat is known: a seat-like pelvis height prior is used; it is "
                                                     "NOT a seat measurement"})
        for i, r in enumerate(c.get("facing_ranges") or []):
            if r["status"] not in CONFIRMED_STATUSES:
                out.append({"where": f"characters.{root}.facing_ranges[{i}]", "value": r["value"],
                            "status": r["status"], "note": r.get("note")})
        for i, r in enumerate(c.get("pose_constraints") or []):
            if r["status"] not in CONFIRMED_STATUSES:
                out.append({"where": f"characters.{root}.pose_constraints[{i}]", "value": sorted(r["parts"]),
                            "status": r["status"], "note": r.get("note")})
        for i, r in enumerate(c.get("contacts") or []):
            if r["status"] not in CONFIRMED_STATUSES:
                out.append({"where": f"characters.{root}.contacts[{i}]", "value": r["type"], "status": r["status"],
                            "note": r.get("note")})
    for i, k in enumerate(cam.get("correspondences") or []):
        if k["status"] not in CONFIRMED_STATUSES:
            out.append({"where": f"camera.correspondences[{i}]", "value": k.get("name") or k["world"],
                        "status": k["status"], "note": k.get("note")})
    for root, c in constraints["characters"].items():
        out.append({"where": f"characters.{root}.limits",
                    "value": "default" if c["limits"] == DEFAULT_LIMITS else "customised", "status": "assumed",
                    "note": "plausibility bounds of the solver, not official requirements"})
    for i, e in enumerate(constraints["environment"]):
        if e["status"] not in CONFIRMED_STATUSES:
            out.append({"where": f"environment[{i}]", "value": (e["object"] or {}).get("name"), "status": e["status"],
                        "note": e.get("note")})
    return out


# ---------------------------------------------------------------- manual corrections (v0.6)

CORRECTION_KINDS = {
    # kind: (required fields, optional fields)
    "floor": (("z", "status"), ("note", "build")),
    "seat": (("character", "status"), ("height", "location", "orientation_deg", "size", "note")),
    "posture": (("character", "value", "status"), ("note",)),
    "template": (("character", "value", "status"), ("note",)),
    "facing": (("character", "value", "status"), ("frames", "tolerance_deg", "note")),
    "contact": (("character", "type", "frames", "status"), ("landmark", "target", "note", "surface_contact")),
    "occluder": (("object", "status"), ("note",)),
    "environment": (("object", "status"), ("role", "seat_height", "note")),
    "camera": (("status",), ("lens", "location", "rotation_deg", "look_at", "sensor_width", "note")),
    "correspondence": (("frame", "px", "world", "status"), ("name", "note")),
    "keypoint": (("character", "frame", "keypoint", "px", "status"), ("note",)),
    "unreliable": (("character", "keypoints", "reason"), ("frames", "weight")),
    "visibility": (("character", "parts", "state", "status"), ("frames", "reason")),
    "pose": (("character", "frame", "status"), ("root_location", "root_yaw_deg", "torso_location", "parts", "note")),
    "pose_constraint": (("character", "frames", "parts", "status"), ("torso_z", "note")),
    # v0.6.1: initial root yaw / location for the first key frame (an initialisation, not a facing value)
    "initial": (("character", "status"), ("yaw_deg", "location", "note")),
}


def validate_corrections(doc) -> dict:
    """Structure of a `yb.reconstruction-corrections/1` document (values are validated again after merging, by
    validate_constraints). Raises ValidationError listing every problem."""
    ctx = _Ctx()
    if not _keys(ctx, "corrections", doc, ("schema", "task_id", "author", "entries"),
                 ("note", "created_at", "parent", "base", "segment")):
        raise ValidationError("Invalid corrections: " + "; ".join(ctx.problems), code="invalid_corrections")
    if doc.get("schema") != CORRECTIONS_SCHEMA:
        ctx.err("schema", f"must be {CORRECTIONS_SCHEMA!r}")
    if not _text(doc.get("author")):
        ctx.err("author", "must name who made the corrections")
    if "segment" in doc and not (isinstance(doc["segment"], str) and SEGMENT_RE.match(doc["segment"])):
        ctx.err("segment", f"{doc['segment']!r} must be a shot segment id (A, B, ...)")
    entries = doc.get("entries")
    if not isinstance(entries, list) or not entries:
        ctx.err("entries", "must be a non-empty list")
        entries = []
    for i, e in enumerate(entries):
        w = f"entries[{i}]"
        if not isinstance(e, dict) or e.get("kind") not in CORRECTION_KINDS:
            ctx.err(w, f"kind must be one of {sorted(CORRECTION_KINDS)}")
            continue
        req, opt = CORRECTION_KINDS[e["kind"]]
        _keys(ctx, f"{w} ({e['kind']})", e, ("kind",) + req, opt + ("segment",))   # (v0.7 R4) the shot it is for
        if "segment" in e and not (isinstance(e["segment"], str) and SEGMENT_RE.match(e["segment"])):
            ctx.err(f"{w}.segment", f"{e['segment']!r} must be a shot segment id (A, B, ...)")
        if "status" in e and e["status"] not in VALUE_STATUSES:
            ctx.err(f"{w}.status", f"must be one of {VALUE_STATUSES}")
    if ctx.problems:
        raise ValidationError("Invalid corrections: " + "; ".join(ctx.problems), code="invalid_corrections",
                              detail={"problems": ctx.problems})
    return doc


def apply_corrections(raw: dict, docs: list) -> tuple[dict, list]:
    """Merge correction documents (in order) into a RAW constraints document; returns (merged copy, change log).
    Single values are replaced, list entries appended. The input documents are not modified. (v0.7 R12) A list entry
    identical to one already present (the same correction applied again, e.g. to a record's stored constraints that
    already contain it) is not appended a second time; the log marks it `already_present`."""
    out = copy.deepcopy(raw)
    log = []
    dup = [False]

    def add(lst, item):
        if item in lst:
            dup[0] = True
            return
        lst.append(item)
    chars = out.setdefault("characters", {})
    for d in docs:
        for i, e in enumerate(d["entries"]):
            k = e["kind"]
            st = e.get("status")
            note = e.get("note")
            where = f"{d.get('id', 'corrections')}#{i}"

            def ch():
                return chars.setdefault(e["character"], {})

            def valued(v):
                item = {"value": v, "status": st}
                if note:
                    item["note"] = note
                if st == "estimated":
                    item["method"] = f"manual correction {where}"
                return item
            if k == "floor":
                out["floor"] = {"z": valued(e["z"]), "build": bool(e.get("build", (out.get("floor") or {}).get("build")))}
            elif k == "seat":
                seat = ch().setdefault("seat", {})
                for f in ("height", "location", "orientation_deg", "size"):
                    if f in e:
                        seat[f] = valued(e[f])
            elif k in ("posture", "template"):
                ch()[k] = valued(e["value"])
            elif k == "facing":
                if e.get("frames") is None:
                    ch()["facing"] = valued(e["value"])
                else:
                    add(ch().setdefault("facing_ranges", []),
                        {"frames": e["frames"], "value": e["value"], "status": st, "note": note,
                         **({"tolerance_deg": e["tolerance_deg"]} if "tolerance_deg" in e else {})})
            elif k == "contact":
                add(ch().setdefault("contacts", []), {kk: e[kk] for kk in ("type", "frames", "status", "landmark",
                                                                            "target", "note", "surface_contact")
                                                      if kk in e})
            elif k in ("occluder", "environment"):
                item = {"object": e["object"], "status": st, "role": "occluder" if k == "occluder" else e.get("role")}
                if note:
                    item["note"] = note
                if "seat_height" in e:
                    item["seat_height"] = e["seat_height"]
                add(out.setdefault("environment", []), {kk: v for kk, v in item.items() if v is not None})
            elif k == "camera":
                cam = out.setdefault("camera", {})
                for f in ("lens", "location", "rotation_deg", "look_at", "sensor_width"):
                    if f in e:
                        cam[f] = valued(e[f])
                if "rotation_deg" in e:
                    cam.pop("look_at", None)
                if "look_at" in e:
                    cam.pop("rotation_deg", None)
            elif k == "correspondence":
                add(out.setdefault("camera", {}).setdefault("correspondences", []),
                    {kk: e[kk] for kk in ("frame", "px", "world", "status", "name", "note") if kk in e})
            elif k == "keypoint":
                add(ch().setdefault("corrections_2d", []), {kk: e[kk] for kk in ("frame", "keypoint", "px", "status",
                                                                                  "note") if kk in e})
            elif k == "unreliable":
                add(ch().setdefault("unreliable_keypoints", []),
                    {kk: e[kk] for kk in ("keypoints", "reason", "frames", "weight") if kk in e})
            elif k == "visibility":
                add(ch().setdefault("visibility", []), {kk: e[kk] for kk in ("parts", "state", "status", "frames",
                                                                              "reason") if kk in e})
            elif k == "pose":
                add(ch().setdefault("corrections_3d", []),
                    {kk: e[kk] for kk in ("frame", "status", "root_location", "root_yaw_deg", "torso_location", "parts",
                                          "note") if kk in e})
            elif k == "initial":
                ini = {"status": st, **{kk: e[kk] for kk in ("yaw_deg", "location") if kk in e}}
                ch()["initial"] = ini
            elif k == "pose_constraint":
                add(ch().setdefault("pose_constraints", []),
                    {kk: e[kk] for kk in ("frames", "parts", "status", "torso_z", "note") if kk in e})
            log.append({"entry": where, "kind": k, "character": e.get("character"), "status": st,
                        **({"already_present": True} if dup[0] else {})})
            dup[0] = False
    return out, log
