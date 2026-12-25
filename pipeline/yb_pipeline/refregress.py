"""(v0.7 R3-A) Reference regression cases: the pipeline run on the source clip of a reference sample, in an isolated
benchmark workspace, and compared with the sample's own (approved) reconstruction.

OUR DIAGNOSTICS, NOT OFFICIAL QC, and not thresholds. A case records what the current pipeline does with default
settings on a clip whose approved result is known. Its result is a REGRESSION BASELINE: failures are written down,
nothing is tuned on these clips (docs/PIPELINE_v0.7_PLAN.md), and the held-out samples are refused by name.

Layout of one case (`<workspace>/tasks/benchmarks/<CASE>/`), all made here, nothing in it belongs to production:

    reference/            copies of the sample material the case needs (source clip, comparison video, reference
                          scene numbers) + manifest.json with the origin and SHA-256 of every file
    input/<task>.zip      a ZIP laid out like a workbench download (target/original.mp4, stored), made from the copy
    work/                 the case's own tasks_dir: active task, vision cache, logs  (configuration: the case's
                          `config` file, e.g. pipeline.ref-s01.toml, which `extends` pipeline.toml)
    staging/ archive/ output/
    reference-benchmark/  `yb reconstruct benchmark --video` of the sample's comparison video
    records/regression-<stamp>.json   yb.reference-regression/1, immutable

The active production task (the main pipeline.toml) is never opened by this module. The sample files themselves are
only read; their hashes are compared with the cases file on every step.

Steps (each one is a method and a CLI command, `yb reference STEP CASE`):
    prepare      copy + verify the material, make the ZIP
    observe      init the task, analyze, GPU/CPU vision, shot segments, draft constraints
    reconstruct  one fit with default solver settings, staging build + render, R1 benchmark of the candidate
    compare      R1 benchmark of the sample's comparison video, figure-by-figure comparison, the 3D comparison when
                 the case has a reference scene, and the regression record
"""
from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path

from . import kinematics as K
from . import projection as P
from . import shots as SH
from .errors import StateError, ValidationError
from .fsutil import copy_new, read_json, sha256_file, stamp, utc_now, write_json_new

SCHEMA = "yb.reference-regression/1"
CASES_SCHEMA = "yb.reference-cases/1"
MANIFEST_SCHEMA = "yb.reference-case-manifest/1"
CASES_FILE = Path(__file__).resolve().parents[1] / "specs" / "reference-cases.json"
KIND = ("regression baseline of this workspace on a reference sample: our diagnostics, not official QC and not "
        "thresholds; failures are recorded, nothing is tuned on these clips")
ROLES = ("source", "comparison", "reference_scene", "provenance")
ZIP_MEMBER = "target/original.mp4"
ZIP_DIRS = ("comparison", "meta", "model_3d", "target", "white_model")
POSE_JOINTS = ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")


# ---------------------------------------------------------------- cases

def load_cases(path: Path | None = None) -> dict:
    """The validated cases file. A held-out sample can never be a case."""
    path = Path(path or CASES_FILE)
    doc = read_json(path)
    problems = []
    if not isinstance(doc, dict) or doc.get("schema") != CASES_SCHEMA:
        raise ValidationError(f"{path}: must be a {CASES_SCHEMA} document", code="invalid_reference_cases")
    held = doc.get("held_out")
    if not isinstance(held, list) or not all(isinstance(h, str) and h for h in held):
        problems.append("held_out must be a list of sample ids")
        held = []
    cases = doc.get("cases")
    if not isinstance(cases, dict) or not cases:
        problems.append("cases must be a non-empty object")
        cases = {}
    for cid, c in cases.items():
        w = f"cases.{cid}"
        if cid in held or cid.upper() in {h.upper() for h in held}:
            problems.append(f"{w}: {cid} is a held-out sample and cannot be a case")
        if not isinstance(c, dict):
            problems.append(f"{w}: must be an object")
            continue
        for key in ("task_id", "config", "description"):
            if not isinstance(c.get(key), str) or not c[key].strip():
                problems.append(f"{w}.{key}: must be a non-empty string")
        if type(c.get("expected_segments")) is not int or c["expected_segments"] < 1:
            problems.append(f"{w}.expected_segments: must be a positive integer")
        mats = c.get("materials")
        if not isinstance(mats, list) or not mats:
            problems.append(f"{w}.materials: must be a non-empty list")
            continue
        roles = []
        for i, m in enumerate(mats):
            if not isinstance(m, dict) or m.get("role") not in ROLES:
                problems.append(f"{w}.materials[{i}].role: must be one of {ROLES}")
                continue
            roles.append(m["role"])
            for key in ("name", "origin", "sha256"):
                if not isinstance(m.get(key), str) or not m[key]:
                    problems.append(f"{w}.materials[{i}].{key}: must be a non-empty string")
            if isinstance(m.get("name"), str) and (Path(m["name"]).name != m["name"] or m["name"].startswith(".")):
                problems.append(f"{w}.materials[{i}].name: must be a plain file name")
            for h in held:                               # never read a held-out file, whatever the case is called
                if _mentions(m.get("origin"), h) or _mentions(m.get("sample"), h):
                    problems.append(f"{w}.materials[{i}]: refers to the held-out sample {h}")
        for role in ("source", "comparison"):
            if roles.count(role) != 1:
                problems.append(f"{w}.materials: exactly one {role!r} is needed")
        if roles.count("reference_scene") > 1:
            problems.append(f"{w}.materials: at most one 'reference_scene'")
    if problems:
        raise ValidationError(f"{path}: " + "; ".join(problems[:20]), code="invalid_reference_cases",
                              detail={"problems": problems})
    return doc


def _mentions(text, held_id: str) -> bool:
    """Does a path name the held-out sample `held_id` (A24 -> 'A24', 'approved-24', 'approved_24')? Whole names only:
    'approved-241' and 'a240' are other names."""
    import re
    if not isinstance(text, str):
        return False
    digits = "".join(ch for ch in held_id if ch.isdigit())
    names = [re.escape(held_id.lower())] + ([rf"approved[-_ ]?{digits}"] if digits else [])
    return re.search(rf"(?<![a-z0-9])(?:{'|'.join(names)})(?![a-z0-9])", text.lower()) is not None


# ---------------------------------------------------------------- small numeric helpers (stdlib)

def _stats(values, nd=4):
    v = sorted(x for x in values if x is not None)
    if not v:
        return None

    def q(p):
        i = p * (len(v) - 1)
        a, b = int(math.floor(i)), int(math.ceil(i))
        return v[a] + (v[b] - v[a]) * (i - a)
    return {"n": len(v), "min": round(v[0], nd), "median": round(q(0.5), nd), "p90": round(q(0.9), nd),
            "max": round(v[-1], nd), "mean": round(sum(v) / len(v), nd)}


def _sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _norm(a):
    return math.sqrt(_dot(a, a))


def _unit(a):
    n = _norm(a)
    return tuple(x / n for x in a) if n > 1e-12 else (0.0, 0.0, 0.0)


def _mid(a, b):
    return tuple((x + y) / 2.0 for x, y in zip(a, b))


def _wrap(deg):
    return (deg + 180.0) % 360.0 - 180.0


def _unwrap(series):
    out, prev = [], None
    for a in series:
        if prev is not None:
            a = prev + _wrap(a - prev)
        out.append(a)
        prev = a
    return out


def is_pose_joint(name: str) -> bool:
    """left_/right_ shoulder, elbow, wrist, hip, knee, ankle: the joints both sides have."""
    side, _, joint = name.partition("_")
    return side in ("left", "right") and joint in POSE_JOINTS


def camera_axes(rows3):
    """(right, up, forward) world unit vectors of a camera from its 3x3 world rotation, rows listed (Blender: the
    camera looks along its local -Z, +Y is up in the picture)."""
    col = lambda j: (rows3[0][j], rows3[1][j], rows3[2][j])        # noqa: E731
    z = col(2)
    return col(0), col(1), (-z[0], -z[1], -z[2])


def pan_tilt(forward):
    """Pan (0 = world +Y, positive = turning left) and tilt (0 = level, positive = up) of a view direction."""
    return math.degrees(math.atan2(-forward[0], forward[1])), math.degrees(math.asin(max(-1.0, min(1.0, forward[2]))))


def body_frame(j: dict) -> dict:
    """Pelvis, forward and up of a figure from its shoulder and hip joints (the same construction for both sides,
    so the two are compared like for like). `j`: {left_shoulder, right_shoulder, left_hip, right_hip} world points."""
    sh, hp = _mid(j["left_shoulder"], j["right_shoulder"]), _mid(j["left_hip"], j["right_hip"])
    left = _unit(_sub(j["left_shoulder"], j["right_shoulder"]))
    up = _unit(_sub(sh, hp))
    return {"pelvis": hp, "shoulders": sh, "forward": _unit(_cross(left, up)), "up": up,
            "torso_length": _norm(_sub(sh, hp))}


def facing_vs_camera(forward, pelvis, cam_loc):
    """Signed horizontal angle between the figure's forward and the direction to the camera: 0 = facing it,
    positive = the camera is on the figure's left."""
    f = (forward[0], forward[1])
    c = (cam_loc[0] - pelvis[0], cam_loc[1] - pelvis[1])
    if math.hypot(*f) < 1e-9 or math.hypot(*c) < 1e-9:
        return None
    return _wrap(math.degrees(math.atan2(c[1], c[0]) - math.atan2(f[1], f[0])))


def frame_facts(joints: dict, cam_loc, cam_rows3, height: float) -> dict:
    """What is compared in 3D, for one figure on one frame, in quantities that do not depend on where the scene's
    origin is: everything is expressed relative to the camera of that frame."""
    right, up, fwd = camera_axes(cam_rows3)
    b = body_frame(joints)
    rel = _sub(b["pelvis"], cam_loc)
    pose = {}
    for side in ("left", "right"):
        for name in POSE_JOINTS:
            key = f"{side}_{name}"
            d = _sub(joints[key], b["pelvis"])
            pose[key] = (_dot(d, right) / height, _dot(d, up) / height, _dot(d, fwd) / height)
    pan, tilt = pan_tilt(fwd)
    return {"distance": _norm(rel), "camera_space": (_dot(rel, right), _dot(rel, up), _dot(rel, fwd)),
            "horizontal": (rel[0], rel[1]), "pelvis_above_camera": rel[2], "pan": pan, "tilt": tilt,
            "facing": facing_vs_camera(b["forward"], b["pelvis"], cam_loc),
            "torso_pitch": math.degrees(math.asin(max(-1.0, min(1.0, _dot(b["up"], (0.0, 0.0, 1.0)))))),
            "pose": pose}


def level_frame(horizontal, pan_deg):
    """A horizontal offset from the camera, turned into the frame of a level camera with that pan:
    (to the right, forward)."""
    a = math.radians(pan_deg)
    fx, fy = -math.sin(a), math.cos(a)                 # forward of the pan
    rx, ry = fy, -fx                                   # right of it
    return horizontal[0] * rx + horizontal[1] * ry, horizontal[0] * fx + horizontal[1] * fy


def compare_scenes(ours: list[dict], ref: list[dict], *, fps: float) -> dict:
    """`ours`, `ref`: per source frame {"frame", **frame_facts}. Frames are paired by source frame index."""
    by = {r["frame"]: r for r in ref}
    pairs = [(o, by[o["frame"]]) for o in ours if o["frame"] in by]
    if not pairs:
        return {"frames_compared": 0}
    o0, r0 = pairs[0]

    def path(rows, pan0):
        pts = [level_frame(r["horizontal"], pan0) for r in rows]
        seg = [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:])]
        return pts, seg
    po, so = path([o for o, _ in pairs], o0["pan"])
    pr, sr = path([r for _, r in pairs], r0["pan"])
    pan_o = _unwrap([o["pan"] for o, _ in pairs])
    pan_r = _unwrap([r["pan"] for _, r in pairs])
    d_pan = [(a - pan_o[0]) - (b - pan_r[0]) for a, b in zip(pan_o, pan_r)]
    d_tilt = [(o["tilt"] - o0["tilt"]) - (r["tilt"] - r0["tilt"]) for o, r in pairs]
    facing = [_wrap(o["facing"] - r["facing"]) for o, r in pairs if o["facing"] is not None and r["facing"] is not None]
    joint_err = {k: [] for k in o0["pose"]}
    mirrored = []
    for o, r in pairs:
        frame_err, frame_mir = [], []
        for k in joint_err:
            e = _norm(_sub(o["pose"][k], r["pose"][k]))
            joint_err[k].append(e)
            frame_err.append(e)
            other = k.replace("left_", "R_").replace("right_", "left_").replace("R_", "right_")
            frame_mir.append(_norm(_sub(o["pose"][k], r["pose"][other])))
        mirrored.append(sum(frame_mir) / len(frame_mir) < sum(frame_err) / len(frame_err))
    mean_err = [sum(joint_err[k][i] for k in joint_err) / len(joint_err) for i in range(len(pairs))]
    cs = [_sub(o["camera_space"], r["camera_space"]) for o, r in pairs]
    out = {
        "frames_compared": len(pairs),
        "units": "metres and degrees; pose errors are fractions of each figure's own height",
        "root_trajectory": {
            "frame": "horizontal position of the pelvis relative to the camera, in the level frame of each scene's "
                     "own first-frame camera (right, forward)",
            "path_length_m": {"ours": round(sum(so), 4), "reference": round(sum(sr), 4)},
            "net_displacement_m": {"ours": [round(po[-1][i] - po[0][i], 4) for i in (0, 1)],
                                   "reference": [round(pr[-1][i] - pr[0][i], 4) for i in (0, 1)]},
            "max_speed_m_s": {"ours": round(max(so, default=0.0) * fps, 4),
                              "reference": round(max(sr, default=0.0) * fps, 4)},
            "position_error_m": _stats([math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(po, pr)]),
            "start_m": {"ours": [round(x, 4) for x in po[0]], "reference": [round(x, 4) for x in pr[0]]},
            "end_m": {"ours": [round(x, 4) for x in po[-1]], "reference": [round(x, 4) for x in pr[-1]]}},
        "camera_distance": {
            "ours_m": _stats([o["distance"] for o, _ in pairs]), "reference_m": _stats([r["distance"] for _, r in pairs]),
            "difference_m": _stats([o["distance"] - r["distance"] for o, r in pairs]),
            "ratio": _stats([o["distance"] / r["distance"] for o, r in pairs if r["distance"] > 1e-9]),
            "first_last_m": {"ours": [round(o0["distance"], 4), round(pairs[-1][0]["distance"], 4)],
                             "reference": [round(r0["distance"], 4), round(pairs[-1][1]["distance"], 4)]}},
        "camera_motion": {
            "pan_net_deg": {"ours": round(pan_o[-1] - pan_o[0], 4), "reference": round(pan_r[-1] - pan_r[0], 4)},
            "pan_range_deg": {"ours": round(max(pan_o) - min(pan_o), 4), "reference": round(max(pan_r) - min(pan_r), 4)},
            "tilt_net_deg": {"ours": round(pairs[-1][0]["tilt"] - o0["tilt"], 4),
                             "reference": round(pairs[-1][1]["tilt"] - r0["tilt"], 4)},
            "tilt_first_deg": {"ours": round(o0["tilt"], 4), "reference": round(r0["tilt"], 4)},
            "pan_difference_deg": _stats([abs(x) for x in d_pan]),
            "tilt_difference_deg": _stats([abs(x) for x in d_tilt]),
            "note": "pan and tilt are compared relative to each scene's first frame (the world headings differ)"},
        "facing_direction": {
            "measure": "signed horizontal angle between the torso's forward (from the shoulder line and the "
                       "hip-to-shoulder axis) and the direction to the camera; 0 = facing the camera",
            "ours_deg": _stats([o["facing"] for o, _ in pairs]), "reference_deg": _stats([r["facing"] for _, r in pairs]),
            "absolute_difference_deg": _stats([abs(x) for x in facing]),
            "frames_more_than_90_deg_apart": sum(1 for x in facing if abs(x) > 90.0)},
        "pose": {
            "measure": "joint positions relative to the pelvis, in the axes of the frame's own camera, divided by "
                       "the figure's height; error = distance between ours and the reference",
            "mean_joint_error_over_height": _stats(mean_err),
            "per_joint_median_over_height": {k: round(_stats(v)["median"], 4) for k, v in joint_err.items()},
            "frames_closer_to_the_mirrored_reference": sum(mirrored),
            "torso_pitch_deg": {"ours": _stats([o["torso_pitch"] for o, _ in pairs]),
                                "reference": _stats([r["torso_pitch"] for _, r in pairs])}},
        "placement": {
            "measure": "pelvis position in the camera's own axes (right, up, depth), ours minus the reference",
            "right_m": _stats([c[0] for c in cs]), "up_m": _stats([c[1] for c in cs]), "depth_m": _stats([c[2] for c in cs]),
            "pelvis_above_camera_m": {"ours": _stats([o["pelvis_above_camera"] for o, _ in pairs]),
                                      "reference": _stats([r["pelvis_above_camera"] for _, r in pairs])}},
    }
    return out


def reference_scene_frames(doc: dict) -> tuple[list[dict], dict]:
    """Per-frame facts of a `yb.work.reference-scene/1` document (one camera, one figure)."""
    height = float(doc["character_static"]["height"].get("stated_m") or doc["summary"]["height"].get("stated_m") or 0) \
        if isinstance(doc.get("character_static", {}).get("height"), dict) else 0.0
    if not height:
        height = _first_number(doc["summary"].get("height")) or 1.0
    rows = []
    for fr in doc["frames"]:
        jw = fr["character"]["joints_world"]
        joints = {f"{side}_{name}": tuple(jw[f"{name}_{s}"]) for side, s in (("left", "L"), ("right", "R"))
                  for name in POSE_JOINTS}
        facts = frame_facts(joints, tuple(fr["camera"]["location"]), fr["camera"]["rotation_matrix_world_3x3_rows"],
                            height)
        rows.append({"frame": fr["source_frame_index"], **facts})
    cam = doc["frames"][0]["camera"]
    return rows, {"height_m": height, "lens_mm": cam["lens_mm"], "sensor_width_mm": cam["sensor_width_mm"],
                  "camera_location": cam["location"], "frames": len(rows),
                  "shots": doc["scene"].get("shots"), "timeline_markers": len(doc["scene"].get("timeline_markers") or [])}


def _first_number(obj):
    if isinstance(obj, (int, float)):
        return float(obj)
    if isinstance(obj, dict):
        for key in ("stated_m", "scene_json_m", "measured_rest_pose_m", "rest_pose_m"):
            if isinstance(obj.get(key), (int, float)):
                return float(obj[key])
        for v in obj.values():
            n = _first_number(v)
            if n:
                return n
    return None


def plan_frames(plan: dict, spec: dict, root: str | None = None) -> tuple[list[dict], dict]:
    """Per-frame facts of one character of a validated single-shot scene plan (the solver's own kinematics)."""
    from .basemodel import reference_height
    chars = plan["characters"]
    ch = next((c for c in chars if c["root"] == root), None) if root else (chars[0] if chars else None)
    if ch is None:
        raise ValidationError(f"The scene plan has no character {root!r}")
    model = K.model_for(spec, ch)
    height = float(ch.get("height_m") or reference_height(spec))
    start = int(plan["scene"].get("frame_start", 1))
    n = int(plan["source"]["frame_count"])
    keyed = {k["frame"] for k in ch["root_keys"]}
    rows = []
    for src in range(n):
        f = SH.blender_frame(src, start)
        if f not in keyed:
            continue
        lm = model.landmarks_world(K.character_pose(ch, f, model))
        cam = P.plan_camera(plan, f)
        rot = K.euler_xyz(cam.rotation_deg)
        rows3 = [list(rot[0:3]), list(rot[3:6]), list(rot[6:9])]
        rows.append({"frame": src, **frame_facts({k: lm[k] for k in lm if is_pose_joint(k)},
                                                 tuple(cam.location), rows3, height)})
    cam0 = P.plan_camera(plan, start)
    return rows, {"height_m": height, "lens_mm": cam0.lens, "sensor_width_mm": cam0.sensor_width,
                  "camera_location": list(cam0.location), "frames": len(rows), "character": ch["root"]}


# ---------------------------------------------------------------- figure-by-figure comparison of two benchmarks

def _box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / union if union > 0 else 0.0


def _norm_box(fig: dict, size) -> list | None:
    box = fig.get("box") or fig.get("bbox")
    if not box or not size:
        return None
    w, h = float(size[0]), float(size[1])
    return [box[0] / w, box[1] / h, box[2] / w, box[3] / h]


def figure_geometry(ours: dict, ref: dict, ours_size, ref_size, pairs: list[tuple[str, str]],
                    frame_of=lambda f: f) -> dict:
    """Our rendered figure against the reference's rendered figure, frame by frame, from the per-frame records of
    the two benchmark measurements (`measure-report.json`). Boxes are normalised by their own picture size, so the
    two may be measured at different resolutions. `frame_of`: our frame number -> source frame index."""
    rby = {f["frame"]: f for f in ref["frames"]}
    out = {}
    for mine, theirs in pairs:
        iou, centre, height, area = [], [], [], []
        seen = 0
        for f in ours["frames"]:
            a = (f["figures"] or {}).get(mine)
            rf = rby.get(frame_of(f["frame"]))
            b = ((rf or {}).get("figures") or {}).get(theirs)
            if not a or not b:
                continue
            ba, bb = _norm_box(a, ours_size), _norm_box(b, ref_size)
            if not ba or not bb:
                continue
            seen += 1
            iou.append(_box_iou(ba, bb))
            hb = max(1e-9, bb[3] - bb[1])
            centre.append(math.hypot((ba[0] + ba[2] - bb[0] - bb[2]) / 2.0 * (ours_size[0] / ours_size[1]),
                                     (ba[1] + ba[3] - bb[1] - bb[3]) / 2.0) / hb)
            height.append((ba[3] - ba[1]) / hb)
            area.append(((ba[2] - ba[0]) * (ba[3] - ba[1])) / max(1e-12, (bb[2] - bb[0]) * (bb[3] - bb[1])))
        out[f"{mine} vs {theirs}"] = {
            "frames_both_visible": seen, "box_iou": _stats(iou),
            "centre_distance_over_reference_figure_height": _stats(centre),
            "box_height_ratio": _stats(height), "box_area_ratio": _stats(area)}
    return out


def pair_figures(ours: dict, ref: dict, ours_size, ref_size, frame_of=lambda f: f) -> list[tuple[str, str]]:
    """Pair each of our figures with the reference figure whose box it overlaps most over the clip (greedy)."""
    mine = sorted({k for f in ours["frames"] for k in (f["figures"] or {})})
    theirs = sorted({k for f in ref["frames"] for k in (f["figures"] or {})})
    score = {}
    for a in mine:
        for b in theirs:
            g = figure_geometry(ours, ref, ours_size, ref_size, [(a, b)], frame_of)[f"{a} vs {b}"]
            score[a, b] = ((g["box_iou"] or {}).get("mean") or 0.0) * g["frames_both_visible"]
    pairs, used_a, used_b = [], set(), set()
    for (a, b), s in sorted(score.items(), key=lambda kv: -kv[1]):
        if a in used_a or b in used_b or s <= 0:
            continue
        pairs.append((a, b))
        used_a.add(a)
        used_b.add(b)
    return sorted(pairs)


HEADLINE_KEYS = ("iou_median", "iou_p10", "iou_min", "centre_distance", "top_edge_offset", "bottom_edge_offset",
                 "height_ratio", "width_ratio", "area_ratio", "frames", "frames_matched")


def headline_delta(ours: dict, ref: dict) -> dict:
    out = {}
    for k in HEADLINE_KEYS:
        a, b = ours.get(k), ref.get(k)
        out[k] = {"ours": a, "reference": b,
                  "difference": round(a - b, 4) if isinstance(a, (int, float)) and isinstance(b, (int, float)) else None}
    return out


# ---------------------------------------------------------------- one case

def _fps(value) -> float:
    """Frames per second from the observations' source block (a number, or {num, den, value})."""
    if isinstance(value, dict):
        if value.get("value"):
            return float(value["value"])
        if value.get("num") and value.get("den"):
            return float(value["num"]) / float(value["den"])
        return 24.0
    return float(value or 24.0)


class ReferenceCase:
    def __init__(self, case_id: str, *, cases_file: Path | None = None, workspace: Path | None = None,
                 config_dir: Path | None = None, config=None):
        """`config`: a ready Config instead of the case's configuration file (tests)."""
        self.cases_file = Path(cases_file or CASES_FILE)
        self.doc = load_cases(self.cases_file)
        held = {h.upper() for h in self.doc["held_out"]}
        if case_id.upper() in held:
            raise ValidationError(f"{case_id} is a held-out validation sample: it is not run, not opened and no "
                                  "setting is chosen from it (docs/PIPELINE_v0.7_PLAN.md)", code="held_out_sample")
        key = next((k for k in self.doc["cases"] if k.upper() == case_id.upper()), None)
        if key is None:
            raise ValidationError(f"Unknown reference case {case_id!r}; known: {sorted(self.doc['cases'])}",
                                  code="unknown_reference_case")
        self.id = key
        self.case = self.doc["cases"][key]
        self.config_dir = Path(config_dir or self.cases_file.parents[1])
        self.config_path = self.config_dir / self.case["config"]
        self._cfg = None
        self.workspace = Path(workspace) if workspace else None
        if config is not None:
            self._cfg = self._checked(config)

    # ---- paths

    @property
    def cfg(self):
        if self._cfg is None:
            from .config import load_config
            self._cfg = self._checked(load_config(self.config_path))
        return self._cfg

    def _checked(self, cfg):
        """A case never runs in the production task area: its tasks_dir must be <...>/benchmarks/<CASE>/work."""
        t = cfg.paths.tasks_dir
        if t.name != "work" or t.parent.name.upper() != self.id.upper() or t.parent.parent.name != "benchmarks":
            raise ValidationError(f"{self.config_path}: [paths] tasks_dir must be <...>/benchmarks/{self.id}/work, "
                                  f"not {t}", code="reference_config")
        return cfg

    @property
    def root(self) -> Path:
        return self.cfg.paths.tasks_dir.parent

    def _origin(self, m: dict) -> Path:
        p = Path(m["origin"])
        if p.is_absolute():
            return p
        base = self.workspace or self.cfg.paths.workspace or self.config_dir.parent
        return (Path(base) / p).resolve()

    def material(self, role: str) -> Path | None:
        m = next((m for m in self.case["materials"] if m["role"] == role), None)
        return self.root / "reference" / m["name"] if m else None

    def pipeline(self):
        from .workspace import Pipeline
        return Pipeline(self.cfg)

    # ---- preserved originals

    def preserved(self) -> dict:
        """SHA-256 of every sample file this case names, against the cases file. Read-only."""
        out = {}
        for m in self.case["materials"]:
            for path, want in ((m.get("sample"), m.get("sample_sha256")), (str(self._origin(m)), m["sha256"])):
                if not path or path in out:
                    continue
                p = Path(path)
                have = sha256_file(p) if p.is_file() else None
                out[path] = {"expected_sha256": want, "sha256": have, "present": have is not None,
                             "unchanged": have == want if want else None}
        return out

    # ---- step 1

    def prepare(self) -> dict:
        ref = self.root / "reference"
        ref.mkdir(parents=True, exist_ok=True)
        entries = []
        for m in self.case["materials"]:
            src, dst = self._origin(m), ref / m["name"]
            if not src.is_file():
                raise ValidationError(f"{self.id}: {m['role']} not found: {src}", code="reference_material_missing")
            have = sha256_file(src)
            if have != m["sha256"]:
                raise StateError(f"{self.id}: {src} is not the file the cases file names "
                                 f"(sha256 {have[:16]} != {m['sha256'][:16]})")
            if dst.exists():
                if sha256_file(dst) != m["sha256"]:
                    raise StateError(f"{dst} differs from its origin; the case folder is never overwritten")
                copied = False
            else:
                copy_new(src, dst)
                copied = True
            entries.append({"role": m["role"], "name": m["name"], "origin": str(src), "sha256": m["sha256"],
                            "size": dst.stat().st_size, "copied_now": copied, "how_made": m.get("how_made"),
                            "sample": m.get("sample"), "sample_sha256": m.get("sample_sha256")})
        manifest = {"schema": MANIFEST_SCHEMA, "case": self.id, "created_at": utc_now(), "kind": KIND,
                    "description": self.case["description"], "materials": entries, "preserved": self.preserved()}
        path = ref / "manifest.json"
        if not path.exists():
            write_json_new(path, manifest)
        zip_path = self.root / "input" / f"{self.case['task_id']}.zip"
        made = False
        if not zip_path.exists():
            zip_path.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zip_path, "x") as zf:
                for d in ZIP_DIRS:
                    zf.writestr(zipfile.ZipInfo(d + "/"), b"")
                zf.write(self.material("source"), ZIP_MEMBER, compress_type=zipfile.ZIP_STORED)
            made = True
        return {"case": self.id, "root": str(self.root), "manifest": str(path), "zip": str(zip_path),
                "zip_made_now": made, "materials": entries, "preserved": manifest["preserved"]}

    # ---- step 2

    def observe(self, *, device: str | None = None, progress=None) -> dict:
        from .reconstruct import Reconstruction
        from .vision import Vision
        log = progress or (lambda m: None)
        prep = self.prepare()
        pipe = self.pipeline()
        task_id = self.case["task_id"]
        active = pipe.store.active_task_id()
        if active is None:
            log(f"{self.id}: importing {Path(prep['zip']).name}")
            pipe.init_task(prep["zip"])
        elif active != task_id:
            raise StateError(f"{self.root}: the active task is {active}, expected {task_id}")
        state = pipe.store.load(task_id)
        if not state.get("video"):
            log(f"{self.id}: analysing the clip")
            pipe.analyze()
        vis = Vision(pipe)
        state = pipe.store.load(task_id)
        if (state.get("vision") or {}).get("status") != "valid":
            log(f"{self.id}: video observations ({device or self.cfg.vision.device})")
            vis.analyze(device=device)
        info = vis.inspect()
        rec = Reconstruction(pipe)
        draft = rec.initialize()
        return {"case": self.id, "task_id": task_id, "observations": info.get("path"),
                "segments": info.get("segments"), "draft": str(draft["constraints"]),
                "tracks": info.get("tracks")}

    # ---- step 3

    def reconstruct(self, constraints: Path | None = None, *, note: str | None = None, progress=None) -> dict:
        from .reconbench import Benchmark
        from .reconstruct import Reconstruction
        pipe = self.pipeline()
        rec = Reconstruction(pipe)
        if constraints is None:
            draft = rec.initialize()
            constraints = Path(draft["constraints"])
        res = rec.fit(Path(constraints), progress=progress,
                      note=note or f"v0.7 R3-A reference regression {self.id}: default solver settings")
        bench = Benchmark(rec).candidate(record=res["document"]["id"], progress=progress)
        return {"case": self.id, "record": res["document"]["id"], "record_dir": str(res["dir"]) if "dir" in res
                else None, "benchmark": str(bench["folder"]), "constraints": str(constraints)}

    # ---- step 4

    def _latest(self, folder: Path, pattern: str) -> Path | None:
        found = sorted(folder.glob(pattern)) if folder.is_dir() else []
        return found[-1] if found else None

    def reference_benchmark(self, *, device: str | None = None, progress=None) -> Path:
        """The R1 benchmark of the sample's comparison video, measured once per case."""
        from .reconbench import Benchmark
        from .reconstruct import Reconstruction
        root = self.root / "reference-benchmark"
        have = self._latest(root, "*/benchmark.json")
        if have:
            doc = read_json(have)
            if doc["inputs"].get("video_sha256") == sha256_file(self.material("comparison")):
                return have.parent
        root.mkdir(parents=True, exist_ok=True)
        out = root / f"{self.id}-{stamp()}"
        res = Benchmark(Reconstruction(self.pipeline())).video(self.material("comparison"), label=f"{self.id}-reference",
                                                               out=out, device=device, progress=progress)
        return Path(res["folder"])

    def compare(self, *, record: str | None = None, device: str | None = None, progress=None) -> dict:
        from . import __version__
        from .reconbench import headline
        from .reconstruct import Reconstruction, segment_records
        from .sceneplan import validate_plan
        log = progress or (lambda m: None)
        pipe = self.pipeline()
        task_id = self.case["task_id"]
        state = pipe.store.load(task_id)
        task_dir = pipe.store.task_dir(task_id)
        rec = Reconstruction(pipe)
        rpath, rdoc = rec._record(state, task_dir, record)
        odoc = read_json(task_dir / rdoc["inputs"]["observations"])
        segs = SH.segments_of(odoc)
        blk = odoc.get("segments") or {}
        corr = [c for _, c in (blk.get("detector") or {}).get("picture_correlation_by_frame") or []]
        shots = {"segments": len(segs), "expected_segments": self.case["expected_segments"],
                 "as_expected": len(segs) == self.case["expected_segments"],
                 "boundaries": [{"frame": b["frame"], "status": b["status"], "detectors": b["detectors"]}
                                for b in blk.get("boundaries") or []],
                 "detector_settings": (blk.get("detector") or {}).get("settings"),
                 "evidence_complete": (blk.get("detector") or {}).get("evidence_complete"),
                 "picture_correlation": _stats(corr), "lowest_picture_correlation": round(min(corr), 5) if corr else None,
                 "worker_cut_candidates": sum(1 for f in odoc["frames"] if (f.get("camera") or {}).get("cut_candidate"))}
        # candidate benchmark of this record
        cands = [p for p in sorted(task_dir.glob("reconstruction/benchmark-*/benchmark.json"))
                 if read_json(p)["inputs"].get("record") == rdoc["id"]]
        if not cands:
            raise StateError(f"Record {rdoc['id']} has no benchmark; run `yb reference reconstruct {self.id}`")
        cdoc = read_json(cands[-1])
        crep = read_json(cands[-1].parent / "measure-report.json")
        log(f"{self.id}: benchmark of the sample's comparison video")
        ref_dir = self.reference_benchmark(device=device, progress=progress)
        rbdoc = read_json(ref_dir / "benchmark.json")
        rrep = read_json(ref_dir / "measure-report.json")
        ours_size = cdoc["method"].get("render_size") or cdoc["method"].get("half_size")
        ref_size = rbdoc["method"].get("half_size")
        start = int((rdoc.get("frame_conversion") or {}).get("frame_start", 1)) if rdoc.get("multi_shot") else None
        if start is None:
            plan_raw = read_json(rpath.parent / rdoc["scene_plan"]["file"])
            start = int(plan_raw["scene"].get("frame_start", 1))
        first = crep["frames"][0]["frame"] if crep["frames"] else 0
        record_frames = [cf["frame"] for sub in segment_records(rdoc) for cf in sub["solver_result"]["camera"]["per_frame"]]
        # the candidate's frames are source frame indices when they start where the record does, else Blender frames
        frame_of = (lambda f: f) if first == (record_frames[0] if record_frames else 0) else (lambda f: f - start)
        pairs = pair_figures(crep, rrep, ours_size, ref_size, frame_of)
        ch_ours = {k: headline(v) for k, v in cdoc["summary"]["figures"].items()}
        ch_ref = {k: headline(v) for k, v in rbdoc["summary"]["figures"].items()}
        bench = {"candidate": {"folder": str(cands[-1].parent), "sheet": cdoc["files"].get("sheet"),
                               "frames": cdoc["summary"]["frames"], "figures": ch_ours},
                 "reference": {"folder": str(ref_dir), "sheet": rbdoc["files"].get("sheet"),
                               "frames": rbdoc["summary"]["frames"], "figures": ch_ref,
                               "video_sha256": rbdoc["inputs"].get("video_sha256")},
                 "pairs": [{"ours": a, "reference": b, "against_the_person": headline_delta(ch_ours[a], ch_ref[b])}
                           for a, b in pairs if a in ch_ours and b in ch_ref],
                 "unpaired": {"ours": sorted(set(ch_ours) - {a for a, _ in pairs}),
                              "reference": sorted(set(ch_ref) - {b for _, b in pairs})},
                 "figure_against_reference_figure": figure_geometry(crep, rrep, ours_size, ref_size, pairs, frame_of),
                 "note": "`against_the_person` compares two measurements on one scale: our figure against the "
                         "observed person, and the sample's figure against the person in its comparison video. "
                         "`figure_against_reference_figure` compares the two rendered figures directly (boxes)."}
        scene = None
        ref_scene = self.material("reference_scene")
        if ref_scene and ref_scene.is_file() and not rdoc.get("multi_shot"):
            spec_path, spec = rec._spec()
            plan = validate_plan(read_json(rpath.parent / rdoc["scene_plan"]["file"]), spec=spec)
            rrows, rinfo = reference_scene_frames(read_json(ref_scene))
            best = None
            for ch in plan["characters"]:
                orows, oinfo = plan_frames(plan, spec, ch["root"])
                fps = _fps(odoc["source"].get("fps"))
                cmpd = compare_scenes(orows, rrows, fps=fps)
                err = ((cmpd.get("placement") or {}).get("depth_m") or {}).get("median")
                if cmpd["frames_compared"] and (best is None or cmpd["frames_compared"] > best[0]["frames_compared"]):
                    best = (cmpd, oinfo, err)
            if best:
                scene = {"ours": best[1], "reference": rinfo, **best[0],
                         "characters_in_our_plan": [c["root"] for c in plan["characters"]]}
        chars = []
        for sub in segment_records(rdoc):
            for ch in sub["solver_result"]["characters"]:
                s = ch.get("summary") or {}
                chars.append({"character": ch["character"], "track_id": ch.get("track_id"),
                              "segment": sub.get("segment"), "frames": s.get("frames"),
                              "reprojection_px_mean": s.get("reprojection_px_mean"),
                              "silhouette_iou_mean": s.get("silhouette_iou_mean"), "flags": s.get("flags"),
                              "convergence": (ch.get("convergence") or {}).get("convergence_rate")})
        vis = state.get("vision") or {}
        perf = rdoc.get("performance") or (rdoc.get("solver_result") or {}).get("performance") or {}
        doc = {
            "schema": SCHEMA, "case": self.id, "created_at": utc_now(), "pipeline_version": __version__, "kind": KIND,
            "description": self.case["description"],
            "inputs": {"task_id": task_id, "config": str(self.config_path),
                       "source_sha256": state["source_video"]["sha256"],
                       "observations": rdoc["inputs"]["observations"],
                       "observations_sha256": rdoc["inputs"]["observations_sha256"],
                       "record": rdoc["id"], "record_sha256": sha256_file(rpath),
                       "constraints_sha256": sha256_file(rpath.parent / "constraints.json")
                       if (rpath.parent / "constraints.json").is_file() else None,
                       "character_model_sha256": cdoc["inputs"].get("character_model_sha256"),
                       "base_model_spec_sha256": cdoc["inputs"].get("base_model_spec_sha256"),
                       "solver": "default settings of the configuration; no per-clip override",
                       "solver_overrides_in_constraints": bool((read_json(rpath.parent / "constraints.json").get("solver")
                                                                if (rpath.parent / "constraints.json").is_file() else None)),
                       "shot_settings_sha256": (blk.get("detector") or {}).get("settings_sha256")},
            "preserved": self.preserved(),
            "source": {**{k: odoc["source"].get(k) for k in ("width", "height", "frame_count")},
                       "fps": _fps(odoc["source"].get("fps"))},
            "shots": shots,
            "vision": {"device": vis.get("device"), "runtime": vis.get("runtime"), "tracks": len(odoc["tracks"]),
                       "frames_analyzed": vis.get("frames_analyzed"),
                       "device_requested": vis.get("device_requested"),
                       "seconds": ((odoc.get("provenance") or {}).get("worker_report") or {}).get("wall_s"),
                       "tracks_detail": [{"track_id": t["track_id"], "frames": [t["first_frame"], t["last_frame"]],
                                          "observed": t["observed_frames"],
                                          "confidence": t.get("mean_detection_confidence")} for t in odoc["tracks"]]},
            "reconstruction": {"record": rdoc["id"], "status": rdoc.get("status"), "multi_shot": bool(rdoc.get("multi_shot")),
                               "assessment": rdoc.get("assessment"), "characters": chars,
                               "seconds": perf.get("total_s") or perf.get("seconds") or perf.get("total_seconds"),
                               "mapping": "proposed (temporary track ids; not confirmed by a person)"},
            "benchmark": bench, "scene_comparison": scene,
        }
        doc["findings"] = findings(doc)
        out = self.root / "records"
        out.mkdir(parents=True, exist_ok=True)
        path = write_json_new(out / f"regression-{stamp()}.json", doc)
        return {"path": path, "document": doc}

    def status(self) -> dict:
        recs = sorted((self.root / "records").glob("regression-*.json")) if (self.root / "records").is_dir() else []
        last = read_json(recs[-1]) if recs else None
        return {"case": self.id, "root": str(self.root), "prepared": (self.root / "reference" / "manifest.json").is_file(),
                "records": [str(p) for p in recs],
                "latest": {"findings": last["findings"], "shots": last["shots"], "record": last["inputs"]["record"]}
                if last else None}


def findings(doc: dict) -> list[dict]:
    """Plain statements of what the record shows, worst first where a direction is clear. No thresholds: a finding
    says how far the candidate is from the approved reference, not whether that is acceptable."""
    out = []

    def add(key, text, **values):
        out.append({"id": key, "text": text, **values})
    s = doc["shots"]
    if not s["as_expected"]:
        add("shot_count", f"{s['segments']} shot segment(s) found, {s['expected_segments']} expected",
            boundaries=s["boundaries"])
    else:
        add("shot_count_ok", f"{s['segments']} shot segment(s), as expected; lowest picture correlation "
                             f"{s['lowest_picture_correlation']}")
    b = doc["benchmark"]
    for p in b["pairs"]:
        d = p["against_the_person"]
        i = d["iou_median"]
        if i["difference"] is not None:
            add("silhouette_iou", f"{p['ours']}: silhouette IoU against the person, median {i['ours']} "
                                  f"(reference figure {p['reference']}: {i['reference']}; difference {i['difference']:+})",
                ours=i["ours"], reference=i["reference"], difference=i["difference"])
        for key, label in (("centre_distance", "centre distance over person height"),
                           ("height_ratio", "height ratio"), ("area_ratio", "area ratio")):
            v = d[key]
            if v["difference"] is not None:
                add(key, f"{p['ours']}: {label} {v['ours']} (reference {v['reference']})",
                    ours=v["ours"], reference=v["reference"], difference=v["difference"])
    for name, g in b["figure_against_reference_figure"].items():
        if g["box_iou"]:
            add("figure_box_iou", f"{name}: box IoU of the two rendered figures, median {g['box_iou']['median']} "
                                  f"(min {g['box_iou']['min']}) over {g['frames_both_visible']} frames",
                median=g["box_iou"]["median"], minimum=g["box_iou"]["min"])
    if b["unpaired"]["ours"]:
        add("extra_figures", f"our figures without a reference figure: {b['unpaired']['ours']}")
    if b["unpaired"]["reference"]:
        add("missing_figures", f"reference figures without one of ours: {b['unpaired']['reference']}")
    sc = doc.get("scene_comparison")
    if sc and sc.get("frames_compared"):
        cd, cm, fd, po, rt = (sc["camera_distance"], sc["camera_motion"], sc["facing_direction"], sc["pose"],
                              sc["root_trajectory"])
        add("camera_distance", f"camera distance: ours median {cd['ours_m']['median']} m, reference "
                               f"{cd['reference_m']['median']} m (ratio median {cd['ratio']['median']})",
            ratio_median=cd["ratio"]["median"])
        add("root_trajectory", f"root path length: ours {rt['path_length_m']['ours']} m, reference "
                               f"{rt['path_length_m']['reference']} m; position error median "
                               f"{rt['position_error_m']['median']} m",
            ours=rt["path_length_m"]["ours"], reference=rt["path_length_m"]["reference"])
        add("camera_motion", f"camera pan net: ours {cm['pan_net_deg']['ours']} deg, reference "
                             f"{cm['pan_net_deg']['reference']} deg; tilt net ours {cm['tilt_net_deg']['ours']}, "
                             f"reference {cm['tilt_net_deg']['reference']}",
            ours=cm["pan_net_deg"]["ours"], reference=cm["pan_net_deg"]["reference"])
        add("facing_direction", f"facing against the camera: absolute difference median "
                                f"{fd['absolute_difference_deg']['median']} deg, max "
                                f"{fd['absolute_difference_deg']['max']} deg; "
                                f"{fd['frames_more_than_90_deg_apart']} frame(s) more than 90 deg apart",
            median=fd["absolute_difference_deg"]["median"], over_90=fd["frames_more_than_90_deg_apart"])
        add("pose", f"pose: mean joint error {po['mean_joint_error_over_height']['median']} of the figure's height "
                    f"(median over frames); {po['frames_closer_to_the_mirrored_reference']} frame(s) closer to the "
                    f"left-right mirrored reference",
            median=po["mean_joint_error_over_height"]["median"],
            mirrored_frames=po["frames_closer_to_the_mirrored_reference"])
        add("height", f"figure height: ours {sc['ours']['height_m']} m, reference {sc['reference']['height_m']} m")
    for path, p in doc["preserved"].items():
        if p["unchanged"] is False or not p["present"]:
            add("sample_changed", f"{path}: not the file the cases file names", **p)
    return out


def summary_lines(doc: dict) -> list[str]:
    lines = [f"Reference regression {doc['case']}  ({doc['inputs']['record']}; {doc['source']['width']}x"
             f"{doc['source']['height']}, {doc['source']['frame_count']} frames)",
             "  Our diagnostics, not official QC; a baseline record, not a pass/fail result."]
    for f in doc["findings"]:
        lines.append(f"  - {f['text']}")
    return lines


def dump(doc) -> str:
    return json.dumps(doc, ensure_ascii=False, indent=1)
