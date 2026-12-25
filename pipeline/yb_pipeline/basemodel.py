"""Base character model specification (schemas `yb.base-model-spec/1` and `/2`).

Two kinds of model are supported; the spec says which one it describes (`template_kind()`):
- `/1`, rigid template (character-base.blend, the old base model): described below;
- `/2`, armature-skinned figure (基础L2.blend, the character model since v0.7): ten meshes, each bound to one deform
  bone, measured by `blender_scripts/model_spec_skinned.py`. The builder makes ten rigid parts from the meshes in the
  same canonical frames as `/1` and leaves the rig, its controls and its script out. A `/2` spec is stored at a
  reference figure height (`height.reference_height_m`); a scene plan may give each character its own `height_m`.


Built from two read-only Blender measurements of the supplied standard character model (character-base.blend):
`blender_scripts/model_spec.py` (parts, pivots, joints sampled over the template's own animation) and
`blender_scripts/inspect_model.py` (materials, scene). The builder only constructs characters from a spec whose
`model.sha256` equals the current model file, so a changed model invalidates the spec and every build made from it.

Verified facts (from the supplied model, docs/BASE_MODEL_SPEC.md):
- characters are 10 rigid MESH parts, no armature, no character root; part identity is the custom property
  `puppet_body`, the actor is `WB13_ACTOR`;
- each part's pivot is its proximal joint (head: its centre); limbs extend along local +Y; front is local +Z;
  torso local +X is the character's left;
- joint attachment points are constant in the parent part's frame (measured on every keyed frame).
Not verified (no official visual acceptance guide is available): official character colours, marker dimensions
or whether markers are required. These come from the template as-is and are flagged `unverified`.
"""
from __future__ import annotations

import hashlib
import json
import math

from .errors import ValidationError

SPEC_SCHEMA = "yb.base-model-spec/1"
SPEC_SCHEMA_SKINNED = "yb.base-model-spec/2"
SPEC_SCHEMAS = (SPEC_SCHEMA, SPEC_SCHEMA_SKINNED)
KIND_RIGID, KIND_SKINNED = "rigid_parts", "armature_skinned"
# Local frame of the built part OBJECTS. The spec, the kinematics and the solver always use the canonical frame
# (segment along +Y, front +Z). The official QC reads a box part's local Z as its bone direction
# (vendor/qc/geom.py _axis_endpoints: body height, joint gaps, foot anchors), so parts built from a schema /2 model
# are stored with Z along the segment: object (x, y, z) = canonical (x, -z, y). World geometry is the same either way.
FRAME_CANONICAL, FRAME_Z_ALONG = "canonical", "z_along_bone"
MIN_HEIGHT_M, MAX_HEIGHT_M = 0.5, 2.5      # accepted figure heights (reference and per character)
# Colours of a figure whose model carries none (sRGB hex -> linear in default_colours()). They are the colour table of
# the reference package described as passed (docs/REFERENCE_VISUAL_SPEC.md M1, M2); not a documented requirement.
SKINNED_COLOURS = {"actor01": "#D63E3D", "actor02": "#2D6BD8"}
SKINNED_MARKER_COLOUR = "#FFFFFF"
PARTS = ("torso", "head", "left_upper_arm", "left_forearm", "right_upper_arm", "right_forearm",
         "left_thigh", "left_shin", "right_thigh", "right_shin")
PARENT = {"head": "torso", "left_upper_arm": "torso", "right_upper_arm": "torso", "left_thigh": "torso",
          "right_thigh": "torso", "left_forearm": "left_upper_arm", "right_forearm": "right_upper_arm",
          "left_shin": "left_thigh", "right_shin": "right_thigh"}
# Mesh-name suffixes recognised by the official QC (vendor/qc/scenedoc.py PART_ALIASES); used for generated names.
QC_ALIAS = {"torso": "Torso", "head": "Head", "left_upper_arm": "UpperArm_L", "left_forearm": "Forearm_L",
            "right_upper_arm": "UpperArm_R", "right_forearm": "Forearm_R", "left_thigh": "Thigh_L",
            "left_shin": "Shin_L", "right_thigh": "Thigh_R", "right_shin": "Shin_R"}
QC_PART = {"torso": "躯干", "head": "头", "left_upper_arm": "左大臂", "left_forearm": "左小臂",
           "right_upper_arm": "右大臂", "right_forearm": "右小臂", "left_thigh": "左大腿", "left_shin": "左小腿",
           "right_thigh": "右大腿", "right_shin": "右小腿"}
JOINT_TOLERANCE = 1e-4      # m: a joint is "verified rigid" when it never moves more than this in its parent frame
EXPORTER_FORBIDDEN_CONSTRAINTS = "all"   # the kit's scene codec audit rejects any object constraint


def _finite(values) -> bool:
    return all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)


def build_spec(raw: dict, inspection: dict, *, model_path: str, model_sha256: str) -> dict:
    """Combine the two measurements into the spec. Raises ValidationError when the model is not the expected
    10-part block figure."""
    actors = {}
    materials = {m["name"]: m for m in inspection.get("materials") or []}
    for actor, info in sorted((raw.get("actors") or {}).items()):
        parts = info.get("parts") or {}
        missing = [p for p in PARTS if p not in parts]
        if missing:
            raise ValidationError(f"Template actor {actor} lacks parts {missing}")
        joints = info.get("joints") or {}
        if sorted(joints) != sorted(PARENT):
            raise ValidationError(f"Template actor {actor}: joints measured {sorted(joints)}")
        out_parts = {}
        for p in PARTS:
            part = parts[p]
            bb = part["local_bbox"]
            mat = materials.get(part.get("material")) or {}
            out_parts[p] = {
                "object": part["object"], "mesh": part["mesh"], "vertices": part["vertices"],
                "polygons": part["polygons"], "local_bbox": bb, "dimensions": part["dimensions"],
                "length_along_y": round(bb["max"][1] - bb["min"][1], 6),
                "pivot": "centre" if p == "head" else "proximal joint (local origin), segment along local +Y",
                "rotation_mode": part["rotation_mode"], "material": part.get("material"),
                "material_color": mat.get("diffuse_color"), "uv_layers": part.get("uv_layers"),
                "constraints": part.get("constraints") or [], "modifiers": part.get("modifiers") or [],
                "markers": part.get("markers") or [], "props": part.get("props") or {},
                "qc_mesh_suffix": QC_ALIAS[p], "qc_part": QC_PART[p]}
        out_joints = {}
        for child, j in sorted(joints.items()):
            out_joints[child] = {"parent": j["parent"], "offset_in_parent": j["offset_in_parent"],
                                 "max_deviation": j["max_deviation"], "samples": j["samples"],
                                 "verified": j["max_deviation"] <= JOINT_TOLERANCE and j["samples"] >= 2}
        # Standing height: torso pivot above the ground when both legs hang straight down (limb rest = 180° about
        # the parent's local Z, see docs/BASE_MODEL_SPEC.md). Lowest foot touches z = 0.
        feet = []
        for side in ("left", "right"):
            thigh = out_joints[f"{side}_thigh"]["offset_in_parent"]
            shin = out_joints[f"{side}_shin"]["offset_in_parent"]
            feet.append(-thigh[1] + shin[1] + out_parts[f"{side}_shin"]["local_bbox"]["max"][1])
        actors[actor] = {"parts": out_parts, "joints": out_joints, "frames_sampled": info.get("frames_sampled"),
                         "standing_torso_height": round(max(feet), 6),
                         "joints_verified": all(j["verified"] for j in out_joints.values())}
    if not actors:
        raise ValidationError("No template actor (objects with the custom property puppet_body) in the model")
    spec = {
        "schema": SPEC_SCHEMA,
        "model": {"path": model_path, "sha256": model_sha256, "blender_version": raw.get("blender_version"),
                  "scene": raw.get("scene"), "file_version": inspection.get("file_version")},
        "structure": {
            "kind": "rigid 10-part block figure (no armature, no character root in the template)",
            "part_identity": "object custom property puppet_body", "actor_identity": "object custom property WB13_ACTOR",
            "parts": list(PARTS), "kinematic_parents": PARENT,
            "axes": {"limb_direction": "+Y (local)", "front": "+Z (local)", "torso_left": "+X (local)"},
            "rest_pose": "torso: local +Y = root +Z (up), local +Z = root -Y (front); head: identity to torso; "
                         "limbs: 180 deg about the parent's local Z (hanging down, same front)",
            "qc_root_pattern": r"^P\d+_root$", "qc_mesh_suffixes": QC_ALIAS,
        },
        "actors": actors,
        "materials": {name: {"diffuse_color": m.get("diffuse_color"), "base_color": m.get("base_color")}
                      for name, m in sorted(materials.items())
                      if any(name == a["parts"][p]["material"] for a in actors.values() for p in PARTS)
                      or any(name == mk.get("material") for a in actors.values() for p in PARTS
                             for mk in a["parts"][p]["markers"])},
        "exporter": {"removed_on_build": "object constraints (kit scene_codec.audit rejects them); the head's "
                                         "SHRINKWRAP 'exact head contact' is replaced by exact joint placement",
                     "animation": "template animation is cleared; the builder keys location + rotation_quaternion"},
        "unverified": {
            "character_colours": "template materials are used unless the plan defines colours; no official palette "
                                 "was supplied",
            "markers": "head/chest front markers are copied as in the template; their dimensions and whether the "
                       "site requires them are not verified",
            "thigh_offsets": "left/right hip joints are not exactly mirrored in the template (3.5 mm in Y); "
                             "used as measured"},
    }
    spec["spec_sha256"] = spec_digest(spec)
    return spec


def srgb_hex_to_linear(code: str) -> list[float]:
    def lin(u):
        u /= 255.0
        return u / 12.92 if u <= 0.04045 else ((u + 0.055) / 1.055) ** 2.4
    return [round(lin(int(code[i:i + 2], 16)), 6) for i in (1, 3, 5)]


def template_kind(spec: dict) -> str:
    """`rigid_parts` (schema /1) or `armature_skinned` (schema /2)."""
    return (spec.get("structure") or {}).get("template_kind") or KIND_RIGID


def reference_height(spec: dict) -> float | None:
    """Figure height the spec's lengths are stored at; None for a model of fixed size (schema /1)."""
    h = (spec.get("height") or {}).get("reference_height_m")
    return float(h) if isinstance(h, (int, float)) and not isinstance(h, bool) else None


def object_frame(spec: dict) -> str:
    return (spec.get("structure") or {}).get("object_frame") or FRAME_CANONICAL


def to_object_vector(spec: dict, v) -> list:
    """A canonical-frame vector in the built object's local frame."""
    return [v[0], -v[2], v[1]] if object_frame(spec) == FRAME_Z_ALONG else list(v)


def to_object_bbox(spec: dict, box: dict) -> dict:
    """A canonical-frame bounding box in the built object's local frame."""
    if object_frame(spec) != FRAME_Z_ALONG:
        return {"min": list(box["min"]), "max": list(box["max"])}
    lo, hi = box["min"], box["max"]
    return {"min": [lo[0], -hi[2], lo[1]], "max": [hi[0], -lo[2], hi[1]]}


def character_scale(spec: dict, height_m) -> float:
    """Factor on the spec's lengths for a character of `height_m` (None = the reference height)."""
    if height_m is None:
        return 1.0
    ref = reference_height(spec)
    if ref is None:
        raise ValidationError("This base model has a fixed size; a character height cannot be set", code="fixed_size")
    return float(height_m) / ref


# ---------------------------------------------------------------- convex outline points of a part (v0.7 R4)

HULL_SCHEMA = "yb.base-model-hull/1"   # sidecar file with the outline points of a spec (the spec file stays as it is)
HULL_FREQUENCY = 3          # direction set of a reduced hull: 10 f^2 + 2 directions and the six axes (f = 3: 98)
HULL_EXACT_FREQUENCY = 16   # direction set that finds every corner of a small mesh (2562 directions, about 2 deg apart)
HULL_MAX_POINTS = 98        # a mesh with more corners than this is reduced to its support points in 98 directions
HULL_BOX_TOLERANCE = 2e-6   # m: hull_vertices against local_bbox (both are rounded to 1e-6 m)


def hull_directions(frequency: int = HULL_FREQUENCY) -> list:
    """Evenly spread unit directions: the vertices of an icosahedron whose faces are divided `frequency` times
    (10 f^2 + 2 directions), with the six axis directions always among them (they are for every even f), so that the
    support points of a mesh include the points that set its bounding box. Deterministic order."""
    if not (isinstance(frequency, int) and 1 <= frequency <= 32):
        raise ValueError("frequency must be 1..32")
    g = (1.0 + math.sqrt(5.0)) / 2.0
    v = [(0.0, s1, s2 * g) for s1 in (1.0, -1.0) for s2 in (1.0, -1.0)]
    v = v + [(c, a, b) for a, b, c in v] + [(b, c, a) for a, b, c in v]
    edge2 = min(sum((a - b) ** 2 for a, b in zip(v[0], q)) for q in v[1:])
    near = [[j for j in range(12) if j != i and sum((a - b) ** 2 for a, b in zip(v[i], v[j])) < edge2 * 1.01]
            for i in range(12)]
    faces = [(i, j, k) for i in range(12) for j in near[i] if j > i for k in near[j] if k > j and k in near[i]]
    seen, out = set(), []

    def add(p):
        n = math.sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2])
        d = (p[0] / n, p[1] / n, p[2] / n)
        key = tuple(round(x, 9) + 0.0 for x in d)
        if key not in seen:
            seen.add(key)
            out.append(d)
    for axis in ((1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, -1.0)):
        add(axis)
    for i, j, k in faces:
        for a in range(frequency + 1):
            for b in range(frequency + 1 - a):
                c = frequency - a - b
                add(tuple(a * v[i][n] + b * v[j][n] + c * v[k][n] for n in range(3)))
    return out


def support_points(points, directions) -> list:
    """The points of `points` that are the furthest one in at least one of `directions`, in the order of `points`.
    Among points equally far (a face or an edge square to the direction) the one furthest from the centre of the
    bounding box is taken, so a box gives its corners and never a point inside a face."""
    pts = [tuple(float(x) for x in p) for p in points]
    if not pts:
        return []
    centre = [(min(p[i] for p in pts) + max(p[i] for p in pts)) / 2.0 for i in range(3)]
    size = max(max(p[i] for p in pts) - min(p[i] for p in pts) for i in range(3))
    far = [sum((p[i] - centre[i]) ** 2 for i in range(3)) for p in pts]
    tie = 1e-7 * max(size, 1e-12)
    keep = set()
    for d in directions:
        dots = [p[0] * d[0] + p[1] * d[1] + p[2] * d[2] for p in pts]
        top = max(dots)
        keep.add(max((i for i, x in enumerate(dots) if x >= top - tie), key=lambda i: (far[i], -i)))
    return [pts[i] for i in sorted(keep)]


def hull_points_of(vertices, max_points: int = HULL_MAX_POINTS) -> list:
    """Points whose convex hull stands for a part's mesh in the solver's outline: every corner of a mesh with at most
    `max_points` corners (a block: 8), else the support points in the 98 directions of `hull_directions()` (the head:
    a sphere-like mesh). The points are vertices of the mesh, so their hull lies inside the mesh's hull."""
    corners = support_points(vertices, hull_directions(HULL_EXACT_FREQUENCY))
    if len(corners) <= max_points:
        return corners
    return support_points(vertices, hull_directions(HULL_FREQUENCY))


def _skinned_scale(parts: dict, joints: dict, reference_height_m: float) -> tuple:
    """(standing torso height, figure height, scale to the reference height) of a skinned measurement, model units."""
    standing_raw = max(-joints[f"{s}_thigh"]["offset_in_parent"][1] + joints[f"{s}_shin"]["offset_in_parent"][1]
                       + parts[f"{s}_shin"]["local_bbox"]["max"][1] for s in ("left", "right"))
    figure_raw = standing_raw + joints["head"]["offset_in_parent"][1] + parts["head"]["local_bbox"]["max"][1]
    return standing_raw, figure_raw, float(reference_height_m) / figure_raw


def skinned_hull(raw: dict, reference_height_m: float) -> dict | None:
    """{part: [[x, y, z], ...]}: the outline points of every part of a skinned measurement, in the frame, unit and
    rounding of the spec's `local_bbox`. None when the measurement holds no vertices (made before v0.7 R4)."""
    info = (raw.get("actors") or {}).get("actor01") or {}
    parts, joints = info.get("parts") or {}, info.get("joints") or {}
    if any(not (parts.get(p) or {}).get("local_vertices") for p in PARTS):
        return None
    k = _skinned_scale(parts, joints, reference_height_m)[2]
    return {p: [[round(x * k, 6) + 0.0 for x in v] for v in hull_points_of(parts[p]["local_vertices"])] for p in PARTS}


def build_hull_sidecar(raw: dict, spec: dict) -> dict:
    """The sidecar document (`yb.base-model-hull/1`) of a schema /2 spec: the outline points of every part, tied to
    the spec by its `spec_sha256`. The spec itself is not changed, so everything hashed from the spec file stays
    valid. Deterministic: the same measurement and spec give the same document."""
    if spec.get("schema") != SPEC_SCHEMA_SKINNED or raw.get("kind") != KIND_SKINNED:
        raise ValidationError("A hull sidecar is made for an armature-skinned model and its schema /2 spec")
    hull = skinned_hull(raw, spec["height"]["reference_height_m"])
    if hull is None:
        raise ValidationError("The measurement holds no vertices (local_vertices); measure the model again")
    doc = {"schema": HULL_SCHEMA, "spec_sha256": spec["spec_sha256"],
           "generator": {"measurement": "blender_scripts/model_spec_skinned.py (local_vertices)",
                         "function": "basemodel.build_hull_sidecar", "model_sha256": spec["model"]["sha256"],
                         "frame": "the part's canonical frame, metres at the spec's reference height, rounded to "
                                  "1e-6 m (as local_bbox)",
                         "rule": f"every corner of a mesh with at most {HULL_MAX_POINTS} corners; else the support "
                                 f"points of the mesh in {len(hull_directions())} evenly spread directions",
                         "points": {p: len(v) for p, v in hull.items()}},
           "actors": {actor: json.loads(json.dumps(hull)) for actor in sorted(spec["actors"])}}
    problems = hull_sidecar_problems(doc, spec)
    if problems:
        raise ValidationError("The hull points do not fit the spec: " + "; ".join(problems))
    return doc


def hull_sidecar_problems(doc, spec: dict) -> list[str]:
    """Why a hull sidecar cannot be used with `spec`; empty = usable."""
    if not isinstance(doc, dict) or doc.get("schema") != HULL_SCHEMA:
        return [f"not a {HULL_SCHEMA} document"]
    if not spec.get("spec_sha256") or doc.get("spec_sha256") != spec.get("spec_sha256"):
        return ["made for another spec (spec_sha256 differs)"]
    actors = doc.get("actors")
    if not isinstance(actors, dict):
        return ["no actors"]
    problems = []
    for name, a in (spec.get("actors") or {}).items():
        mine = actors.get(name)
        for p in PARTS:
            if not isinstance(mine, dict) or p not in mine:
                problems.append(f"{name}: part {p} missing")
            else:
                problems.extend(f"{name}: part {p}: {why}" for why in _hull_problems(
                    {"hull_vertices": mine[p], "local_bbox": ((a.get("parts") or {}).get(p) or {}).get("local_bbox")}))
    return problems


def build_spec_skinned(raw: dict, inspection: dict, *, model_path: str, model_sha256: str,
                       reference_height_m: float, inline_hull: bool = False) -> dict:
    """Spec (schema /2) from the measurement of an armature-skinned figure. Lengths are stored at
    `reference_height_m`; `bake_matrix` stays in model units. The outline points of the parts go into a sidecar
    (`build_hull_sidecar`), so that the spec of an unchanged model stays byte for byte what it was; `inline_hull`
    stores them in the spec instead, as `hull_vertices` per part."""
    if raw.get("kind") != KIND_SKINNED:
        raise ValidationError("Not a measurement of an armature-skinned model")
    if raw.get("problems"):
        raise ValidationError("The character model cannot be built as rigid parts: " + "; ".join(raw["problems"]),
                              code="model_unsupported", detail={"problems": raw["problems"]})
    if not (isinstance(reference_height_m, (int, float)) and MIN_HEIGHT_M <= reference_height_m <= MAX_HEIGHT_M):
        raise ValidationError(f"character height {reference_height_m!r} must be {MIN_HEIGHT_M}..{MAX_HEIGHT_M} m")
    info = (raw.get("actors") or {}).get("actor01") or {}
    parts, joints = info.get("parts") or {}, info.get("joints") or {}
    missing = [p for p in PARTS if p not in parts]
    if missing or sorted(joints) != sorted(PARENT):
        raise ValidationError(f"The model lacks parts {missing} or joints (measured {sorted(joints)})")
    # canonical standing pose: torso up, limbs straight down; lowest shin end on the ground, head top = height
    standing_raw, figure_raw, k = _skinned_scale(parts, joints, reference_height_m)
    hull = skinned_hull(raw, reference_height_m) if inline_hull else None

    def scaled(v):
        return [round(x * k, 6) + 0.0 for x in v]

    def box(b):
        return {"min": scaled(b["min"]), "max": scaled(b["max"])}
    out_parts = {}
    for p in PARTS:
        part = parts[p]
        bb = box(part["local_bbox"])
        marker = part.get("marker_faces")
        if marker:
            marker = {**marker, "local_bbox": box(marker["local_bbox"]), "area": round(marker["area"] * k * k, 6)}
        out_parts[p] = {
            "object": part["object"], "mesh": part["mesh"], "bone": part["bone"], "vertices": part["vertices"],
            "polygons": part["polygons"], "local_bbox": bb,
            "dimensions": [round(h - l, 6) for l, h in zip(bb["min"], bb["max"])],
            "length_along_y": round(bb["max"][1] - bb["min"][1], 6),
            "pivot": "centre of the head mesh" if p == "head" else "proximal joint (rest bone head), segment along local +Y",
            "rotation_mode": "QUATERNION", "material": (part.get("material_slots") or [None])[0],
            "material_slots": part.get("material_slots") or [], "material_color": None,
            "uv_layers": part.get("uv_layers"), "constraints": [], "modifiers": ["ARMATURE"], "markers": [],
            "marker_faces": marker, "bake_matrix": part["bake_matrix"], "props": {},
            "qc_mesh_suffix": QC_ALIAS[p], "qc_part": QC_PART[p]}
        if hull:
            # (v0.7 R4) points of the part's convex outline, same frame and unit as local_bbox: what the
            # reconstruction solver draws and measures instead of the eight corners of the box
            out_parts[p]["hull_vertices"] = hull[p]
    out_joints = {c: {"parent": j["parent"], "offset_in_parent": scaled(j["offset_in_parent"]), "max_deviation": 0.0,
                      "samples": 1, "verified": True,
                      "basis": "rest bone positions; the part is bound to one bone with weight 1, so it is rigid"}
                  for c, j in sorted(joints.items())}
    actor = {"parts": out_parts, "joints": out_joints, "frames_sampled": 0,
             "standing_torso_height": round(standing_raw * k, 6), "joints_verified": True}
    materials = {m["name"]: m for m in inspection.get("materials") or []}
    used = {name for p in out_parts.values() for name in p["material_slots"] if name}
    spec = {
        "schema": SPEC_SCHEMA_SKINNED,
        "model": {"path": model_path, "sha256": model_sha256, "blender_version": raw.get("blender_version"),
                  "scene": raw.get("scene"), "file_version": raw.get("file_version") or inspection.get("file_version")},
        "structure": {
            "template_kind": KIND_SKINNED,
            "kind": "armature-skinned 10-part block figure, built as 10 rigid parts (the rig is not built)",
            "part_identity": "the one deform bone each mesh is bound to (weight 1)",
            "actor_identity": "one figure in the model; actor01 and actor02 are the same shape with different "
                              "default colours, so that plans written for the old template stay valid",
            "parts": list(PARTS), "kinematic_parents": PARENT,
            "axes": {"limb_direction": "+Y (local)", "front": "+Z (local)", "torso_left": "+X (local)"},
            "object_frame": FRAME_Z_ALONG,
            "object_axes": {"segment": "+Z (object local)", "front": "-Y (object local)",
                            "from_canonical": "object (x, y, z) = canonical (x, -z, y)",
                            "why": "the official QC reads a box part's local Z as its bone direction"},
            "rest_pose": "torso: local +Y = root +Z (up), local +Z = root -Y (front); head: identity to torso; "
                         "limbs: 180 deg about the parent's local Z (hanging down, same front). This is the "
                         "builder's rest pose, not the model's modelled A-pose",
            "qc_root_pattern": r"^P\d+_root$", "qc_mesh_suffixes": QC_ALIAS,
            "rig": raw.get("rig"), "armatures": raw.get("armatures") or [], "texts": raw.get("texts") or [],
            "modelled_rest": raw.get("modelled_rest"),
        },
        "height": {"model_figure_height": round(figure_raw, 6), "reference_height_m": float(reference_height_m),
                   "reference_scale": round(k, 9),
                   "basis": "canonical standing pose: lowest shin end on the ground to the top of the head. Every "
                            "length in this spec is in metres at the reference height; bake_matrix is in model "
                            "units. A character's height_m scales the figure uniformly"},
        "actors": {"actor01": actor, "actor02": json.loads(json.dumps(actor))},
        "defaults": {"character_colors": {a: srgb_hex_to_linear(c) for a, c in SKINNED_COLOURS.items()},
                     "character_colors_srgb": dict(SKINNED_COLOURS),
                     "marker_color": srgb_hex_to_linear(SKINNED_MARKER_COLOUR), "marker_color_srgb": SKINNED_MARKER_COLOUR,
                     "roughness": 1.0,
                     "basis": "colour table of the reference package described as passed; the model's own "
                              "materials are plain grey"},
        "materials": {name: {"diffuse_color": m.get("diffuse_color"), "base_color": m.get("base_color")}
                      for name, m in sorted(materials.items()) if name in used},
        "exporter": {"removed_on_build": "the armatures, control shapes, helper empties, vertex groups, Armature "
                                         "modifiers and embedded text blocks of the model; only the ten meshes are used",
                     "animation": "the builder keys location + rotation_quaternion of every part on every frame"},
        "unverified": {
            "character_colours": "default colours come from the reference sample's table; no official palette "
                                 "was supplied",
            "markers": "the eye and chest bands are faces of the model (second material slot); whether the site "
                       "requires them, and in which colour, is not verified",
            "character_height": "the reference height is this workspace's default, not a measurement of anyone; "
                                "set height_m per character when the person's height is known",
            "rig": "the model's control rig is not delivered; whether the site requires it is not verified"},
    }
    spec["spec_sha256"] = spec_digest(spec)
    return spec


def spec_digest(spec: dict) -> str:
    body = {k: v for k, v in spec.items() if k != "spec_sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def _hull_problems(part: dict) -> list[str]:
    """`hull_vertices` of a part: at least four finite points, none outside `local_bbox`, and reaching every face of
    it (the hull stands for the same mesh the box was measured from)."""
    pts, box = part.get("hull_vertices"), part.get("local_bbox") or {}
    box = box if isinstance(box, dict) else {}
    if not (isinstance(pts, list) and len(pts) >= 4
            and all(isinstance(v, list) and len(v) == 3 and _finite(v) for v in pts)):
        return ["hull_vertices is not a list of at least four finite points"]
    lo, hi = box.get("min"), box.get("max")
    if not (isinstance(lo, list) and isinstance(hi, list) and len(lo) == 3 and len(hi) == 3 and _finite(lo + hi)):
        return ["hull_vertices without a valid local_bbox"]
    t = HULL_BOX_TOLERANCE
    if any(abs(min(v[i] for v in pts) - lo[i]) > t or abs(max(v[i] for v in pts) - hi[i]) > t for i in range(3)):
        return ["hull_vertices do not span local_bbox"]
    return []


def validate_spec(spec, *, model_sha256: str | None = None) -> list[str]:
    """Problems that make a spec unusable for building; empty = usable."""
    if not isinstance(spec, dict) or spec.get("schema") not in SPEC_SCHEMAS:
        return ["not a yb.base-model-spec/1 document"]
    problems = []
    skinned = spec["schema"] == SPEC_SCHEMA_SKINNED
    if skinned != (template_kind(spec) == KIND_SKINNED):
        problems.append("schema and structure.template_kind disagree")
    if skinned:
        h = spec.get("height") or {}
        if not (_finite([h.get("reference_height_m"), h.get("reference_scale")])
                and MIN_HEIGHT_M <= h["reference_height_m"] <= MAX_HEIGHT_M and h["reference_scale"] > 0):
            problems.append("height.reference_height_m / reference_scale missing or out of range")
    if spec.get("spec_sha256") != spec_digest(spec):
        problems.append("spec content does not match its spec_sha256 (edited after generation)")
    if model_sha256 is not None and (spec.get("model") or {}).get("sha256") != model_sha256:
        problems.append("the character model changed since the spec was made (model SHA-256 differs)")
    actors = spec.get("actors") or {}
    if not actors:
        problems.append("no template actors")
    for name, a in actors.items():
        for p in PARTS:
            if p not in (a.get("parts") or {}):
                problems.append(f"{name}: part {p} missing")
            elif skinned:
                m = a["parts"][p].get("bake_matrix")
                if not (isinstance(m, list) and len(m) == 4 and all(isinstance(r, list) and len(r) == 4 and _finite(r)
                                                                    for r in m)):
                    problems.append(f"{name}: part {p} has no valid bake_matrix")
                if "hull_vertices" in a["parts"][p]:           # (v0.7 R4) optional: a spec made before R4 has none
                    problems.extend(f"{name}: part {p}: {why}" for why in _hull_problems(a["parts"][p]))
        for child, j in (a.get("joints") or {}).items():
            if not j.get("verified"):
                problems.append(f"{name}: joint {child} is not rigid in the template (max deviation {j.get('max_deviation')})")
            if not _finite(j.get("offset_in_parent") or [None]):
                problems.append(f"{name}: joint {child} offset is not finite")
    return problems
