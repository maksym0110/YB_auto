"""Reconstruction result -> `yb.scene-plan/1` (v0.5) for the v0.3 builder.

- every solved source frame becomes a key on Blender frame `frame_start + index` (LINEAR; the builder bakes every
  frame, so the plan reproduces the solved poses exactly on those frames - verified by kinematics vs Blender);
- characters: root = P<NN>_root from the constraints mapping, root location (x, y, floor z), rotation (0, 0, yaw),
  every part's XYZ rotation, torso location (0, 0, pelvis height); template actor from the mapping;
- camera: rotation_deg + location + lens; keys per frame when the camera moves;
- environment: only what the constraints provide (a floor box when `floor.build` is true, user objects). Nothing is
  invented: no floor or furniture appears in the plan unless the constraints contain it;
- annotations: experimental status, mapping status and every assumption, so the build manifest carries them.
"""
from __future__ import annotations

from pathlib import Path

from . import posefit as PF
from .basemodel import PARTS
from .sceneplan import validate_plan

PLAN_LIGHT = {"name": "Recon_Sun", "type": "SUN", "energy": 3.0, "rotation_deg": [40.0, 0.0, 30.0]}


def _r(v, n=5):
    return [round(float(a), n) for a in v]


def build_plan(result: dict, constraints: dict, observations: dict, *, frame_start: int = 1,
               assumptions: list | None = None, record_id: str | None = None) -> dict:
    src = observations["source"]
    fps = f"{src['fps']['num']}/{src['fps']['den']}"
    floor = result["floor_z"]
    chars = []
    for ch in result["characters"]:
        root_keys, part_keys = [], {p: [] for p in PARTS}
        prev_yaw = None
        for f in result["frames"]:
            x = ch["_x"][f]
            yaw = x[2]
            if prev_yaw is not None:                      # keep yaw continuous (no 360-degree jumps between keys)
                while yaw - prev_yaw > 180:
                    yaw -= 360
                while yaw - prev_yaw < -180:
                    yaw += 360
            prev_yaw = yaw
            bf = frame_start + f
            root_keys.append({"frame": bf, "location": _r([x[0], x[1], floor]), "rotation_deg": _r([0.0, 0.0, yaw], 4)})
            _, _, pr, tl = PF.to_pose(x, floor)
            for p in PARTS:
                k = {"frame": bf, "rotation_deg": _r(pr[p], 4)}
                if p == "torso":
                    k["location"] = _r(tl)
                part_keys[p].append(k)
        chars.append({"root": ch["character"], "template_actor": ch["template_actor"], "interpolation": "LINEAR",
                      **({"height_m": ch["height_m"]} if ch.get("height_m") is not None else {}),
                      "label": f"{ch['track_id']} ({ch['mapping_status']} mapping)"[:200],
                      "root_keys": root_keys, "part_keys": part_keys})
    cams = result["camera"]["per_frame"]
    first = cams[0]
    moving = any(c["rotation_deg"] != first["rotation_deg"] or c["location"] != first["location"]
                 or c["lens"] != first["lens"] for c in cams)
    camera = {"name": "Recon_Camera", "lens": round(first["lens"], 4),
              "sensor_width": constraints["camera"]["sensor_width"]["value"],
              "sensor_fit": constraints["camera"].get("sensor_fit", "AUTO"),
              "location": _r(first["location"]), "rotation_deg": _r(first["rotation_deg"], 4)}
    if moving:
        camera["interpolation"] = "LINEAR"
        camera["keys"] = [{"frame": frame_start + c["frame"], "location": _r(c["location"]),
                           "rotation_deg": _r(c["rotation_deg"], 4), "lens": round(c["lens"], 4)} for c in cams]
    env = []
    if constraints.get("floor") and constraints["floor"].get("build"):
        env.append({"name": "Recon_Floor", "type": "box", "kind": "floor", "size": [12.0, 12.0, 0.1],
                    "location": [0.0, 2.0, round(floor - 0.05, 5)],
                    "label": f"floor z={floor} ({constraints['floor']['z']['status']})"})
    for e in constraints.get("environment") or []:
        obj = dict(e["object"])
        obj.setdefault("label", f"{e['status']}{' ' + e['note'] if e.get('note') else ''}"[:200])
        env.append(obj)
    notes = [{"frame": frame_start, "label": "v0.5 reconstruction (experimental candidate)"
              if constraints["experimental"] else "v0.5 reconstruction",
              "note": (f"record {record_id}; " if record_id else "") +
                      "track->character mappings: " + ", ".join(f"{s['track_id']}->{s['character']} "
                                                                f"{s['mapping_status']}"
                                                                for s in constraints["tracks"]["selected"])}]
    cal = constraints["camera"].get("calibration")
    if cal:
        # (v0.7 R5) where the camera comes from: the calibration record and what of it was applied
        notes.append({"frame": frame_start, "label": f"camera: calibration shot {cal['shot']} "
                                                     f"({cal.get('hypothesis') or 'calibrated'})"[:200],
                      # compact (scene-plan notes hold 200 characters); the full path and SHA-256 are in the record
                      "note": (f"{Path(str(cal['file'])).parent.name} sha256 {str(cal['sha256'])[:16]}; motion "
                               f"{cal.get('motion_model')}; applied: "
                               + (", ".join(k for k, v in (cal.get("applied") or {}).items() if v) or "none"))[:200]})
    for a in (assumptions or [])[:40]:
        notes.append({"frame": frame_start, "label": f"assumption: {a['where']}"[:200],
                      "note": f"{a['value']!r} ({a['status']}){': ' + str(a['note']) if a.get('note') else ''}"[:200]})
    return {"schema": "yb.scene-plan/1", "task_id": observations["task_id"],
            "description": "Generated by the v0.5 reconstruction engine from v0.4 observations and constraints. "
                           "Candidate only: not visually accepted, not QC-checked.",
            "source": {"sha256": src["sha256"], "fps": fps, "frame_count": src["frame_count"],
                       "width": src["width"], "height": src["height"]},
            "scene": {"name": "Recon_Scene", "frame_start": frame_start},
            "characters": chars, "environment": env, "camera": camera, "lights": [dict(PLAN_LIGHT)],
            "annotations": notes}


def merge_shot_plans(parts: list, *, frame_start: int = 1, record_id: str | None = None) -> dict:
    """(v0.7 R3) [(segment, plan built by `build_plan` from that segment only)] -> one plan with `shots`.
    Nothing is recomputed or blended: every character keeps the keys of its own shot, every shot keeps its own
    camera (renamed Recon_Camera_<id>). The floor box a shot builds is named per shot; an environment object
    with the same name in two shots must be the same object."""
    from .errors import ValidationError
    from .shots import blender_frame
    first = parts[0][1]
    chars, env, shots, notes, seen = [], [], [], [], {}
    for seg, plan in parts:
        sid = seg["id"]
        cam = dict(plan["camera"])
        cam["name"] = f"Recon_Camera_{sid}"
        names = []
        for e in plan.get("environment") or []:
            e = dict(e)
            if e["name"] == "Recon_Floor":
                e["name"] = f"Recon_Floor_{sid}"
            if e["name"] in seen:
                if seen[e["name"]] != e:
                    raise ValidationError(f"environment object {e['name']!r} is defined differently in two shots; "
                                          "give it one definition or two names", code="invalid_constraints")
            else:
                seen[e["name"]] = e
                env.append(e)
            names.append(e["name"])
        chars += plan["characters"]
        shots.append({"id": sid, "source_frames": [seg["first_frame"], seg["last_frame"]], "camera": cam,
                      "characters": [c["root"] for c in plan["characters"]], "environment": names,
                      "label": f"shot {sid}: source frames {seg['first_frame']}..{seg['last_frame']} "
                               f"({seg.get('starts_at', '')})"[:200]})
        at = blender_frame(seg["first_frame"], frame_start)
        for n in plan.get("annotations") or []:
            notes.append({**n, "frame": at, "label": f"[{sid}] {n['label']}"[:200]})
    return {"schema": first["schema"], "task_id": first["task_id"],
            "description": f"Generated by the reconstruction engine, {len(parts)} shots, each solved from its own "
                           "segment of the observations. Candidate only: not visually accepted, not QC-checked.",
            "source": first["source"], "scene": first["scene"], "characters": chars, "environment": env,
            "shots": shots, "lights": first["lights"], "annotations": notes[:400]}


def check_plan(plan: dict, *, spec: dict | None = None, task: dict | None = None) -> dict:
    """validate_plan (raises ValidationError with every problem) and return the normalised plan."""
    return validate_plan(plan, spec=spec, task=task)
