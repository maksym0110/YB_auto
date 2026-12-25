"""(v0.8 R4B) `yb inspect PLAN --render SCENE.blend`: does the saved Blender scene show what the inspected plan says, and what the source shows?

Everything else in the inspection is geometry computed from the plan. This stage opens the saved scene (read-only, on a few frames) and compares
    transforms    corners of every body part, camera, lens, scale                                       plan against Blender
    presence      people and furniture of the shot that are missing, hidden in the render, or left over from another shot
    picture       which body part each grid point shows, and its depth                                   Blender against plan, Blender against the source's masks
    final picture the colour at the points of each person: is the person really in the rendered image?
Never a whole video. Stdlib only; the Blender side is blender_scripts/render_check.py."""
from __future__ import annotations

import colorsys
import dataclasses
import math
from pathlib import Path

from . import kinematics as K
from . import projection as P
from .basemodel import PARTS
from .errors import ToolError, ValidationError
from .fsutil import read_json

SCRIPT = Path(__file__).resolve().parent / "blender_scripts" / "render_check.py"
LIMITS = {"corner_m": 0.005, "corner_block_m": 0.02, "camera_px": 2.0, "scale": 0.001, "agree": 0.85, "cells": 12, "hue_deg": 30.0, "mask_drop": 0.10}
FRAMES, PICTURES = 14, 8


def choose(doc: dict, plan: dict, limit: int = FRAMES) -> dict:
    """{source frame: [why]}: worst frames of blocking findings, of every question, both sides of each cut, contacts, covered people, an ordinary
    frame of each shot. The first `limit` in this order."""
    start, out = doc["frame_start"], {}
    n = doc["frames"]
    put = lambda f, why: out.setdefault(f, []).append(why) if 0 <= f < n else None
    rows = doc["findings"]
    for s in plan["shots"]:
        a, b = s["frames"][0] - start, s["frames"][1] - start
        put(a, f"first frame of shot {s['id']}")
        if b > a:
            put(b, f"last frame of shot {s['id']}")
            put((a + b) // 2, f"middle of shot {s['id']}")
    for sev in ("blocking", "review"):
        for d in doc.get("decisions") or []:
            if d["severity"] == sev:
                put(d["worst_frame"], f"{sev}: {d['character']} {d['topic']}")
    for c in doc.get("contacts") or []:
        if c.get("status") in ("confirmed", "assumed") or c.get("confirmed"):
            for f, why in ((c["frames"][0], "start of a contact"), (sum(c["frames"]) // 2, "contact"), (c["frames"][1] + 2, "release of a contact")):
                put(f, why)
    for r in rows:
        if r["detector"] in ("occlusion", "part_visibility", "depth_order") and r["severity"] != "info":
            put(r["worst_frame"], f"{r['detector'].replace('_', ' ')} {r['character']}")
    return dict(sorted(list(out.items())[:limit]))


def _hue(rgb):
    h, s, _ = colorsys.rgb_to_hsv(*(max(0.0, min(1.0, v)) for v in rgb))
    return h * 360.0, s


def compare(plan: dict, spec: dict, scene: dict, start: int, observed: dict | None = None) -> dict:
    """plan: validated and in one-shot form. scene: scene.json of the Blender side. observed: {person: {source frame: cells of the mask}}."""
    from . import occlusion as OC
    from .visualcheck import CELL
    L, rows, bad = LIMITS, [], []
    raster = P.plan_raster(plan)
    chars = {c["root"]: c for c in plan["characters"]}
    objects, cell = set(scene["objects"]), scene["cell"]
    if [raster.width, raster.height] != scene["size"]:
        bad.append({"what": "picture size", "severity": "blocking", "frame": None, "text": f"the scene renders {scene['size']}, the plan says {[raster.width, raster.height]}"})
    if scene["range"] != [plan["scene"]["frame_start"], plan["scene"]["frame_end"]]:
        bad.append({"what": "frame range", "severity": "blocking", "frame": None, "text": f"the scene has frames {scene['range']}"})
    group = {e["name"]: e for e in plan.get("environment") or []}
    solid = [n for n, e in group.items() if e.get("type") != "empty"]
    gone = [n for n in solid if n not in objects]
    if gone:
        bad.append({"what": "missing furniture", "severity": "review", "frame": None, "text": f"{len(gone)} objects of the plan are not in the scene: {', '.join(gone[:5])}"})
    who = lambda i: scene["parts"].get(scene["names"][i]) if i >= 0 else None
    gw, gh = len(range(cell // 2, raster.width, cell)), len(range(cell // 2, raster.height, cell))
    for fr in scene["frames"]:
        f, src = fr["frame"], fr["frame"] - start
        shot = next(s for s in plan["shots"] if s["frames"][0] <= f <= s["frames"][1])
        here = shot.get("characters") or []
        cam, c = P.plan_camera(plan, f), fr["camera"]
        row = {"source_frame": src, "shot": shot["id"], "people": {}}
        note = lambda what, sev, text, person=None, part=None: bad.append({"what": what, "severity": sev, "frame": src, "character": person, "part": part, "text": text})
        if not c:
            note("camera", "blocking", "the scene has no active camera")
            rows.append(row)
            continue
        inv, k = K.inverse(P.camera_transform(cam)), P.intrinsics(cam, raster)
        cr = [v for r in c["rotation"] for v in r]
        fit = P.intrinsics(dataclasses.replace(cam, lens=c["lens"], sensor_width=c["sensor_width"]), raster)
        away = 0.0
        for r in here:
            w = K.character_pose(chars[r], f, m := K.model_for(spec, chars[r]))
            for part in PARTS:
                lo, hi = m.bbox[part]
                q = K.apply(w[part], [(i + j) / 2 for i, j in zip(lo, hi)])
                u = P.project_camera_space(K.apply(inv, q), k)
                v = P.project_camera_space(K.apply(K.inverse((tuple(cr), tuple(c["location"]))), q), fit)
                if u and v:
                    away = max(away, math.dist(u[:2], v[:2]))
        row["camera"] = {"name": c["name"], "picture_shift_px": round(away, 2), "lens": round(c["lens"], 3)}
        if away > L["camera_px"] or c["type"] != "PERSP" or any(abs(v) > 1e-6 for v in c["shift"]):
            note("camera", "blocking", f"the camera {c['name']} moves the picture by {away:.1f} px against the plan")
        for r in here:
            got, w, m = fr["parts"].get(r) or {}, K.character_pose(chars[r], f, K.model_for(spec, chars[r])), K.model_for(spec, chars[r])
            lost = [p for p in PARTS if p not in got]
            hid = [p for p in PARTS if p in got and got[p]["hide_render"]]
            if lost or hid:
                note("missing person" if len(lost) + len(hid) == len(PARTS) else "missing part", "blocking", f"{', '.join(lost + hid)}: {'not in the scene' if lost else 'hidden in the render'}", r, (lost + hid)[0])
            far, wide = {}, 0.0
            for p in got:
                lo, hi = m.bbox[p]
                want = [K.apply(w[p], (x, y, z)) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
                far[p] = max(min(math.dist(a, b) for b in want) for a in got[p]["corners"])
                wide = max(wide, max(abs(s - 1.0) for s in got[p]["scale"]))
            worst = max(far, key=far.get) if far else None
            row["people"][r] = {"largest_corner_error_mm": round(1000 * far[worst], 2) if worst else None, "scale_error": round(wide, 5)}
            if worst and far[worst] > L["corner_m"]:
                note("wrong place", "blocking" if far[worst] > L["corner_block_m"] else "review", f"{worst} lies {100 * far[worst]:.1f} cm from the plan", r, worst)
            if wide > L["scale"]:
                note("wrong size", "blocking", f"a part is scaled by {1 + wide:.3f}", r)
        for r, got in fr["parts"].items():
            if r not in here and any(not p["hide_render"] for p in got.values()):
                note("extra person", "blocking", f"{r} belongs to another shot and is visible", r)
        mine = set(shot.get("environment") or [])
        parent = {n: group[n].get("parent") for n in group}
        top = lambda n: next((g for g in iter(_up(parent, n)) if g in mine), None)
        listed = [n for n in solid if not mine or n in mine or top(n)]
        hid = [n for n in listed if n in fr["hidden"]]
        extra = [n for n in solid if mine and n not in listed and n in objects and n not in fr["hidden"]]
        if hid:
            note("hidden furniture", "review", f"{len(hid)} objects of this shot are hidden in the render: {', '.join(hid[:4])}")
        if extra:
            note("furniture of another shot", "review", f"{', '.join(extra[:4])} visible")
        # what each grid point shows: Blender against the plan, and against the source's masks
        sc = OC.Scene(plan, spec, f)
        seen = {}                                                     # person -> {(row, column): part} in Blender
        for i, n in enumerate(fr["ids"]):
            q = who(n)
            if q:
                seen.setdefault(q[0], {})[(i // gw, i % gw)] = q[1]
        want = {}
        rect = [sc.character_rect(r) for r in here]
        rect = [q for q in rect if q]
        if rect:
            c0, c1 = max(0, int(min(q[0] for q in rect) // cell) - 1), min(gw - 1, int(max(q[2] for q in rect) // cell) + 1)
            r0, r1 = max(0, int(min(q[1] for q in rect) // cell) - 1), min(gh - 1, int(max(q[3] for q in rect) // cell) + 1)
            for gr in range(r0, r1 + 1):
                for gc in range(c0, c1 + 1):
                    hit = sc.cast(gc * cell + cell // 2, gr * cell + cell // 2)
                    if hit and hit[0][1] == "character":
                        r, p = hit[0][2].split(":")
                        want.setdefault(r, {})[(gr, gc)] = p
        for r in here:
            a, b = seen.get(r) or {}, want.get(r) or {}
            both = set(a) & set(b)
            out = row["people"][r]
            out["seen_cells"], out["plan_cells"] = len(a), len(b)
            out["person_agreement"] = round(len(both) / max(1, len(set(a) | set(b))), 3)
            out["part_agreement"] = round(sum(a[q] == b[q] for q in both) / max(1, len(both)), 3)
            z = sorted(fr["depth"][q[0] * gw + q[1]] for q in a)
            out["depth_m"] = [round(z[0], 2), round(z[len(z) // 2], 2), round(z[-1], 2)] if z else None
            if len(b) >= L["cells"] and out["person_agreement"] < L["agree"]:
                note("other picture", "blocking" if not a else "review", f"only {100 * out['person_agreement']:.0f} % of this person's picture is where the plan has it", r)
            if z and z[0] < c["clip"][0] * 1.05:
                note("cut by the camera", "review", "a part lies in front of the camera's near limit", r)
            mask = set(map(tuple, ((observed or {}).get(r) or {}).get(src) or ())) if cell == CELL else set()
            if mask:
                others = {q for o, per in (observed or {}).items() if o != r for q in map(tuple, per.get(src) or ())}
                iou = lambda s: round(len(set(s) & mask) / max(1, len(set(s) | mask)), 3)
                out["source_iou_render"], out["source_iou_plan"] = iou(a), iou(b)
                out["covers_other_people"] = len((set(a) & others) - mask)
                if out["source_iou_render"] < out["source_iou_plan"] - L["mask_drop"]:
                    note("fits the source worse than the plan", "review", f"overlap with the source {out['source_iou_render']} in Blender, {out['source_iou_plan']} from the plan", r)
            if fr.get("rgb") and len(a) >= L["cells"]:
                _colour(plan, chars[r], r, a, fr["rgb"], gw, out, note)
        rows.append(row)
    ok = not any(b["severity"] == "blocking" for b in bad)
    return {"frames": rows, "problems": bad, "status": "failed" if not ok else "review" if bad else "agrees", "blender": scene["blender"], "engine": scene["engine"], "seconds": scene["seconds"], "limits": LIMITS,
            "note": "the saved Blender scene on these frames only; nothing was measured on the frames between them"}


def _up(parent, n):
    seen = set()
    while n and n not in seen:
        seen.add(n)
        yield n
        n = parent.get(n)


def _colour(plan, ch, root, cells, rgb, gw, out, note):
    """Share of the person's points whose rendered colour has the hue of the person's material (its white bands left out)."""
    m = (plan.get("materials") or {}).get(ch.get("material")) or {}
    if not m.get("color"):
        return
    hue, sat = _hue(m["color"][:3])
    if sat < 0.25:
        return
    n = ok = 0
    for r, c in cells:
        v = rgb[r * gw + c]
        h, s = _hue([q / 255.0 for q in v])
        if s < 0.15 and max(v) > 60:
            continue                                                  # a white band, or an edge
        n += 1
        ok += abs((h - hue + 180.0) % 360.0 - 180.0) <= LIMITS["hue_deg"]
    out["final_picture_share"] = round(ok / n, 3) if n else 0.0
    if not n or ok < 0.7 * n:
        note("not in the final picture", "blocking" if ok < 0.3 * max(1, n) else "review", f"the rendered picture has this person's colour on {100 * ok / max(1, n):.0f} % of the points where the person should be", root)


def run(cfg, doc: dict, g: dict, blend, folder, *, cells=None, limit: int = FRAMES, pictures: int = PICTURES) -> dict:
    """Runs Blender once on the chosen frames and writes the result into `doc` (attach). folder: new; keeps scene.json and the final pictures."""
    from .blender import BlenderAdapter
    from .sceneplan import one_shot
    from .visualinspect import RASTER_CELL
    blend, folder = Path(blend), Path(folder)
    if not blend.is_file():
        raise ValidationError(f"No such scene: {blend}")
    if folder.exists():
        raise ValidationError(f"{folder} exists; nothing is overwritten", code="exists")
    folder.parent.mkdir(parents=True, exist_ok=True)
    plan, start = one_shot(g["plan"]), doc["frame_start"]
    why = choose(doc, plan, limit)
    first = sorted(why, key=lambda f: (not any(w.startswith("blocking") for w in why[f]), not any(w.startswith("review") for w in why[f]), f))[:pictures]
    b = cfg.blender
    ad = BlenderAdapter(cfg.resolve_tool("blender"), timeout_s=min(b.timeout_s, 900), factory_startup=True, disable_autoexec=True, expected_version=b.expected_version)
    r = ad.run_script(SCRIPT, blend=blend, script_args=["--out", str(folder), "--frames", ",".join(str(f + start) for f in sorted(why)), "--render", ",".join(str(f + start) for f in sorted(first)), "--cell", str(RASTER_CELL)])
    if not (folder / "scene.json").is_file():
        raise ToolError(f"Blender wrote no result: {r.stdout_tail[-400:]}")
    observed = {}
    if cells:
        for q in plan["shots"]:
            for root in q.get("characters") or []:
                tid = g["mapping"].get(root)
                if tid:
                    observed[root] = cells(tid, [f for f in why if q["frames"][0] <= f + start <= q["frames"][1]], RASTER_CELL)
    res = compare(plan, g["spec"], read_json(folder / "scene.json"), start, observed)
    res["scene"], res["chosen"], res["blender_seconds"] = str(blend), {str(f): w for f, w in why.items()}, round(r.duration_s, 1)
    res["pictures"] = {str(f): str(folder / f"final_{f + start:04d}.png") for f in first if (folder / f"final_{f + start:04d}.png").is_file()}
    attach(doc, res)
    return res


def attach(doc: dict, res: dict) -> None:
    """Problems of the scene become findings of the inspection; the status is made again from all of them."""
    from .visualinspect import conclude
    n, seen = 0, {}
    for b in res["problems"]:
        key = (b["what"], b.get("character"), b.get("part"), b["severity"])
        f = b["frame"] if b["frame"] is not None else 0
        if key in seen:                                                # the same problem on another frame: one finding
            q = seen[key]
            q["source_frames"] = [min(q["source_frames"][0], f), max(q["source_frames"][1], f)]
            q["evidence"]["frames_checked"] += 1
            continue
        n += 1
        shot = next((r["shot"] for r in res["frames"] if r["source_frame"] == b["frame"]), None)
        seen[key] = {"id": f"R{n:03d}", "category": "render", "detector": "render_mismatch", "character": b.get("character"), "shot": shot, "part": b.get("part"), "source_frames": [f, f], "worst_frame": f, "severity": b["severity"],
                     "confidence": "measured in Blender", "evidence": {"what": b["what"], "note": b["text"], "frames_checked": 1}, "threshold": LIMITS, "suggested_action": "build the scene again from this plan", "auto_correction": "none",
                     "picture": None}
    doc["findings"] += list(seen.values())
    doc["render_validation"] = res
    doc["kind"] = "geometry of the plan, and the saved Blender scene on the frames of render_validation"
    conclude(doc)

