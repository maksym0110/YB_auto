"""(v0.7 R3) Does the official kit read a multi-shot scene the way the plan means it?

The kit's geometry check decides what a cut is from the scene itself: a change of the ACTIVE CAMERA through
camera-bound timeline markers (vendor/qc/geom.py `Scene.cut_frames`), and it reads visibility from the
hide_render / hide_viewport curves (`Scene.visibility`). A visibility switch on a cut frame is normal editing; one
anywhere else is a finding (`mid_clip_visibility`), and parts of one character that disagree are a failure
(`visibility_disagree`).

This module asks the kit's own code - unchanged, run under the kit's interpreter on the kit's own `scene.json`
export of a staging copy - for those facts and compares them with the plan's shots. It runs no QC, gives no score
and packs nothing; a pass here says only that the kit sees the cuts and the visibility where the plan puts them.
"""
from __future__ import annotations

import json
from pathlib import Path

from .errors import ToolError
from .proc import run_tool, tail

# Run under the kit's Python with the vendored qc package on sys.path. argv: vendor dir, scene.json, JSON list of
# object names whose visibility is wanted.
SHOT_CODE = (
    "import json, sys\n"
    "sys.dont_write_bytecode = True\n"
    "sys.path.insert(0, sys.argv[1])\n"
    "from pathlib import Path\n"
    "from qc import geom\n"
    "s = geom.Scene(Path(sys.argv[2]))\n"
    "def spans(v):\n"
    "    return [[int(a), int(b)] for a, b in geom._intervals(v, s.frames)]\n"
    "chars = {}\n"
    "for root, info in s.characters().items():\n"
    "    v = geom._visibility(s, info.get('parts') or {})\n"
    "    chars[root] = {'spans': {p: [[int(a), int(b)] for a, b in sp] for p, sp in v['spans'].items()},\n"
    "                   'mid_clip_switches': [{k: (int(x) if k == 'frame' else x) for k, x in m.items()}\n"
    "                                         for m in v['mid_clip_switches']],\n"
    "                   'switches_at_cut': int(v['switches_at_cut']), 'parts_disagree': bool(v['parts_disagree']),\n"
    "                   'always_visible': bool(v['always_visible'])}\n"
    "objs = {n: spans(s.visibility(n)) for n in json.loads(sys.argv[3]) if n in s.objects}\n"
    "print(json.dumps({'frame_start': int(s.frame_start), 'frame_end': int(s.frame_end),\n"
    "                  'cut_frames': {str(int(k)): v for k, v in s.cut_frames().items()},\n"
    "                  'active_camera': s.active_camera(), 'scene_camera': s.scene_camera,\n"
    "                  'markers': s.markers, 'characters': chars, 'objects': objs}, ensure_ascii=False))\n")


def kit_shot_facts(prod, scene_json: Path, names: list[str], log: Path | None = None) -> dict:
    """The kit's reading of a scene.json: cut frames, active camera per frame, markers, visibility spans."""
    from .production import last_json_line, write_log
    kit = prod.kit()
    vendor = kit.path("white-model-script-qc/scripts/vendor")
    run = run_tool([kit.python, "-c", SHOT_CODE, vendor, scene_json, json.dumps(sorted(names))], timeout=600,
                   check=False, env=kit.environment(), runner=prod.runner)
    if log is not None:
        write_log(log, run)
    data = last_json_line(run.stdout)
    if run.returncode != 0 or not isinstance(data, dict):
        raise ToolError(f"The kit's scene reader failed (exit {run.returncode}): {tail(run.stderr, 400)}")
    return data


def compare(plan: dict, facts: dict) -> dict:
    """Compare the kit's facts with a normalised plan that has `shots`. Every expectation is stated in Blender
    frames; the conversion from source frames is the plan's (`shots.blender_frame`)."""
    problems = []
    shots = plan["shots"]
    f0, f1 = plan["scene"]["frame_start"], plan["scene"]["frame_end"]
    if [facts.get("frame_start"), facts.get("frame_end")] != [f0, f1]:
        problems.append(f"the kit reads frames {facts.get('frame_start')}..{facts.get('frame_end')}, the plan has "
                        f"{f0}..{f1}")
    want_cuts = [s["frames"][0] for s in shots[1:]]
    got_cuts = sorted(int(k) for k in facts.get("cut_frames") or {})
    if got_cuts != want_cuts:
        problems.append(f"the kit finds cuts at Blender frames {got_cuts}, the plan's shots start at {want_cuts}")
    want_cam = []
    for f in range(f0, f1 + 1):
        cur = shots[0]
        for s in shots:
            if s["frames"][0] <= f:
                cur = s
        want_cam.append(cur["camera"]["name"])
    got_cam = facts.get("active_camera") or []
    wrong = [f0 + i for i, (a, b) in enumerate(zip(want_cam, got_cam)) if a != b]
    if len(got_cam) != len(want_cam) or wrong:
        problems.append(f"the kit's active camera differs from the plan on frames {wrong[:8]} "
                        f"({len(got_cam)} of {len(want_cam)} frames read)")
    want_markers = sorted((s["frames"][0], s["camera"]["name"]) for s in shots)
    got_markers = sorted((m["frame"], m["camera"]) for m in facts.get("markers") or [] if m.get("camera"))
    if got_markers != want_markers:
        problems.append(f"the kit reads camera-bound markers {got_markers}, expected {want_markers}")
    vis = {v["object"]: v for v in plan.get("visibility") or []}
    chars = facts.get("characters") or {}
    for c in plan["characters"]:
        root = c["root"]
        k = chars.get(root)
        if k is None:
            problems.append(f"the kit does not find character {root}")
            continue
        want = [list(x) for x in vis[root]["frames"]] if root in vis else [[f0, f1]]
        if k["parts_disagree"]:
            problems.append(f"{root}: the kit sees parts with different visible spans (visibility_disagree)")
        bad = {p: sp for p, sp in k["spans"].items() if sp != want}
        if bad:
            part, sp = next(iter(bad.items()))
            problems.append(f"{root}: the kit reads visible frames {sp} for {part} ({len(bad)} parts differ), the "
                            f"plan says {want}")
        if k["mid_clip_switches"]:
            problems.append(f"{root}: the kit sees visibility switches away from a cut "
                            f"{k['mid_clip_switches'][:3]} (mid_clip_visibility)")
    for name, v in vis.items():
        if v["kind"] != "environment":
            continue
        got = (facts.get("objects") or {}).get(name)
        if got != [list(x) for x in v["frames"]]:
            problems.append(f"{name}: the kit reads visible frames {got}, the plan says {v['frames']}")
    return {"ok": not problems, "problems": problems,
            "expected": {"cut_frames": want_cuts, "markers": [list(m) for m in want_markers],
                         "cameras": [[s["id"], s["frames"], s["camera"]["name"]] for s in shots]},
            "kit": {"cut_frames": facts.get("cut_frames"), "markers": facts.get("markers"),
                    "scene_camera": facts.get("scene_camera"),
                    "active_camera_runs": _runs(got_cam, f0),
                    "characters": {r: {"spans": sorted({json.dumps(sp) for sp in k["spans"].values()}),
                                       "switches_at_cut": k["switches_at_cut"],
                                       "mid_clip_switches": k["mid_clip_switches"],
                                       "parts_disagree": k["parts_disagree"]} for r, k in chars.items()},
                    "objects": facts.get("objects")},
            "method": "kit blender_ops.py export (scene.json) of a staging copy, then vendored qc.geom.Scene: "
                      "cut_frames(), active_camera(), visibility() and _visibility() under the kit's interpreter; "
                      "no QC run, no score"}


def _runs(seq: list, first: int) -> list:
    out = []
    for i, v in enumerate(seq):
        if out and out[-1][0] == v:
            out[-1][2] = first + i
        else:
            out.append([v, first + i, first + i])
    return out


def check_record(recon, *, record: str | None = None, progress=None) -> dict:
    """(v0.7 R3) An isolated inspection of a multi-shot record's scene by the kit's own reader: the record's scene
    plan is built in a new staging folder (never registered as a build), exported by the kit's blender_ops.py and
    read with the kit's `qc.geom.Scene`. Says whether the kit sees the cuts (camera-bound markers), the active camera
    of every frame and the visibility spans the plan states. No QC run, no score, nothing packed.
    Writes reconstruction/shotcheck-<record>-<stamp>/shot-check.json in the task."""
    from .errors import StateError
    from .fsutil import copy_new, make_read_only, read_json, sha256_file, stamp, unique_child, utc_now, write_json_new
    from .production import Production
    from .sceneplan import canonical, validate_plan
    from .state import add_history
    log = progress or (lambda m: None)
    scripts = Path(__file__).parent / "blender_scripts"
    task_id, state, task_dir = recon._load("reconstruct shot-check")
    path, doc = recon._record(state, task_dir, record)
    if doc.get("status") != "valid":
        raise StateError(f"Record {doc.get('id')} is not valid ({doc.get('status')})")
    plan_path = path.parent / doc["scene_plan"]["file"]
    if sha256_file(plan_path) != doc["scene_plan"]["file_sha256"]:
        raise StateError("The stored scene plan differs from its recorded fingerprint")
    spec_path, spec = recon._spec()
    plan = validate_plan(read_json(plan_path), spec=spec, task=state)
    if not plan.get("shots"):
        raise StateError(f"Record {doc['id']} has one shot: its plan has no camera markers or visibility intervals "
                         "to check", code="single_shot_record")
    prod = Production(recon.p)
    adapter = prod._blender()
    version = adapter.check_version()
    if not version["exact_match"]:
        raise ToolError(f"Blender {version['actual']} is not the required {version['expected']}")
    model = recon.cfg.paths.character_model
    if not model or not model.is_file():
        raise StateError(f"[paths] character_model is not configured or missing ({model})")
    staging = prod._staging(task_id, "shotcheck")
    tpl = staging / "input" / "character-model.blend"
    tpl.parent.mkdir()
    model_sha = sha256_file(model)
    if copy_new(model, tpl) != model_sha:
        raise StateError("The character model changed while it was copied")
    make_read_only(tpl)
    plan_copy = staging / "plan.json"
    with open(plan_copy, "x", encoding="utf-8", newline="\n") as fh:
        fh.write(canonical(plan))
    spec_copy = staging / "base-model-spec.json"
    copy_new(spec_path, spec_copy)
    blend = staging / "out" / "shotcheck.blend"
    blend.parent.mkdir()
    log("building the record's plan in staging (Blender)")
    bl = adapter.run_script(scripts / "build_scene.py", blend=tpl,
                            script_args=["--plan", plan_copy, "--spec", spec_copy, "--out", blend,
                                         "--report", staging / "build-report.json"],
                            log_path=staging / "logs" / "build-blender.log", timeout=recon.cfg.build.timeout_s)
    if bl.returncode != 0 or not blend.is_file():
        failed = prod._fail_staging(staging)
        raise ToolError(f"Shot-check build failed (exit {bl.returncode}); see {failed or staging}")
    blend_sha = sha256_file(blend)
    kit = prod.kit()
    scene_json = staging / "kit" / "scene.json"
    scene_json.parent.mkdir()
    log("exporting the scene with the kit's blender_ops.py and reading it with the kit's scene reader")
    run = run_tool(prod.kit_ops_command(blend, "export", scene_json), timeout=recon.cfg.build.timeout_s, check=False,
                   env=kit.environment(), runner=prod.runner)
    (staging / "logs" / "kit-export.log").write_text(
        f"exit {run.returncode}\n--- stdout ---\n{tail(run.stdout, 4000)}\n--- stderr ---\n{tail(run.stderr, 4000)}",
        encoding="utf-8")
    if run.returncode != 0 or not scene_json.is_file():
        raise ToolError(f"The kit's export failed (exit {run.returncode}); see {staging / 'logs' / 'kit-export.log'}")
    names = [v["object"] for v in plan.get("visibility") or [] if v["kind"] == "environment"]
    facts = kit_shot_facts(prod, scene_json, names, staging / "logs" / "kit-shots.log")
    res = compare(plan, facts)
    folder = unique_child(task_dir / "reconstruction", f"shotcheck-{doc['id']}-{stamp()}")
    folder.mkdir()
    out = {"schema": "yb.shot-check/1", "created_at": utc_now(), "task_id": task_id, "record": doc["id"],
           "kind": "the kit's own reading of the scene's cuts, cameras and visibility; not a QC run, no score",
           "ok": res["ok"], "problems": res["problems"], "expected": res["expected"], "kit": res["kit"],
           "method": res["method"],
           "frame_conversion": {"frame_start": plan["scene"]["frame_start"],
                                "rule": "Blender frame = frame_start + source frame index",
                                "shots": [{"id": s["id"], "source_frames": s["source_frames"], "frames": s["frames"],
                                           "camera": s["camera"]["name"]} for s in plan["shots"]]},
           "visibility": plan.get("visibility"),
           "inputs": {"record_sha256": sha256_file(path), "scene_plan_sha256": doc["scene_plan"]["file_sha256"],
                      "character_model_sha256": model_sha, "blend_sha256": blend_sha,
                      "blend_unchanged_by_the_kit": sha256_file(blend) == blend_sha,
                      "scene_json_sha256": sha256_file(scene_json), "blender_version": version["actual"],
                      "kit_python": str(kit.python)},
           "staging": str(staging)}
    write_json_new(folder / "shot-check.json", out)
    write_json_new(folder / "kit-facts.json", facts)
    with recon.store.lock():
        st = recon._load("reconstruct shot-check")[1]
        add_history(st, "reconstruction_shot_checked", id=doc["id"], ok=res["ok"],
                    folder=folder.relative_to(task_dir).as_posix())
        recon.store.save(st)
    return {"folder": folder, "document": out}
