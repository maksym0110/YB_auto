"""Command line: yb <command> [options]. Run `yb --help` or see docs/PIPELINE_CLI.md."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__, isolation
from .config import load_config
from .errors import ConfirmationRequired, NotImplementedInVersion, PipelineError, StateError, ValidationError
from .builder import Builder
from .production import Production
from .provenance import chain_summary
from .vision import Vision
from .reconstruct import Reconstruction
from .stages import FUTURE_BY_NAME, FUTURE_COMMANDS
from .workspace import Pipeline

NOT_RECORDED = (ConfirmationRequired, NotImplementedInVersion)


def _frames(text: str) -> list[int]:
    try:
        return [int(x) for x in text.replace(" ", "").split(",") if x != ""]
    except ValueError:
        raise argparse.ArgumentTypeError("use comma-separated frame numbers, e.g. 0,24,48") from None


def _range(text: str) -> list[int]:
    try:
        a, _, b = text.replace(" ", "").partition("-")
        return [int(a), int(b or a)]
    except ValueError:
        raise argparse.ArgumentTypeError("use FIRST-LAST source frames, e.g. 40-72") from None


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="yb", description=f"YB white-model pipeline {__version__}")
    p.add_argument("--config", help="configuration file (default: $YB_PIPELINE_CONFIG or pipeline/pipeline.toml)")
    p.add_argument("--version", action="version", version=f"yb {__version__}")
    sub = p.add_subparsers(dest="command", required=True, metavar="COMMAND")

    from . import wfcli                                       # (v1.0) yb run, yb set
    wfcli.add_parsers(sub)

    s = sub.add_parser("init", help="start the active task from a task ZIP")
    s.add_argument("zip", help="task ZIP downloaded from the workbench")
    s.add_argument("--task-id", help="task ID, when it cannot be read from the ZIP (must agree with it)")

    s = sub.add_parser("status", help="show the active task")
    s.add_argument("--json", action="store_true", help="print the full state as JSON")

    s = sub.add_parser("isolation", help="show which folders this configuration writes to and whether it is an "
                                         "isolated benchmark workspace (v0.8 R3A; exit code 0 = isolated)")
    s.add_argument("--json", action="store_true")

    s = sub.add_parser("analyze", help="read the source video's metadata with ffprobe")
    s.add_argument("--no-count-frames", action="store_true", help="use the container frame count (faster)")
    s.add_argument("--no-black-bars", action="store_true", help="skip black-bar detection")
    s.add_argument("--json", action="store_true")

    s = sub.add_parser("extract", help="extract reference frames from the source video")
    s.add_argument("--mode", choices=("every_n", "count", "list"))
    s.add_argument("--every", type=int, dest="every_n", metavar="N", help="every_n: one frame every N frames")
    s.add_argument("--count", type=int, metavar="N", help="count: N evenly spaced frames")
    s.add_argument("--frames", type=_frames, metavar="LIST", help="list: 0-based frame numbers, e.g. 0,24,48")
    s.add_argument("--format", choices=("png", "jpg"), dest="fmt")
    s.add_argument("--width", type=int, help="scale to this width (0 = source width)")
    s.add_argument("--name", help="run folder name (default: <mode>-<timestamp>)")

    s = sub.add_parser("archive", help="move the active task to the archive (asks for confirmation)")
    s.add_argument("--confirm", metavar="TASK_ID", help="the active task's ID, to confirm")
    s.add_argument("--allow-incomplete", action="store_true",
                   help="archive although QC, review or packaging are not finished")

    s = sub.add_parser("restore", help="bring an archived task back for rework")
    s.add_argument("task_id")
    s.add_argument("--entry", help="archive entry (timestamp folder); default: the latest")

    s = sub.add_parser("doctor", help="check tools, packing kit and folders")
    s.add_argument("--json", action="store_true")
    s.add_argument("--skip-kit-doctor", action="store_true", help="do not run the packing kit's own doctor")

    s = sub.add_parser("env", help="print the isolated kit environment (for activate-kit-env.ps1 / .cmd)")
    s.add_argument("--format", choices=("powershell", "cmd", "json"), default="json", dest="fmt")

    s = sub.add_parser("scene", help="working scene: import, inspect, base-model spec, scene plans")
    ss = s.add_subparsers(dest="scene_cmd", required=True, metavar="ACTION")
    x = ss.add_parser("import", help="copy a .blend into the task as the working scene and inspect it")
    x.add_argument("blend")
    x.add_argument("--note")
    x.add_argument("--json", action="store_true")
    x = ss.add_parser("inspect", help="read-only deep inspection of a .blend (runs on a staged copy)")
    x.add_argument("blend")
    x.add_argument("--out", help="write the inspection JSON here (must not exist)")
    x.add_argument("--frames", type=_frames, metavar="LIST", help="also sample character world matrices on frames")
    x.add_argument("--json", action="store_true", help="print the full inspection")
    x = ss.add_parser("model-spec", help="measure [paths] character_model and write the base-model spec")
    x.add_argument("--out", help="spec path (default: [build] base_model_spec; must not exist)")
    x.add_argument("--hull-out", help="(v0.7 R4) also write the outline points of the parts to this sidecar file "
                                      "(yb.base-model-hull/1; must not exist)")
    x = ss.add_parser("validate-plan", help="validate a scene plan (yb.scene-plan/1) against the spec and task")
    x.add_argument("plan")
    x.add_argument("--no-task", action="store_true", help="do not compare with the active task's source")
    x.add_argument("--json", action="store_true", help="print the normalised plan")
    x = ss.add_parser("export-plan", help="write the scene plan the current build was made from")
    x.add_argument("--out", required=True)

    s = sub.add_parser("build", help="build the working scene from a scene plan (v0.3) and register it")
    s.add_argument("plan", help="scene plan JSON (yb.scene-plan/1)")
    s.add_argument("--note")
    s.add_argument("--json", action="store_true")

    s = sub.add_parser("appearance", help="(v0.7 R7) role colours, white bands, flat materials and render profile")
    as_ = s.add_subparsers(dest="appearance_cmd", required=True, metavar="ACTION")
    x = as_.add_parser("apply", help="write a NEW scene plan that uses the appearance profile (the input is not changed)")
    x.add_argument("plan", help="scene plan JSON (yb.scene-plan/1), e.g. a record's scene_plan.json")
    x.add_argument("--out", required=True, help="new plan file (must not exist)")
    x.add_argument("--profile", help="appearance profile (default: [build] appearance_profile)")
    x.add_argument("--role", action="append", default=[], metavar="ROOT=ROLE",
                   help="give a character its role (protagonist, second, ...); repeatable. Others are ranked "
                        "provisionally by visible frames")
    x.add_argument("--json", action="store_true")
    x = as_.add_parser("show", help="show the appearance profile: roles, colours, materials, render settings")
    x.add_argument("--profile")
    x.add_argument("--json", action="store_true")

    s = sub.add_parser("environment", help="(v0.7 R9) environment macros: place an inventory through a plan's "
                                           "cameras, merge it into a plan, check a plan's environment")
    es = s.add_subparsers(dest="environment_cmd", required=True, metavar="ACTION")
    x = es.add_parser("place", help="place an environment inventory through a scene plan's cameras -> NEW file")
    x.add_argument("inventory", help="environment inventory JSON (yb.environment-inventory/1)")
    x.add_argument("--plan", required=True, help="scene plan whose cameras the picks are made through")
    x.add_argument("--out", required=True, help="new environment file (yb.environment/1; must not exist)")
    x.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                   help="override an inventory constant (e.g. a contact-height hypothesis); repeatable")
    x.add_argument("--json", action="store_true")
    x = es.add_parser("merge", help="write a NEW scene plan = the plan + an environment (the inputs are not changed)")
    x.add_argument("environment", help="environment file from `yb environment place`")
    x.add_argument("--plan", required=True, help="scene plan to add the environment to")
    x.add_argument("--out", required=True, help="new plan file (must not exist)")
    x.add_argument("--allow-camera-mismatch", action="store_true",
                   help="merge although the environment was placed through other cameras")
    x.add_argument("--json", action="store_true")
    x = es.add_parser("check", help="validate a plan's environment: schema, ids, transforms, shots, visibility, "
                                    "materials, camera projection; with --blend also the kit's exporter and reader")
    x.add_argument("plan", help="scene plan JSON")
    x.add_argument("--blend", help="a scene built from this plan: run the kit's export and scene reader on a copy")
    x.add_argument("--work", help="folder for the kit's export with --blend (new; default: a temporary folder)")
    x.add_argument("--json", action="store_true")
    x = es.add_parser("macros", help="list the environment macros and their parameters")
    x.add_argument("--json", action="store_true")

    s = sub.add_parser("contact", help="(v0.7 R10) character-object contact constraints: resolve through a plan's "
                                       "environment into corrections, evaluate a plan")
    cs = s.add_subparsers(dest="contact_cmd", required=True, metavar="ACTION")
    x = cs.add_parser("resolve", help="contact document + plan environment -> NEW corrections file (kind contact, "
                                      "type surface) for `yb reconstruct fit --corrections`")
    x.add_argument("contacts", help="contact document (yb.contact-constraints/1)")
    x.add_argument("--plan", required=True, help="scene plan with the environment (same cameras as the record)")
    x.add_argument("--out", required=True, help="new corrections file (must not exist)")
    x.add_argument("--segment", metavar="ID", help="shot segment the contacts belong to (A, B, ...)")
    x.add_argument("--author", help="author written into the corrections (default: the contact document's)")
    x.add_argument("--json", action="store_true")
    x = cs.add_parser("evaluate", help="measure a plan against a contact document on every frame")
    x.add_argument("contacts", help="contact document (yb.contact-constraints/1)")
    x.add_argument("--plan", required=True, help="scene plan with characters and the environment")
    x.add_argument("--out", help="new evaluation file (must not exist)")
    x.add_argument("--json", action="store_true")
    x = cs.add_parser("body", help="(v0.8 R4B) carry out a hand resting on the own chest, belly or head as a movement (approach, contact, release): writes a "
                                   "NEW plan; nothing is registered or selected")
    x.add_argument("plan", help="finished scene plan")
    x.add_argument("--statements", required=True, help="JSON list of statements (form of solver.body_contact_confirmed): status confirmed (a person said so) or "
                                                       "assumed (an experiment; the result stays marked as unconfirmed)")
    x.add_argument("--record", help="reconstruction record that names the observations and the people")
    x.add_argument("--observations", metavar="RUN", help="observations run, when there is no record")
    x.add_argument("--map", action="append", dest="maps", metavar="CHARACTER=TRACK")
    x.add_argument("--out", required=True, help="new plan file (must not exist)")
    x.add_argument("--report", help="new report file (yb.contact-lifecycle/1; must not exist)")
    x.add_argument("--json", action="store_true")
    s = sub.add_parser("inspect", help="(v0.8 R4A) independent visual inspection of a finished scene plan against its source (reads only; "
                                       "no task state, no log, no selection)")
    s.add_argument("plan", help="scene plan (final poses, cameras, environment)")
    s.add_argument("--record", help="reconstruction record (folder, file or id) that names the observations and the people; default: the "
                                    "record in the plan's own folder")
    s.add_argument("--observations", metavar="RUN", help="observations run (folder or observations.json), when there is no record")
    s.add_argument("--map", action="append", dest="maps", metavar="CHARACTER=TRACK", help="which detected person a character is (repeatable)")
    s.add_argument("--contacts", help="contact document (hands on objects)")
    s.add_argument("--confirmed", help="JSON list of a person's statements about hands on bodies (form of solver.body_contact_confirmed)")
    s.add_argument("--evidence", help="arm evidence (default: the newest one of the task that fits the observations)")
    s.add_argument("--every-s", type=float, default=0.5, help="spacing of the frames on which people are compared with their outlines "
                                                              "(default 0.5 s; everything else runs on every frame)")
    s.add_argument("--workers", type=int, default=0, help="processes (default: up to 8)")
    s.add_argument("--sheets", metavar="DIR", help="draw one picture per finding into this new folder")
    s.add_argument("--max-pictures", type=int, default=12)
    s.add_argument("--render", metavar="SCENE.blend", help="(v0.8 R4B) also check the saved Blender scene of this plan on selected frames (read-only)")
    s.add_argument("--render-out", metavar="DIR", help="keep Blender's data and final pictures in this new folder")
    s.add_argument("--render-frames", type=int, default=14, help="most frames opened in Blender (default 14)")
    s.add_argument("--html", metavar="FILE", help="(v0.8 R4B) one self-contained page for a person: status, questions, pictures, filters (must not exist)")
    s.add_argument("--every", action="store_true", help="list every finding below the questions")
    s.add_argument("--out", help="new report file (yb.visual-inspection/1; must not exist)")
    s.add_argument("--json", action="store_true")
    s = sub.add_parser("collision", help="(v0.7 R10) environment-aware collision diagnostics of a scene plan")
    cs = s.add_subparsers(dest="collision_cmd", required=True, metavar="ACTION")
    x = cs.add_parser("check", help="every frame: parts vs environment solids and other characters")
    x.add_argument("plan", help="scene plan with characters and the environment")
    x.add_argument("--contacts", help="contact document: its contacts count as intended")
    x.add_argument("--tolerance-mm", type=float, default=5.0,
                   help="numerical tolerance (default 5 mm: a provisional diagnostic value, not an official rule)")
    x.add_argument("--out", help="new report file (must not exist)")
    x.add_argument("--json", action="store_true")
    x = cs.add_parser("self", help="(v0.7 R16; v0.8 R2: all 45 part pairs) every frame: a character vs its own body, elbow / "
                                    "resting-arm / heading cues")
    x.add_argument("plan", help="scene plan")
    x.add_argument("--character", action="append", help="only this character root (repeatable)")
    x.add_argument("--tolerance-mm", type=float, default=5.0, help="numerical tolerance (default 5 mm, provisional)")
    x.add_argument("--contacts", help='(v0.8 R2) JSON list of declared body contacts {"type": "self", "character", "part", '
                                      '"other_part", "frames": [first, last]}: a touch there is intended, a penetration '
                                      'stays a penetration')
    x.add_argument("--findings", metavar="FILE", help="(v0.8 R2) also write yb.visual-findings/1 (must not exist)")
    x.add_argument("--out", help="new report file (must not exist)")
    x.add_argument("--json", action="store_true")
    s = sub.add_parser("occlusion", help="(v0.7 R10) visible vs full character masks from scene geometry")
    cs = s.add_subparsers(dest="occlusion_cmd", required=True, metavar="ACTION")
    x = cs.add_parser("check", help="model masks through the plan's cameras vs the record's observed masks")
    x.add_argument("plan", help="scene plan with characters and the environment")
    x.add_argument("--record", required=True, help="the record whose tracks / observations the plan comes from")
    x.add_argument("--frames", required=True, help="source frames: FIRST-LAST or a comma list")
    x.add_argument("--factor", type=int, default=8, help="grid cell size in pixels (default 8, the solver's)")
    x.add_argument("--no-keypoints", action="store_true", help="skip the per-landmark occluder test")
    x.add_argument("--out", help="new report file (must not exist)")
    x.add_argument("--json", action="store_true")

    s = sub.add_parser("render", help="render the working scene to the white-model video (with provenance)")
    s.add_argument("--json", action="store_true")

    s = sub.add_parser("actors", help="map scene characters to people in the source video")
    ss = s.add_subparsers(dest="actors_cmd", required=True, metavar="ACTION")
    x = ss.add_parser("discover", help="list the characters the kit's QC sees in the working scene")
    x.add_argument("--json", action="store_true")
    x = ss.add_parser("set", help="propose a mapping: CHARACTER=PERSON ...")
    x.add_argument("assign", nargs="+", metavar="CHARACTER=PERSON")
    x.add_argument("--by", help="who entered the mapping")
    x = ss.add_parser("confirm", help="confirm the proposed mapping (asks for the task ID)")
    x.add_argument("--by", help="who confirms it")
    x.add_argument("--confirm", metavar="TASK_ID")
    x = ss.add_parser("show", help="show the mapping")
    x.add_argument("--json", action="store_true")

    s = sub.add_parser("pack", help="build the submission ZIP with the official kit and check it")
    s.add_argument("--json", action="store_true")

    s = sub.add_parser("qc", help="run the official QC and the internal readiness gate")
    s.add_argument("--reevaluate", action="store_true",
                   help="(v0.7 R14) evaluate the readiness gate again on the stored official output; no new QC run")
    s.add_argument("--json", action="store_true")

    s = sub.add_parser("align-review", help="(v0.7 R14) record a person's visual review of characters in a "
                                            "single-frame shot whose official alignment is inconclusive")
    s.add_argument("--by", metavar="NAME")
    s.add_argument("--decision", choices=("approve", "reject"))
    s.add_argument("--reason")
    s.add_argument("--accept-low", action="append", default=[], metavar="CHARACTER",
                   help="accept a character whose single-frame IoU is below 0.5 explicitly (repeatable)")
    s.add_argument("--confirm", metavar="TASK_ID")
    s.add_argument("--json", action="store_true")
    s.add_argument("--show", action="store_true", help="only list what needs review (records nothing)")

    s = sub.add_parser("release", help="copy a READY package to the output folder (never uploads)")
    s.add_argument("--confirm", metavar="TASK_ID")

    s = sub.add_parser("vision", help="video observations: people, silhouettes, 2D pose, tracks, camera motion (v0.4)")
    ss = s.add_subparsers(dest="vision_cmd", required=True, metavar="ACTION")
    x = ss.add_parser("doctor", help="check the isolated vision runtime, weights and devices")
    x.add_argument("--load-models", action="store_true", help="also load both models once (slow)")
    x.add_argument("--json", action="store_true")
    x = ss.add_parser("analyze", help="analyse source frames (resumable; results are evidence, not a scene)")
    x.add_argument("--start", type=int, metavar="N", help="first source frame (0-based, default 0)")
    x.add_argument("--end", type=int, metavar="N", help="last source frame, inclusive (default: the last)")
    x.add_argument("--every", type=int, metavar="N", help="analyse every N-th frame (default [vision] every_n)")
    x.add_argument("--frames", type=_frames, metavar="LIST", help="exact 0-based frames, e.g. 0,24,48")
    x.add_argument("--device", choices=("cpu", "cuda", "auto"), help="default [vision] device")
    x.add_argument("--json", action="store_true", help="print the state record and worker report")
    x = ss.add_parser("inspect", help="validate and summarise observations")
    x.add_argument("--run", help="observations run folder or file (default: the current record)")
    x.add_argument("--json", action="store_true")
    x = ss.add_parser("shots", help="shot segments of the source: show them, or record a person's boundaries (v0.7 R3)")
    x.add_argument("--propose", type=_frames, metavar="LIST", help="first source frame(s) of a new segment (proposed)")
    x.add_argument("--confirm", type=_frames, metavar="LIST", help="confirm boundaries (needs --by)")
    x.add_argument("--reject", type=_frames, metavar="LIST", help="reject detected boundaries (needs --by)")
    x.add_argument("--clear", type=_frames, metavar="LIST", help="forget a person's decision about these frames")
    x.add_argument("--by", metavar="NAME", help="who decided")
    x.add_argument("--note", help="free text kept with the decision")
    x.add_argument("--json", action="store_true")
    x = ss.add_parser("reliability", help="per-landmark reliability from patch tracking (v0.7 R13; derived evidence, "
                                          "the observations are not changed)")
    x.add_argument("--run", help="observations run (default: the current record)")
    x.add_argument("--tracks", type=lambda s: [t for t in s.split(",") if t], metavar="LIST",
                   help="track ids, e.g. T004 (default: every track)")
    x.add_argument("--json", action="store_true")
    x = ss.add_parser("arm-evidence", help="where the pictures show the upper arms and forearms: beside the body, in front of "
                                           "it, clear of it, or not (v0.8 R3A; needed by solver profile v0.8r3a)")
    x.add_argument("--run", help="observations run (default: the current record)")
    x.add_argument("--tracks", type=lambda s: [t for t in s.split(",") if t], metavar="LIST", help="track ids (default: all)")
    x.add_argument("--json", action="store_true")
    x = ss.add_parser("compare", help="compare two observation runs, e.g. CPU vs CUDA (v0.5.1)")
    x.add_argument("run_a", help="reference run (folder name under vision/, or path)")
    x.add_argument("run_b", help="run to compare with it")
    x.add_argument("--json", action="store_true")
    x = ss.add_parser("preview", help="draw boxes, track IDs, silhouettes and keypoints on source frames")
    x.add_argument("--run", help="observations run (default: the current record)")
    x.add_argument("--frames", type=_frames, metavar="LIST", help="analysed frames to draw")
    x.add_argument("--count", type=int, default=8, help="evenly spaced frames when --frames is not given")
    x.add_argument("--no-sheet", action="store_true", help="no contact sheet")

    s = sub.add_parser("camera", help="(v0.7 R5) camera calibration from background tracks and vertical lines, per shot")
    cs = s.add_subparsers(dest="camera_cmd", required=True, metavar="ACTION")
    x = cs.add_parser("calibrate", help="track the background of every shot and calibrate the camera (new record)")
    x.add_argument("--run", help="observations run (default: the current record)")
    x.add_argument("--lens", type=float, default=35.0, help="assumed lens (mm) where the focal length is not measured")
    x.add_argument("--profile", default="v0.7r6", choices=("v0.7r6", "v0.7r5"),
                   help="calibration profile: v0.7r6 (orientation confidence checks) or v0.7r5 (the R5 calibration)")
    x = cs.add_parser("show", help="summary of a calibration record")
    x.add_argument("--calibration", help="cal-<stamp> folder or calibration.json (default: the newest)")
    x = cs.add_parser("apply", help="write a NEW constraints file whose camera is the calibrated camera")
    x.add_argument("--calibration", help="cal-<stamp> folder or calibration.json (default: the newest)")
    x.add_argument("--constraints", type=Path, required=True, help="constraints file to start from (not changed)")
    x.add_argument("--out", type=Path, required=True, help="new constraints file (must not exist)")
    x.add_argument("--shot", action="append", help="shot to apply (repeatable; default: every shot)")
    x.add_argument("--tilt", type=float, help="hypothesis: tilt (deg, up +) instead of the measured one")
    x.add_argument("--roll", type=float, help="hypothesis: roll (deg) instead of the measured one")
    x.add_argument("--lens", type=float, help="hypothesis: lens (mm) instead of the measured focal length")
    x.add_argument("--no-focal", action="store_true", help="keep the assumed lens even when the focal length is measured")
    x.add_argument("--no-orientation", action="store_true", help="keep the assumed tilt and roll")
    x.add_argument("--rotation-only", action="store_true",
                   help="apply the measured rotation of a shot whose camera also translates (recorded as an "
                        "approximation; the focal length stays assumed unless --lens)")
    x.add_argument("--label", help="name of the camera hypothesis (recorded)")
    x = cs.add_parser("evaluate", help="predict held-out background tracks through the calibrated camera and through "
                                       "records' planned cameras (same tracks, same measure)")
    x.add_argument("--calibration", help="cal-<stamp> folder or calibration.json (default: the newest)")
    x.add_argument("--record", action="append", default=[], help="reconstruction record to compare (repeatable)")
    x.add_argument("--shot", help="only this shot")
    for x in cs.choices.values():
        x.add_argument("--json", action="store_true", help="print the result as JSON")

    s = sub.add_parser("reference", help="(v0.7 R3) reference regression cases: the pipeline on a reference sample's "
                                         "source clip, in its own benchmark workspace, against the sample's result")
    rs = s.add_subparsers(dest="ref_cmd", required=True, metavar="STEP")
    x = rs.add_parser("list", help="the cases and the held-out samples")
    x.add_argument("--json", action="store_true")
    for name, text in (("prepare", "copy and verify the sample material, make the task ZIP"),
                       ("observe", "init, analyze, video observations, shot segments, draft constraints"),
                       ("reconstruct", "one fit with default solver settings, then build, render and benchmark it"),
                       ("compare", "benchmark the sample's comparison video, compare, write the regression record"),
                       ("run", "observe + reconstruct + compare"), ("status", "the case's records and findings")):
        x = rs.add_parser(name, help=text)
        x.add_argument("case", help="case id (see `yb reference list`); held-out samples are refused")
        x.add_argument("--json", action="store_true")
        if name in ("observe", "compare", "run"):
            x.add_argument("--device", choices=["cpu", "cuda", "auto"], help="default: [vision] device")
        if name in ("reconstruct", "run"):
            x.add_argument("--constraints", type=Path, help="constraints file (default: the draft of "
                                                            "`reconstruct initialize`, unchanged)")
        if name == "compare":
            x.add_argument("--record", help="record id (default: the case's current record)")

    s = sub.add_parser("reconstruct", help="constrained 3D poses and camera from observations -> scene plan (v0.6)")
    ss = s.add_subparsers(dest="recon_cmd", required=True, metavar="ACTION")
    x = ss.add_parser("initialize", help="write a DRAFT constraints file (all mappings proposed, values assumed)")
    x.add_argument("--out", type=Path, help="new constraints file (default: <task>/reconstruction/constraints/)")
    x.add_argument("--json", action="store_true")
    x = ss.add_parser("fit", help="fit poses and camera, generate and validate a scene plan (immutable record)")
    x.add_argument("constraints", type=Path, help="yb.reconstruction-constraints/1 file")
    x.add_argument("--note", help="free text stored in the record")
    x.add_argument("--corrections", type=Path, action="append", default=[], metavar="FILE",
                   help="(v0.6) yb.reconstruction-corrections/1 file merged into the constraints; repeatable, in order")
    x.add_argument("--refit-from", metavar="RECORD", help="(v0.6) partial refit: inherit camera and every other "
                                                          "character/frame from this record")
    x.add_argument("--character", help="(v0.6) with --refit-from: the character root to refit")
    x.add_argument("--frames", type=_range, metavar="FIRST-LAST", help="(v0.6) with --refit-from: source frames")
    x.add_argument("--reinit", action="store_true", help="(v0.6) with --refit-from: re-initialise the range "
                                                         "(hypotheses) instead of warm-starting it")
    x.add_argument("--candidate", action="store_true", help="(v0.6.1) store the record as a candidate: the current "
                                                            "reconstruction does not change (use `select` later)")
    x.add_argument("--segment", metavar="ID", help="(v0.7 R4) several shots: solve this shot again (A, B, ...); the "
                                                   "other shots are carried over unchanged from --refit-from RECORD, "
                                                   "else from the current record")
    x.add_argument("--no-inherit", action="store_true", help="(v0.7 R4) several shots: solve every shot, also when "
                                                             "corrections or --segment name only one")
    x.add_argument("--json", action="store_true")
    x = ss.add_parser("correct", help="(v0.6) validate a corrections file and store an immutable copy")
    x.add_argument("corrections", type=Path, help="yb.reconstruction-corrections/1 file")
    x.add_argument("--json", action="store_true")
    x = ss.add_parser("assess", help="(v0.6) consistent measurements of a record (keypoints, plausibility, ...)")
    x.add_argument("--record", help="record folder or id (default: the current record)")
    x.add_argument("--segment", metavar="ID", help="(v0.7 R3) one shot segment of a multi-shot record (A, B, ...)")
    x.add_argument("--json", action="store_true")
    x = ss.add_parser("problems", help="(v0.6) worst frames/body regions and the human inputs that are needed")
    x.add_argument("--record", help="record folder or id (default: the current record)")
    x.add_argument("--segment", metavar="ID", help="(v0.7 R3) one shot segment of a multi-shot record (A, B, ...)")
    x.add_argument("--json", action="store_true")
    x = ss.add_parser("findings", help="(v0.8 R2) physical findings (yb.visual-findings/1) and the internal pose gate of a "
                                       "record; reports, never selects or blocks a command")
    x.add_argument("--record", help="record folder or id (default: the current record)")
    x.add_argument("--contacts", help="JSON list of declared body contacts (see yb collision self)")
    x.add_argument("--out", help="new findings file (must not exist)")
    x.add_argument("--json", action="store_true")
    x = ss.add_parser("arm-visibility", help="(v0.8 R3A) are the arms as visible in the pose as in the picture, and what hides "
                                             "them (yb.arm-visibility/1; needs yb vision arm-evidence; reads only)")
    x.add_argument("--record", help="record folder or id (default: the current record)")
    x.add_argument("--every", type=int, default=1, help="check every Nth frame")
    x.add_argument("--out", help="new report file (must not exist)")
    x.add_argument("--json", action="store_true")
    x = ss.add_parser("compare", help="(v0.6) measure several records the same way; (v0.6.1) balanced assessment")
    x.add_argument("records", nargs="+", help="record folders or ids")
    x.add_argument("--baseline", action="append", dest="baselines", metavar="REC",
                   help="reference record (repeatable; default: the first record and every v0.5 / v0.6.0 profile "
                        "record)")
    x.add_argument("--segment", metavar="ID", help="(v0.7 R3) the shot segment on which multi-shot records are "
                                                   "compared")
    x.add_argument("--json", action="store_true")
    x = ss.add_parser("diff", help="(v0.8 R1) what changed between two records or scene plans: per character, part "
                                    "and frame, with declared and undeclared changes (reads only)")
    x.add_argument("before", help="record folder or id, or a scene plan file")
    x.add_argument("after", help="record folder or id, or a scene plan file")
    x.add_argument("--plan-before", type=Path, metavar="PLAN", help="measure this plan for BEFORE (e.g. with the "
                                                                   "environment) instead of the record's own")
    x.add_argument("--plan-after", type=Path, metavar="PLAN")
    x.add_argument("--character", help="only these characters (comma-separated roots)")
    x.add_argument("--frames", metavar="A-B", help="source-frame range")
    x.add_argument("--contacts", type=Path, help="contact document measured on both sides")
    x.add_argument("--masks", type=int, default=0, metavar="N", help="part pictures without Blender on every Nth frame")
    x.add_argument("--out", type=Path, help="write the full report to this new file")
    x.add_argument("--json", action="store_true")
    x = ss.add_parser("refine", help="(v0.6) bounded iterative refinement: candidates as new records, ranked")
    x.add_argument("--record", help="starting record (default: the current record)")
    x.add_argument("--max-rounds", type=int, default=2)
    x.add_argument("--max-candidates", type=int, default=6)
    x.add_argument("--time-budget", type=float, default=3600.0, metavar="SECONDS")
    x.add_argument("--no-v05-baseline", action="store_true",
                   help="(v0.6.1) do not fit the same constraints with the v0.5 profile as a reference baseline")
    x.add_argument("--rendered-frames", type=_frames, metavar="LIST",
                   help="(v0.6.1) render every candidate on these frames (Blender) and use the rendered IoU")
    x.add_argument("--segment", metavar="ID", help="(v0.7 R4) multi-shot record: refine only this shot (default: "
                                                   "every shot with a character, one after the other)")
    x.add_argument("--note")
    x.add_argument("--json", action="store_true")
    x = ss.add_parser("review-sheet", help="(v0.6.1) labelled contact sheets of original frames and record previews "
                                           "for human review")
    x.add_argument("spec", type=Path, help="yb.reconstruction-review-spec/1 JSON")
    x.add_argument("--out", type=Path, required=True, help="NEW directory for the sheets (never overwritten)")
    x.add_argument("--json", action="store_true")
    x = ss.add_parser("select", help="(v0.6) make a valid record (e.g. a refinement candidate) the current one")
    x.add_argument("record", help="record folder or id")
    x.add_argument("--note")
    x.add_argument("--by", help="who decided")
    x = ss.add_parser("shot-check", help="(v0.7 R3) isolated inspection of a multi-shot record's scene by the kit's own "
                                         "reader: cuts (camera-bound markers), active cameras, visibility spans; "
                                         "no QC run")
    x.add_argument("--record", help="record folder or id (default: the current record)")
    x.add_argument("--json", action="store_true")
    x = ss.add_parser("benchmark", help="(v0.7) reference benchmark of a record (Blender ID render) or of any stacked "
                                        "comparison video; read-only diagnostics, not official QC")
    x.add_argument("--record", help="record folder or id (default: the current record)")
    x.add_argument("--video", type=Path, help="a stacked comparison video (original on top) instead of a record; "
                                              "needs no task")
    x.add_argument("--label", help="with --video: name of the result (default: the file name)")
    x.add_argument("--out", type=Path, help="with --video: NEW result folder (default: <tasks_dir>/benchmarks/...)")
    x.add_argument("--device", choices=("cpu", "cuda", "auto"), help="with --video: device for the person masks "
                                                                     "(default: [vision] device)")
    x.add_argument("--max-frames", type=int, help="with --video: measure only the first N frames")
    x.add_argument("--every", type=int, default=1, help="with a record: every Nth record frame (default 1)")
    x.add_argument("--percent", type=int, help="with a record: render size in percent (default [benchmark] percent)")
    x.add_argument("--json", action="store_true")
    x = ss.add_parser("diagnose", help="(v0.6) rendered diagnostic panels (Blender ID render vs observed masks)")
    x.add_argument("--record", help="record folder or id (default: the current record)")
    x.add_argument("--frames", type=_frames, metavar="LIST", help="0-based source frames (default: worst + spread)")
    x.add_argument("--count", type=int, default=6)
    x.add_argument("--full", action="store_true", help="render at 100%% instead of 50%%")
    x = ss.add_parser("inspect", help="status, assumptions, diagnostics and performance of a reconstruction")
    x.add_argument("--record", help="record folder or id (default: the current record)")
    x.add_argument("--json", action="store_true")
    x = ss.add_parser("preview", help="overlays of observed vs fitted model on source frames + diagnostic charts")
    x.add_argument("--record", help="record folder or id (default: the current record)")
    x.add_argument("--frames", type=_frames, metavar="LIST", help="0-based source frames")
    x.add_argument("--count", type=int, default=6, help="evenly spaced frames when --frames is not given")
    x = ss.add_parser("export-plan", help="copy the generated scene plan to a new file (for yb build)")
    x.add_argument("out", type=Path, help="new plan file (never overwritten)")
    x.add_argument("--record", help="record folder or id (default: the current record)")
    x = ss.add_parser("stability", help="(v0.7 R12.1) motion diagnostics of a record: per character, part, frame "
                                         "and interval (report folder stability-<stamp>/)")
    x.add_argument("--record", help="record folder or id (default: the current record)")
    x.add_argument("--character", help="only these characters (comma-separated roots)")
    x.add_argument("--no-charts", action="store_true")
    x.add_argument("--json", action="store_true")
    x = ss.add_parser("stabilize", help="(v0.7 R12.1) a NEW candidate record with adaptively stabilized motion "
                                         "(never across a shot cut; nothing selected)")
    x.add_argument("--record", help="input record folder or id (default: the current record)")
    x.add_argument("--profile", default="auto-v1", choices=("auto-v1", "auto-v2"),
                   help="stabilizer profile (default auto-v1, R12.1; auto-v2 = R13: foot contacts and grounding of "
                        "seen legs, landmark reliability, evidence-weighted arm targets, shot ends; experimental)")
    x.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                   help="override one stabilizer setting (JSON value), e.g. --set rest_cutoff_hz=2.0")
    x.add_argument("--reliability", help="(auto-v2) a yb vision reliability record (folder, id or reliability.json); "
                                         "default: the newest fresh one of the record's observations; 'none' = "
                                         "without")
    x.add_argument("--allow-stabilized-input", action="store_true",
                   help="accept an input record that is itself stabilized (normally refused)")
    x.add_argument("--character", help="only these characters (comma-separated roots); others unchanged")
    x.add_argument("--note")
    x.add_argument("--json", action="store_true")
    x = ss.add_parser("auto", help="(v0.7 R13) the two-stage reconstruction as one resumable run: validate, "
                                    "camera, stage 1 without contacts, evaluate, declared contacts, stage 2, optional "
                                    "stabilization, evaluate (run folder auto-<stamp>/; candidates only)")
    x.add_argument("--constraints", type=Path, help="shot constraints (default: drafted from the observations; every "
                                                    "mapping is then proposed and the result needs review)")
    x.add_argument("--corrections", type=Path, action="append", default=[], metavar="FILE",
                   help="corrections file applied in stage 1 (repeatable)")
    x.add_argument("--calibration", help="camera calibration to apply (cal-<stamp>; default: as the constraints "
                                         "declare it, else the newest of these observations; 'none' = as declared)")
    x.add_argument("--stabilize", choices=("auto-v1", "auto-v2"), help="optional post-solve stabilization profile")
    x.add_argument("--run", help="resume this run (auto-<stamp>); the inputs must be unchanged")
    x.add_argument("--note")
    x.add_argument("--json", action="store_true")
    x = ss.add_parser("compare-stability", help="(v0.7 R12.1) the same motion and alignment measures for several "
                                                 "records (report folder stability-compare-<stamp>/)")
    x.add_argument("records", nargs="+", help="record folders or ids (2 or more; charts show the first 3)")
    x.add_argument("--intervals", help="source-frame intervals for the keypoint errors, e.g. 1-30,34-40")
    x.add_argument("--labels", help="comma-separated labels, one per record")
    x.add_argument("--character", help="only these characters (comma-separated roots)")
    x.add_argument("--reliability", help="(R13) reliability record for the reliable-keypoint diagnostics (folder, "
                                         "id or file; default: the newest fresh one; 'none' = raw only)")
    x.add_argument("--no-charts", action="store_true")
    x.add_argument("--json", action="store_true")

    for spec in FUTURE_COMMANDS:
        sub.add_parser(spec.name, help=f"{spec.summary} [not implemented in {__version__}]")
    return p


# ---------------------------------------------------------------- output

def _fmt_bytes(n) -> str:
    if n is None:
        return "?"
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return str(n)


def format_state(state: dict, task_dir: str) -> str:
    rows = [("Task", f"{state['task_id']}{' (repair)' if state['is_repair'] else ''}  [{state['lifecycle']}]"),
            ("Folder", task_dir), ("Stage", state["stage"]),
            ("Source ZIP", f"{state['source_zip']['original_path']}"),
            ("", f"sha256 {state['source_zip']['sha256']}  {_fmt_bytes(state['source_zip']['size'])}"),
            ("Source video", f"{state['source_video']['path']}  ({state['source_video']['rule']})")]
    v = state.get("video")
    if v:
        rows.append(("", f"{v['width']}x{v['height']}  {v['fps_fraction']} fps "
                         f"({'constant' if v['constant_frame_rate'] else 'VARIABLE'})  {v['frame_count']} frames "
                         f"({v['frame_count_method']})  {v['duration_s']} s  {v['codec']} {v['pix_fmt']}  "
                         f"SAR {v['sample_aspect_ratio']}"))
        audio = state.get("audio") or {}
        if audio.get("present"):
            for a in audio["streams"]:
                rows.append(("Audio", f"{a['codec']} {a['sample_rate']} Hz {a['channels']} ch "
                                      f"{(a['bit_rate'] or 0) // 1000} kb/s"))
        else:
            rows.append(("Audio", "none"))
        analysis = state.get("analysis") or {}
        bars = analysis.get("black_bars")
        if bars:
            rows.append(("Black bars", "none (full frame)" if bars["full_frame"] else str(bars["bars"])))
        for w in analysis.get("warnings") or []:
            rows.append(("Warning", f"{w['message']}" + (f"  [QC rule {w['qc_rule']}]" if w.get("qc_rule") else "")))
    else:
        rows.append(("", "not analysed yet (yb analyze)"))
    vis = state.get("vision")
    if vis:
        rows.append(("Observations", f"{vis['run']} [{vis['status']}]  {vis['frames_analyzed']}/{vis['frames_requested']} "
                                     f"frames  {vis['tracks']} track(s)" +
                     (f"  ({vis.get('stale_reason')})" if vis["status"] == "stale" else "")))
    recon = state.get("reconstruction")
    if recon:
        rows.append(("Reconstruction", f"{recon['id']} [{recon['status']}]" +
                     ("  experimental" if recon.get("experimental") or "assessment" not in recon else "") +
                     (f"  ({recon.get('stale_reason') or recon.get('error')})" if recon["status"] != "valid" else "")))
    build = state.get("build")
    if build:
        rows.append(("Build", f"{build['id']} [{build['status']}]  plan {build['plan_sha256'][:16]}  "
                              f"characters {', '.join(build['characters'])}" +
                     (f"  ({build.get('stale_reason')})" if build["status"] == "stale" else "")))
    blend = state.get("working_blend")
    rows.append(("Working blend", (blend["path"] + (f"  [{blend.get('origin', 'import')}]")) if blend else "none"))
    runs = state.get("frame_runs") or []
    rows.append(("Frame runs", ", ".join(f"{r['name']} ({r['count']})" for r in runs) if runs else "none"))
    pkg = state.get("output_package")
    rows.append(("Package", pkg["path"] if pkg else "none"))
    rows.append(("QC", state["qc"]["status"] + (f"  score {state['qc'].get('score')}"
                                                 if state["qc"].get("score") is not None else "")))
    chain = chain_summary(state)
    rows.append(("Chain", "  ".join(f"{k}={v or '-'}" for k, v in chain.items())))
    mapping = state.get("actor_mapping")
    if mapping and mapping.get("links"):
        rows.append(("Actors", f"{mapping['status']}: " + ", ".join(f"{k}->{v}" for k, v in mapping["links"].items())))
    readiness = state.get("readiness")
    if readiness:
        blockers = ", ".join(b["id"] for b in readiness.get("blockers") or [])
        rows.append(("Readiness", readiness["status"] + (f": {blockers}" if blockers else "")))
    review = state["review"]
    rows.append(("Review", review["status"] + (f" by {review['reviewer']}" if review.get("reviewer") else "")))
    errors = state.get("errors") or []
    rows.append(("Errors", f"{len(errors)}" + (f"; last: [{errors[-1]['command']}] {errors[-1]['message'][:120]}"
                                                if errors else "")))
    rows.append(("Updated", state["updated_at"]))
    width = max(len(k) for k, _ in rows)
    return "\n".join(f"{k:<{width}}  {val}" for k, val in rows)


def _print_json(data) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2, default=str))


# ---------------------------------------------------------------- handlers

def cmd_init(pipe: Pipeline, ns) -> int:
    state = pipe.init_task(ns.zip, task_id=ns.task_id)
    print(f"Task {state['task_id']} is now active.")
    print(f"  source video: {state['source_video']['path']}")
    print("Next: yb analyze")
    return 0


def cmd_status(pipe: Pipeline, ns) -> int:
    info = pipe.status()
    if ns.json:
        _print_json(info)
        return 0
    if info["active"]:
        print(format_state(info["active"], info["task_dir"]))
    else:
        print("No active task.")
    if info["archived"]:
        print("\nArchived: " + ", ".join(f"{tid} ({len(e)})" for tid, e in info["archived"].items()))
    return 0


def cmd_analyze(pipe: Pipeline, ns) -> int:
    state = pipe.analyze(count_frames=False if ns.no_count_frames else None,
                         black_bars=False if ns.no_black_bars else None)
    if ns.json:
        _print_json({k: state[k] for k in ("video", "audio", "container", "analysis")})
    else:
        print(format_state(state, str(pipe.store.task_dir(state["task_id"]))))
    return 0


def cmd_extract(pipe: Pipeline, ns) -> int:
    mode = ns.mode or ("list" if ns.frames else None)
    state = pipe.extract(mode=mode, every_n=ns.every_n, count=ns.count, frames=ns.frames, fmt=ns.fmt,
                         width=ns.width, name=ns.name)
    run = state["frame_runs"][-1]
    print(f"Extracted {run['count']} frames to {pipe.store.task_dir(state['task_id']) / run['path']}")
    return 0


def cmd_archive(pipe: Pipeline, ns) -> int:
    confirm = ns.confirm
    if confirm is None and sys.stdin.isatty():
        active = pipe.store.active_task_id()
        if active:
            try:
                confirm = input(f"Type the task ID ({active}) to archive it: ").strip()
            except EOFError:
                confirm = None
    dest = pipe.archive(confirm=confirm, allow_incomplete=ns.allow_incomplete)
    print(f"Archived to {dest}")
    return 0


def cmd_restore(pipe: Pipeline, ns) -> int:
    state = pipe.restore(ns.task_id, entry=ns.entry)
    print(f"Task {state['task_id']} restored for rework (stage {state['stage']}, QC {state['qc']['status']}).")
    return 0


def cmd_doctor(pipe: Pipeline, ns) -> int:
    report = pipe.doctor(run_kit_doctor=not ns.skip_kit_doctor)
    if ns.json:
        _print_json(report)
    else:
        for c in report["checks"]:
            print(f"[{c['status'].upper():4}] {c['name']}: {c['detail']}")
        print("\nOK" if report["ok"] else "\nProblems found")
    return 0 if report["ok"] else 1


def kit_shell_environment(cfg, base: dict) -> dict:
    """What a shell needs to run the kit by hand exactly as the pipeline does: the kit environment (process-local
    PATH with the configured FFmpeg first, UTF-8, bytecode cache prefix, scrubbed variables) plus the venv's
    Scripts folder first on PATH, so `python` is the kit interpreter. Returns {"set": {...}, "unset": [...],
    "vars": {...}}."""
    import os
    from .packkit import SCRUBBED_ENV, PackingKit
    kit = PackingKit.from_config(cfg)
    env = kit.environment(base)
    python = kit.python
    parts = [str(python.parent), *env["PATH"].split(os.pathsep)]
    env["PATH"] = os.pathsep.join(dict.fromkeys(p for p in parts if p))
    if (python.parent.parent / "pyvenv.cfg").is_file():
        env["VIRTUAL_ENV"] = str(python.parent.parent)
    changed = {k: v for k, v in env.items() if base.get(k) != v}
    return {"set": changed, "unset": [k for k in SCRUBBED_ENV if k in base],
            "vars": {"KIT": str(cfg.paths.packing_kit), "KIT_PY": str(python),
                     "BL": str(cfg.resolve_tool("blender")), "FF": str(cfg.resolve_tool("ffmpeg").parent),
                     "MAKE_PACKAGE": str(cfg.kit_file("make_package_entry")), "PACK": str(cfg.kit_file("pack_entry")),
                     "QC": str(cfg.kit_file("qc_entry")), "STAGING": str(cfg.paths.staging_dir),
                     "OUTPUT": str(cfg.paths.output_dir)}}


def cmd_env(pipe: Pipeline, ns) -> int:
    import os
    data = kit_shell_environment(pipe.cfg, dict(os.environ))
    if ns.fmt == "json":
        _print_json(data)
    elif ns.fmt == "powershell":
        q = lambda v: "'" + str(v).replace("'", "''") + "'"  # noqa: E731
        for k in data["unset"]:
            print(f"Remove-Item Env:{k} -ErrorAction SilentlyContinue")
        for k, v in data["set"].items():
            print(f"$env:{k} = {q(v)}")
        for k, v in data["vars"].items():
            print(f"${k} = {q(v)}")
    else:
        for k in data["unset"]:
            print(f'set "{k}="')
        for k, v in {**data["set"], **data["vars"]}.items():
            print(f'set "{k}={v}"')
    return 0


def _show(pipe, state, ns, keys) -> None:
    if getattr(ns, "json", False):
        _print_json({k: state.get(k) for k in keys})
    else:
        print(format_state(state, str(pipe.store.task_dir(state["task_id"]))))


def cmd_scene(pipe: Pipeline, ns) -> int:
    if ns.scene_cmd == "inspect":
        res = Builder(pipe).inspect_blend(ns.blend, out=ns.out, frames=ns.frames)
        data = res["inspection"]
        if ns.json:
            _print_json(data)
            return 0
        rd = data.get("render") or {}
        print(f"{data['inspected_file']['path']}  sha256 {data['inspected_file']['sha256']}")
        print(f"Blender {data.get('blender_version')}  scene {data.get('scene')}  ({len(data.get('scenes') or [])} scene(s))")
        print(f"Render: {rd.get('resolution')}  {rd.get('fps')}/{rd.get('fps_base')} fps  frames "
              f"{rd.get('frame_start')}-{rd.get('frame_end')}  camera {rd.get('camera')}  engine {rd.get('engine')}")
        print("Objects: " + ", ".join(f"{k} {v}" for k, v in (data.get("counts") or {}).items()))
        chars = data.get("characters") or {}
        print(f"Characters (official QC rules): {len(chars)}")
        for root, info in chars.items():
            print(f"  {root}: {info.get('kind')}, {len(info.get('parts') or {})} parts, "
                  f"{len(info.get('meshes') or [])} meshes")
        if data.get("libraries"):
            print(f"Linked libraries: {data['libraries']}")
        print(f"Inspection: {res['out'] or res['staging']}")
        return 0
    if ns.scene_cmd == "model-spec":
        res = Builder(pipe).model_spec(out=ns.out, hull_out=ns.hull_out)
        spec = res["spec"]
        print(f"Base-model spec written: {res['path']}")
        if res.get("hull_path"):
            print(f"Hull sidecar written: {res['hull_path']}  (for spec_sha256 {spec['spec_sha256']})")
        print(f"  model {spec['model']['path']}  sha256 {spec['model']['sha256']}")
        for name, a in spec["actors"].items():
            print(f"  {name}: 10 parts, joints {'verified rigid' if a['joints_verified'] else 'NOT rigid'}, "
                  f"standing torso height {a['standing_torso_height']} m")
        if spec.get("height"):
            h = spec["height"]
            print(f"  figure height: {h['reference_height_m']} m reference ([build] character_height_m); the model "
                  f"is {h['model_figure_height']} m at scale 1; a plan character may set height_m")
        for k, v in spec["unverified"].items():
            print(f"  unverified {k}: {v}")
        for x in res["problems"]:
            print(f"  problem: {x}", file=sys.stderr)
        return 0 if not res["problems"] else 1
    if ns.scene_cmd == "validate-plan":
        res = Builder(pipe).validate_plan_file(ns.plan, use_task=not ns.no_task)
        if ns.json:
            _print_json(res)
            return 0
        plan = res["plan"]
        print(f"Valid scene plan {plan['schema']} for {plan['task_id']}  sha256 {res['plan_sha256']}")
        print(f"  frames {plan['scene']['frame_start']}-{plan['scene']['frame_end']} at {plan['source']['fps']} fps, "
              f"{plan['source']['width']}x{plan['source']['height']}")
        print(f"  characters: {', '.join(c['root'] for c in plan['characters'])}; environment objects: "
              f"{len(plan['environment'])}; lights: {len(plan['lights'])}; camera: {plan['camera']['name']}")
        print(f"  checked against: spec={res['checked_against']['spec']} task={res['checked_against']['task']}")
        for n in res["notes"]:
            print(f"  note: {n}")
        return 0
    if ns.scene_cmd == "export-plan":
        res = Builder(pipe).export_plan(ns.out)
        print(f"Plan of build {res['build_id']} written to {res['path']} (plan sha256 {res['plan_sha256']})")
        return 0
    state = Production(pipe).import_scene(ns.blend, note=ns.note)
    _show(pipe, state, ns, ("working_blend",))
    compat = state["working_blend"]["compatibility"]
    if not compat["ok"]:
        print("\nThe scene does not match the source; render will refuse it:\n  " + "\n  ".join(compat["problems"]),
              file=sys.stderr)
        return 1
    return 0


def cmd_build(pipe: Pipeline, ns) -> int:
    state = Builder(pipe).build(ns.plan, note=ns.note, argv=["yb", *sys.argv[1:]])
    if ns.json:
        _print_json({k: state.get(k) for k in ("build", "working_blend")})
    else:
        print(format_state(state, str(pipe.store.task_dir(state["task_id"]))))
    compat = state["working_blend"]["compatibility"]
    if not compat["ok"]:
        print("\nThe built scene does not match the source; render will refuse it:\n  " +
              "\n  ".join(compat["problems"]), file=sys.stderr)
        return 1
    return 0


def cmd_appearance(pipe: Pipeline, ns) -> int:
    from . import appearance as A
    from .fsutil import read_json, write_json_new
    from .sceneplan import validate_plan
    path = Path(ns.profile) if ns.profile else pipe.cfg.appearance_profile()
    profile = A.load_profile(path)
    if ns.appearance_cmd == "show":
        if ns.json:
            _print_json({"profile": str(path), **profile})
            return 0
        print(f"Appearance profile {profile.get('name')} ({path})")
        for role in profile["roles"]["order"]:
            print(f"  {role:<12} {profile['roles']['colors_srgb'][role]}")
        print(f"  bands        {profile['marker']['color_srgb']}")
        m, r = profile["material"], profile["render"]
        print(f"  material     roughness {m['roughness']}, metallic {m['metallic']}, specular {m['specular']}")
        print(f"  render       {r['engine']}, {r.get('view_transform')}, world {r['world']['color_srgb']} x "
              f"{r['world']['strength']}, sun {r['sun']['energy']} at {r['sun']['rotation_deg']}")
        return 0
    roles = {}
    for item in ns.role:
        root, sep, role = item.partition("=")
        if not sep or not root or not role:
            raise ValidationError(f"--role {item!r} must be ROOT=ROLE", code="invalid_roles")
        roles[root.strip()] = role.strip()
    if Path(ns.out).exists():
        raise ValidationError(f"{ns.out} already exists; nothing is overwritten", code="exists")
    plan = read_json(Path(ns.plan))
    new = A.apply_profile(plan, profile, roles)
    spec = read_json(pipe.cfg.base_model_spec()) if pipe.cfg.base_model_spec().is_file() else None
    validate_plan(new, spec=spec)                     # refuse to write a plan the builder would refuse
    out = write_json_new(Path(ns.out), new)
    if ns.json:
        _print_json({"plan": str(out), "profile": str(path), "characters": A.summary(new)})
        return 0
    print(f"Plan: {out}  (profile {profile.get('name')})")
    for root, info in A.summary(new).items():
        print(f"  {root}: {info['material']}  bands {info['marker_material']}")
    for a in new["annotations"][-2:]:
        if a["label"].startswith("appearance: provisional"):
            print(f"  note: {a['note']}")
    return 0


def cmd_environment(pipe: Pipeline, ns) -> int:
    from . import envinventory as EI
    from . import envmacros as EM
    from .fsutil import read_json, write_json_new
    from .sceneplan import validate_plan
    spec = read_json(pipe.cfg.base_model_spec()) if pipe.cfg.base_model_spec().is_file() else None
    if ns.environment_cmd == "macros":
        info = {m: {"required": list(EM.MACROS[m][2]), "defaults": EM.MACROS[m][1], "anchor": EM.MACROS[m][3],
                    "kind": EM.MACROS[m][4], "doc": (EM.MACROS[m][0].__doc__ or "").strip()} for m in EM.macro_names()}
        if ns.json:
            _print_json(info)
            return 0
        for m, i in info.items():
            print(f"{m:<17} ({i['anchor']} origin) required {', '.join(i['required'])}")
        return 0
    if ns.environment_cmd in ("place", "merge") and Path(ns.out).exists():
        raise ValidationError(f"{ns.out} already exists; nothing is overwritten", code="exists")
    if ns.environment_cmd == "place":
        overrides = {}
        for item in ns.set:
            k, sep, v = item.partition("=")
            try:
                overrides[k.strip()] = float(v)
            except ValueError:
                sep = ""
            if not sep or not k.strip():
                raise ValidationError(f"--set {item!r} must be NAME=NUMBER", code="invalid_args")
        plan = read_json(Path(ns.plan))
        vplan = validate_plan(plan, spec=spec)
        env = EI.place(read_json(Path(ns.inventory)), vplan, overrides=overrides)
        env["inputs"] = {"inventory": str(Path(ns.inventory)), "plan": str(Path(ns.plan))}
        out = write_json_new(Path(ns.out), env)
        if ns.json:
            _print_json({"environment": str(out), "objects": len(env["objects"]), "items": len(env["items"]),
                         "camera_signature": env["camera_signature"], "constants": env["constants"]})
            return 0
        print(f"Environment: {out}  ({len(env['objects'])} objects, {len(env['items'])} plan items)")
        for o in env["objects"]:
            print(f"  {o['id']:<28} {o['macro']:<16} shot {o['shot']}  at {o['origin']} yaw {o['yaw_deg']}")
        return 0
    if ns.environment_cmd == "merge":
        plan = read_json(Path(ns.plan))
        vplan = validate_plan(plan, spec=spec)
        new = EI.merge(read_json(Path(ns.environment)), plan, vplan, allow_camera_mismatch=ns.allow_camera_mismatch)
        vnew = validate_plan(new, spec=spec)          # refuse to write a plan the builder would refuse
        rep = EI.check(vnew)
        if not rep["ok"]:
            raise ValidationError("the merged plan fails the environment check: " + "; ".join(rep["problems"][:5]),
                                  code="invalid_environment")
        out = write_json_new(Path(ns.out), new)
        if ns.json:
            _print_json({"plan": str(out), "check": rep})
            return 0
        print(f"Plan: {out}  ({rep['objects']} environment objects; warnings {len(rep['warnings'])})")
        for w in rep["warnings"]:
            print(f"  warning: {w}")
        return 0
    # check
    plan = read_json(Path(ns.plan))
    try:
        vplan = validate_plan(plan, spec=spec)
    except ValidationError as e:
        rep = {"ok": False, "problems": [str(e)], "warnings": [], "schema": "invalid"}
        if ns.json:
            _print_json(rep)
        else:
            print(f"Environment check: FAILED (schema)\n  {e}")
        return 1
    rep = EI.check(vplan)
    rep["schema"] = "valid"
    if ns.blend:
        rep["kit"] = _environment_kit_read(pipe, vplan, Path(ns.blend), Path(ns.work) if ns.work else None)
        rep["ok"] = rep["ok"] and rep["kit"]["ok"]
    if ns.json:
        _print_json(rep)
    else:
        print(f"Environment check: {'OK' if rep['ok'] else 'FAILED'}  ({rep['objects']} objects, "
              f"{rep['mesh_objects']} meshes)")
        for p in rep["problems"] + (rep.get("kit") or {}).get("problems", []):
            print(f"  problem: {p}")
        for w in rep["warnings"]:
            print(f"  warning: {w}")
        for sid, s in rep["shots"].items():
            print(f"  shot {sid}: {s['in_view']} of {s['objects']} objects project into the picture on frames {s['frames']}")
        if rep.get("kit"):
            print(f"  kit: export + scene reader {'agree' if rep['kit']['ok'] else 'DISAGREE'} with the plan "
                  f"({rep['kit']['checked_objects']} environment objects checked)")
    return 0 if rep["ok"] else 1


def _frame_list(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        a, sep, b = part.strip().partition("-")
        try:
            out += list(range(int(a), int(b) + 1)) if sep else [int(a)]
        except ValueError:
            raise ValidationError(f"--frames {text!r}: FIRST-LAST or a comma list of integers",
                                  code="invalid_args") from None
    return sorted(set(out))


def _new_out(path):
    if path and Path(path).exists():
        raise ValidationError(f"{path} already exists; nothing is overwritten", code="exists")


def cmd_contact(pipe: Pipeline, ns) -> int:
    """(v0.7 R10) contact resolve | evaluate."""
    from . import contacts as C
    from .fsutil import read_json, sha256_file, write_json_new
    from .sceneplan import validate_plan
    spec = read_json(pipe.cfg.base_model_spec())
    _new_out(ns.out)
    doc = C.validate(read_json(Path(ns.contacts)))
    vplan = validate_plan(read_json(Path(ns.plan)), spec=spec)
    resolved = C.resolve(doc, vplan, environment_sha256=sha256_file(Path(ns.plan)))
    if ns.contact_cmd == "resolve":
        corr = C.corrections(doc, resolved, author=ns.author or doc["author"], segment=ns.segment,
                             note=f"contacts {Path(ns.contacts).name} resolved through {Path(ns.plan).name}")
        from .reconschema import validate_corrections
        validate_corrections(corr)
        out = write_json_new(Path(ns.out), corr)
        if ns.json:
            _print_json({"corrections": str(out), "entries": len(corr["entries"])})
            return 0
        print(f"Corrections: {out}  ({len(corr['entries'])} surface contact entries)")
        for e in corr["entries"]:
            print(f"  {e['surface_contact']['contact_id']}: {e['character']} source {e['frames'][0]}-{e['frames'][1]}"
                  f" confidence {e['surface_contact']['confidence']}")
        return 0
    ev = C.evaluate(vplan, doc, resolved, spec, frame_start=vplan["scene"].get("frame_start", 1)
                    if isinstance(vplan.get("scene"), dict) else 1)
    if ns.out:
        write_json_new(Path(ns.out), ev)
    if ns.json:
        _print_json(ev)
        return 0
    for c in ev["contacts"]:
        print(f"{c['id']} {c['character']} {c['proxy']['part']}/{c['proxy']['point']} on {c['object']}: "
              f"{c['frames_in_tolerance']}/{c['enforced_frames']} enforced frames in tolerance, outside median "
              f"{c['outside_m_median']} m max {c['outside_m_max']} m, penetration max {c['max_penetration_m']} m, "
              f"onset {c['onset']}, release {c['release']}")
    return 0


def cmd_contact_body(cfg, ns) -> int:
    """(v0.8 R4B) yb contact body PLAN. Without the pipeline object: a new plan and a report are written, no task state, no record, no log."""
    from . import contactphase as CP
    from . import inspectrun as IR
    from .fsutil import read_json, write_json_new
    from .sceneplan import validate_plan
    _new_out(ns.out)
    _new_out(ns.report)
    given = IR.gather(cfg, ns.plan, record=ns.record, observations=ns.observations, maps=ns.maps, confirmed=ns.statements)
    if not given["observations"]:
        raise ValidationError("The observations of the source are needed (--record or --observations)")
    told = read_json(Path(ns.statements))
    new, doc = CP.on_plan(read_json(Path(ns.plan)), given["plan"], given["spec"], given["observations"], given["mapping"], told)
    validate_plan(new, spec=given["spec"])
    if doc["changed"]:
        write_json_new(Path(ns.out), new)
    doc["plan"], doc["new_plan"] = str(ns.plan), str(ns.out) if doc["changed"] else None
    if ns.report:
        write_json_new(Path(ns.report), doc)
    if ns.json:
        _print_json(doc)
        return 0
    for d in doc["contacts"]:
        a, b = d["frames"]
        print(f"{d['character']} {d['side']} hand on {d['target'].get('character', '')} {d['target'].get('part', d['target'].get('object'))}, source {a}-{b}: {d['status'].upper()}, {d['state']}"
              + (f" ({d['why']})" if d.get("why") else ""))
        if d.get("after"):
            u, v = d["before"], d["after"]
            print(f"  phases {', '.join(p['phase'] + ' ' + '-'.join(map(str, p['frames'])) for p in d['phases'])}")
            print(f"  touching {u['touching_frames']} -> {v['touching_frames']} of {v['contact_frames']} frames; wrist {u['wrist_px_median']} -> {v['wrist_px_median']} px; elbow {u['elbow_px_median']} -> "
                  f"{v['elbow_px_median']} px; largest arm step {u['largest_step_deg']} -> {v['largest_step_deg']} deg; penetration {v['penetration_mm_max']} mm")
    for e in doc["needs_review"]:
        print(f"  not used: {e.get('character')} {e.get('side')} {e.get('frames')}: {e['why']}")
    for e in doc.get("conflicts") or []:
        print(f"  FOR A PERSON: {e['character']} {e['side']} hand, source {e['frames'][0]}-{e['frames'][1]}: {e['question']} (at best {e['least_px']} px off, reached {e['reached_px']} px)")
    print(f"New plan: {ns.out}" if doc["changed"] else "No plan written: nothing was carried out.")
    if doc["assumptions"]:
        print("EXPERIMENT: the contact is an assumption nobody has confirmed. Nothing was registered or selected.")
    return 0


def cmd_inspect(cfg, ns) -> int:
    """(v0.8 R4A) yb inspect PLAN. Runs without the pipeline object: nothing is logged, no task state is read or written."""
    import tempfile

    from . import inspectrun as IR
    from .fsutil import write_json_new
    from .visualinspect import text
    _new_out(ns.out)
    _new_out(ns.html)
    doc, given = IR.run(cfg, ns.plan, record=ns.record, observations=ns.observations, maps=ns.maps, contacts=ns.contacts, confirmed=ns.confirmed, evidence=ns.evidence,
                        workers=ns.workers, every_s=ns.every_s)
    with tempfile.TemporaryDirectory(prefix="yb_render_") as tmp:
        if ns.render:
            from . import rendercheck as RD
            RD.run(cfg, doc, given, ns.render, ns.render_out or Path(tmp) / "render", cells=given.get("cells"), limit=ns.render_frames)
        made = IR.sheets(cfg, doc, given, ns.sheets, limit=ns.max_pictures) if ns.sheets else None
        doc["pictures"] = made
        if ns.html:
            IR.page(cfg, doc, given, Path(ns.html))
    if ns.render and not ns.render_out:
        doc["render_validation"]["pictures"] = {}                    # they lay in a temporary folder
    if ns.out:
        write_json_new(Path(ns.out), doc)
    if ns.json:
        _print_json(doc)
        return 0
    print("\n".join(text(doc, every=ns.every)))
    for n in doc["notes"]:
        print(f"  note: {n}")
    if made and made["pictures"]:
        print(f"  {made['pictures']} pictures in {made['folder']} (overview.png)")
    if ns.html:
        print(f"  page for a person: {ns.html}")
    print("An internal inspection with provisional limits: not official QC, not an approval; nothing was changed or selected.")
    return 0


def cmd_collision(pipe: Pipeline, ns) -> int:
    """(v0.7 R10) collision check."""
    from . import collisions as CO
    from . import contacts as C
    from .fsutil import read_json, write_json_new
    from .sceneplan import validate_plan
    spec = read_json(pipe.cfg.base_model_spec())
    _new_out(ns.out)
    vplan = validate_plan(read_json(Path(ns.plan)), spec=spec)
    if ns.collision_cmd == "self":
        from . import selfcollision as SC
        from . import visualfindings as VF
        _new_out(ns.findings)
        touches = read_json(Path(ns.contacts)) if ns.contacts else None
        rep = SC.check(vplan, spec, tolerance_m=ns.tolerance_mm / 1000.0, characters=ns.character, contacts=touches)
        found = VF.build(vplan, spec, report=rep, tolerance_m=ns.tolerance_mm / 1000.0)
        if ns.out:
            write_json_new(Path(ns.out), rep)
        if ns.findings:
            write_json_new(Path(ns.findings), found)
        if ns.json:
            _print_json(rep)
            return 0
        print(f"Self-collisions (tolerance {ns.tolerance_mm} mm): {rep['penetrations']} penetration events on "
              f"{rep['penetration_frames']} character-frames, max {rep['max_penetration_m']} m")
        for e in rep["events"]:
            if e["class"] == "penetration":
                print(f"  {e['character']} {e['part']} / {e['other_part']} source {e['source_frames'][0]}-"
                      f"{e['source_frames'][1]} max {e['max_depth_m']} m")
        for e in rep["cues"]:
            print(f"  cue {e['cue']} {e['character']} {e['part']} source {e['source_frames'][0]}-"
                  f"{e['source_frames'][1]} max {e['max']}")
        g = found["gate"]
        print(f"  {rep['pairs_tested']} part pairs; {rep['between_frames']['poses_tested']} poses between frames tested, "
              f"{len(rep['between_frames']['penetrations'])} penetrating; pose gate {g['status'].upper()} "
              f"({g['blocking']} blocking, {g['review']} to review)")
        return 0
    contacts = C.validate(read_json(Path(ns.contacts)))["contacts"] if ns.contacts else None
    rep = CO.check(vplan, spec, contacts=contacts, tolerance_m=ns.tolerance_mm / 1000.0)
    if ns.out:
        write_json_new(Path(ns.out), rep)
    if ns.json:
        _print_json(rep)
        return 0
    print(f"Collisions (tolerance {ns.tolerance_mm} mm): {rep['penetrations']} penetration events, max "
          f"{rep['max_penetration_m']} m; summary {rep['summary']}")
    for e in rep["events"]:
        if e["class"] != "intended_contact":
            print(f"  {e['class']:<20} {e['character']} {e['part']} / {e['object']} source {e['source_frames'][0]}-"
                  f"{e['source_frames'][1]} max {e['max_depth_m']} m")
    return 0


def cmd_occlusion(pipe: Pipeline, ns) -> int:
    """(v0.7 R10) occlusion check."""
    from . import occlusion as O
    from .fsutil import read_json, write_json_new
    from .reconstruct import MaskStore
    from .sceneplan import validate_plan
    spec = read_json(pipe.cfg.base_model_spec())
    _new_out(ns.out)
    vplan = validate_plan(read_json(Path(ns.plan)), spec=spec)
    rec = Reconstruction(pipe)
    _tid, state, task_dir = rec._load("occlusion check")
    _path, doc = rec._record(state, task_dir, ns.record)
    obs_path = task_dir / doc["inputs"]["observations"]
    obs = read_json(obs_path)
    mapping = {t["track_id"]: t["character"] for t in doc["tracks"]["selected"]}
    rep = O.report(vplan, spec, obs, MaskStore(obs_path.parent), mapping, _frame_list(ns.frames),
                   factor=ns.factor, frame_start=doc.get("frame_start", 1), keypoints=not ns.no_keypoints)
    rep["record"] = doc["id"]
    if ns.out:
        write_json_new(Path(ns.out), rep)
    if ns.json:
        _print_json(rep)
        return 0
    for fr in rep["frames"]:
        for r, it in fr["characters"].items():
            print(f"source {fr['source_frame']} {r}: IoU full {(it.get('full') or {}).get('iou')} visible "
                  f"{(it.get('visible') or {}).get('iou')}; hidden by {it['hidden_by']}; observed covered by "
                  f"furniture {it.get('observed_cells_covered_by_environment')}")
    return 0


def _environment_kit_read(pipe: Pipeline, vplan: dict, blend: Path, work: Path | None) -> dict:
    """The kit's exporter and scene reader on a COPY of a built scene; nothing is written to the task."""
    import shutil
    import tempfile
    from . import envinventory as EI
    from .fsutil import sha256_file
    from .proc import run_tool, tail
    from .shotcheck import compare, kit_shot_facts
    if not blend.is_file():
        raise ValidationError(f"{blend} does not exist", code="missing_input")
    prod = Production(pipe)
    kit = prod.kit()
    tmp = None
    if work is None:
        tmp = tempfile.TemporaryDirectory(prefix="yb-envcheck-")
        work = Path(tmp.name)
    elif work.exists():
        raise ValidationError(f"{work} already exists; nothing is overwritten", code="exists")
    try:
        work.mkdir(parents=True, exist_ok=True)
        copy = work / "scene-copy.blend"
        shutil.copyfile(blend, copy)
        before = sha256_file(blend)
        scene_json = work / "scene.json"
        run = run_tool(prod.kit_ops_command(copy, "export", scene_json), timeout=900, check=False,
                       env=kit.environment(), runner=prod.runner)
        if run.returncode != 0 or not scene_json.is_file():
            return {"ok": False, "problems": [f"the kit's export failed (exit {run.returncode}): {tail(run.stderr, 400)}"]}
        names = sorted({e["name"] for e in vplan["environment"]} |
                       {v["object"] for v in vplan.get("visibility") or []})
        facts = kit_shot_facts(prod, scene_json, names)
        sj = json.loads(scene_json.read_text(encoding="utf-8"))
        exported = {o.get("name"): o for o in sj.get("objects") or []}
        res = EI.kit_compare(vplan, facts, exported, ((sj.get("extensions") or {}).get("objects") or {}))
        shots = compare(vplan, facts) if vplan.get("shots") else {"ok": True, "problems": []}
        copy.unlink()
        return {"ok": res["ok"] and shots["ok"], "problems": res["problems"] + shots["problems"],
                "checked_objects": res["checked_objects"], "cut_frames": facts.get("cut_frames"),
                "blend_unchanged": sha256_file(blend) == before,
                "method": "kit blender_ops.py export of a copy + vendored qc.geom.Scene (no QC run, no score)"}
    finally:
        if tmp is not None:
            tmp.cleanup()


def cmd_render(pipe: Pipeline, ns) -> int:
    state = Production(pipe).render()
    _show(pipe, state, ns, ("render",))
    return 0


def cmd_actors(pipe: Pipeline, ns) -> int:
    prod = Production(pipe)
    if ns.actors_cmd == "discover":
        state = prod.discover_characters()
    elif ns.actors_cmd == "set":
        state = prod.set_actors(ns.assign, entered_by=ns.by)
    elif ns.actors_cmd == "confirm":
        confirm, by = ns.confirm, ns.by
        if sys.stdin.isatty() and (confirm is None or by is None):
            _, st, _ = pipe._active()
            for k, v in ((st.get("actor_mapping") or {}).get("links") or {}).items():
                print(f"  {k} -> {v}")
            try:
                by = by or input("Your name: ").strip()
                confirm = confirm or input(f"Type the task ID ({st['task_id']}) to confirm: ").strip()
            except EOFError:
                pass
        state = prod.confirm_actors(confirm=confirm, by=by)
    else:
        _, state, _ = pipe._active()
    m = state.get("actor_mapping")
    if getattr(ns, "json", False):
        _print_json(m)
    elif not m:
        print("No actor mapping yet (yb actors discover).")
    else:
        disc = m.get("discovered") or {}
        print(f"Characters: {', '.join(disc.get('characters') or []) or '(not discovered)'}")
        print(f"Mapping: {m['status']}" + (f" by {m['confirmed_by']} at {m['confirmed_at']}"
                                           if m.get("confirmed_by") else ""))
        for k, v in (m.get("links") or {}).items():
            print(f"  {k} -> {v}")
        for p in m.get("problems") or []:
            print(f"  problem: {p}")
    return 0


def cmd_pack(pipe: Pipeline, ns) -> int:
    state = Production(pipe).pack()
    _show(pipe, state, ns, ("output_package",))
    return 0


def cmd_align_review(pipe: Pipeline, ns) -> int:
    from .readiness import alignment_review_status
    prod = Production(pipe)
    if ns.show:
        task_id, state, task_dir = prod._load("align-review")
        stored, loaded = prod._stored_qc(state, task_dir)
        from .readiness import alignment_review_items
        items = alignment_review_items(loaded["raw"])
        _print_json({"package_sha256": state["output_package"]["sha256"], "items": items,
                     "status": alignment_review_status(loaded["raw"], state.get("alignment_review"),
                                                       state["output_package"]["sha256"])})
        return 0
    if not ns.decision:
        raise ValidationError("--decision approve|reject is required (or --show)")
    state = prod.align_review(by=ns.by, decision=ns.decision, reason=ns.reason, accept_low=ns.accept_low,
                              confirm=ns.confirm)
    r = state["readiness"]
    print(f"Review recorded ({ns.decision} by {ns.by}). Readiness: {'READY' if r['ready'] else 'NOT READY'}")
    for b in r["blockers"]:
        print(f"  [{b['id']}] {b['detail']}")
    return 0 if r["ready"] else 1


def cmd_qc(pipe: Pipeline, ns) -> int:
    if getattr(ns, "reevaluate", False):
        state = Production(pipe).reevaluate()
        r = state["readiness"]
        print(f"Readiness (re-evaluated, no new official run): {'READY' if r['ready'] else 'NOT READY'}")
        for b in r["blockers"]:
            print(f"  [{b['id']}] {b['detail']}")
        return 0 if r["ready"] else 1
    state = Production(pipe).qc()
    if ns.json:
        _print_json({k: state.get(k) for k in ("qc", "official_qc", "readiness")})
    else:
        off = state["official_qc"]["kit"]
        print(f"Official QC: {off.get('status')}  score {off.get('score')}  ({off.get('verdict')})")
        attempts = state["official_qc"].get("attempts") or []
        if len(attempts) > 1:
            print(f"  The official QC ran {len(attempts)} times: an earlier run's rebuild failed with Blender's "
                  "save-rename error. The last run is shown; all runs are kept and listed in the report.")
        r = state["readiness"]
        print(f"Readiness:   {'READY' if r['ready'] else 'NOT READY'}")
        for b in r["blockers"]:
            print(f"  [{b['id']}] {b['detail']}")
        print(f"Report: {pipe.store.task_dir(state['task_id']) / r['report']}")
    return 0 if state["readiness"]["ready"] else 1


def cmd_release(pipe: Pipeline, ns) -> int:
    state = Production(pipe).release(confirm=ns.confirm)
    print(f"Copied to {state['output_package']['released']['path']} (not uploaded).")
    return 0


def _print_segments(blk: dict) -> None:
    det = blk["detector"]
    print(f"Shot segments: {blk['count']}" + ("" if det["evidence_complete"] else
                                              f"  (picture evidence INCOMPLETE: {det['evidence_error']})"))
    for s in blk["segments"]:
        print(f"  {s['id']}  source frames {s['first_frame']}..{s['last_frame']}  ({s['frames']} frame"
              f"{'s' if s['frames'] != 1 else ''}, {s['analysed_frames']} analysed; {s['starts_at']})")
    for b in blk["boundaries"]:
        ev = b["evidence"]
        pc = ev.get("picture_correlation")
        print(f"  boundary at frame {b['frame']}: {b['status']}"
              + (f" by {b['by']}" if b.get("by") else "") + f"  [{', '.join(b['detectors']) or 'manual only'}]"
              + (f"  picture correlation {pc:.3f}" if pc is not None else "")
              + (f" (neighbours {ev['neighbour_median']:.3f})" if ev.get("neighbour_median") is not None else ""))
    for b in blk["rejected"]:
        print(f"  REJECTED boundary at frame {b['frame']} by {b['by']}  [{', '.join(b['detectors'])}]")
    for o in blk.get("overruled_cues") or []:              # rule version 2; absent in older blocks
        print(f"  old cut cue at frame {o['frame']}: overruled by the picture evidence ({o['reason']})")


def cmd_camera(pipe: Pipeline, ns) -> int:
    from .camcalib import CameraCalibration
    from .fsutil import read_json
    tool = CameraCalibration(pipe)
    if ns.camera_cmd == "calibrate":
        res = tool.calibrate(run=ns.run, lens_mm=ns.lens, progress=lambda m: print(m, flush=True),
                             profile=ns.profile)
        if ns.json:
            _print_json({"folder": str(res["folder"]), "calibration": res["calibration"]})
            return 0
        print(f"Calibration: {res['folder']}")
        _print_calibration(res["calibration"])
        return 0
    if ns.camera_cmd == "show":
        p = tool.find(ns.calibration)
        doc = read_json(p)
        if ns.json:
            _print_json(doc)
            return 0
        print(f"Calibration: {p.parent}")
        _print_calibration(doc)
        return 0
    if ns.camera_cmd == "apply":
        hyp = {k: v for k, v in (("tilt_deg", ns.tilt), ("roll_deg", ns.roll), ("lens_mm", ns.lens),
                                 ("label", ns.label)) if v is not None}
        if ns.no_focal:
            hyp["use_focal"] = False
        if ns.no_orientation:
            hyp["use_orientation"] = False
        if ns.rotation_only:
            hyp["rotation_only"] = True
        res = tool.apply(calibration=ns.calibration, constraints=ns.constraints, out=ns.out, shots=ns.shot,
                         hypothesis=hyp or None)
        if ns.json:
            _print_json(res)
            return 0
        print(f"Constraints written: {res['constraints']} (camera of {res['calibration']}; shots {res['applied']})")
        for sk in res["skipped"]:
            print(f"  not applied: shot {sk['shot']}: {sk['reason']}")
        return 0
    if ns.camera_cmd == "evaluate":
        res = tool.evaluate(calibration=ns.calibration, records=ns.record, shot=ns.shot)
        if ns.json:
            _print_json(res)
            return 0
        for s in res["shots"]:
            print(f"Shot {s['shot']} frames {s['frames']}: {s['static_held_out_tracks']} static held-out tracks "
                  f"(of {s['held_out_tracks']})")
            for name, m in s["cameras"].items():
                print(f"  {name:<28} median {m['median_px']} px  p90 {m['p90_px']} px  terminal median "
                      f"{m['terminal_median_px']} px ({m['terminal_median_pct_width']} % of the width)  "
                      f"p90 {m['terminal_p90_px']} px")
        return 0
    raise AssertionError(ns.camera_cmd)


def _print_calibration(doc: dict) -> None:
    for s in doc["shots"]:
        f = s.get("focal") or {}
        o = s.get("orientation") or {}
        m = s.get("motion") or {}
        ts = s.get("trajectory_summary") or {}
        print(f"Shot {s['name']} frames {s['frames']}: motion {m.get('model') or m.get('status')}; "
              f"focal {f.get('status')} {f.get('focal_px')} px"
              + (f" (interval {f.get('interval_px')})" if f.get("interval_px") else "")
              + f"; tilt {o.get('tilt_deg')} +- {o.get('tilt_sd_deg')} deg, roll {o.get('roll_deg')} +- "
                f"{o.get('roll_sd_deg')} deg ({o.get('status')})")
        print(f"  frames: {ts.get('measured')} measured, {ts.get('interpolated')} interpolated, "
              f"{ts.get('extrapolated')} extrapolated, {ts.get('unavailable')} unavailable; black bars "
              f"{s.get('black_bars_px')}; held-out terminal median "
              f"{(s.get('holdout') or {}).get('evaluation', {}).get('terminal_median_px')} px")


def cmd_vision(pipe: Pipeline, ns) -> int:
    vis = Vision(pipe)
    if ns.vision_cmd == "doctor":
        rep = vis.doctor(load_models=ns.load_models)
        if ns.json:
            _print_json(rep)
        else:
            for c in rep["checks"]:
                print(f"{c['status'].upper():<5} {c['name']:<16} {c['detail']}")
            print("OK" if rep["ok"] else "PROBLEMS FOUND")
        return 0 if rep["ok"] else 1
    if ns.vision_cmd == "analyze":
        res = vis.analyze(start=ns.start, end=ns.end, every=ns.every, frames=ns.frames, device=ns.device)
        rec, rep = res["record"], res["worker_report"]
        if ns.json:
            _print_json({"record": rec, "worker_report": rep})
            return 0 if rec["complete"] else 1
        doc = res["document"]
        print(f"Observations: {res['observations']}")
        print(f"Frames: {rec['frames_analyzed']} of {rec['frames_requested']} analysed"
              f" ({rep.get('cached', 0)} from cache, {rep.get('processed', 0)} computed) on {rep.get('device')}")
        if rec["frames_failed"]:
            print(f"FAILED frames (rerun to retry): {rec['frames_failed']}")
        rt = rec.get("runtime") or {}
        print(f"Runtime: device {rec.get('device')} (requested {rec.get('device_requested')}), torch "
              f"{rt.get('torch')}, torchvision {rt.get('torchvision')}, CUDA {rt.get('cuda_runtime')}"
              + (f", {rt.get('gpu')}" if rt.get("gpu") else "") + f", {rt.get('precision')}")
        for fb in rep.get("fallbacks") or []:
            print(f"Device fallback: {fb['from']} -> {fb['to']} at {fb.get('at')} ({fb['reason']})")
        mem = rep.get("cuda_memory") or {}
        if mem:
            print(f"CUDA memory: peak allocated {mem.get('peak_allocated_mb')} MB, peak reserved "
                  f"{mem.get('peak_reserved_mb')} MB of {mem.get('total_mb')} MB")
        for r in rep.get("oom_retries") or []:
            print(f"CUDA out-of-memory retry: frame {r['frame']} attempt {r['attempt']}")
        _print_segments(doc["segments"])
        print(f"Tracks (temporary IDs, not actor identities): {len(doc['tracks'])}")
        for t in doc["tracks"]:
            print(f"  {t['track_id']}  frames {t['first_frame']}..{t['last_frame']}  observed {t['observed_frames']}"
                  f"  missing {t['missing_frames']}"
                  + (f"  segment {t['segment']}" if doc["segments"]["count"] > 1 else ""))
        cam = doc["camera"]
        print(f"Camera: {cam['classification']} ({cam['moving_frames']} moving, {cam['static_frames']} static, "
              f"{cam['frames_unknown']} unknown; image plane, uncalibrated)")
        print(f"Worker: {rep.get('wall_s')} s, peak RSS {rep.get('peak_rss_mb')} MB")
        return 0 if rec["complete"] else 1
    if ns.vision_cmd == "shots":
        out = vis.shots(propose=ns.propose, confirm=ns.confirm, reject=ns.reject, clear=ns.clear, by=ns.by,
                        note=ns.note)
        if ns.json:
            _print_json(out)
            return 0
        if out["changed"]:
            print(f"Recorded in {out['boundaries_file']}. Observations: {out['observations_status']}; "
                  "run `yb vision analyze` to apply (cached frames are reused).")
        if not out["worker_cue_known"]:
            print("No observations yet: the segments below rest on the picture evidence and a person's entries only.")
        _print_segments(out["segments"])
        print("Lowest picture correlations (step into frame): "
              + ", ".join(f"{s['frame']}: {s['picture_correlation']:.3f}" for s in out["lowest_steps"]))
        return 0
    if ns.vision_cmd == "arm-evidence":
        res = vis.arm_evidence(run=ns.run, tracks=ns.tracks)
        if ns.json:
            _print_json({"folder": str(res["folder"]), "summary": res["document"]["summary"]})
            return 0
        print(f"Arm evidence: {res['folder']}")
        for tid, t in res["document"]["summary"].items():
            for part, n in t.items():
                print(f"  {tid} {part}: " + ", ".join(f"{k} {v}" for k, v in n.items()))
        print("Derived evidence; the observations are unchanged.")
        return 0
    if ns.vision_cmd == "reliability":
        res = vis.reliability(run=ns.run, tracks=ns.tracks)
        doc = res["document"]
        if ns.json:
            _print_json({"folder": str(res["folder"]), "seconds": doc["seconds"],
                         "tracks": {t: v["counts"] for t, v in doc["tracks"].items()}})
            return 0
        print(f"Reliability: {res['folder']}")
        print(f"Tracking {doc['seconds']['tracking']} s, classification {doc['seconds']['classification']} s")
        for tid, t in doc["tracks"].items():
            print(f"  {tid}: " + ", ".join(f"{k} {v}" for k, v in sorted(t["counts"].items())))
        print("Derived evidence; the observations are unchanged.")
        return 0
    if ns.vision_cmd == "compare":
        rep = vis.compare(ns.run_a, ns.run_b)
        if ns.json:
            _print_json(rep)
            return 0
        fr, tr = rep["frames"], rep["tracks"]
        print(f"Report: {rep['path']}")
        for side in ("a", "b"):
            rt = rep[side]["runtime"] or {}
            print(f"  {side}: {rep[side]['run']}  device {rt.get('device')}  torch {rt.get('torch')}  "
                  f"CUDA {rt.get('cuda_runtime')}  {rt.get('precision')}")
        c = fr["counts"]
        print(f"Frames compared: {fr['frames']}; detections a/b {c['a_all']}/{c['b_all']} (>= high score "
              f"{c['a_high']}/{c['b_high']}); frames with a different count: {c['frames_count_differs_all']} "
              f"(high {c['frames_count_differs_high']})")
        for k in ("match_box_iou", "box_abs_diff_px", "score_abs_diff", "mask_iou", "keypoint_dist_px",
                  "keypoint_score_abs_diff"):
            st = fr[k]
            print(f"  {k:<24} " + ("-" if not st else f"mean {st['mean']}  p95 {st['p95']}  max {st['max']}  "
                                                       f"min {st['min']}  (n {st['n']})"))
        print(f"  keypoint status agreement {fr['keypoint_status_agreement']}")
        print(f"  unmatched detections {len(fr['unmatched'])} (high score {len(fr['unmatched_high'])})")
        print(f"Tracks a {len(tr['tracks_a'])}, b {len(tr['tracks_b'])}; matched {len(tr['matched'])}; "
              f"unmatched a {tr['unmatched_a']} b {tr['unmatched_b']}")
        for m in tr["matched"]:
            print(f"  {m['a']} <-> {m['b']}  frames both {m['frames_both']}  mean box IoU {m['mean_box_iou']}  "
                  f"frames a/b {m['a_frames']}/{m['b_frames']}")
        return 0
    if ns.vision_cmd == "inspect":
        out = vis.inspect(run=ns.run)
        if ns.json:
            _print_json(out)
        else:
            print(f"{out['path']}\n  {'VALID' if out['valid'] else 'INVALID'}  record status: {out['status']}"
                  + (f" ({out['stale_reason']})" if out.get("stale_reason") else ""))
            for p in out["problems"][:20]:
                print(f"  problem: {p}")
            print(f"  frames {out['frames']} (failed {out['frames_failed']}), detections {out['detections']}")
            for t in out["tracks"]:
                print(f"  {t['track_id']}  {t['frames']}  observed {t['observed']}  missing {t['missing']}  "
                      f"with pose {t['with_pose']}  interpolated keypoints {t['interpolated_keypoints']}")
            for e in out["events"]:
                print(f"  event {e['frame']:>5} {e['event']:<12} {e.get('track_id') or e.get('track_ids')}  "
                      f"{e.get('note', '')}")
            cam = out["camera"] or {}
            print(f"  camera {cam.get('classification')}  cut candidates {cam.get('cut_candidates')}")
            for s in out["segments"]:
                print(f"  segment {s['id']}  source frames {s['first_frame']}..{s['last_frame']}  tracks "
                      f"{s.get('tracks') if s.get('tracks') is not None else '(observations from before R3)'}")
            for b in out["shot_boundaries"]:
                print(f"  shot boundary at frame {b['frame']}: {b['status']}"
                      + (f" by {b['by']}" if b.get("by") else "") + f" {b['detectors']}")
            print(f"  keypoints {out['uncertainty'].get('keypoint_status_counts')}")
        return 0 if out["valid"] else 1
    res = vis.preview(run=ns.run, frames=ns.frames, count=ns.count, sheet=not ns.no_sheet)
    print(f"Previews of frames {res['frames']} in {res['folder']}")
    for f in res["files"]:
        print(f"  {f}")
    return 0


def cmd_reconstruct(pipe: Pipeline, ns) -> int:
    rec = Reconstruction(pipe)
    if ns.recon_cmd == "initialize":
        res = rec.initialize(out=ns.out)
        if ns.json:
            _print_json({"constraints": str(res["constraints"]), "notes": res["notes"],
                         "confirmation_required": res["confirmation_required"]})
            return 0
        print(f"Draft constraints: {res['constraints']}")
        for blk in res["draft"].get("shots") or [res["draft"]]:
            if blk.get("segment"):
                print(f"  shot {blk['segment']}: {blk.get('description')}")
            for s in blk["tracks"]["selected"]:
                print(f"  proposed  {s['track_id']} -> {s['character']}  ({s['note']})")
            for e in blk["tracks"]["excluded"]:
                print(f"  proposed exclusion  {e['track_id']}: {e['reason']}")
        for n in res["notes"]:
            print(f"  note: {n}")
        print("Every mapping is PROPOSED and every value ASSUMED: review and edit the file (postures, camera, floor, "
              "unreliable keypoints) before fitting; mark mappings confirmed only after checking them.")
        return 0
    prog = (lambda m: print(f"  {m}", flush=True, file=sys.stderr if getattr(ns, "json", False) else sys.stdout))
    if ns.recon_cmd == "benchmark":
        return _cmd_benchmark(rec, ns, prog)
    if ns.recon_cmd == "shot-check":
        from . import shotcheck
        res = shotcheck.check_record(rec, record=ns.record, progress=prog)
        d = res["document"]
        if ns.json:
            _print_json({"folder": str(res["folder"]), "ok": d["ok"], "problems": d["problems"],
                         "expected": d["expected"], "kit": d["kit"]})
            return 0 if d["ok"] else 1
        print(f"Shot check of {d['record']} (the kit's own scene reader; not a QC run): {res['folder']}")
        for s in d["frame_conversion"]["shots"]:
            print(f"  shot {s['id']}: source frames {s['source_frames'][0]}..{s['source_frames'][1]} = Blender frames "
                  f"{s['frames'][0]}..{s['frames'][1]}, camera {s['camera']}")
        print(f"  kit: cut frames {sorted(int(k) for k in d['kit']['cut_frames'] or {})} "
              f"(expected {d['expected']['cut_frames']}); active camera {d['kit']['active_camera_runs']}")
        for root, k in (d["kit"]["characters"] or {}).items():
            print(f"  kit: {root} visible on {k['spans']}; switches at a cut {k['switches_at_cut']}, away from a cut "
                  f"{len(k['mid_clip_switches'])}, parts disagree {k['parts_disagree']}")
        for name, sp in (d["kit"]["objects"] or {}).items():
            print(f"  kit: {name} visible on {sp}")
        for p in d["problems"]:
            print(f"  PROBLEM: {p}")
        print("  The kit reads the shots as planned." if d["ok"] else "  The kit does NOT read the shots as planned.")
        return 0 if d["ok"] else 1
    if ns.recon_cmd in ("correct", "assess", "findings", "problems", "compare", "refine", "select", "diagnose", "review-sheet"):
        return _cmd_reconstruct_v06(rec, ns, prog)
    if ns.recon_cmd == "arm-visibility":
        from .fsutil import write_json_new
        _new_out(ns.out)
        d = rec.arm_visibility(ns.record, every=ns.every)
        if ns.out:
            write_json_new(Path(ns.out), d)
        if ns.json:
            _print_json(d)
            return 0
        print(f"Arm visibility of {d['record']} ({d['frames']} frames; V visible in both, A partly or fully hidden in both, B hidden "
              "although the picture shows it, C drawn in front although not shown, D outside the picture, E not enough evidence)")
        for root, parts in d["counts"].items():
            for part, n in parts.items():
                print(f"  {root} {part}: " + ", ".join(f"{k} {v}" for k, v in n.items() if v))
        for x in d["findings"]:
            fr = x["source_frames"]
            print(f"  finding {x['finding']} {x['character']} {x['part']}"
                  + (f" source {fr[0]}-{fr[-1]} ({len(fr)} frames)" if fr else ""))
        print("A measurement, not a score: more visible is not better.")
        return 0
    if ns.recon_cmd == "fit":
        res = rec.fit(ns.constraints, note=ns.note, progress=prog, corrections=ns.corrections,
                      refit_from=ns.refit_from, frames=ns.frames, character=ns.character, reinit=ns.reinit,
                      make_current=not ns.candidate, segment=ns.segment, inherit=not ns.no_inherit)
        doc, perf = res["document"], res["result"]["performance"]
        if ns.json:
            _print_json({"record": str(res["record"]), "plan": str(res["plan"]), "state": res["state"]})
            return 0
        print(f"Reconstruction {doc['id']}: {res['dir']}")
        print(f"Scene plan (validated): {res['plan']}  sha {doc['scene_plan']['plan_sha256'][:16]}")
        _print_assessment(doc.get("assessment"))
        if doc.get("multi_shot"):
            cov = doc["coverage"]
            print(f"  {len(doc['segments'])} shots, each solved on its own; source frames covered "
                  f"{cov['covered_frames']} of {cov['source_frames']}"
                  + ("" if cov["exact"] else f"  NOT EXACT: gaps {cov['gaps']} overlaps {cov['overlaps']}"))
            for sg in doc["segments"]:
                pf = sg["solver_result"]["performance"]
                og = sg.get("origin") or {}
                how = (f"carried over unchanged from {og.get('from')} (not solved again)"
                       if og.get("mode") == "inherited" else
                       f"partial refit of {og.get('character')} source frames {og.get('frames')}, the rest from "
                       f"{og.get('from')}, {pf['total_s']} s" if og.get("mode") == "partial_refit" else
                       f"{pf['total_s']} s")
                print(f"  shot {sg['id']}: source frames {sg['source_frames'][0]}..{sg['source_frames'][1]} = Blender "
                      f"frames {sg['blender_frames'][0]}..{sg['blender_frames'][1]}, camera "
                      f"{sg['camera_assumptions']['mode']}, {how}"
                      + ("  NO CHARACTER (camera only)" if sg.get("no_character") else "")
                      + (f"  (cut: {sg['boundary']['status']} {sg['boundary']['detectors']})" if sg.get("boundary")
                         else ""))
        for ch in res["result"]["characters"]:
            s = ch["summary"]
            print(f"  {ch['character']} <- {ch['track_id']} [{ch['mapping_status']}]  reprojection mean "
                  f"{s['reprojection_px_mean']} px (p90 {s['reprojection_px_p90']})  silhouette IoU "
                  f"{s['silhouette_iou_mean']}  flags {s['flags']}  convergence {ch['convergence']['convergence_rate']}")
        print(f"  {len(doc['assumptions'])} assumption(s) recorded; time {perf['total_s']} s "
              f"({perf['seconds_per_character_frame']} s per character-frame), peak memory {perf['peak_memory_mb']} MB")
        print("This is a candidate scene plan. It is not visually accepted and not QC-checked.")
        return 0
    if ns.recon_cmd in ("stability", "stabilize", "compare-stability"):
        return _cmd_stability(pipe, ns, prog)
    if ns.recon_cmd == "auto":
        return _cmd_recon_auto(pipe, ns, prog)
    if ns.recon_cmd == "diff":
        return _cmd_recon_diff(rec, ns)
    if ns.recon_cmd == "inspect":
        out = rec.inspect(record=ns.record)
        if ns.json:
            _print_json(out)
            return 0
        print(f"{out['path']}\n  {out['id']}  status {out['status']}" +
              (f" ({out['stale_reason']})" if out.get("stale_reason") else "") +
              ("  EXPERIMENTAL" if out.get("experimental") else ""))
        if out.get("error"):
            print(f"  error: {out['error']}")
        _print_assessment(out.get("assessment"), indent="  ")
        for sg in out.get("segments") or []:
            b = sg.get("boundary")
            print(f"  shot {sg['id']}: source frames {sg['source_frames'][0]}..{sg['source_frames'][1]} = Blender "
                  f"frames {sg['blender_frames'][0]}..{sg['blender_frames'][1]}"
                  + (f"  cut {b['status']}" + (f" by {b['by']}" if b.get("by") else "") + f" {b['detectors']}"
                     if b else "  (clip start)")
                  + f"  temporal terms: {sg['independence']['temporal_terms']}"
                  + ("  NO CHARACTER (camera only)" if sg.get("no_character") else "")
                  + (f"  [{sg['origin']['mode']}" + (f" from {sg['origin']['from']}" if sg["origin"].get("from")
                                                      else "") + "]" if sg.get("origin") else ""))
        if out.get("coverage"):
            cov = out["coverage"]
            print(f"  coverage: {cov['covered_frames']} of {cov['source_frames']} source frames"
                  + (", exact" if cov["exact"] else f", NOT EXACT (gaps {cov['gaps']}, overlaps {cov['overlaps']})"))
        for ch in out.get("characters") or []:
            print(f"  {ch['character']} <- {ch['track_id']} [{ch['mapping_status']}]"
                  + (f" shot {ch['segment']}" if ch.get("segment") else "") + f" {ch['summary']}")
        for a in out.get("assumptions") or []:
            print(f"  assumption {a['where']}: {a['value']!r} ({a['status']})")
        return 0
    if ns.recon_cmd == "preview":
        res = rec.preview(record=ns.record, frames=ns.frames, count=ns.count)
        print(f"Previews of frames {res['frames']} in {res['folder']}")
        for f in res["files"]:
            print(f"  {f}")
        return 0
    res = rec.export_plan(ns.out, record=ns.record)
    print(f"Scene plan written: {res['plan']}  (plan sha {res['plan_sha256'][:16]})"
          + ("  EXPERIMENTAL candidate (not production-ready)" if res["experimental"] else ""))
    return 0


def _cmd_recon_diff(rec, ns) -> int:
    """(v0.8 R1) yb reconstruct diff BEFORE AFTER. Reads records and plans; writes only --out."""
    from . import motionquality as MQ
    from . import recondiff as RD
    from .fsutil import read_json, sha256_file, write_json_new
    from .sceneplan import validate_plan
    _new_out(ns.out)
    task_id, state, task_dir = rec._load("reconstruct inspect")
    _, spec = rec._spec()

    def load(rid):
        try:
            path, doc = rec._record(state, task_dir, rid)
        except StateError:
            return None
        cd = path.parent / "corrections"
        return doc, [(f.stem, read_json(f)) for f in sorted(cd.glob("*.json"))] if cd.is_dir() else []

    def side(ref, override):
        p = Path(ref)
        if p.is_file() and p.name != "reconstruction.json":
            return {"record": None, "plan": override or p, "doc": None}
        path, doc = rec._record(state, task_dir, ref)
        return {"record": doc["id"], "plan": override or path.parent / "scene_plan.json", "doc": doc}
    A, B = side(ns.before, ns.plan_before), side(ns.after, ns.plan_after)
    plans = [validate_plan(read_json(Path(x["plan"])), spec=spec) for x in (A, B)]
    frames = None
    if ns.frames:
        try:
            lo, hi = (int(v) for v in (ns.frames.split("-") if "-" in ns.frames else (ns.frames, ns.frames)))
        except ValueError:
            raise ValidationError(f"--frames must be A-B, not {ns.frames!r}", code="usage") from None
        frames = range(lo, hi + 1)
    declared, line = RD.declared_changes(load, B["record"], A["record"]) if B["record"] else ([], [])
    det = {}
    doc = B["doc"] or A["doc"]
    if doc and state.get("vision"):
        _, _, obs = rec._observations(state, task_dir)
        for sg in doc.get("segments") or []:
            for c in (sg.get("solver_result") or {}).get("characters") or []:
                det[c["character"]] = MQ.detections_of(obs, c["track_id"])
    contacts = None
    if ns.contacts:
        from . import contacts as C
        contacts = C.validate(read_json(ns.contacts))
    rep = RD.diff(*plans, spec, characters=[c.strip() for c in ns.character.split(",")] if ns.character else None,
                  frames=frames, declared=declared, detections=det, contacts=contacts, mask_step=ns.masks)
    rep["inputs"] = {k: {"record": x["record"], "plan": str(x["plan"]), "plan_sha256": sha256_file(Path(x["plan"]))}
                     for k, x in (("before", A), ("after", B))}
    rep["task_id"], rep["lineage"] = task_id, line
    if ns.out:
        write_json_new(ns.out, rep)
    if ns.json:
        _print_json(rep)
        return 0
    print(f"Difference {A['record'] or A['plan']} -> {B['record'] or B['plan']} (neither side is ground truth)")
    for x in line:
        print(f"  chain: {x['record']}  {x['step']}" + (f"  corrections {x['corrections']}" if x.get("corrections")
                                                         else ""))
    for sid, c in rep["camera"].items():
        print(f"  shot {sid} camera: {'CHANGED' if c['changed'] else 'identical'}"
              + (f" (up to {c['max_position_cm']} cm, {c['max_rotation_deg']} deg)" if c["changed"] else ""))
    for root, parts in rep["characters"].items():
        for r in parts:
            un = r["changed_without_declared_correction"]
            print(f"  {root} shot {r['shot']}: {r['frames_changed']} frame(s) changed"
                  + (f", source {r['changed_range'][0]}-{r['changed_range'][1]}" if r["changed_range"] else "")
                  + (f"; {len(un)} without a declared correction" if un else ""))
            for k in ("self_collision", "collision"):
                if r.get(k):
                    b, a = r[k]["before"], r[k]["after"]
                    print(f"    {k.replace('_', ' ')}: {b['frames']} frames, max {b['max_cm']} cm -> {a['frames']} "
                          f"frames, max {a['max_cm']} cm")
            for e in sorted(r["intervals"], key=lambda e: (e["unit"], -abs(e["peak"]) * e["frames"]))[:40]:
                if "rotation" in e["channel"]:
                    continue
                print(f"    {e['channel']:<34} source {e['source_frames'][0]}-{e['source_frames'][1]}: peak "
                      f"{e['peak']} {e['unit']} at {e['peak_frame']}, mean {e['mean_abs']}"
                      + ("  UNDECLARED" if e["undeclared"] else ""))
    if ns.out:
        print(f"Report: {ns.out}")
    return 0


def _cmd_recon_auto(pipe: Pipeline, ns, prog) -> int:
    """(v0.7 R13) yb reconstruct auto."""
    from .reconauto import AutoReconstruction
    res = AutoReconstruction(pipe).run(constraints=ns.constraints, corrections=ns.corrections,
                                       calibration=ns.calibration, stabilize=ns.stabilize, run=ns.run, note=ns.note,
                                       progress=prog)
    d = res["document"]
    if ns.json:
        _print_json({"run": d["run"], "result": str(res["result"]), "stages": d["stages"], "records": d["records"],
                     "final_record": d["final_record"], "automation": d["automation"],
                     "pose_gate": d.get("pose_gate"),
                     "review_required": d["review_required"], "review_reasons": d["review_reasons"]})
        return 0
    print(f"Reconstruction run {d['run']} ({d['seconds']} s): {res['result']}")
    for name, st in d["stages"].items():
        print(f"  {name:<12} {st}" + (f"  {', '.join(d['records'][name])}" if d["records"].get(name) else ""))
    print(f"  final record {d['final_record']} (a candidate; nothing selected)")
    print(f"  automation: {d['automation']}; declared or assumed inputs: {len(d['declared_or_assumed_inputs'])}, "
          f"confirmed by a person: {len(d['human_confirmed_inputs'])}")
    print(f"  pose gate: {(d.get('pose_gate') or {}).get('status', 'not_checked').upper()} (internal, not official QC)")
    if d["review_required"]:
        print("  REVIEW REQUIRED:")
        for r in d["review_reasons"]:
            print(f"    - {r}")
    print(f"  visual review: {d['visual_review']}")
    return 0 if all(v != "failed" for v in d["stages"].values()) else 1


def _cmd_stability(pipe: Pipeline, ns, prog) -> int:
    """(v0.7 R12.1) yb reconstruct stability | stabilize | compare-stability."""
    import json as _json
    from .reconstabilize import Stabilization
    stb = Stabilization(pipe)
    chars = [c.strip() for c in ns.character.split(",") if c.strip()] if getattr(ns, "character", None) else None
    if ns.recon_cmd == "stability":
        res = stb.stability(record=ns.record, characters=chars, charts=not ns.no_charts)
        d = res["document"]
        if ns.json:
            _print_json({"report": str(res["report"]), "summary": d["summary"],
                         "stabilization_freshness": d["stabilization_freshness"]})
            return 0
        print(f"Motion diagnostics of {d['record']}: {res['report']}")
        fr = d["stabilization_freshness"]
        if fr["status"] != "not_stabilized":
            print(f"  stabilization provenance: {fr['status'].upper()}" + (f" ({'; '.join(fr['reasons'])})"
                                                                         if fr["reasons"] else ""))
        for sid, chs in d["summary"].items():
            for root, sm in chs.items():
                if sm.get("note"):
                    print(f"  shot {sid} {root}: {sm['note']}")
                    continue
                print(f"  shot {sid} {root} frames {sm['frames'][0]}..{sm['frames'][1]}: torso (world) high-frequency "
                      f"median {sm['torso_world_hf_deg']['median']} deg, head (relative) "
                      f"{sm['head_relative_hf_deg']['median']} deg, root {sm['root_hf_mm']['median']} mm"
                      + (f", unsupported image motion median {sm['instability_permille_h']['median']} per mille of "
                         f"the figure's height" if sm.get("instability_permille_h") else ""))
                for iv in sm.get("intervals") or []:
                    print(f"    unstable interval {iv['frames'][0]}..{iv['frames'][1]} peak {iv['peak_permille_h']} "
                          f"per mille, parts {iv.get('parts')}")
        print("Diagnostics, not QC thresholds: a lower jitter number alone is not proof of a better motion.")
        return 0
    if ns.recon_cmd == "stabilize":
        ov = {}
        for item in ns.set:
            if "=" not in item:
                raise ValidationError(f"--set {item!r} must be NAME=VALUE", code="invalid_args")
            k, v = item.split("=", 1)
            try:
                ov[k.strip()] = _json.loads(v)
            except ValueError:
                raise ValidationError(f"--set {item!r}: the value must be JSON (a number, true/false, a list)",
                                      code="invalid_args") from None
        try:
            res = stb.stabilize(record=ns.record, profile=ns.profile, overrides=ov or None, characters=chars,
                                note=ns.note, progress=prog, reliability=ns.reliability,
                                allow_stabilized_input=ns.allow_stabilized_input)
        except (KeyError, ValueError) as e:
            raise ValidationError(str(e.args[0]) if e.args else str(e), code="invalid_args") from None
        st = res["document"]["stabilization"]
        if ns.json:
            _print_json({"id": res["id"], "record": str(res["record"]), "plan": str(res["plan"]),
                         "input": st["input"]["id"], "profile": st["profile"], "runtime_s": st["runtime_s"],
                         "reliability": st.get("reliability"), "quality": st["quality"]})
            return 0
        print(f"Stabilized candidate record {res['id']} (from {st['input']['id']}, profile {st['profile']}, "
              f"{st['runtime_s']} s): {res['record']}")
        if "reliability" in st:
            print(f"  landmark reliability: {st['reliability']['id'] if st['reliability'] else 'not used'}")
        for sid, chs in st["quality"].items():
            for root, q in chs.items():
                b, a = q["before"], q["after"]
                if b.get("note"):
                    print(f"  shot {sid} {root}: unchanged ({b['note']})")
                    continue
                print(f"  shot {sid} {root}: torso high-frequency {b['torso_world_hf_deg']['median']} -> "
                      f"{a['torso_world_hf_deg']['median']} deg, head {b['head_relative_hf_deg']['median']} -> "
                      f"{a['head_relative_hf_deg']['median']} deg, root {b['root_hf_mm']['median']} -> "
                      f"{a['root_hf_mm']['median']} mm")
        print("A candidate only: nothing was selected. Measure it (yb reconstruct compare-stability, compare, "
              "contact evaluate, collision check) and review the renders before using it.")
        return 0
    iv = None
    if ns.intervals:
        iv = []
        for part in ns.intervals.split(","):
            a, _, b = part.strip().partition("-")
            iv.append([int(a), int(b or a)])
    labels = [x.strip() for x in ns.labels.split(",")] if ns.labels else None
    if labels and len(labels) != len(ns.records):
        raise ValidationError("--labels needs one label per record", code="invalid_args")
    res = stb.compare(ns.records, intervals=iv, characters=chars, charts=not ns.no_charts, labels=labels,
                      reliability=ns.reliability)
    d = res["document"]
    if ns.json:
        _print_json({"report": str(res["report"]), "reliability": d.get("reliability"),
                     "records": [{k: r[k] for k in ("label", "record", "summary", "keypoint_errors_px",
                                                    "stabilization_freshness", "agreement")}
                                 for r in d["records"]]})
        return 0
    print(f"Stability comparison: {res['report']}")
    for r in d["records"]:
        print(f"  {r['label']} ({r['record']})" + ("" if r["stabilization_freshness"]["status"] != "stale" else
                                                   "  STALE stabilization: " +
                                                   "; ".join(r["stabilization_freshness"]["reasons"])))
        for sid, chs in r["summary"].items():
            for root, sm in chs.items():
                if sm.get("note"):
                    continue
                kp = r["keypoint_errors_px"].get(sid, {}).get(root, {}).get("_all_keypoints", {}).get("all", {})
                ag = ((r.get("agreement") or {}).get("segments", {}).get(sid, {}).get(root) or {})
                al = ag.get("_all_keypoints") or {}
                gr = ag.get("grounding") or {}
                print(f"    shot {sid} {root}: torso hf {sm['torso_world_hf_deg']['median']} deg, head "
                      f"{sm['head_relative_hf_deg']['median']} deg, root {sm['root_hf_mm']['median']} mm, keypoints "
                      f"median {kp.get('median')} px"
                      + (f" (reliable {al['reliable']['median']} px)" if al.get("reliable") else "")
                      + (f", image-motion error {al['velocity_error_px_median_of_keypoints']} px/frame"
                         if al.get("velocity_error_px_median_of_keypoints") is not None else "")
                      + ("".join(f", {sd} sole min {g['lowest_sole_mm']} mm ({g['frames_below_3mm']} frames < -3 mm)"
                                 for sd, g in gr.items())))
    if d.get("reliability"):
        print(f"  reliable keypoints: detections the reliability record {d['reliability']} classes reliable or "
              f"rapid_motion (derived evidence)")
    print("Diagnostics, not QC thresholds; errors against the detections include the detector's own noise.")
    return 0


def _print_metrics(m, indent="  "):
    for root, c in m["characters"].items():
        kp, pl = c["keypoint_error_px"], c["plausibility"]
        print(f"{indent}{root} [{c['posture']}, template {c['template']}]  keypoint error (reliable visible) median "
              f"{kp['reliable_visible']['median']} px, p90 {kp['reliable_visible']['p90']} px "
              f"(all detected median {kp['detected_all']['median']})")
        print(f"{indent}  plausibility mean {pl['mean_score']}  labels {pl['labels']}  issues {pl['issue_frames']}")
        print(f"{indent}  temporal p90 step {c['temporal']['max_angle_step_deg']['p90']} deg  limit saturation "
              f"{c['joint_limit_saturation']['fraction']:.0%} {list(c['joint_limit_saturation']['parameters'])[:4]}"
              f"  contact violations {c['contact_violation_frames']['value']}  proxy silhouette IoU "
              f"{c['silhouette_proxy_iou_mean']['value']}")
        print(f"{indent}  worst frames (plausibility) {[w['frame'] for w in pl['worst_frames']]}  (keypoints) "
              f"{[w['frame'] for w in c['worst_frames_keypoint_error']]}  worst regions "
              f"{[w['region'] for w in c['worst_body_regions']]}")


def _print_balanced(a):
    print(f"Balanced assessment (silhouette: {a['silhouette']}; baselines {a['baselines']}):")
    for root, crit in a["per_character"].items():
        print(f"  {root}:")
        for name, d in crit.items():
            if any(v is not None for v in d["values"].values()):
                vals = "  ".join(f"{rid[-7:]}={v}" for rid, v in d["values"].items())
                print(f"    {name:<26} {vals}")
    for rid, fails in a["blocked"].items():
        print(f"  blocked {rid}: " + "; ".join(f"{f['character']} {f['criterion']} {f['value']} vs {f['baseline']} "
                                               f"({f['against']})" for f in fails))
    print(f"  pareto front: {a['pareto_front']}")
    for t in a["tradeoffs"]:
        print(f"  trade-off {t['a']} better in {t['a_better']}; {t['b']} better in {t['b_better']}")
    print(f"  decision: {a['decision']}  recommended: {a['recommended']}  ({a['note']})")


def _cmd_benchmark(rec, ns, prog) -> int:
    from .reconbench import Benchmark, headline
    bench = Benchmark(rec)
    if ns.video is not None:
        if ns.record or ns.every != 1 or ns.percent is not None:
            raise ValidationError("--record, --every and --percent do not apply to --video")
        res = bench.video(ns.video, label=ns.label, out=ns.out, device=ns.device, max_frames=ns.max_frames,
                          progress=prog)
    else:
        if ns.label or ns.out or ns.device or ns.max_frames is not None:
            raise ValidationError("--label, --out, --device and --max-frames apply only to --video")
        res = bench.candidate(record=ns.record, every=ns.every, percent=ns.percent, progress=prog)
    doc = res["document"]
    if ns.json:
        _print_json({"folder": str(res["folder"]), "mode": doc["mode"], "label": doc["label"],
                     "summary": {k: headline(v) for k, v in doc["summary"]["figures"].items()},
                     "sheet": doc["files"]["sheet"]})
        return 0
    print(f"Benchmark of {doc['label']} ({doc['mode']}, {doc['summary']['frames']} frames, "
          f"{doc['method']['half_size'][0]}x{doc['method']['half_size'][1]}): {res['folder']}")
    print("  Our diagnostics, not official QC. Sample numbers are context, not thresholds.")
    cols = (("iou_median", "IoU med", "{:.2f}"), ("iou_p10", "p10", "{:.2f}"), ("iou_min", "min", "{:.2f}"),
            ("centre_distance", "centre", "{:.3f}"), ("top_edge_offset", "top", "{:+.3f}"),
            ("bottom_edge_offset", "bottom", "{:+.3f}"), ("height_ratio", "height", "{:.2f}"),
            ("width_ratio", "width", "{:.2f}"), ("area_ratio", "area", "{:.2f}"))

    def row(name, h, frames):
        cells = "".join(f"{('n/a' if h.get(k) is None else fmt.format(h[k])):>9}" for k, _, fmt in cols)
        bands = "" if h.get("eye_band_frames") is None else f"   eye {h['eye_band_frames']}/{frames} chest {h['chest_band_frames']}/{frames}"
        return f"  {name:<22}{cells}{bands}"
    print(f"  {'':<22}" + "".join(f"{t:>9}" for _, t, _ in cols))
    for key, fig in doc["summary"]["figures"].items():
        h = headline(fig)
        print(row(key, h, h["frames"]))
    ctx = doc.get("reference_context")
    if ctx:
        print("  Reference samples, measured with this command (for orientation only):")
        for sid, s in ctx["samples"].items():
            for key, h in s["figures"].items():
                print(row(f"{sid} {key}", h, h.get("frames")))
    if doc.get("segments"):
        cov = doc.get("coverage") or {}
        print(f"  Shots (each measured on its own; source frames covered {cov.get('covered_frames')} of "
              f"{cov.get('source_frames')}{', exact' if cov.get('exact') else ', NOT EXACT'}):")
        for sd in doc["segments"]:
            print(f"    shot {sd['segment']}: source frames {sd['source_frames'][0]}..{sd['source_frames'][1]}, "
                  f"{sd['frames_measured']} measured, characters {sd['characters']}"
                  + (f"; sheet {res['folder'] / sd['sheet']}" if sd.get("sheet") else ""))
        if doc.get("shot_render"):
            print(f"  Shot switching in the render: {doc['shot_render']['verdict']}")
        return 0
    if doc["files"]["sheet"]:
        print(f"  Contact sheet: {res['folder'] / doc['files']['sheet']}")
    return 0


def _cmd_reconstruct_v06(rec, ns, prog) -> int:
    from .recondiag import Diagnostics
    if ns.recon_cmd == "correct":
        res = rec.correct(ns.corrections)
        if ns.json:
            _print_json(res)
            return 0
        print(f"Corrections stored (read-only): {res['stored']}  sha {res['sha256'][:16]}  by {res['author']}")
        print(f"  entries {res['entries']}; use them with: yb reconstruct fit CONSTRAINTS --corrections {res['stored']}")
        return 0
    if ns.recon_cmd == "assess":
        res = rec.assess(record=ns.record, segment=ns.segment)
        if ns.json:
            _print_json(res)
            return 0
        print(f"{res['path']}  (measured; not official QC)")
        if res.get("multi_shot"):
            cov = res["coverage"]
            print(f"  coverage: {cov['covered_frames']} of {cov['source_frames']} source frames"
                  + (", exact" if cov["exact"] else f", NOT EXACT (gaps {cov['gaps']}, overlaps {cov['overlaps']})"))
            for sg in res["segments"]:
                og = sg.get("origin") or {}
                print(f"  shot {sg['segment']}: source frames {sg['source_frames'][0]}..{sg['source_frames'][1]}"
                      + (f"  [{og['mode']}" + (f" from {og['from']}" if og.get("from") else "") + "]" if og else "")
                      + ("  no character (camera only): nothing to measure" if sg.get("no_character") else ""))
                _print_metrics(sg["metrics"], indent="    ")
            print(f"  {res['temporal_note']}")
            _print_physical(res["physical"])
            return 0
        _print_metrics(res["metrics"])
        _print_physical(res["physical"])
        return 0
    if ns.recon_cmd == "problems":
        res = rec.problems(record=ns.record, segment=ns.segment)
        if ns.json:
            _print_json(res)
            return 0
        print(f"{res['path']}")
        for c in res["characters"]:
            print(f"  {c['character']} <- {c['track_id']}" + (f" (shot {c['segment']})" if c.get("segment") else "")
                  + ": worst plausibility frames "
                  f"{[(w['frame'], w['issues']) for w in c['worst_frames_plausibility'][:3]]}; worst regions "
                  f"{c['worst_body_regions']}; torso {c['torso_estimate']}")
        print("Human inputs needed (values are requested, not filled in):")
        for r in res["required_inputs"]:
            print(f"  - {r['character'] or 'scene'}: {r['input']} -- {r['why']}; look at frames {r['reference_frames']}")
        print(res["note"])
        return 0
    if ns.recon_cmd == "compare":
        res = rec.compare(ns.records, baselines=ns.baselines, segment=ns.segment)
        if ns.json:
            _print_json(res)
            return 0
        # (v0.7 R4) multi-shot records without --segment: one comparison per shot, never mixed
        for part in (res["segments"] if res.get("multi_shot") and "metrics" not in res else [res]):
            if part.get("segment") and "metrics" not in res:
                print(f"=== shot {part['segment']}: source frames {part['source_frames'][0]}.."
                      f"{part['source_frames'][1]} ===")
            for n in part.get("notes") or []:
                print(f"  note: {n}")
            if part.get("no_character"):
                print("  no character in this shot: nothing to compare")
                continue
            for m in part["metrics"]:
                print(f"{m['record']}  (solver {m['solver_version']}, profile {m['profile']})"
                      + (f"  shot {m['segment']}: source frames {m['source_frames'][0]}..{m['source_frames'][1]}"
                         if m.get("segment") else ""))
                _print_metrics(m)
            print("Legacy ranking (" + part["rule"] + "):")
            for i, (rid, key) in enumerate(part["ranking"], 1):
                print(f"  {i}. {rid}  {key}")
            _print_balanced(part["assessment"])
        for rid, d in res["physical"].items():
            print(f"--- {rid} ({res['physical_note']})")
            _print_physical(d)
        if res.get("note"):
            print(res["note"])
        return 0
    if ns.recon_cmd == "findings":
        from .fsutil import read_json, write_json_new
        _new_out(ns.out)
        d = rec.physical(ns.record, contacts=read_json(Path(ns.contacts)) if ns.contacts else None)
        if ns.out:
            write_json_new(Path(ns.out), d)
        if ns.json:
            _print_json(d)
        else:
            print(f"{d['record']}")
            _print_physical(d, limit=1000)
        return 0
    if ns.recon_cmd == "refine":
        res = rec.refine(record=ns.record, limits={"max_rounds": ns.max_rounds, "max_candidates": ns.max_candidates,
                                                   "time_budget_s": ns.time_budget}, progress=prog, note=ns.note,
                         v05_baseline=not ns.no_v05_baseline, rendered_frames=ns.rendered_frames,
                         segment=ns.segment)
        d = res["document"]
        if d.get("multi_shot"):                   # (v0.7 R4) one refinement per shot
            if ns.json:
                _print_json({"session": str(res["session"]), "multi_shot": True, "recommended": d["recommended"],
                             "decision": d["decision"], "stopped": d["stopped"], "fits": d["fits"],
                             "segments": [{"segment": s["segment"], "skipped": s.get("skipped"),
                                           "ranking": s.get("ranking"),
                                           "pareto_front": (s.get("assessment") or {}).get("pareto_front"),
                                           "blocked": (s.get("assessment") or {}).get("blocked")}
                                          for s in d["segments"]]})
                return 0
            print(f"Refinement session {res['session']}: {d['fits']} candidate fit(s) over "
                  f"{len(d['segments'])} shot(s)")
            for s in d["segments"]:
                print(f"=== shot {s['segment']}: source frames {s['source_frames'][0]}..{s['source_frames'][1]} ===")
                if s.get("skipped"):
                    print(f"  not refined: {s['skipped']}")
                    continue
                print(f"  {s['fits']} candidate fit(s), stopped: {s['stopped']}")
                for c in s["candidates"]:
                    print(f"  {c['spec']['name']:<40} {c['status']:<9} {c.get('record') or ''}  "
                          f"{c.get('key') or c.get('error')}")
                _print_balanced(s["assessment"])
                print(f"  Recommended for shot {s['segment']}: {s['recommended']}")
            print(d["recommendation_note"])
            return 0
        if ns.json:
            _print_json({"session": str(res["session"]), "recommended": d["recommended"], "decision": d["decision"],
                         "ranking": d["ranking"], "stopped": d["stopped"],
                         "pareto_front": d["assessment"]["pareto_front"], "blocked": d["assessment"]["blocked"]})
            return 0
        print(f"Refinement session {res['session']}: {d['fits']} candidate fit(s), stopped: {d['stopped']}")
        for c in d["candidates"]:
            print(f"  {c['spec']['name']:<40} {c['status']:<9} {c.get('record') or ''}  {c.get('key') or c.get('error')}")
        _print_balanced(d["assessment"])
        print(f"Recommended: {d['recommended']}  ({d['recommendation_note']})")
        return 0
    if ns.recon_cmd == "review-sheet":
        from .fsutil import read_json
        from .reconreview import make_sheets
        res = make_sheets(rec, read_json(ns.spec), ns.out, progress=prog)
        if ns.json:
            _print_json({"out_dir": str(res["out_dir"]), "files": res["index"]["files"]})
            return 0
        print(f"Review sheets in {res['out_dir']} ({res['index']['banner']})")
        for sh in res["index"]["sheets"]:
            print(f"  {sh['file']}  -- {sh['question']}")
        return 0
    if ns.recon_cmd == "select":
        res = rec.select(ns.record, note=ns.note, by=ns.by)
        print(f"Current reconstruction: {res['selected']} (was {res['previous']})")
        for ch in res["changes"]:
            print(f"  {ch}")
        return 0
    res = Diagnostics(rec).run(record=ns.record, frames=ns.frames, count=ns.count, percent=100 if ns.full else 50,
                               progress=prog)
    print(f"Diagnostics of {res['report']['record']} frames {res['report']['frames']}: {res['folder']}")
    for root, s in res["report"]["rendered_summary"].items():
        print(f"  {root}: rendered visible-region IoU mean {s['rendered_iou_visible_mean']} "
              f"(min {s['rendered_iou_visible_min']}, {s['frames']} frames)  [rendered, not official QC]")
    for f in res["panels"]:
        print(f"  {f}")
    return 0


def _print_physical(d, limit=12):
    """(v0.8 R2) Physical findings and the internal pose gate."""
    from . import visualfindings as VF
    for ln in VF.text(d, limit):
        print("  " + ln)


def _print_assessment(a, indent=""):
    """(v0.5.1) The independent status records of a reconstruction."""
    if not a:
        return
    if "actor_mapping" not in a:
        print(f"{indent}{a.get('note')}")
        return
    print(f"{indent}Status records (independent):")
    for k in ("actor_mapping", "solver_convergence", "reconstruction_quality", "visual_review", "official_qc",
              "submission_readiness"):
        print(f"{indent}  {k:<24} {(a.get(k) or {}).get('status')}")
    print(f"{indent}  {'production_ready':<24} {'YES' if a.get('production_ready') else 'NO'}"
          + ("  (EXPERIMENTAL candidate)" if a.get("experimental") else ""))


def cmd_future(pipe: Pipeline, ns) -> int:
    spec = FUTURE_BY_NAME[ns.command]
    raise NotImplementedInVersion(f"'{spec.name}' is not implemented in pipeline {__version__} "
                                  f"({spec.summary}; planned to run after stage '{spec.requires_stage}'). "
                                  f"Nothing was changed.")


def cmd_reference(pipe, ns) -> int:
    """(v0.7 R3-A) Reference regression cases in their own benchmark workspaces. `pipe` (the configured pipeline) is
    not used: every case has its own configuration and never touches the active production task."""
    from . import refregress as RR
    prog = (lambda m: print(f"  {m}", flush=True, file=sys.stderr if getattr(ns, "json", False) else sys.stdout))
    if ns.ref_cmd == "list":
        doc = RR.load_cases()
        if ns.json:
            _print_json({"cases": {k: {"task_id": v["task_id"], "config": v["config"]} for k, v in doc["cases"].items()},
                         "held_out": doc["held_out"]})
            return 0
        for cid, c in doc["cases"].items():
            st = RR.ReferenceCase(cid).status()
            print(f"{cid}: {c['description']}")
            print(f"  workspace {st['root']}; prepared {'yes' if st['prepared'] else 'no'}; "
                  f"{len(st['records'])} regression record(s)")
        print(f"Held out (never run, never opened): {', '.join(doc['held_out'])}")
        return 0
    case = RR.ReferenceCase(ns.case)
    if ns.ref_cmd == "prepare":
        res = case.prepare()
    elif ns.ref_cmd == "observe":
        res = case.observe(device=ns.device, progress=prog)
    elif ns.ref_cmd == "reconstruct":
        res = case.reconstruct(ns.constraints, progress=prog)
    elif ns.ref_cmd == "compare":
        out = case.compare(record=ns.record, device=ns.device, progress=prog)
        if ns.json:
            _print_json({"path": str(out["path"]), "findings": out["document"]["findings"]})
            return 0
        print("\n".join(RR.summary_lines(out["document"])))
        print(f"Regression record: {out['path']}")
        return 0
    elif ns.ref_cmd == "run":
        case.observe(device=ns.device, progress=prog)
        case.reconstruct(ns.constraints, progress=prog)
        out = case.compare(device=ns.device, progress=prog)
        print("\n".join(RR.summary_lines(out["document"])))
        print(f"Regression record: {out['path']}")
        return 0
    else:
        res = case.status()
    if ns.json:
        _print_json(res)
        return 0
    if ns.ref_cmd == "prepare":
        print(f"Reference case {res['case']}: {res['root']}")
        for m in res["materials"]:
            print(f"  {m['role']:<16}{m['name']:<24}sha {m['sha256'][:16]}  "
                  f"{'copied' if m['copied_now'] else 'already there, verified'}")
        print(f"  task ZIP {res['zip']} ({'made' if res['zip_made_now'] else 'already there'})")
        bad = [p for p, v in res["preserved"].items() if v["unchanged"] is False or not v["present"]]
        print("  original sample files: unchanged" if not bad else f"  original sample files CHANGED: {bad}")
    elif ns.ref_cmd == "observe":
        print(f"Reference case {res['case']} (task {res['task_id']}): observations {res['observations']}")
        for s in res.get("segments") or []:
            print(f"  shot {s['id']}: source frames {s['first_frame']}..{s['last_frame']} "
                  f"({s['frames']} frame(s); {s['starts_at']}); tracks {s.get('tracks')}")
        print(f"  draft constraints: {res['draft']}")
    elif ns.ref_cmd == "reconstruct":
        print(f"Reference case {res['case']}: record {res['record']}; benchmark {res['benchmark']}")
    else:
        print(f"Reference case {res['case']}: {res['root']}; prepared {'yes' if res['prepared'] else 'no'}")
        for p in res["records"]:
            print(f"  {p}")
        for f in ((res.get("latest") or {}).get("findings") or []):
            print(f"  - {f['text']}")
    return 0


HANDLERS = {"init": cmd_init, "status": cmd_status, "analyze": cmd_analyze, "extract": cmd_extract,
            "archive": cmd_archive, "restore": cmd_restore, "doctor": cmd_doctor, "env": cmd_env,
            "scene": cmd_scene, "build": cmd_build, "appearance": cmd_appearance, "environment": cmd_environment, "contact": cmd_contact, "collision": cmd_collision, "occlusion": cmd_occlusion, "render": cmd_render, "actors": cmd_actors, "pack": cmd_pack, "qc": cmd_qc, "align-review": cmd_align_review,
            "release": cmd_release, "vision": cmd_vision, "camera": cmd_camera, "reconstruct": cmd_reconstruct, "reference": cmd_reference,
            **{spec.name: cmd_future for spec in FUTURE_COMMANDS}}


def cmd_isolation(cfg, ns) -> int:
    d = isolation.describe(cfg)
    if ns.json:
        _print_json(d)
    else:
        print(f"Configuration {d['config']} (role {d['role']}; {isolation.ENV} "
              f"{'required' if d['isolation_required'] else 'not set'})")
        for k, v in d["write_folders"].items():
            print(f"  writes {k:12s} {v}")
        for c in d["conflicts"]:
            print(f"  conflict: {c['folder']} touches the protected {c['protected']} {c['protected_path']}")
        print("Isolated from the production workspace." if d["isolated"] else "NOT isolated: commands write to production."
              if d["conflicts"] else "Separate folders, but not declared as a benchmark workspace.")
    return 0 if d["isolated"] else isolation.IsolationError.exit_code


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = build_parser()
    ns, extra = parser.parse_known_args(argv)
    if extra and ns.command not in FUTURE_BY_NAME:  # placeholder commands accept (and ignore) anything
        parser.error(f"unrecognized arguments: {' '.join(extra)}")
    pipe = None
    try:
        cfg = load_config(ns.config)
        if ns.command == "isolation":
            return cmd_isolation(cfg, ns)
        isolation.enforce(cfg)
        isolation.enforce_arguments(cfg, ns)     # before the pipeline exists: a refusal is not logged anywhere
        if ns.command in ("run", "set"):          # they make the pipeline object of the task's own workspace
            from . import wfcli
            return {"run": wfcli.cmd_run, "set": wfcli.cmd_set}[ns.command](cfg, ns)
        if ns.command == "inspect":
            return cmd_inspect(cfg, ns)
        if ns.command == "contact" and ns.contact_cmd == "body":
            return cmd_contact_body(cfg, ns)
        pipe = Pipeline(cfg)
        return HANDLERS[ns.command](pipe, ns)
    except PipelineError as exc:
        print(f"error [{exc.code}]: {exc}", file=sys.stderr)
        if pipe is not None and not isinstance(exc, NOT_RECORDED):
            pipe.record_failure(ns.command, exc)
        return exc.exit_code
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
