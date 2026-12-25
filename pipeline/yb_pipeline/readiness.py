"""Internal readiness gate (schema `yb.readiness/1`): docs/QC_READINESS_REQUIREMENTS.md R0-R8.

`evaluate()` is a pure function over (a) the official QC output exactly as the kit wrote it and (b) the pipeline's
own records. It never reads the official score (R0.1) and it fails closed: missing evidence, an unexpected format or
an exception is a blocker, never a pass. The official output is not modified.
"""
from __future__ import annotations

import json
from pathlib import Path

READINESS_SCHEMA = "yb.readiness/1"
FORBIDDEN_FINDINGS = ("decode_failed", "rebuild_skipped", "rebuild_unverified", "alignment_unverified")
EFFRES_DECODE_FAILED = "抽帧失败"
MAX_MATRIX_DIFF = 1e-4
# Blender's message when it wrote `name.blend@` and could not rename it over `name.blend` (seen intermittently on this
# machine's drive D:, also with an empty scene). The kit's rebuild script saves once and does not try again.
SAVE_ERROR_MARKER = "Cannot change old file (file saved with @)"


def load_qc_output(qc_out: Path) -> dict:
    """Read the official run_qc.py output folder. Missing files are recorded as None (fail closed later)."""
    qc_out = Path(qc_out)
    result = {"qc_out": str(qc_out), "summary_item": None, "report_dir": None, "raw": None,
              "execution_issues": None, "commands": None, "load_errors": []}

    def read(path):
        try:
            return json.loads(Path(path).read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as exc:
            result["load_errors"].append(f"{Path(path).name}: {exc}")
            return None

    summary = read(qc_out / "summary.json")
    items = (summary or {}).get("items") if isinstance(summary, dict) else None
    if not items or len(items) != 1:
        result["load_errors"].append("summary.json must list exactly one package")
        return result
    item = items[0]
    result["summary_item"] = item
    rep = Path(item.get("report_dir") or "")
    result["report_dir"] = str(rep)
    if not rep.is_dir():
        result["load_errors"].append(f"report folder missing: {rep}")
        return result
    result["raw"] = read(rep / "raw.qc.json")
    result["execution_issues"] = read(rep / "execution-issues.json") if (rep / "execution-issues.json").is_file() else None
    if result["execution_issues"] is None:
        result["load_errors"].append("execution-issues.json missing")
    result["commands"] = read(rep / "commands.json") if (rep / "commands.json").is_file() else None
    return result


def rebuild_save_error(qc: dict) -> bool:
    """True only when the official run's rebuild did not produce a scene and the error the kit recorded for it is
    Blender's save-rename error. Read from the kit's own raw.qc.json; any other rebuild failure, and a missing or
    unreadable report, is False. This decides whether the QC stage may run the official QC again (`[qc]
    save_error_retries`); it never changes a result."""
    raw = qc.get("raw")
    layers = raw.get("layers") if isinstance(raw, dict) else None
    manifest = layers.get("manifest") if isinstance(layers, dict) else None
    rb = manifest.get("rebuild") if isinstance(manifest, dict) else None
    if not isinstance(rb, dict) or rb.get("rebuilt") is not False:
        return False
    return isinstance(rb.get("error"), str) and SAVE_ERROR_MARKER in rb["error"]


def official_record(qc: dict) -> dict:
    """The `official_qc` block: copied from the kit's own files, never interpreted (R0)."""
    item, raw = qc.get("summary_item") or {}, qc.get("raw") or {}
    findings = raw.get("findings") if isinstance(raw.get("findings"), list) else []
    return {"status": item.get("status"), "machine_status": item.get("machine_status"), "score": item.get("score"),
            "verdict": item.get("verdict") or raw.get("verdict"), "qc_version": raw.get("qc_version"),
            "incomplete_reasons": item.get("incomplete_reasons") or [], "reasons": item.get("reasons") or [],
            "needs_review": item.get("needs_review"),
            "findings": [{"id": f.get("id"), "level": f.get("level"), "msg": f.get("msg")} for f in findings
                         if isinstance(f, dict)],
            "report_dir": qc.get("report_dir"), "qc_out": qc.get("qc_out"),
            "input_sha256": item.get("input_sha256")}


def scan_scene_json(doc) -> list[str]:
    """R6.3: content of scene.json that could carry code or files and must be held for a human."""
    if not isinstance(doc, dict):
        return ["scene.json is not a JSON object"]
    holds = []
    if doc.get("texts"):
        holds.append(f"text blocks: {sorted(doc['texts'])[:5]}")
    if doc.get("embedded_files"):
        holds.append(f"embedded files: {sorted(doc['embedded_files'])[:5]}")
    objects = doc.get("objects")
    items = objects.values() if isinstance(objects, dict) else (objects or [])
    with_drivers = [o.get("name", "?") for o in items if isinstance(o, dict) and o.get("drivers")]
    if with_drivers:
        holds.append(f"drivers on: {with_drivers[:5]}")
    return holds


def _same_path(a, b) -> bool:
    try:
        return Path(a).resolve() == Path(b).resolve()
    except (TypeError, OSError):
        return False


def single_frame_characters(raw: dict) -> dict:
    """(v0.7 R14) {character: frame} of characters whose every part is shown on exactly one scene frame, and that
    frame is a whole shot by itself (the official geometry layer's cut_frames and frame range). From the official
    raw report only; anything missing gives {}."""
    g = ((raw or {}).get("layers") or {}).get("geometry") or {}
    try:
        f0, f1 = int(g["frame_start"]), int(g["frame_end"])
        cuts = sorted(int(c) for c in g.get("cut_frames") or [])
    except (KeyError, TypeError, ValueError):
        return {}
    bounds = [f0] + [c for c in cuts if f0 < c <= f1] + [f1 + 1]
    shots = [(a, b - 1) for a, b in zip(bounds, bounds[1:])]
    out = {}
    for root, c in (g.get("characters") or {}).items():
        spans = ((c or {}).get("visibility") or {}).get("spans") or {}
        frames = {f for sp in spans.values() for a, b in sp for f in range(int(a), int(b) + 1)}
        if len(frames) == 1:
            f = next(iter(frames))
            if any(a == b == f for a, b in shots):
                out[root] = f
    return out


def alignment_review_items(raw: dict) -> dict:
    """(v0.7 R14) The characters whose alignment the official layer could not conclude, with their measured values:
    {character: {mean_iou, scored_frames, visible_frames, single_frame (bool), frame}}."""
    al = ((raw or {}).get("layers") or {}).get("alignment") or {}
    single = single_frame_characters(raw)
    items = {}
    for root, c in (al.get("characters") or {}).items():
        if isinstance(c, dict) and c.get("conclusive") is False:
            items[root] = {"mean_iou": c.get("mean_iou"), "scored_frames": c.get("scored_frames"),
                           "visible_frames": c.get("visible_frames"), "single_frame": root in single,
                           "frame": single.get(root)}
    return items


def alignment_review_status(raw: dict, review: dict | None, package_sha256: str | None) -> dict:
    """(v0.7 R14) Whether a recorded human review covers the alignment_unverified finding: the alignment layer ran;
    every inconclusive character is in a genuinely single-frame shot; the review is an approval by a named person of
    this package (SHA-256), lists exactly those characters with the measured IoU unchanged, and accepts every
    character below ALIGN_REVIEW_LOW_IOU explicitly. Anything else: not satisfied, with the reason."""
    al = ((raw or {}).get("layers") or {}).get("alignment") or {}
    if al.get("available") is not True:
        return {"satisfied": False, "detail": "the alignment layer did not execute"}
    items = alignment_review_items(raw)
    multi = sorted(r for r, it in items.items() if not it["single_frame"])
    if multi:
        return {"satisfied": False, "detail": f"inconclusive alignment in multi-frame shots (no review possible): {multi}"}
    if not items:
        return {"satisfied": False, "detail": "alignment_unverified without inconclusive characters in the layer"}
    pending = {r: it["mean_iou"] for r, it in items.items()}
    if not review:
        return {"satisfied": False, "detail": f"single-frame alignment needs a human visual review: {pending} "
                                              "(yb align-review)"}
    if review.get("package_sha256") != package_sha256:
        return {"satisfied": False, "detail": "the single-frame alignment review was made for another package"}
    if review.get("decision") != "approve" or not review.get("reviewer") or not review.get("reason"):
        return {"satisfied": False, "detail": f"single-frame alignment review decision={review.get('decision')}"}
    rc = review.get("characters") or {}
    if set(rc) != set(items):
        return {"satisfied": False, "detail": f"the review covers {sorted(rc)}, the package needs {sorted(items)}"}
    for r, it in items.items():
        if rc[r].get("mean_iou") != it["mean_iou"]:
            return {"satisfied": False, "detail": f"{r}: reviewed IoU {rc[r].get('mean_iou')} != measured {it['mean_iou']}"}
        low = it["mean_iou"] is None or it["mean_iou"] < ALIGN_REVIEW_LOW_IOU
        if low and rc[r].get("accept_low_iou") is not True:
            return {"satisfied": False, "detail": f"{r}: IoU {it['mean_iou']} below {ALIGN_REVIEW_LOW_IOU} not accepted "
                                                  "explicitly (--accept-low)"}
    return {"satisfied": True, "detail": f"reviewed by {review['reviewer']} at {review.get('reviewed_at')}: {pending}"}


ALIGN_REVIEW_LOW_IOU = 0.5     # the official alignment veto line (align.py); a lower single-frame IoU needs --accept-low


def evaluate(qc: dict, ctx: dict) -> dict:
    """ctx keys (all produced by the pipeline, see production.py):
    tools {blender, ffmpeg, ffprobe}, approved_sha256, qc_argv, require_alignment,
    environment_ok, environment_problems, environment_at_qc, environment_now, kit_integrity_ok, kit_problems,
    package {status, sha256, check{ok, problems}, task_id}, package_scene_holds,
    render {status, blend_sha256, manifest_ok, matches_source}, working_blend_sha256,
    mapping {status, complete, problems}, package_white_packets_match."""
    checks: dict[str, dict] = {}

    def check(rid, ok, detail=""):
        checks[rid] = {"ok": bool(ok), "detail": detail}

    try:
        _evaluate(qc, ctx, check)
    except Exception as exc:  # noqa: BLE001 - fail closed on anything unexpected
        check("R0.2", False, f"readiness evaluation failed: {type(exc).__name__}: {exc}")
    blockers = [{"id": rid, "detail": c["detail"]} for rid, c in checks.items() if not c["ok"]]
    return {"schema": READINESS_SCHEMA, "ready": not blockers and bool(checks), "blockers": blockers,
            "checks": checks}


def _evaluate(qc, ctx, check):
    raw = qc.get("raw")
    item = qc.get("summary_item") or {}
    check("R0.load", not qc.get("load_errors") and isinstance(raw, dict),
          "; ".join(qc.get("load_errors") or []) or ("raw.qc.json missing" if not isinstance(raw, dict) else ""))
    raw = raw if isinstance(raw, dict) else {}
    layers = raw.get("layers") if isinstance(raw.get("layers"), dict) else {}
    findings = [f for f in raw.get("findings", []) if isinstance(f, dict)] if isinstance(raw.get("findings"), list) else []
    ids = {f.get("id") for f in findings}

    # R1 environment
    check("R1.1", ctx.get("environment_ok") is True,
          "; ".join(ctx.get("environment_problems") or []) or ("" if ctx.get("environment_ok") else "not checked"))
    at, now = ctx.get("environment_at_qc"), ctx.get("environment_now")
    check("R1.3", bool(at) and at == now, "" if at and at == now else "environment fingerprint missing or changed since QC")
    # R2 mandatory algorithms executed
    issues = qc.get("execution_issues")
    check("R2.1", isinstance(issues, list) and not issues,
          "execution-issues.json missing" if not isinstance(issues, list) else
          (f"{len(issues)} execution issue(s): {[i.get('kind') for i in issues if isinstance(i, dict)]}" if issues else ""))
    px = layers.get("pixel") if isinstance(layers.get("pixel"), dict) else {}
    stitch = px.get("stitch") if isinstance(px.get("stitch"), dict) else {}
    missing = [k for k in ("letterbox", "cuts", "frame_rate", "stitch") if k not in px]
    px_ok = px.get("available") is True and (px.get("frames_analyzed") or 0) >= 4 and not missing \
        and stitch.get("available") is True
    check("R2.2", px_ok, "" if px_ok else f"pixel layer available={px.get('available')}, "
          f"frames={px.get('frames_analyzed')}, missing={missing}, stitch.available={stitch.get('available')}")
    er = layers.get("effective_resolution") if isinstance(layers.get("effective_resolution"), dict) else None
    pe = (er or {}).get("pixel_estimate")
    er_ok = er is not None and isinstance(pe, dict) and pe.get("reason") != EFFRES_DECODE_FAILED
    check("R2.3", er_ok, "" if er_ok else f"effective_resolution present={er is not None}, "
          f"pixel_estimate reason={(pe or {}).get('reason') if isinstance(pe, dict) else pe!r}")
    videos = ((layers.get("probe") or {}).get("videos") or {}) if isinstance(layers.get("probe"), dict) else {}
    bad_probe = [k for k in ("source", "white_model", "comparison")
                 if not isinstance(videos.get(k), dict) or videos[k].get("error")]
    check("R2.4", not bad_probe, f"probe entries missing or with error: {bad_probe}" if bad_probe else "")
    rb = (((layers.get("manifest") or {}).get("rebuild")) or {}) if isinstance(layers.get("manifest"), dict) else {}
    flags = ("available", "rebuilt", "probe_mode", "compared", "consistent", "camera_consistent")
    rb_bad = [f for f in flags if rb.get(f) is not True]
    diff = rb.get("max_matrix_diff")
    rb_ok = (not rb_bad and (rb.get("frames_compared") or 0) >= 2 and rb.get("missing_objects") == []
             and isinstance(diff, (int, float)) and diff <= MAX_MATRIX_DIFF)
    check("R2.5", rb_ok, "" if rb_ok else f"rebuild flags not true: {rb_bad}, frames_compared="
          f"{rb.get('frames_compared')}, missing_objects={rb.get('missing_objects')}, max_matrix_diff={diff}")
    check("R2.6", isinstance(layers.get("geometry"), dict), "" if isinstance(layers.get("geometry"), dict) else "geometry layer missing")
    forbidden = sorted(ids & set(FORBIDDEN_FINDINGS))
    if not ctx.get("require_alignment", True):
        forbidden = [f for f in forbidden if f != "alignment_unverified"]
    r27_note = ""
    if "alignment_unverified" in forbidden:
        # (v0.7 R14) only for characters that exist in a genuinely single-frame shot, and only with a recorded human
        # review of this exact package (alignment_review_status); the official finding itself is never changed
        rv = alignment_review_status(raw, ctx.get("alignment_review"), (ctx.get("package") or {}).get("sha256"))
        if rv["satisfied"]:
            forbidden = [f for f in forbidden if f != "alignment_unverified"]
            r27_note = f"alignment_unverified covered by the human single-frame review: {rv['detail']}"
        else:
            r27_note = rv["detail"]
    check("R2.7", not forbidden, (f"forbidden findings present: {forbidden}" + (f" ({r27_note})" if r27_note else ""))
          if forbidden else r27_note)
    al = layers.get("alignment") if isinstance(layers.get("alignment"), dict) else {}
    if ctx.get("require_alignment", True):
        check("R2.7a", al.get("available") is True,
              "" if al.get("available") is True else "the alignment layer did not execute (vision runtime/weights)")
    cmds = qc.get("commands")
    tools = ctx.get("tools") or {}
    if not isinstance(cmds, list):
        check("R2.8", False, "commands.json missing")
    else:
        allowed = [tools.get(k) for k in ("blender", "ffmpeg", "ffprobe") if tools.get(k)]
        foreign, no_autoexec = [], 0
        for entry in cmds:
            argv = entry.get("command") if isinstance(entry, dict) else entry
            if not isinstance(argv, list) or not argv:
                foreign.append(repr(entry)[:80])
                continue
            if not any(_same_path(argv[0], t) for t in allowed):
                foreign.append(str(argv[0]))
            elif _same_path(argv[0], tools.get("blender")) and "--disable-autoexec" not in argv:
                no_autoexec += 1
        check("R2.8", not foreign and not no_autoexec and len(allowed) == 3,
              f"foreign executables {sorted(set(foreign))[:5]}, Blender calls without --disable-autoexec: {no_autoexec}"
              if foreign or no_autoexec or len(allowed) != 3 else "")
    # R3 official result is a pass and was produced the required way
    status_ok = item.get("status") == "passed" and item.get("machine_status") == "passed" \
        and not item.get("incomplete_reasons")
    check("R3.1", status_ok, "" if status_ok else f"official status={item.get('status')}, machine_status="
          f"{item.get('machine_status')}, incomplete_reasons={item.get('incomplete_reasons')}")
    fails = sorted({f.get("id") for f in findings if f.get("level") == "fail"})
    check("R3.2", not fails, f"findings at level fail: {fails}" if fails else "")
    argv = [str(a) for a in ctx.get("qc_argv") or []]
    approved = ctx.get("approved_sha256")
    mode_ok = ("--native" in argv and "--mode" in argv and argv[argv.index("--mode") + 1] == "machine"
               and "--inspect-only" not in argv and approved and "--approved-script-sha256" in argv
               and argv[argv.index("--approved-script-sha256") + 1] == approved)
    check("R3.3", mode_ok, "" if mode_ok else "QC was not run as --mode machine --native with the approved SHA-256")
    # R4/R5/R6 package and inputs
    pkg = ctx.get("package") or {}
    pc = pkg.get("check") or {}
    check("R4.3", pc.get("ok") is True, "; ".join(pc.get("problems") or []) or ("" if pc.get("ok") else "package not checked"))
    same_zip = bool(pkg.get("sha256")) and item.get("input_sha256") == pkg.get("sha256")
    check("R4.5", same_zip and pkg.get("status") == "valid",
          "" if same_zip and pkg.get("status") == "valid" else
          f"QC input SHA-256 {item.get('input_sha256')} vs package {pkg.get('sha256')}, package status {pkg.get('status')}")
    rnd = ctx.get("render") or {}
    r_ok = (rnd.get("status") == "valid" and rnd.get("manifest_ok") is True and rnd.get("matches_source") is True
            and rnd.get("blend_sha256") == ctx.get("working_blend_sha256") and ctx.get("working_blend_sha256"))
    check("R5.2", r_ok, "" if r_ok else f"render status={rnd.get('status')}, manifest_ok={rnd.get('manifest_ok')}, "
          f"matches_source={rnd.get('matches_source')}, rendered from current .blend="
          f"{rnd.get('blend_sha256') == ctx.get('working_blend_sha256')}")
    check("R5.3", ctx.get("package_scene_blend_sha256") == ctx.get("working_blend_sha256") is not None,
          "" if ctx.get("package_scene_blend_sha256") == ctx.get("working_blend_sha256") else
          "scene.json source_blend_sha256 differs from the working .blend")
    check("R5.4", ctx.get("package_white_packets_match") is True,
          "" if ctx.get("package_white_packets_match") is True else
          "the packaged white model's video packets are not the verified render's")
    holds = ctx.get("package_scene_holds")
    check("R6.3", holds == [], f"scene.json held for review: {holds}" if holds else ("" if holds == [] else "not scanned"))
    check("R6.1", bool(approved) and approved == ctx.get("expected_reconstruct_sha256"),
          "" if approved and approved == ctx.get("expected_reconstruct_sha256") else "approved SHA is not the kit's bundle hash")
    check("R7.1", ctx.get("kit_integrity_ok") is True, "; ".join(ctx.get("kit_problems") or []) or
          ("" if ctx.get("kit_integrity_ok") else "kit integrity not checked"))
    mp = ctx.get("mapping") or {}
    check("MAP", mp.get("status") == "confirmed" and mp.get("complete") is True and not mp.get("problems"),
          "" if mp.get("status") == "confirmed" and mp.get("complete") and not mp.get("problems") else
          f"actor mapping status={mp.get('status')}, problems={mp.get('problems')}")
