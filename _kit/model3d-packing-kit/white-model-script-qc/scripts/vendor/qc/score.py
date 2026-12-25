"""评分：把各层指标合成 0-5 分。

v0.9.0 起以甲方圆柱人的自动验收为准：甲方规则命中即一票否决；我们自己多查、甲方不查的项
（1080P、帧率转换、穿模、关节、马赛克、拼接等）一律降为告警，
留在报告里供参考，不影响通过与否。例外是我方的两类规则，和甲方规则一样一票否决：
「原片」（原片只许去黑边和重新编码，不许裁剪、拉伸、放大）与「配对一致性」（交付规范要求原片与白模的
分辨率、画幅、帧率及裁剪范围含黑边一致）。四个维度分以豆包的打分为主，机器指标负责封顶。
交付包必须自带重建能力，scene.json 重建不出来或与主工程对不上的，和缺件一样不予接收（v0.9.4 起）。
"""

from . import vlm

WEIGHTS = {"D1": 0.20, "D2": 0.30, "D3": 0.25, "D4": 0.25}

# 不予接收：命中即判 0 分。交付包缺件或结构不规范，甲方的检查根本跑不起来；
# scene.json 重建不出来或与主工程对不上，交付包就不具备自带的重建能力。
FATAL_IDS = {
    "manifest_incomplete",    # 必备文件缺失或为空
    "package_structure",      # 压缩包结构不规范（多了一层包装目录等），需全量重新打包
    "rebuild_failed",         # reconstruct.py 跑不通，scene.json 重建不出来
    "rebuild_mismatch",       # 重建产物与主工程逐帧数值对不上（对象缺失、矩阵差超容差、可见性或渲染设置不一致）
}

# 甲方规则，按甲方的分类。按命中的类数扣档：命中一类总分压到 2，两类及以上压到 1。
CLIENT_RULES = {
    "对齐": {"alignment_iou"},
    "接触": {"contact", "no_ground"},
    "运动": {"person_jump", "limb_snap", "limb_turn"},
    "相机": {"camera_jump", "camera_zoom_jump"},
    # 能用的场景相机、有效的演员关联、写明场景帧与画面如何对应到原片（帧率、补边）。
    # 场景或声明文件缺失、读不出来，声明了却与实物对不上，都等于没有写明
    "交付包": {"scene_camera_missing", "scene_missing", "scene_parse",
            "actor_links",
            "mapping_undeclared", "meta_missing", "meta_parse",
            "meta_fps", "meta_frames", "meta_range", "meta_res"},
}
# 我方自己的交付规则，甲方不查但同样一票否决、按类计入：原片只许去黑边和重新编码；
# 原片与白模的分辨率、画幅、帧率及裁剪范围（含黑边）必须一致，否则两支视频逐帧对不齐
OWN_RULES = {
    "原片": {"footage_cropped", "footage_stretched", "footage_upscaled"},
    "配对一致性": {"res_mismatch", "letterbox_mismatch", "fps_mismatch", "frames_mismatch", "vfr"},
}
GATE_IDS = set().union(*CLIENT_RULES.values(), *OWN_RULES.values())
RULE_OF = {i: rule for rules in (CLIENT_RULES, OWN_RULES) for rule, ids in rules.items() for i in ids}

# 交付包里少写或写错了声明，改 meta.json 就能过，与画面和几何质量无关。报告里单列「仅缺声明」
DECLARATION_IDS = {"actor_links", "mapping_undeclared", "meta_res"}

# 机器核对不了、要人看的：认不出角色（接触、运动、对齐都没查）、骨骼角色取不到肢体、对齐没下结论。
# 分数照算，但不能当作这些规则已经过了，交付清单单列「待复核」
NEEDS_REVIEW_IDS = {"no_character", "bones_unprobed", "alignment_unverified"}

# 原先的硬性不合格里，帧率转换、1080P 降为告警，三支视频一致改归「配对一致性」一票否决，这一档不再使用；
# 字段保留，旧报告和下游表格照旧能读
HARD_REJECT_IDS: set[str] = set()

# 不降级的：质检自己跑崩了，结论本身不可信
_KEEP_LEVEL = GATE_IDS | FATAL_IDS | {"processing_error"}

# 机器指标归到哪个维度
FINDING_DIMENSION = {
    "res_mismatch": "D1", "comparison_layout": "D1", "fps_mismatch": "D1",
    "frames_mismatch": "D1", "vfr": "D1", "effective_resolution": "D1",
    "declared_vs_pixel": "D1", "shift_without_logo_crop": "D1",
    "logo_crop_camera": "D1", "logo_crop_scale": "D1", "meta_fps": "D1",
    "meta_frames": "D1", "meta_res": "D1", "meta_res_comparison": "D1",
    "meta_res_from_scene": "D1",
    "meta_range": "D1", "no_audio": "D1",
    "meta_declared_from_scene": "D1",
    "meta_parse": "D1", "meta_missing": "D1",
    "manifest_incomplete": "D1", "package_structure": "D1", "manifest_optional": "D1",
    "hash_stale": "D1", "hash_script_modified": "D1",
    "rebuild_failed": "D1", "rebuild_mismatch": "D1", "rebuild_skipped": "D1",
    "rebuild_unverified": "D1",
    "rebuild_camera_mismatch": "D1", "rebuild_camera_expected": "D1",
    "watermark": "D1", "watermark_undecidable": "D1", "watermark_hint": "D1", "mosaic": "D1",
    "hardcoded_subtitle_hint": "D1",
    "detail_dropout": "D1",
    "frame_rate_converted": "D1", "letterbox": "D1", "decode_failed": "D1",
    "frame_rate_undecidable": "D1",
    "letterbox_mismatch": "D1", "letterbox_uncertain": "D1",
    "effective_width_uncertain": "D1",
    "stitch_swapped": "D1", "stitch_mismatch": "D1",
    "actor_links": "D1", "mapping_undeclared": "D1",
    "footage_cropped": "D1", "footage_stretched": "D1", "footage_upscaled": "D1",
    "floating": "D2", "floating_severe": "D2",
    "contact": "D2", "no_ground": "D2", "contact_unverified": "D2",
    "floating_unverifiable": "D2", "floating_static_offset": "D2",
    "penetration": "D2", "object_floating": "D2", "body_height": "D2",
    "penetration_implausible": "D2",
    "person_jump": "D3", "limb_snap": "D3", "limb_turn": "D3",
    "teleport": "D3", "visibility_disagree": "D3", "mid_clip_visibility": "D3",
    "scale_jump": "D3", "parts_missing": "D3",
    "foot_slide": "D3", "joint_gap": "D3",
    "scene_parse": "D4", "scene_missing": "D4", "no_character": "D4",
    "shot_cut": "D4", "scene_camera_missing": "D4",
    "camera_jump": "D4", "camera_zoom_jump": "D4",
    "alignment_iou": "D4", "alignment_unverified": "D4",
}

FAIL_CAP = 2.0      # 该维度有机器判定的硬错误时，分数封顶
WARN_CAP = 4.0      # 只有可疑项时的封顶

VERDICTS = {
    5: "直接入库",
    4: "轻微瑕疵，可用",
    3: "需人工确认",
    2: "退回返修",
    1: "退回重做",
    0: "不予接收",
}


def collect_findings(*layers: dict) -> list[dict]:
    """汇总各层的问题。多层可能查到同一件事（比如 scene.json 解析失败），去重。"""
    out, seen = [], set()
    for layer in layers:
        for f in layer.get("findings") or []:
            key = (f["id"], f["msg"])
            if key not in seen:
                seen.add(key)
                out.append(f)
    return out


def metrics_summary(probe_r: dict, effres_r: dict, geom_r: dict,
                    pixel_r: dict | None = None,
                    manifest_r: dict | None = None,
                    footage_r: dict | None = None) -> str:
    """给豆包的上下文：机器测到了什么，让它带着线索去看画面。"""
    lines = []
    rebuild = (manifest_r or {}).get("rebuild", {})
    if rebuild.get("compared"):
        lines.append(f"- 场景数据可重建，与主工程逐帧比对最大矩阵差 "
                     f"{rebuild['max_matrix_diff']:.3g}")
    src = probe_r.get("videos", {}).get("source", {})
    if "error" not in src:
        lines.append(f"- 原片 {src['width']}x{src['height']} @ {src['r_frame_rate']} fps，"
                     f"{src['nb_frames']} 帧")
    if effres_r.get("effective_width"):
        lines.append(f"- 有效画面 {effres_r['effective_width']}x{effres_r['effective_height']}"
                     f"（名义 {effres_r.get('nominal_width')}x{effres_r.get('nominal_height')}），"
                     f"按原始画幅撑满 1080P 框的 {effres_r['fill']:.0%}")
    if (pixel_r or {}).get("available"):
        fr = pixel_r["frame_rate"]
        lines.append(f"- 重复帧 {fr['repeat_frac']:.1%}"
                     + (f"，节律每 {fr['cadence']} 帧，推算原始帧率 "
                        f"{fr['inferred_original_fps']}" if fr["cadence"] else ""))
        if not pixel_r["watermark"].get("applicable"):
            wm = pixel_r["watermark"]
            where = "、".join(f"{h['quadrant']}角" for h in (wm.get("hints") or [])[:3])
            lines.append(f"- 台标/水印程序判不了（{wm.get('reason', '画面整体几乎不动')}），请你重点看一下角落"
                         + (f"，尤其是{where}" if where else ""))
        elif hints := pixel_r["watermark"].get("edge_hints"):
            where = "、".join(f"{h['quadrant']}角" for h in hints)
            lines.append(f"- 原片{where}有始终不动的笔画边缘，可能是半透明水印或小台标，"
                         f"也可能是不动的景物，请你看一下原片这几个角")
        if (pixel_r.get("subtitle") or {}).get("regions"):
            lines.append("- 原片底部有一条不随镜头移动的横向文字笔画，疑似硬字幕，"
                         "请你看一下原片下方有没有烧进画面的字幕")
    for root, c in (geom_r.get("characters") or {}).items():
        k, m = c.get("contact") or {}, c.get("motion") or {}
        if k.get("available") and k.get("visible_frames"):
            lines.append(f"- {root}：接触点看得见的 {k['visible_frames']} 帧里，浮空或陷入超过 5cm 的占 "
                         f"{k['frac_violation']:.0%}（浮空最高 {k['max_float_m']:.2f}m，"
                         f"陷入最深 {k['max_sink_m']:.2f}m，第 {k['worst_frames'][:3]} 帧）")
        elif k.get("available"):
            lines.append(f"- {root}：脚和臀部一直在画外或被布景挡住，接触从画面上核对不了")
        if m.get("available") and (m["jump_count"] or m["snap_count"] or m["turn_count"]):
            lines.append(f"- {root}：镜头内单帧跳动 {m['jump_count']} 处，肢体单帧甩开 {m['snap_count']} 处、"
                         f"单帧猛转 {m['turn_count']} 处")
    cam = geom_r.get("camera") or {}
    if cam.get("jump_count") or cam.get("zoom_count"):
        lines.append(f"- 相机：镜头内单帧跳动 {cam['jump_count']} 处，焦距单帧突变 {cam['zoom_count']} 处")
    for x in collect_findings(manifest_r or {}, probe_r, effres_r, footage_r or {}, geom_r, pixel_r or {}):
        x = _as_client(x)
        if x["level"] in ("fail", "warn"):
            owner = "我方规则" if RULE_OF.get(x["id"]) in OWN_RULES else "甲方规则"
            tag = ((f"{owner}·否决" if x["level"] == "fail" else f"{owner}·告警") if x["id"] in GATE_IDS
                   else "内部附加项" if x.get("internal_level") else x["level"])
            lines.append(f"- [{tag}] {x['msg']}")
    return "\n".join(lines)


def _round_half(x: float) -> float:
    return round(x * 2) / 2


def _as_client(x: dict) -> dict:
    """甲方不查的 fail 降为 warn，原级别留在 internal_level 里，报告里标作内部附加项。"""
    if x["level"] == "fail" and x["id"] not in _KEEP_LEVEL:
        return {**x, "level": "warn", "internal_level": "fail"}
    return x


def _grade(findings: list[dict], review: dict | None) -> dict:
    """由（已按甲方口径定级的）问题和豆包评审定维度分、总分。"""
    dims = {}
    for d in WEIGHTS:
        if review:
            base = float(review["dimensions"][d]["score"])
            reason = review["dimensions"][d]["reason"]
        else:
            base = 5.0
            reason = "未经视觉评审，仅由机器指标定分"

        hits = [x for x in findings if FINDING_DIMENSION.get(x["id"]) == d]
        cap = 5.0
        if any(x["level"] == "fail" for x in hits):
            cap = FAIL_CAP
        elif any(x["level"] == "warn" for x in hits):
            cap = WARN_CAP
        dims[d] = {
            "score": min(base, cap),
            "vlm_score": base if review else None,
            "machine_cap": cap,
            "reason": reason,
            "findings": [x["id"] for x in hits],
            "about": vlm.DIMENSIONS[d],
        }

    total = sum(WEIGHTS[d] * dims[d]["score"] for d in WEIGHTS)
    fatal = [x for x in findings if x["id"] in FATAL_IDS and x["level"] == "fail"]
    gates = [x for x in findings
             if x["id"] in GATE_IDS and x["level"] == "fail" and x not in fatal]
    # 按类计：两个人都浮空算「接触」一类，缺演员关联和缺映射声明同属「交付包」一类
    rules_hit = {RULE_OF[x["id"]] for x in gates}
    if fatal:
        final = 0.0                                  # 连质检前提都不成立
    else:
        if len(rules_hit) >= 2:                      # 命中 2 类及以上压到 1
            total = 1.0
        elif rules_hit:
            total = min(total, 2.0)
        final = _round_half(max(1.0, min(5.0, total)))
    return {"score": final, "dims": dims, "fatal": fatal, "gates": gates}


def run(probe_r: dict, effres_r: dict, geom_r: dict, vlm_r: dict | None,
        pixel_r: dict | None = None, manifest_r: dict | None = None,
        footage_r: dict | None = None) -> dict:
    findings = collect_findings(manifest_r or {}, probe_r, effres_r, footage_r or {}, geom_r,
                                pixel_r or {})

    # 严重悬浮单独立项，便于作为否决条件。geom 那边同一条件只记 warn，不重复处罚
    for root, c in (geom_r.get("characters") or {}).items():
        f = c.get("floating", {})
        if not (f.get("available") and f.get("frac_above_severe", 0) > 0.5):
            continue
        # 脚下压根没有场景面时，支撑高度退回到角色自身足底的分位数，判据自我循环，
        # 结论不可信（实测占命中的 7.8%），只提示需目视确认
        # 间隙恒定且幅度在常见坐高以内：多半是坐/躺在没被重建的座椅、床、台面上
        # （实测 Baby Driver 的「女乘客」、Singin' in the Rain 的「台面上的男人」）。
        # 真悬浮是飘动的，不会每帧抬高同一个数
        if f.get("static_offset"):
            findings.append({
                "id": "floating_static_offset", "level": "warn",
                "msg": f"{root} 整段足底恒定高出支撑面约 {f.get('median_gap_m', 0):.2f}m，"
                       f"更像坐或躺在未被重建的物件上，而非悬浮，需目视确认",
            })
            continue
        if f.get("unsupported_frac", 0) > 0.5:
            findings.append({
                "id": "floating_unverifiable", "level": "warn",
                "msg": f"{root} 有 {f['frac_above_severe']:.1%} 的帧足底明显高于支撑面，"
                       f"但其中 {f['unsupported_frac']:.0%} 的帧脚下没有任何场景面，"
                       f"支撑高度只能用兜底地面推算，不足以据此判不合格，需目视确认",
            })
            continue
        findings.append({
            "id": "floating_severe", "level": "fail",
            "msg": f"{root} 有 {f['frac_above_severe']:.1%} 的帧足底高于支撑面 0.15m 以上",
        })

    findings = [_as_client(x) for x in findings]
    review = vlm_r if (vlm_r or {}).get("available") else None
    g = _grade(findings, review)
    # 不计声明缺失的口径：演员关联、映射声明当告警再定一次分，看补上字段后能不能过
    bare = _grade([{**x, "level": "warn"} if x["id"] in DECLARATION_IDS and x["level"] == "fail" else x
                   for x in findings], review)
    rules: dict[str, list[str]] = {}
    for x in g["gates"]:
        rules.setdefault(RULE_OF[x["id"]], []).append(x["id"])

    return {
        "score": g["score"],
        "verdict": VERDICTS[int(round(g["score"]))],
        "fatal": bool(g["fatal"]),
        "fatals": [{"id": f["id"], "msg": f["msg"]} for f in g["fatal"]],
        "hard_reject": False,
        "reviewed_by_vlm": bool(review),
        "dimensions": g["dims"],
        "hard_rejects": [],
        "gates": [{"id": x["id"], "msg": x["msg"]} for x in g["gates"]],
        "client_rules": {r: sorted(set(ids)) for r, ids in rules.items()},
        "score_excluding_declarations": bare["score"],
        "declaration_only": bool(g["gates"]) and not g["fatal"]
                            and all(x["id"] in DECLARATION_IDS for x in g["gates"]),
        "internal_findings": sorted({x["id"] for x in findings if x.get("internal_level")}),
        "needs_review": [{"id": x["id"], "msg": x["msg"]} for x in findings if x["id"] in NEEDS_REVIEW_IDS],
        "findings": findings,
    }
