"""命令行入口。

    python -m qc run <clip_dir> [--no-vlm] [--vendor 名称] [--batch 批次]
    python -m qc run-all [目录] [--jobs N] [--vendor 名称] [--batch 批次]
    python -m qc stats [--db 路径]
"""

import argparse
import csv
import fcntl
import io
import json
import os
import signal
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from . import (align, catalog, config, effres, footage, geom, manifest, pixel, probe,
               score, store, vlm)

_LEVEL_MARK = {"fail": "x", "warn": "!", "info": "-"}


def resolve_vendor(clip_dir: Path, override: str | None) -> str:
    """供应商：命令行指定优先，其次 meta.json 的声明，最后退回上级目录名。"""
    if override:
        return override
    meta = clip_dir / config.P_META
    if meta.exists():
        try:
            declared = json.loads(meta.read_text(encoding="utf-8"))
            for key in ("vendor", "supplier", "annotator", "供应商"):
                if declared.get(key):
                    return str(declared[key])
        except (ValueError, OSError):
            pass
    parent = clip_dir.resolve().parent.name
    return parent or "unknown"


def attach_conflict(report: dict, conflict: dict) -> None:
    """把来源冲突记进报告。只报警不改分——这是管理问题，不是数据质量问题。"""
    others = "、".join(conflict["previous_vendors"])
    hint = ("两次的目录路径相同，更像是来源标注写错了"
            if conflict.get("same_path") else "目录路径也不同，像是重复交付")
    report["vendor_conflict"] = conflict
    report["findings"].append({
        "id": "vendor_conflict", "level": "warn",
        "msg": f"来源冲突：这条数据此前记在 {others} 名下，本次记为 "
               f"{conflict['current_vendor']}。{hint}，需人工确认",
    })


def run_clip(clip_dir: Path, use_vlm: bool = True, vendor: str | None = None,
             batch: str | None = None, do_rebuild: bool = True) -> dict:
    """跑完一条数据，返回完整报告。

    清单核对和重建测试走在最前面：包不完整或重建不出来的，
    后面的检查都没有意义，直接 0 分不予接收。
    """
    started = time.time()
    manifest_r = manifest.run(clip_dir, do_rebuild)
    probe_r = probe.run(clip_dir)
    pixel_r = pixel.run(clip_dir, probe_r)          # 有效分辨率要扣黑边，得先跑像素层
    effres_r = effres.run(clip_dir, probe_r, pixel_r)
    footage_r = footage.run(clip_dir, probe_r, effres_r, manifest_r)   # 原片有没有被裁剪、拉伸、放大
    src = (probe_r.get("videos") or {}).get("source") or {}
    geom_r = geom.run(clip_dir, (pixel_r.get("cuts") or {}).get("all_frames"),
                      (src.get("width"), src.get("height")) if "error" not in src else None,
                      pixel_r.get("step_sad"), effres_r.get("padding"))
    align_r = align.run(clip_dir, (src.get("width"), src.get("height")) if "error" not in src else None,
                        pixel_r)                    # 对齐 IoU，读遮罩/分割缓存；没有缓存只告警
    geom_r["findings"] += align_r.get("findings", [])
    fatal = any(f["id"] in score.FATAL_IDS and f["level"] == "fail"
                for f in manifest_r["findings"])

    vlm_r = None
    if use_vlm and not fatal:          # 包都不成立，没必要再花钱看画面
        summary = score.metrics_summary(probe_r, effres_r, geom_r, pixel_r, manifest_r, footage_r)
        vlm_r = vlm.run(clip_dir, summary)

    verdict = score.run(probe_r, effres_r, geom_r, vlm_r, pixel_r, manifest_r, footage_r)
    vendor_name = resolve_vendor(clip_dir, vendor)
    catalog_info = catalog.lookup(vendor_name, clip_dir.name, clip_dir,
                                  probe_r.get("meta"))
    return {
        "clip_id": clip_dir.name,
        "vendor": vendor_name,
        "title_en": catalog_info["title_en"],
        "year": catalog_info["year"],
        "imdb_id": catalog_info["imdb_id"],
        "batch": batch,
        "qc_version": config.QC_VERSION,
        "source_dir": str(clip_dir.resolve()),
        "elapsed_s": round(time.time() - started, 2),
        **verdict,
        "layers": {"manifest": manifest_r, "probe": probe_r,
                   "effective_resolution": effres_r, "footage": footage_r, "geometry": geom_r,
                   "pixel": pixel_r, "vlm": vlm_r, "alignment": align_r},
    }


class ClipTimeout(BaseException):
    """单条质检超时。

    必须继承 BaseException：流水线里多处有 except Exception / except OSError，
    而 TimeoutError 正是 OSError 的子类，用它会被这些兜底分支悄悄吞掉。
    """


def _on_timeout(signum, frame):
    raise ClipTimeout("单条质检超时")


def run_one(task: tuple) -> dict:
    """进程池 worker。

    质检里大量是 Python 层的逐帧循环，用线程会被 GIL 串死（实测 45 核只跑出
    2.4 核的等效算力），所以改用进程。必须是模块级函数才能被 pickle。
    单条异常不能拖垮整批，出错也返回一条可落库的 0 分兜底结论。
    """
    clip_dir, use_vlm, vendor, batch, rebuild, timeout_s = task
    if timeout_s:
        # 个别包的 scene.json 能到几百 MB，几何检查会慢到挡住整批。
        # 超时的不代表数据不合格，只是没跑完，要单独挑出来人工处理。
        signal.signal(signal.SIGALRM, _on_timeout)
        signal.alarm(int(timeout_s))
    try:
        return run_clip(clip_dir, use_vlm, vendor, batch, rebuild)
    except (ClipTimeout, Exception) as exc:  # noqa: BLE001 — 兜住任何单条失败
        print(f"[错误] {clip_dir.name} 质检异常：{exc}", file=sys.stderr)
        return error_report(clip_dir, exc, vendor, batch)
    finally:
        if timeout_s:
            signal.alarm(0)


def acquire_db_lock(db: Path):
    """同一个库同时只允许一个批次在写。

    重复启动会让同一条数据被跑两遍：库里插两行，而 json 互相覆盖只剩一份。
    返回 None 表示已有批次在跑。
    """
    db.parent.mkdir(parents=True, exist_ok=True)
    handle = db.with_name(db.name + ".lock").open("w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        return None
    handle.write(f"{os.getpid()}\n")
    handle.flush()
    return handle


def error_report(clip_dir: Path, exc: BaseException, vendor: str | None,
                 batch: str | None) -> dict:
    """某条数据质检时抛异常的兜底结论：判 0 分、留痕，保证整批不被一条拖垮。"""
    vendor_name = vendor or (clip_dir.resolve().parent.name or "unknown")
    try:
        info = catalog.lookup(vendor_name, clip_dir.name, clip_dir, None)
    except Exception:
        info = {"title_en": None, "year": None, "imdb_id": None}
    return {
        "clip_id": clip_dir.name, "vendor": vendor_name,
        "title_en": info["title_en"], "year": info["year"], "imdb_id": info["imdb_id"],
        "batch": batch, "qc_version": config.QC_VERSION,
        "source_dir": str(clip_dir.resolve()), "elapsed_s": 0.0,
        "score": 0.0, "reviewed_by_vlm": False, "dimensions": {}, "gates": [],
        "hard_rejects": [],
        "layers": {},
        # 超时只说明我们没跑完，不代表交付件不合格，不能按不予接收处理
        **({"verdict": "质检未完成，需人工复核", "fatal": False, "fatals": [],
            "findings": [{"id": "processing_timeout", "level": "warn",
                          "msg": f"质检超时未跑完（{exc}），该包体积异常大，需单独处理"}]}
           if isinstance(exc, ClipTimeout) else
           {"verdict": "不予接收", "fatal": True,
            "fatals": [{"id": "processing_error", "msg": str(exc)}],
            "findings": [{"id": "processing_error", "level": "fail",
                          "msg": f"质检过程异常，未能完成：{exc}"}]}),
    }


def write_report(report: dict) -> Path:
    config.JSON_DIR.mkdir(parents=True, exist_ok=True)
    path = config.JSON_DIR / f"{report['clip_id']}.qc.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def print_report(report: dict) -> None:
    print(f"\n{report['clip_id']}  [{report.get('vendor', 'unknown')}"
          f"{'/' + report['batch'] if report.get('batch') else ''}]")
    if report.get("title_en") or report.get("imdb_id"):
        bits = [report.get("title_en") or "片名未知"]
        if report.get("year"):
            bits.append(f"({report['year']})")
        if report.get("imdb_id"):
            bits.append(report["imdb_id"])
        print(f"  作品：{' '.join(str(b) for b in bits)}")
    print(f"  得分 {report['score']}/5 — {report['verdict']}"
          f"{'' if report['reviewed_by_vlm'] else '（仅机器指标）'}"
          f"  用时 {report['elapsed_s']}s")
    for d, info in report["dimensions"].items():
        capped = " 已被机器封顶" if info["score"] < (info["vlm_score"] or 5.0) else ""
        print(f"    {d} {info['score']:.1f}{capped}  {info['about'].split('：')[0]}")
        if info["reason"]:
            print(f"        {info['reason'][:110]}")
    shown = set()
    for f in report.get("fatals", []):
        print(f"    [不予接收] {f['msg']}")
        shown.add(f["id"])
    if conflict := report.get("vendor_conflict"):
        print(f"    [来源冲突] 此前记在 "
              f"{'、'.join(conflict['previous_vendors'])} 名下，需人工确认")
        shown.add("vendor_conflict")
    for h in report.get("hard_rejects", []):
        print(f"    [不合格] {h['msg']}")
        shown.add(h["id"])
    for g in report["gates"]:
        print(f"    [否决] {g['msg']}")
        shown.add(g["id"])
    for x in report.get("needs_review", []):
        print(f"    [需人工复核] {x['msg']}")
        shown.add(x["id"])
    for f in report["findings"]:
        if f["id"] not in shown:
            mark = "内部" if f.get("internal_level") else _LEVEL_MARK.get(f["level"], "?")
            print(f"    [{mark}] {f['msg']}")
    v = report["layers"].get("vlm")
    if v and not v.get("available"):
        print(f"    [!] 视觉评审未完成：{v.get('error')}")
    elif v and v.get("issues"):
        print(f"    豆包指出 {len(v['issues'])} 处问题：")
        for issue in v["issues"][:6]:
            print(f"        {issue['timestamp']} [{issue['severity']}] "
                  f"{issue['dimension']} {issue['description'][:90]}")


def find_clips(root: Path) -> list[Path]:
    """clip 目录的标志是同时有 meta/meta.json 和 target/original.mp4。

    结构多了一层包装目录的包也要纳入——让质检阶段明确判它结构不规范、
    需重新打包，而不是因为根目录找不到标志文件就被静默跳过。
    """
    if (root / config.P_META).exists():
        return [root]
    out = []
    for d in sorted(root.iterdir()):
        if not d.is_dir():
            continue
        if (d / config.P_META).exists() and (d / config.P_SOURCE).exists():
            out.append(d)
        elif manifest.wrapper_dirs(d):
            out.append(d)
    return out


def _effective_res(report: dict):
    """有效分辨率「宽x高」。只看宽度会把通过的 4:3（1440x1080）读成不达标。
    v0.8.0 之前的报告只记了宽度，原样给宽度。"""
    eff = (report.get("layers") or {}).get("effective_resolution") or {}
    w, h = eff.get("effective_width"), eff.get("effective_height")
    return f"{w}x{h}" if w and h else w


def write_csv(reports: list[dict], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["clip_id", "供应商", "批次", "英文片名", "年份", "IMDb",
                    "得分", "结论", "不予接收",
                    "硬性不合格", "来源冲突", "D1", "D2", "D3", "D4",
                    "有效分辨率", "否决项", "问题数",
                    "不计声明得分", "仅缺声明", "内部附加项", "需人工复核"])
        for r in reports:
            eff = _effective_res(r)
            c = r.get("vendor_conflict")
            # 异常兜底的报告 layers、dimensions 都是空的，照样要能写进汇总
            dims = r.get("dimensions") or {}
            w.writerow([
                r["clip_id"], r.get("vendor"), r.get("batch"),
                r.get("title_en"), r.get("year"), r.get("imdb_id"),
                r["score"], r["verdict"],
                "; ".join(f["id"] for f in r.get("fatals", [])),
                "; ".join(h["id"] for h in r.get("hard_rejects", [])),
                "、".join(c["previous_vendors"]) if c else "",
                *[f"{dims[d]['score']:.1f}" if d in dims else "" for d in ("D1", "D2", "D3", "D4")],
                eff, "; ".join(g["id"] for g in r["gates"]), len(r["findings"]),
                r.get("score_excluding_declarations", ""), "是" if r.get("declaration_only") else "",
                "; ".join(r.get("internal_findings") or []),
                "; ".join(sorted({x["id"] for x in r.get("needs_review") or []})),
            ])


_EXPORT_HEADER = ["clip_id", "供应商", "英文片名", "年份", "IMDb", "得分", "结论",
                  "D1", "D2", "D3", "D4", "有效分辨率",
                  "不予接收", "硬性不合格", "主要问题"]


def _export_rows(conn, max_score: float, vendor: str | None = None):
    """取低分数据及其 fail 项。用 latest_reports 视图，一条数据只取最新一次结论。"""
    where = "score < ?" + (" AND vendor = ?" if vendor else "")
    args = (max_score, vendor) if vendor else (max_score,)
    rows = conn.execute(
        f"""SELECT clip_id, vendor, title_en, year, imdb_id, score, verdict,
                   d1, d2, d3, d4, effective_width, report_json
            FROM latest_reports WHERE {where}
            ORDER BY vendor, score, clip_id""", args).fetchall()
    out = []
    for r in rows:
        fails = [f[0] for f in conn.execute(
            "SELECT DISTINCT finding_id FROM findings "
            "WHERE clip_id = ? AND vendor = ? AND level = 'fail'", (r[0], r[1]))]
        report = json.loads(r[12]) if r[12] else {}
        out.append({
            "clip_id": r[0], "vendor": r[1], "report": report,
            "csv": [r[0], r[1], r[2], r[3], r[4], r[5], r[6],
                    r[7], r[8], r[9], r[10], _effective_res(report) or r[11],
                    "; ".join(x["id"] for x in report.get("fatals", [])),
                    "; ".join(x["id"] for x in report.get("hard_rejects", [])),
                    "; ".join(fails)],
        })
    return out


def _csv_bytes(rows: list[list]) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(_EXPORT_HEADER)
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8-sig")       # 带 BOM，Excel 直接认中文


def export_low_scores(db: Path, max_score: float, out_zip: Path,
                      vendor: str | None = None) -> int:
    """把低分数据导出成压缩包，方便直接发回整改。

    指定 vendor 时只导这一家，包内不再按供应商分目录。
    """
    if not db.exists():
        print(f"数据库不存在: {db}", file=sys.stderr)
        return 2
    conn = store.connect(db)
    items = _export_rows(conn, max_score, vendor)
    if not items:
        print(f"没有得分低于 {max_score} 的数据"
              + (f"（供应商 {vendor}）" if vendor else ""))
        return 0

    if vendor:
        out_zip.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("汇总.csv", _csv_bytes([it["csv"] for it in items]))
            for it in items:
                zf.writestr(f"reports/{it['clip_id']}.qc.json",
                            json.dumps(it["report"], ensure_ascii=False, indent=2))
        total, = conn.execute(
            "SELECT COUNT(*) FROM latest_reports WHERE vendor = ?", (vendor,)).fetchone()
        conn.close()
        print(f"已导出 {out_zip}（{out_zip.stat().st_size / 1048576:.1f} MB）："
              f"{vendor} 得分 < {max_score} 共 {len(items)} / {total} 条"
              f"（{len(items) * 100 / total:.1f}%）")
        return 0

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    by_vendor: dict[str, list] = {}
    for it in items:
        by_vendor.setdefault(it["vendor"], []).append(it)

    totals = dict(conn.execute(
        "SELECT vendor, COUNT(*) FROM latest_reports GROUP BY vendor").fetchall())

    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("汇总.csv", _csv_bytes([it["csv"] for it in items]))
        for vendor, group in by_vendor.items():
            zf.writestr(f"{vendor}/汇总.csv", _csv_bytes([it["csv"] for it in group]))
            for it in group:
                zf.writestr(f"{vendor}/reports/{it['clip_id']}.qc.json",
                            json.dumps(it["report"], ensure_ascii=False, indent=2))
    conn.close()

    size_mb = out_zip.stat().st_size / 1048576
    print(f"已导出 {out_zip}（{size_mb:.1f} MB），得分 < {max_score} 共 {len(items)} 条：")
    for vendor, group in sorted(by_vendor.items()):
        total = totals.get(vendor, 0)
        pct = f"{len(group) * 100 / total:.1f}%" if total else "-"
        print(f"  {vendor:<10}{len(group):>5} / {total} 条（{pct}）")
    return 0


_TIER_NAME = [("不予接收", score.FATAL_IDS), ("硬性不合格", score.HARD_REJECT_IDS),
              ("一票否决", score.GATE_IDS)]


def _tier_of(finding_id: str) -> str:
    for name, ids in _TIER_NAME:
        if finding_id in ids:
            return name
    return "维度扣分"      # 不触发一票否决，但会压低所属维度的得分


def write_pass_list(db: Path, vendor: str, pass_score: float, out_dir: Path) -> int:
    """出三份交付清单：合格的（可直接入库）、待复核的、不合格的（带命中的规则与原因）。

    得分 >= pass_score 算过，和报告口径一致；其中有机器核对不了的项（认不出角色、骨骼角色取不到肢体、
    对齐没下结论）的单列待复核，人看过才能入库。不合格那份把命中的规则按类列出来，
    并单列「仅缺交付声明」——那些补 meta.json 字段即可，不用改画面。
    """
    if not db.exists():
        print(f"数据库不存在: {db}", file=sys.stderr)
        return 2
    conn = store.connect(db)
    reps = [json.loads(r[0]) for r in conn.execute(
        "SELECT report_json FROM latest_reports WHERE vendor = ? AND report_json IS NOT NULL",
        (vendor,)) if r[0]]
    conn.close()
    if not reps:
        print(f"库里没有供应商 {vendor} 的数据", file=sys.stderr)
        return 2

    out_dir.mkdir(parents=True, exist_ok=True)
    good, review, bad = [], [], []
    for r in sorted(reps, key=lambda x: x["clip_id"]):
        rules = r.get("client_rules") or {}
        row = {"clip_id": r["clip_id"], "得分": r["score"], "结论": r.get("verdict", "")}
        if r["score"] >= pass_score and (todo := r.get("needs_review")):
            review.append({**row, "需人工复核": "、".join(sorted({x["id"] for x in todo})),
                           "原因": "；".join(x["msg"] for x in todo)[:600]})
        elif r["score"] >= pass_score:
            good.append({**row, "告警项": "、".join(
                f["id"] for f in r.get("findings", []) if f.get("level") == "warn")})
        else:
            hits = [f for f in r.get("findings", []) if f.get("level") == "fail"]
            bad.append({**row,
                        "命中规则": "、".join(sorted(rules)),
                        "仅缺交付声明": "是" if r.get("declaration_only") else "",
                        "不计声明得分": r.get("score_excluding_declarations", ""),
                        "判否项": "、".join(f["id"] for f in hits),
                        "原因": "；".join(f["msg"] for f in hits)[:600]})

    for name, rows in (("交付清单_合格.csv", good), ("交付清单_待复核.csv", review),
                       ("交付清单_不合格.csv", bad)):
        path = out_dir / name
        with path.open("w", newline="", encoding="utf-8-sig") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["clip_id"])
            wr.writeheader()
            wr.writerows(rows)
        print(f"{name}: {len(rows)} 条 -> {path}")
    n = len(reps)
    decl = sum(1 for r in bad if r["仅缺交付声明"] == "是")
    print(f"合计 {n} 条，合格 {len(good)}（{len(good) * 100 / n:.1f}%），待复核 {len(review)}，"
          f"不合格 {len(bad)}" + (f"，其中仅缺交付声明 {decl} 条" if decl else ""))
    return 0


def write_markdown_report(db: Path, vendor: str, pass_score: float,
                          out_md: Path) -> int:
    """给单个供应商出一份 Markdown 质检报告。"""
    if not db.exists():
        print(f"数据库不存在: {db}", file=sys.stderr)
        return 2
    conn = store.connect(db)
    total, ok, avg, d1, d2, d3, d4 = conn.execute(
        """SELECT COUNT(*), SUM(score >= ?), ROUND(AVG(score), 2), ROUND(AVG(d1), 2),
                  ROUND(AVG(d2), 2), ROUND(AVG(d3), 2), ROUND(AVG(d4), 2)
           FROM latest_reports WHERE vendor = ?""", (pass_score, vendor)).fetchone()
    if not total:
        print(f"库里没有供应商 {vendor} 的数据", file=sys.stderr)
        return 2

    dist = conn.execute(
        "SELECT score, COUNT(*) FROM latest_reports WHERE vendor = ? "
        "GROUP BY score ORDER BY score", (vendor,)).fetchall()
    findings = conn.execute(
        """SELECT f.finding_id, MAX(f.dimension), COUNT(DISTINCT f.clip_id)
           FROM findings f JOIN latest_reports r ON f.report_id = r.id
           WHERE r.vendor = ? AND f.level = 'fail'
           GROUP BY f.finding_id ORDER BY 3 DESC""", (vendor,)).fetchall()
    manual = conn.execute(
        "SELECT clip_id FROM latest_reports WHERE vendor = ? AND verdict LIKE '%人工复核%'",
        (vendor,)).fetchall()
    worst = conn.execute(
        """SELECT clip_id, title_en, year, score, verdict FROM latest_reports
           WHERE vendor = ? AND score < ? ORDER BY score, clip_id LIMIT 20""",
        (vendor, pass_score)).fetchall()
    reps = [json.loads(r[0]) for r in conn.execute(
        "SELECT report_json FROM latest_reports WHERE vendor = ? AND report_json IS NOT NULL",
        (vendor,))]
    conn.close()

    fail = total - (ok or 0)
    bare_ok = sum(1 for r in reps if r.get("score_excluding_declarations", r["score"]) >= pass_score)
    decl_only = sum(1 for r in reps if r.get("declaration_only"))
    review = [r for r in reps if r.get("needs_review")]
    review_ok = sum(1 for r in review if r["score"] >= pass_score)
    lines = [
        f"# {vendor} 交付质检报告", "",
        f"- 质检条数：**{total}**",
        f"- 合格（得分 ≥ {pass_score}）：**{ok}** 条，通过率 **{(ok or 0) * 100 / total:.1f}%**"
        + (f"，其中 **{review_ok}** 条有机器核对不了的项，需人工复核后才能入库" if review_ok else ""),
        f"- 需整改（得分 < {pass_score}）：**{fail}** 条"
        + (f"，其中 **{decl_only}** 条只差交付声明（演员关联、映射声明、分辨率声明），改 meta.json 即可" if decl_only else ""),
        f"- 不计声明缺失时合格：**{bare_ok}** 条，通过率 **{bare_ok * 100 / total:.1f}%**",
        f"- 需人工复核：**{len(review)}** 条（认不出角色、骨骼角色取不到肢体、对齐没下结论，"
        f"这几项机器没法替甲方下结论）",
        f"- 平均分：**{avg}** / 5",
        f"- 规则版本：{config.QC_VERSION}（以甲方圆柱人自动验收为准；机器指标全量，未启用视觉评审）", "",
        "## 维度平均分", "",
        "| 维度 | 含义 | 平均分 |", "| --- | --- | ---: |",
        f"| D1 | 规格与封装 | {d1} |", f"| D2 | 物理合理性 | {d2} |",
        f"| D3 | 时间连续性 | {d3} |", f"| D4 | 空间与透视 | {d4} |", "",
        "## 分数分布", "", "| 得分 | 条数 | 占比 |", "| ---: | ---: | ---: |",
    ]
    lines += [f"| {s} | {n} | {n * 100 / total:.1f}% |" for s, n in dist]

    by_rule: dict[str, int] = {}
    for r in reps:
        for rule in r.get("client_rules") or {}:
            by_rule[rule] = by_rule.get(rule, 0) + 1
    lines += ["", "## 规则命中", "",
              "按甲方的五类规则和我方的原片规则统计判不合格的条数，一条数据可同时命中多类。", "",
              "| 规则 | 命中条数 | 占全量 |", "| --- | ---: | ---: |"]
    rule_rows = [(r, r) for r in score.CLIENT_RULES] + [(r, f"{r}（我方规则）") for r in score.OWN_RULES]
    lines += [f"| {label} | {by_rule.get(rule, 0)} | {by_rule.get(rule, 0) * 100 / total:.1f}% |"
              for rule, label in rule_rows]

    lines += ["", "## 问题项统计", "",
              "一条数据可同时命中多项，故合计大于不合格条数。处罚档的含义："
              "**不予接收**判 0 分；"
              "**一票否决**（甲方五类规则与我方原片规则）按类计，命中一类压到 2 分、两类及以上压到 1 分。", "",
              "| 问题项 | 维度 | 处罚档 | 命中条数 | 占全量 |",
              "| --- | :---: | --- | ---: | ---: |"]
    lines += [f"| `{fid}` | {dim or '-'} | {_tier_of(fid)} | {n} | {n * 100 / total:.1f}% |"
              for fid, dim, n in findings]

    internal: dict[str, int] = {}
    for r in reps:
        for fid in r.get("internal_findings") or []:
            internal[fid] = internal.get(fid, 0) + 1
    if internal:
        lines += ["", "## 内部附加项（告警，不影响通过）", "",
                  "我们自己多查、甲方圆柱人不查的项。原本判不合格，现只作告警留在报告里。", "",
                  "| 问题项 | 维度 | 命中条数 | 占全量 |", "| --- | :---: | ---: | ---: |"]
        lines += [f"| `{fid}` | {score.FINDING_DIMENSION.get(fid, '-')} | {n} | {n * 100 / total:.1f}% |"
                  for fid, n in sorted(internal.items(), key=lambda kv: -kv[1])]

    if manual:
        lines += ["", "## 未能完成质检，需人工复核", "",
                  "这些包体积异常大，几何检查跑不动，并非判定为不合格。", ""]
        lines += [f"- `{c[0]}`" for c in manual]

    if worst:
        lines += ["", f"## 最低分的 {len(worst)} 条", "",
                  "| clip_id | 片名 | 年份 | 得分 | 结论 |",
                  "| --- | --- | ---: | ---: | --- |"]
        lines += [f"| `{c}` | {t or ''} | {y or ''} | {s} | {v} |"
                  for c, t, y, s, v in worst]

    lines += ["", "---", "",
              f"数据来源：`{db}` 的 `latest_reports` 视图。"
              f"完整逐条报告见同名导出包中的 `reports/<clip_id>.qc.json`。", ""]

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"已生成 {out_md}：{vendor} 共 {total} 条，合格 {ok}（"
          f"{(ok or 0) * 100 / total:.1f}%），需整改 {fail}")
    return 0


def print_stats(db: Path) -> int:
    if not db.exists():
        print(f"数据库不存在: {db}", file=sys.stderr)
        return 2
    conn = store.connect(db)
    rows = store.vendor_summary(conn)
    if not rows:
        print("库里还没有数据")
        return 0

    print("按供应商：")
    print(f"  {'供应商':<24}{'条数':>6}{'均分':>7}{'可用(>=4)':>11}{'退回(<=2)':>11}"
          f"{'不予接收':>10}{'可用率':>9}")
    for r in rows:
        print(f"  {r['vendor'][:22]:<24}{r['clips']:>6}{r['avg_score']:>7}"
              f"{r['usable']:>11}{r['returned']:>11}{r['rejected']:>10}"
              f"{r['usable_pct']:>8}%")

    print("\n分数分布：")
    for r in store.score_histogram(conn):
        print(f"  {r['score']:>4}  {'#' * min(r['clips'], 60)} {r['clips']}")

    print("\n高频问题：")
    for r in store.top_findings(conn):
        tag = {"fatal": "不予接收", "hard_reject": "不合格",
               "gate": "否决"}.get(r["severity"], r["level"])
        print(f"  {r['clips']:>4} 条  [{tag}] {r['finding_id']:<24} "
              f"来源: {r['vendors'][:50]}")

    if rows := store.conflicts(conn):
        print(f"\n来源冲突（同一条数据出现在多家供应商名下，共 {len(rows)} 条）：")
        for r in rows:
            print(f"  {r['clip_id']:<42} {r['vendors']}"
                  f"（{r['path_count']} 个路径，{r['first_seen'][:10]} 起）")
    conn.close()
    return 1 if rows else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="qc", description="方块人 v2b 数据质检")
    parser.add_argument("command",
                        choices=["run", "run-all", "stats", "export", "report", "pass-list"])
    parser.add_argument("path", nargs="?", default=".", help="clip 目录或其父目录")
    parser.add_argument("--no-vlm", action="store_true", help="跳过豆包视觉评审")
    parser.add_argument("--no-rebuild", action="store_true",
                        help="跳过 Blender 重建测试（每条约 2 秒）")
    parser.add_argument("--jobs", type=int, default=4, help="run-all 的并发数")
    parser.add_argument("--vendor", help="供应商标识，不给则取 meta.json 声明或上级目录名")
    parser.add_argument("--batch", help="批次标识")
    parser.add_argument("--db", type=Path, default=config.DB_PATH, help="SQLite 库路径")
    parser.add_argument("--no-db", action="store_true", help="不写数据库")
    parser.add_argument("--max-score", type=float, default=4.0,
                        help="export 用：导出得分低于此值的数据")
    parser.add_argument("--out", type=Path, default=config.OUT_DIR / "低分复核.zip",
                        help="export 用：输出的压缩包路径")
    parser.add_argument("--clip-timeout", type=int, default=0,
                        help="单条质检的秒数上限，0 为不限。防止个别超大包挡住整批")
    parser.add_argument("--resume", action="store_true",
                        help="续跑：跳过当前 qc_version 下库里已有结论的 clip")
    parser.add_argument("--exclude", type=Path,
                        help="run-all 用：跳过这个文件里列出的 clip_id（一行一个，# 开头为注释），"
                             "如已知会超时的超大包")
    args = parser.parse_args(argv)

    if args.command == "export":
        return export_low_scores(args.db, args.max_score, args.out, args.vendor)
    if args.command == "report":
        if not args.vendor:
            print("report 需要 --vendor 指定供应商", file=sys.stderr)
            return 2
        return write_markdown_report(args.db, args.vendor, args.max_score, args.out)
    if args.command == "pass-list":
        if not args.vendor:
            print("pass-list 需要 --vendor 指定供应商", file=sys.stderr)
            return 2
        # --out 的默认值是 export 用的压缩包路径，这里要的是目录
        return write_pass_list(args.db, args.vendor, args.max_score,
                               args.out if not args.out.suffix else config.OUT_DIR)
    if args.command == "stats":
        return print_stats(args.db)

    root = Path(args.path).resolve()
    if not root.exists():
        print(f"路径不存在: {root}", file=sys.stderr)
        return 2

    clips = [root] if args.command == "run" else find_clips(root)
    if args.exclude:
        skip = {s for line in args.exclude.read_text(encoding="utf-8").splitlines()
                if (s := line.split("#", 1)[0].strip())}
        kept = [c for c in clips if c.name not in skip]
        print(f"按 {args.exclude} 跳过 {len(clips) - len(kept)} 条")
        clips = kept
    if not clips:
        print(f"在 {root} 下没找到 clip 目录", file=sys.stderr)
        return 2

    use_vlm = not args.no_vlm
    if use_vlm and not config.ark_api_key():
        print("没有找到 ARK_API_KEY，本次只跑机器指标", file=sys.stderr)
        use_vlm = False

    if not args.no_rebuild and manifest.find_blender() is None:
        print("没找到 Blender，本次跳过重建测试；"
              "可设 BLENDER_BIN 环境变量指向可执行文件", file=sys.stderr)

    lock = None
    if not args.no_db:
        if (lock := acquire_db_lock(args.db)) is None:
            print(f"已有批次正在写 {args.db}，本次不启动，避免同一条数据被跑两遍",
                  file=sys.stderr)
            return 2
    conn = None if args.no_db else store.connect(args.db)

    # 续跑：跳过当前规则版本下库里已有结论的 clip
    if args.resume and conn is not None:
        done = {row[0] for row in conn.execute(
            "SELECT DISTINCT clip_id FROM reports WHERE qc_version = ?",
            (config.QC_VERSION,))}
        before = len(clips)
        clips = [c for c in clips if c.name not in done]
        if before != len(clips):
            print(f"续跑：跳过已质检 {before - len(clips)} 条，待跑 {len(clips)} 条")
    if not clips:
        if conn is not None:
            conn.close()
        print("没有待质检的 clip（可能已全部续跑完成）")
        return 0

    reports: list[dict] = []
    seen: dict[str, str] = {}

    def persist(r: dict) -> None:
        # 每条算完立即落库：可中断、可用 --resume 续跑，一条坏数据不丢整批
        if (prior := seen.get(r["clip_id"])) and prior != r["vendor"]:
            attach_conflict(r, {"clip_id": r["clip_id"], "current_vendor": r["vendor"],
                                "previous_vendors": [prior], "previous_paths": [],
                                "same_path": False})
        seen.setdefault(r["clip_id"], r["vendor"])
        if conn is not None:
            if conflict := store.check_vendor(conn, r["clip_id"], r["vendor"]):
                attach_conflict(r, conflict)
        write_report(r)
        if conn is not None:
            store.save(conn, r, r["vendor"], r.get("batch"), r["source_dir"])
        print_report(r)
        reports.append(r)

    done_n, total = 0, len(clips)
    rebuild = not args.no_rebuild
    tasks = [(c, use_vlm, args.vendor, args.batch, rebuild, args.clip_timeout)
             for c in clips]
    if len(clips) == 1:
        persist(run_one(tasks[0]))
    else:
        with ProcessPoolExecutor(max_workers=max(1, args.jobs)) as pool:
            futures = {pool.submit(run_one, t): t[0] for t in tasks}
            for fut in as_completed(futures):
                clip = futures[fut]
                try:
                    report = fut.result()
                except Exception as exc:  # noqa: BLE001 — 子进程整个崩掉也要留痕
                    print(f"[错误] {clip.name} 子进程异常：{exc}", file=sys.stderr)
                    report = error_report(clip, exc, args.vendor, args.batch)
                persist(report)
                done_n += 1
                if done_n % 25 == 0 or done_n == total:
                    print(f"  …进度 {done_n}/{total}", file=sys.stderr)
    if conn is not None:
        conn.close()
        print(f"\n已写入 {args.db}（qc_version={config.QC_VERSION}）")
    if lock is not None:
        lock.close()                                 # 关闭即释放 flock

    if len(reports) > 1:
        csv_path = config.OUT_DIR / "summary.csv"
        write_csv(sorted(reports, key=lambda r: r["score"]), csv_path)
        print(f"共 {len(reports)} 条，汇总写入 {csv_path}")
        for r in sorted(reports, key=lambda r: r["score"]):
            mark = " 硬性不合格" if r.get("hard_reject") and not r.get("fatal") else ""
            print(f"  {r['score']:.1f}  [{r['vendor']}] {r['clip_id']}  "
                  f"{r['verdict']}{mark}")

    if clashed := [r for r in reports if r.get("vendor_conflict")]:
        print(f"\n警告：{len(clashed)} 条数据的来源有冲突，同一条数据只应来自一家供应商")
        for r in clashed:
            c = r["vendor_conflict"]
            print(f"  {r['clip_id']}：{'、'.join(c['previous_vendors'])} "
                  f"-> {c['current_vendor']}")

    return 1 if clashed or any(r["score"] <= 2 for r in reports) else 0


if __name__ == "__main__":
    raise SystemExit(main())
