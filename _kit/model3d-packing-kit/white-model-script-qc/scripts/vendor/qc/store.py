"""质检结论落库。

完整报告以 JSON 原样存一份，同时把得分和问题拆成可查询的列，
便于按供应商、按批次、按问题类型横向比较。
"""

import json
import sqlite3
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

from . import config, score

SCHEMA = """
CREATE TABLE IF NOT EXISTS reports (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    clip_id         TEXT    NOT NULL,
    vendor          TEXT    NOT NULL DEFAULT 'unknown',
    batch           TEXT,
    qc_version      TEXT    NOT NULL,
    score           REAL    NOT NULL,
    verdict         TEXT    NOT NULL,
    fatal           INTEGER NOT NULL DEFAULT 0,
    hard_reject     INTEGER NOT NULL DEFAULT 0,
    rebuild_ok      INTEGER,
    manifest_ok     INTEGER,
    reviewed_by_vlm INTEGER NOT NULL DEFAULT 0,
    d1 REAL, d2 REAL, d3 REAL, d4 REAL,
    effective_width INTEGER,
    source_fps      TEXT,
    frames          INTEGER,
    duration_s      REAL,
    title_en        TEXT,
    year            INTEGER,
    imdb_id         TEXT,
    elapsed_s       REAL,
    source_dir      TEXT,
    created_at      TEXT    NOT NULL,
    report_json     TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_reports_clip   ON reports(clip_id);
CREATE INDEX IF NOT EXISTS idx_reports_vendor ON reports(vendor, batch);
CREATE INDEX IF NOT EXISTS idx_reports_score  ON reports(score);

CREATE TABLE IF NOT EXISTS findings (
    report_id   INTEGER NOT NULL REFERENCES reports(id) ON DELETE CASCADE,
    clip_id     TEXT    NOT NULL,
    vendor      TEXT    NOT NULL,
    finding_id  TEXT    NOT NULL,
    level       TEXT    NOT NULL,
    dimension   TEXT,
    severity    TEXT    NOT NULL DEFAULT 'normal',
    msg         TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_findings_report ON findings(report_id);
CREATE INDEX IF NOT EXISTS idx_findings_id     ON findings(finding_id, vendor);

-- 每条数据只看最近一次跑的结论
CREATE VIEW IF NOT EXISTS latest_reports AS
SELECT * FROM reports r
WHERE r.id = (SELECT MAX(id) FROM reports WHERE clip_id = r.clip_id);

-- 一条数据只应来自一家供应商，出现多家说明来源串了
CREATE VIEW IF NOT EXISTS vendor_conflicts AS
SELECT clip_id,
       COUNT(DISTINCT vendor)          AS vendor_count,
       GROUP_CONCAT(DISTINCT vendor)   AS vendors,
       COUNT(DISTINCT source_dir)      AS path_count,
       MIN(created_at)                 AS first_seen,
       MAX(created_at)                 AS last_seen
FROM reports GROUP BY clip_id HAVING vendor_count > 1;
"""


def _migrate(conn: sqlite3.Connection) -> None:
    """给早于片目字段的旧库补列，老数据这几项留空。"""
    have = {r["name"] for r in conn.execute("PRAGMA table_info(reports)")}
    for name, decl in (("title_en", "TEXT"), ("year", "INTEGER"), ("imdb_id", "TEXT"),
                       ("duration_s", "REAL")):
        if name not in have:
            conn.execute(f"ALTER TABLE reports ADD COLUMN {name} {decl}")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_reports_imdb ON reports(imdb_id)")


def connect(path: Path | None = None) -> sqlite3.Connection:
    path = Path(path or config.DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    _migrate(conn)
    return conn


def check_vendor(conn: sqlite3.Connection, clip_id: str, vendor: str) -> dict | None:
    """这条数据以前是不是挂在别的供应商名下。

    同一个 clip_id 只应来自一家供应商。出现第二家要么是重复交付，
    要么是来源记错了，都得人工确认，所以只报警不改分。
    """
    rows = conn.execute(
        "SELECT DISTINCT vendor, source_dir FROM reports WHERE clip_id = ? AND vendor <> ?",
        (clip_id, vendor)).fetchall()
    if not rows:
        return None
    paths = {r["source_dir"] for r in rows if r["source_dir"]}
    return {
        "clip_id": clip_id,
        "current_vendor": vendor,
        "previous_vendors": sorted({r["vendor"] for r in rows}),
        "previous_paths": sorted(paths),
        # 路径也不同才像是真的重复交付，路径相同更可能只是来源标注写错了
        "same_path": not paths or all(p.endswith(clip_id) for p in paths),
    }


def _duration(src: dict) -> float | None:
    """原片时长（秒），结算按这个口径走。

    优先用 ffprobe 读到的容器时长，缺失时退回 帧数 / 帧率。
    实测 1604 条两者完全一致（最大差 0.000s）。不用供应商清单里自报的时长——
    xuedong 有一批把片源整段时长写成了切片时长，会放大数倍。
    """
    d = src.get("duration")
    if d is not None:
        return float(d)
    frames, fps = src.get("nb_frames"), src.get("r_frame_rate")
    if frames and fps:
        try:
            return float(frames) / float(Fraction(str(fps)))
        except (ValueError, ZeroDivisionError):
            return None
    return None


def _severity(finding: dict, report: dict) -> str:
    """问题在本次结论里起了什么作用：不予接收、硬性不合格、一票否决，还是普通扣分。"""
    if any(f["id"] == finding["id"] for f in report.get("fatals", [])):
        return "fatal"
    if any(h["id"] == finding["id"] for h in report.get("hard_rejects", [])):
        return "hard_reject"
    if any(g["id"] == finding["id"] for g in report.get("gates", [])):
        return "gate"
    return "normal"


def save(conn: sqlite3.Connection, report: dict, vendor: str = "unknown",
         batch: str | None = None, source_dir: str | None = None) -> int:
    """写入一次质检结论，返回 report id。同一条数据多次跑会各留一行。"""
    layers = report.get("layers", {})
    src = (layers.get("probe", {}).get("videos", {}).get("source", {})) or {}
    eff = layers.get("effective_resolution", {}) or {}
    man = layers.get("manifest", {}) or {}
    rebuild = man.get("rebuild", {})
    dims = report.get("dimensions", {})
    rebuild_ok = (None if not rebuild.get("available")
                  else int(bool(rebuild.get("rebuilt")) and rebuild.get("consistent", True)))
    duration_s = _duration(src)

    cur = conn.execute(
        """INSERT INTO reports (clip_id, vendor, batch, qc_version, score, verdict,
               fatal, hard_reject, rebuild_ok, manifest_ok, reviewed_by_vlm,
               d1, d2, d3, d4, effective_width,
               source_fps, frames, duration_s, title_en, year, imdb_id,
               elapsed_s, source_dir, created_at, report_json)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (report["clip_id"], vendor, batch, config.QC_VERSION,
         report["score"], report["verdict"],
         int(report.get("fatal", False)), int(report.get("hard_reject", False)),
         rebuild_ok,
         int(man.get("files", {}).get("complete", False)) if man else None,
         int(report.get("reviewed_by_vlm", False)),
         *[dims.get(d, {}).get("score") for d in ("D1", "D2", "D3", "D4")],
         eff.get("effective_width"), src.get("r_frame_rate"), src.get("nb_frames"),
         duration_s,
         report.get("title_en"), report.get("year"), report.get("imdb_id"),
         report.get("elapsed_s"), source_dir,
         datetime.now(timezone.utc).isoformat(timespec="seconds"),
         json.dumps(report, ensure_ascii=False)),
    )
    report_id = int(cur.lastrowid)

    conn.executemany(
        """INSERT INTO findings (report_id, clip_id, vendor, finding_id, level,
                                 dimension, severity, msg)
           VALUES (?,?,?,?,?,?,?,?)""",
        [(report_id, report["clip_id"], vendor, f["id"], f["level"],
          score.FINDING_DIMENSION.get(f["id"]), _severity(f, report), f["msg"])
         for f in report.get("findings", [])],
    )
    conn.commit()
    return report_id


def vendor_summary(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    """按供应商看交付质量。"""
    return conn.execute("""
        SELECT vendor,
               COUNT(*)                                        AS clips,
               ROUND(AVG(score), 2)                            AS avg_score,
               SUM(score >= 4)                                 AS usable,
               SUM(fatal)                                      AS rejected,
               SUM(hard_reject)                                AS hard_rejects,
               SUM(score <= 2)                                 AS returned,
               ROUND(100.0 * SUM(score >= 4) / COUNT(*), 1)    AS usable_pct
        FROM latest_reports GROUP BY vendor ORDER BY usable_pct
    """).fetchall()


def top_findings(conn: sqlite3.Connection, limit: int = 15) -> list[sqlite3.Row]:
    """最高频的问题项，附带它在哪些供应商那里出现。"""
    return conn.execute("""
        SELECT f.finding_id, f.level, f.severity,
               COUNT(DISTINCT f.clip_id)       AS clips,
               GROUP_CONCAT(DISTINCT f.vendor) AS vendors
        FROM findings f
        JOIN latest_reports r ON r.id = f.report_id
        WHERE f.level IN ('fail', 'warn')
        GROUP BY f.finding_id, f.level, f.severity
        ORDER BY clips DESC LIMIT ?
    """, (limit,)).fetchall()


def conflicts(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    """所有来源有冲突的数据。"""
    return conn.execute(
        "SELECT * FROM vendor_conflicts ORDER BY vendor_count DESC, clip_id").fetchall()


def score_histogram(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute("""
        SELECT score, COUNT(*) AS clips FROM latest_reports
        GROUP BY score ORDER BY score
    """).fetchall()
