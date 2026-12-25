"""片目信息：从供应商交付清单补齐英文片名 / 发行年份 / IMDb id。

质检本身只看文件和画面，不关心这条数据是哪部片子。但入库时需要把它挂到具体
作品上，便于检索与去重。这些信息质检包里不一定齐全，权威来源是供应商随包下发的
交付清单（CSV）。本模块按 clip_id 去清单里查，查不到再从包内 meta.json 或
目录名兜底。电视剧记片名（剧名），电影记英文片名；IMDb id 允许为空。
"""

import csv
import re
from pathlib import Path

from . import config

# 不同供应商的列名不一样，按含义归一。英文片名与剧名都落到 title_en。
# meta.title 放在最后——xuedong 的 meta.title 常是镜头中文描述而非片名，只当最后兜底。
_TITLE_COLS = ("movie_title_en", "片名", "title_en", "movie_title", "title")
_YEAR_COLS = ("release_year", "年份", "year")
_IMDB_COLS = ("imdb", "imdb_id", "imdb id")
# clip_id 在清单里对应的键：bingzi 用 package_name，xuedong 用 交付ID
_KEY_COLS = ("package_name", "交付id", "package", "clip_id")

_IMDB_RE = re.compile(r"(tt\d{6,})")
_YEAR_RE = re.compile(r"(\d{4})")

# 解析过的清单目录缓存，key 为解析后的绝对路径
_cache: dict[Path, dict[str, dict]] = {}


def _pick(row: dict, cols: tuple[str, ...]) -> str | None:
    """按给定列名（大小写不敏感）取第一个非空值。"""
    lower = {str(k).lower(): v for k, v in row.items()}
    for c in cols:
        v = lower.get(c.lower())
        if v is not None and str(v).strip():
            return str(v).strip()
    return None


def _manifest_dirs(vendor: str, clip_dir: Path) -> list[Path]:
    """可能放着交付清单的目录：从 clip 目录逐级向上找 manifest/，再补上
    仓库根下以供应商命名的 manifest/。保序去重。"""
    dirs: list[Path] = []
    for parent in (clip_dir, *clip_dir.parents):
        m = parent / "manifest"
        if m.is_dir():
            dirs.append(m)
    if vendor:
        v = config.REPO_ROOT / vendor / "manifest"
        if v.is_dir():
            dirs.append(v)
    seen, out = set(), []
    for d in dirs:
        rd = d.resolve()
        if rd not in seen:
            seen.add(rd)
            out.append(d)
    return out


def _score_rec(rec: dict) -> int:
    return sum(1 for v in rec.values() if v)


def _load_dir(mdir: Path) -> dict[str, dict]:
    """把一个 manifest 目录下所有带片名/IMDb/年份列的 CSV 读成 {clip_id: rec}。

    下载用的清单（只有文件名、桶路径，没有片名列）会被跳过。
    同一 clip_id 在多份清单里出现时，保留信息更全的一条。
    """
    key = mdir.resolve()
    if key in _cache:
        return _cache[key]
    index: dict[str, dict] = {}
    for csv_path in sorted(mdir.glob("*.csv")):
        try:
            with csv_path.open(newline="", encoding="utf-8-sig") as fh:
                reader = csv.DictReader(fh)
                cols_lower = [str(c).lower() for c in (reader.fieldnames or [])]
                relevant = _TITLE_COLS + _IMDB_COLS + _YEAR_COLS
                if not any(c.lower() in cols_lower for c in relevant):
                    continue  # 下载清单，没有片目信息，跳过
                for row in reader:
                    ckey = _pick(row, _KEY_COLS)
                    if not ckey:
                        continue
                    rec = {
                        "title_en": _pick(row, _TITLE_COLS),
                        "year": _pick(row, _YEAR_COLS),
                        "imdb_id": _pick(row, _IMDB_COLS),
                    }
                    old = index.get(ckey)
                    if old is None or _score_rec(rec) > _score_rec(old):
                        index[ckey] = rec
        except (OSError, csv.Error, UnicodeError):
            continue
    _cache[key] = index
    return index


def _norm_year(raw) -> int | None:
    if raw is None:
        return None
    m = _YEAR_RE.search(str(raw))
    return int(m.group(1)) if m else None


def _norm_imdb(raw) -> str | None:
    if not raw:
        return None
    m = _IMDB_RE.search(str(raw))
    return m.group(1) if m else None


def lookup(vendor: str, clip_id: str, clip_dir: Path,
           meta: dict | None = None) -> dict:
    """查 clip 所属作品的英文片名 / 年份 / IMDb id。任一项都可能为 None。"""
    title = year = imdb = None

    # 1) 供应商交付清单（权威来源）
    for mdir in _manifest_dirs(vendor, clip_dir):
        rec = _load_dir(mdir).get(clip_id)
        if rec:
            title = title or rec.get("title_en")
            year = year or rec.get("year")
            imdb = imdb or rec.get("imdb_id")

    # 2) 包内 meta.json 兜底（bingzi 的 meta 带英文片名与年份）
    meta = meta or {}
    title = title or _pick(meta, _TITLE_COLS)
    year = year or _pick(meta, _YEAR_COLS)
    imdb = imdb or _pick(meta, _IMDB_COLS)

    # 3) 目录名兜底：xuedong 的 clip_id 常以 tt 开头，可抠出 IMDb id
    imdb = imdb or clip_id

    return {
        "title_en": title or None,
        "year": _norm_year(year),
        "imdb_id": _norm_imdb(imdb),
    }
