"""演员关联：从对齐缓存自动生成 meta.json 的 actor_links 建议。

甲方要求每个交付包声明场景里的角色各对应画面里的哪个人，现有供应商的 meta.json 普遍没写，
package 层的 actor_links 会整批否决。这个模块把对齐那一步已经算过的东西复用起来：
qc.align 渲染的角色遮罩和原片的人物实例分割，本来就是逐帧按 IoU 配对的，
取每个角色配得最好的那一帧，就得到一条带锚点（帧号 + 画面里的框）的关联，人工可以秒验。

画面人物编号 p1..pn 是这里自编的，按锚点框的左边界从左到右排，同一条 clip 重跑结果稳定。
甲方若另有画面人物的 ID 规格（跟踪 ID、演员名），改 config.ACTOR_FOOTAGE_KEYS 和取值即可。

默认只写旁挂建议文件，不碰交付包；apply 才会改 meta.json，且原件备份为 meta.json.bak。

用法：
    QC_OUT_DIR=<批次目录> python3 -m qc.actorlink propose <批次目录>
    QC_OUT_DIR=<批次目录> python3 -m qc.actorlink apply <批次目录> [--only-high]
"""

import argparse
import csv
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np

from . import align, config

MIN_ANCHOR_IOU = 0.5      # 锚点帧的 IoU 低于此值，关联不算可靠
BBOX_OVERLAP_MAX = 0.3    # 两个角色的锚点框重合这么多，左右分不开，不算可靠
# 角色根名里的通用前缀，去掉后剩下的才是对人的描述（"人物_主角_红衣男人" -> "红衣男人"）
NAME_PREFIX = re.compile(r"^(?:人物|角色|char|character|person)[_\-]*(?:主角|第二角色|第三角色|配角|角色)?[_\-]*", re.I)


def link_dir() -> Path:
    return config.OUT_DIR / "actor_links"


def _name(root: str) -> str:
    """角色根名 -> 对人的中文描述。剥不出东西就用原名，宁可啰嗦也不要空。"""
    s = root
    for _ in range(3):                       # "人物_角色_人物_前方男" 这种套了好几层
        stripped = NAME_PREFIX.sub("", s)
        if stripped == s or not stripped:
            break
        s = stripped
    return s or root


def _bbox_iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / area if area > 0 else 0.0


def _best_match(clip_id: str) -> tuple[list[str], dict[str, tuple[int, float, list[float]]]] | None:
    """读对齐缓存，给每个角色找配得最好的那一帧。

    返回 (角色根顺序, {角色根: (帧号, IoU, 画面里的人的归一化框)})。缺缓存返回 None。
    配对逻辑和 align.run 保持一致（同样的面积下限、同样的贪心配对），只是这里取最好的一帧而非平均。
    """
    render_path, footage_path = align._paths(clip_id)
    if not (render_path.exists() and footage_path.exists()):
        return None
    r, f = np.load(render_path), np.load(footage_path)
    roots = [str(x) for x in r["roots"]]
    rmasks, rframes = r["masks"], [int(x) for x in r["frames"]]
    h, w = (int(x) for x in f["shape"])
    det = np.unpackbits(f["det_masks"], axis=1, count=h * w).reshape(-1, h, w).astype(bool) \
        if len(f["det_masks"]) else np.zeros((0, h, w), bool)
    det_frame = f["det_frame"]
    footage_frames = {int(x) for x in f["frames"]}
    min_px = align.MIN_AREA_FRAC * h * w
    best: dict[str, tuple[int, float, list[float]]] = {}
    for t, frame in enumerate(rframes):
        if frame not in footage_frames:
            continue
        ids = rmasks[t]
        chars = [(k, ids == k) for k in range(1, len(roots) + 1)]
        chars = [(k, m) for k, m in chars if m.sum() >= min_px]
        people = det[det_frame == frame]
        if not chars or not len(people):
            continue
        ious = np.zeros((len(chars), len(people)))
        for a, (_, m) in enumerate(chars):
            for b, p in enumerate(people):
                ious[a, b] = np.logical_and(m, p).sum() / max(np.logical_or(m, p).sum(), 1)
        got = dict(align._match(ious))
        for a, (k, _) in enumerate(chars):
            if a not in got or ious[a, got[a]] <= 0:
                continue
            root, iou = roots[k - 1], float(ious[a, got[a]])
            if root in best and iou <= best[root][1]:
                continue
            ys, xs = np.where(people[got[a]])
            box = [round(float(xs.min()) / w, 4), round(float(ys.min()) / h, 4),
                   round(float(xs.max() + 1) / w, 4), round(float(ys.max() + 1) / h, 4)]
            best[root] = (frame, iou, box)
    return roots, best


def _roots_from_scene(clip_dir: Path) -> list[str]:
    from . import geom
    try:
        return list(geom.Scene(config.scene_json_path(clip_dir)).characters())
    except Exception:                                   # noqa: BLE001  场景本身坏了另有 scene_parse 报
        return []


def propose(clip_dir: Path) -> dict:
    """一条 clip 的演员关联建议。

    返回 {clip, links, confidence, problems}。confidence 为 "high" 时每个角色都有
    IoU 足够高、彼此分得开的锚点，可以直接用；"low" 的要人工看一眼锚点帧再定。
    """
    hit = _best_match(clip_dir.name)
    if hit is None:
        roots, best = _roots_from_scene(clip_dir), {}
        problems = ["缺对齐缓存，无法自动匹配（需先跑 qc.align render / segment）"]
    else:
        roots, best = hit
        problems = []
    if not roots:
        return {"clip": clip_dir.name, "links": [], "confidence": "low",
                "problems": problems + ["场景里没认出角色"]}

    matched = [rt for rt in roots if rt in best]
    order = sorted(matched, key=lambda rt: best[rt][2][0])      # 按锚点框的左边界，从左到右
    pid = {rt: f"p{i + 1}" for i, rt in enumerate(order)}
    for i, rt in enumerate(rt for rt in roots if rt not in best):
        pid[rt] = f"p{len(order) + i + 1}"                      # 没匹配上的也得有编号，否则关联不完整

    links = []
    for rt in roots:
        entry = {"scene_object": rt, "footage_person": pid[rt], "name": _name(rt)}
        if rt in best:
            frame, iou, box = best[rt]
            entry["anchor"] = {"frame": frame, "bbox_norm_xyxy": box, "iou": round(iou, 3)}
            entry["source"] = f"qc.align v{config.QC_VERSION} 遮罩-检测 IoU 匹配"
            if iou < MIN_ANCHOR_IOU:
                entry["confidence"] = "low"          # 锚点帧重合不足，关联待人工确认
        else:
            entry["source"] = "待人工确认：取样帧里没匹配上画面人物"
            entry["confidence"] = "low"
            problems.append(f"{rt} 没匹配上画面人物")
        links.append(entry)

    for rt in matched:
        if best[rt][1] < MIN_ANCHOR_IOU:
            problems.append(f"{rt} 锚点帧 IoU 只有 {best[rt][1]:.2f}")
    for i, a in enumerate(order):
        for b in order[i + 1:]:
            if (ov := _bbox_iou(best[a][2], best[b][2])) > BBOX_OVERLAP_MAX:
                problems.append(f"{_name(a)} 与 {_name(b)} 的锚点框重合 {ov:.2f}，左右分不开")
    return {"clip": clip_dir.name, "links": links,
            "confidence": "low" if problems else "high", "problems": problems}


def _write_all(root: Path, out_dir: Path) -> int:
    """给批次里每条 clip 出一份建议 JSON，外加一份汇总 CSV 方便人工过一遍。"""
    clips = align._clips(root)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, high = [], 0
    for i, clip in enumerate(clips, 1):
        p = propose(clip)
        (out_dir / f"{clip.name}.json").write_text(
            json.dumps({"actor_links": p["links"]}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        high += p["confidence"] == "high"
        rows.append({
            "clip": p["clip"], "角色数": len(p["links"]), "可信": "是" if p["confidence"] == "high" else "否",
            "关联": "；".join(f"{e['footage_person']}={e['name']}" for e in p["links"]),
            "锚点": "；".join(f"{e['footage_person']}@{e['anchor']['frame']}帧 IoU{e['anchor']['iou']:.2f}"
                              for e in p["links"] if "anchor" in e),
            "问题": "；".join(p["problems"]),
        })
        if i % 100 == 0 or i == len(clips):
            print(f"  …{i}/{len(clips)}", flush=True)
    sheet = out_dir / "演员关联建议.csv"
    with sheet.open("w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["clip"])
        wr.writeheader()
        wr.writerows(rows)
    n = len(rows) or 1
    print(f"{len(rows)} 条，可信 {high}（{high * 100 / n:.1f}%），待人工 {len(rows) - high}")
    print(f"建议文件 -> {out_dir}\n汇总 -> {sheet}")
    return 0


def apply(clip_dir: Path, links: list[dict]) -> str:
    """把关联写进 clip 的 meta.json，原件备份为 meta.json.bak（已有备份就不覆盖）。"""
    meta_path = clip_dir / config.P_META
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return f"读不了 meta.json：{exc}"
    if not isinstance(meta, dict):
        return "meta.json 不是对象"
    if meta.get("actor_links"):
        return "已有 actor_links，跳过"
    backup = meta_path.with_suffix(".json.bak")
    if not backup.exists():
        shutil.copy2(meta_path, backup)
    meta["actor_links"] = links
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return "已写入"


def _apply_all(root: Path, only_high: bool) -> int:
    clips = align._clips(root)
    done, skipped = 0, []
    for clip in clips:
        p = propose(clip)
        if not p["links"] or (only_high and p["confidence"] != "high"):
            skipped.append(clip.name)
            continue
        status = apply(clip, p["links"])
        if status == "已写入":
            done += 1
        else:
            skipped.append(f"{clip.name}（{status}）")
    print(f"写入 {done} 条，跳过 {len(skipped)} 条")
    for s in skipped[:20]:
        print(f"  {s}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="qc.actorlink", description="从对齐缓存生成 meta.json 的演员关联")
    ap.add_argument("command", choices=["propose", "apply"])
    ap.add_argument("path", type=Path)
    ap.add_argument("--out", type=Path, help="propose 的输出目录，默认 QC_OUT_DIR/actor_links")
    ap.add_argument("--only-high", action="store_true", help="apply 只写可信的那些")
    args = ap.parse_args(argv)
    root = args.path.resolve()
    if args.command == "propose":
        return _write_all(root, args.out or link_dir())
    return _apply_all(root, args.only_high)


if __name__ == "__main__":
    sys.exit(main())
