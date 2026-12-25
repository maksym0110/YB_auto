"""抽检与校准：对齐甲方「agent 抽检 + 人工抽检，人工通过率 ≥95%」的两步验收。

本项目的 xuedong 批本身就是审核通过、又经人工视觉核验的交付，所以校准直接拿这批当人工基准：
看 QC 在「人工认可」的数据里通过率够不够 95%（只差交付声明的不算真不合格）。这一步用 calibrate 跑，
不需要豆包。

- calibrate：拿某批的 QC 结论对已有的人工核验结果（整批视为人工通过，再叠加 人工改判.csv 的否项），
  算 QC 对人工的符合率，即「人工认可的里面 QC 也通过的比例」。这是反方向的校准，不是甲方要的那个数。
- sample / stats：甲方的两步抽检。默认只从 QC 判通过（要交付）的条目里抽，人工填完后 stats 给出
  甲方要的「QC 通过的里人工也通过 ≥95%」。agent 抽检是可选的 --vlm：换一套甲方视角提示，让豆包就
  五类规则和原片是否被拉伸、裁切判通过与否。原片规则不和源片比对，自动线索看不出的拉伸、裁切靠这一步兜住。

每批的流程：sample 从 QC 通过的里抽样（可加 --vlm 先让 agent 过一遍）→ 人工填「人工结论」和
「人工·原片拉伸或裁切」两列 → stats 核对是否达到 95%。

用法：
    python3 -m qc.audit calibrate <批次目录>                       # 对已有人工核验算符合率
    python3 -m qc.audit sample <批次目录> [-n 40] [--vlm] [--population passed|all]
    python3 -m qc.audit stats <抽检表.csv>                         # 人工列填好后统计
"""

import argparse
import csv
import json
import random
import urllib.error
import urllib.request
from pathlib import Path

from . import config

PASS = 3.5
RULES = ["对齐", "接触", "运动", "相机", "交付包", "原片"]

_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["rules", "overall_pass", "summary"],
    "properties": {
        "rules": {
            "type": "object", "additionalProperties": False, "required": RULES,
            "properties": {r: {
                "type": "object", "additionalProperties": False,
                "required": ["pass", "note"],
                "properties": {"pass": {"type": "boolean"}, "note": {"type": "string"}},
            } for r in RULES},
        },
        "overall_pass": {"type": "boolean"},
        "summary": {"type": "string"},
    },
}

_PROMPT = """你是三维重建交付的验收抽检员。给你的是一条「方块人」数据：原片实拍与按它重建的白模动画，
时间轴完全对齐。白模里人物由头、躯干、四肢共 10 个几何体块组成（主角红、第二角色蓝、其他各一色），
场景只做简化结构面。白模缺手指、表情、布料、背景群演，这些都不算问题。

请按甲方的五类自动验收规则，加上我方的原片规则，判断这条数据每一类是否通过，并给出总体是否通过：

- 对齐：每个人经白模相机渲染后，轮廓与原片里对应的人是否基本重合（整体对得上即可，不苛求边缘）。
- 接触：人的脚或其他承重部位有没有明显浮空或陷进地面/台面；坐着时臀部是否贴着座面；人身下是否有可站立的面。
- 运动：同一镜头内，人有没有整体瞬间跳动；四肢有没有单帧突然甩开或乱转（正常快速动作不算）。
- 相机：同一镜头内、原片画面没切换时，白模相机有没有突然平移、转向或焦距突变（原片本身的运镜不算）。
- 交付包：白模相机、角色与画面人物的对应、帧与画面的对应关系是否齐备可用（仅就画面能看出的部分判断）。
- 原片：原片画面有没有被拉伸或裁切。拉伸看人物、车轮、钟面这类圆形物体的比例是否失真；裁切看画面边缘
  有没有被截掉一半的字幕、台标、人物，构图是否不自然地贴边。去掉上下或左右的黑边不算裁切。

判断口径从严但务实：明显、反复出现的问题才判不通过；偶发一两帧的轻微偏差算通过。
{metrics}请严格按给定 JSON 结构输出，note 用一句话说明，发现问题给出时间戳（形如 00:02.5）。"""


def build_prompt(metrics_summary: str = "") -> str:
    block = ("供参考的程序化检测结果（以你看到的画面为准）：\n" + metrics_summary + "\n\n"
             if metrics_summary else "")
    return _PROMPT.format(metrics=block)


def review(clip_dir: Path, metrics_summary: str = "", api_key: str | None = None) -> dict:
    """甲方视角的豆包抽检：原片与白模分两段送进去，按五类规则判通过/不通过。"""
    from .vlm import _data_url, _inputs

    videos = _inputs(clip_dir, "split")
    if missing := [p.name for _, p in videos if not p.exists()]:
        return {"available": False, "error": f"缺少 {'、'.join(missing)}"}
    for _, p in videos:
        if p.stat().st_size / 1048576 > config.VLM_MAX_VIDEO_MB:
            return {"available": False, "error": f"{p.name} 超过 {config.VLM_MAX_VIDEO_MB}MB 上限"}
    key = api_key or config.ark_api_key()
    if not key:
        return {"available": False, "error": "没有 ARK_API_KEY"}

    content: list[dict] = []
    for label, path in videos:
        content.append({"type": "text", "text": f"【{label}】"})
        content.append({"type": "video_url", "video_url": {"url": _data_url(path), "fps": config.VLM_FPS}})
    content.append({"type": "text", "text": build_prompt(metrics_summary)})
    payload = {
        "model": config.ARK_MODEL, "thinking": {"type": "enabled"},
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "qc_audit", "strict": True, "schema": _SCHEMA}},
        "messages": [{"role": "user", "content": content}],
    }
    req = urllib.request.Request(config.ARK_BASE_URL, data=json.dumps(payload).encode(),
                                headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    try:
        with urllib.request.urlopen(req, timeout=config.VLM_TIMEOUT_S) as resp:
            body = json.loads(resp.read())
        out = json.loads(body["choices"][0]["message"]["content"])
    except urllib.error.HTTPError as exc:
        return {"available": False, "error": f"HTTP {exc.code}: {exc.read().decode(errors='replace')[:200]}"}
    except (urllib.error.URLError, TimeoutError, ValueError, KeyError, IndexError) as exc:
        return {"available": False, "error": f"请求失败: {exc}"}
    return {"available": True, "usage": body.get("usage"), **out}


# ---------- 抽检表 ----------

def _reports(batch_dir: Path) -> dict[str, dict]:
    """批次目录下 json/ 里当前版本的逐条报告，按 clip_id。"""
    out = {}
    for p in sorted((batch_dir / "json").glob("*.qc.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        if r.get("qc_version") == config.QC_VERSION:
            out[r["clip_id"]] = r
    return out


def _find_clip(batch_dir: Path, clip_id: str) -> Path | None:
    hits = list(batch_dir.glob(f"*/data/{clip_id}")) + list(batch_dir.glob(f"data/{clip_id}"))
    return hits[0] if hits else None


FIELDS = ["clip_id", "QC得分", "QC机器结论", "QC否决项", "QC内部附加项", "QC需人工复核",
          "豆包结论", "豆包不通过类", "豆包说明",
          "人工结论", "人工·原片拉伸或裁切", "人工备注"]


def sample(batch_dir: Path, n: int, seed: int, out: Path, use_vlm: bool,
           population: str = "passed") -> int:
    """抽检表。population=passed 只从 QC 判通过的里抽，直接对应甲方的「QC 通过的里人工通过 ≥95%」。"""
    reports = _reports(batch_dir)
    if not reports:
        print(f"{batch_dir}/json 下没有 {config.QC_VERSION} 的报告", flush=True)
        return 2
    ids = sorted(cid for cid, r in reports.items() if population == "all" or r["score"] >= PASS)
    if not ids:
        print(f"{batch_dir} 没有 QC 判通过的条目，抽不出交付样本（可加 --population all 从全部里抽）", flush=True)
        return 2
    random.Random(seed).shuffle(ids)
    picked = ids[:n]
    rows = []
    for i, cid in enumerate(picked, 1):
        r = reports[cid]
        qc_pass = r["score"] >= PASS
        row = {f: "" for f in FIELDS}
        row.update({"clip_id": cid, "QC得分": r["score"],
                    "QC机器结论": "通过" if qc_pass else "不通过",
                    "QC否决项": "; ".join(g["id"] for g in r.get("gates", [])) or ("" if not r.get("fatal") else "; ".join(f["id"] for f in r.get("fatals", []))),
                    "QC内部附加项": "; ".join(r.get("internal_findings") or []),
                    "QC需人工复核": "; ".join(sorted({x["id"] for x in r.get("needs_review") or []}))})
        if use_vlm:
            clip = _find_clip(batch_dir, cid)
            v = review(clip) if clip else {"available": False, "error": "找不到 clip 目录"}
            if v.get("available"):
                bad = [k for k, x in v["rules"].items() if not x["pass"]]
                row.update({"豆包结论": "通过" if v["overall_pass"] else "不通过",
                            "豆包不通过类": "; ".join(bad), "豆包说明": v.get("summary", "")[:200]})
            else:
                row["豆包说明"] = f"[未评审] {v.get('error', '')}"[:200]
            print(f"  …{i}/{len(picked)} {cid} 豆包={row['豆包结论'] or '未评审'}", flush=True)
        rows.append(row)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    qc_pass_n = sum(1 for r in rows if r["QC机器结论"] == "通过")
    print(f"抽样 {len(rows)} 条 -> {out}（QC 通过 {qc_pass_n}）。请人工填「人工结论」（通过/不通过）和"
          f"「人工·原片拉伸或裁切」（有/无）两列后跑 stats。")
    return 0


def _agree(a: list[str], b: list[str]) -> str:
    both = [(x, y) for x, y in zip(a, b) if x and y]
    if not both:
        return "无可比对"
    same = sum(1 for x, y in both if x == y)
    return f"{same}/{len(both)} = {same * 100 / len(both):.0f}%"


def stats(sheet: Path) -> int:
    rows = list(csv.DictReader(sheet.open(encoding="utf-8-sig")))
    human = [r.get("人工结论", "").strip() for r in rows]
    qc = [r.get("QC机器结论", "").strip() for r in rows]
    doubao = [r.get("豆包结论", "").strip() for r in rows]
    n_human = sum(1 for h in human if h)
    print(f"抽检表 {sheet}：{len(rows)} 条，人工已填 {n_human} 条")
    if not n_human:
        print("人工列还没填，无法统计。请在「人工结论」列填 通过/不通过。")
        return 1
    print(f"- QC vs 人工 一致率：{_agree(qc, human)}")
    print(f"- 豆包 vs 人工 一致率：{_agree(doubao, human)}")
    print(f"- QC vs 豆包 一致率：{_agree(qc, doubao)}")
    # 甲方的硬指标：机器判通过的，人工也判通过的比例要 ≥95%
    passed = [(q, h) for q, h in zip(qc, human) if q == "通过" and h]
    if passed:
        ok = sum(1 for _, h in passed if h == "通过")
        flag = "达标" if ok * 100 / len(passed) >= 95 else "未达标，需收紧规则或复核"
        print(f"- 【关键】QC 判通过的 {len(passed)} 条里，人工通过 {ok} 条 = {ok * 100 / len(passed):.1f}%（目标 ≥95%，{flag}）")
    # 原片规则不和源片比对，自动线索漏掉的拉伸、裁切只能从这一列看出来
    altered = [r["clip_id"] for r in rows if r.get("人工·原片拉伸或裁切", "").strip() == "有"]
    if altered:
        print(f"- 人工看出原片被拉伸或裁切 {len(altered)} 条（QC 的原片规则没判出来的要补线索）："
              f"{'、'.join(altered)}")
    # 分歧清单
    disagree = [r["clip_id"] for r, q, h in zip(rows, qc, human) if q and h and q != h]
    if disagree:
        print(f"- QC 与人工分歧 {len(disagree)} 条：{'、'.join(disagree)}")
    return 0


def calibrate(batch_dir: Path) -> int:
    """以「整批已人工核验通过、再叠加 人工改判.csv 的否项」为人工基准，算 QC 对人工的符合率。"""
    reports = _reports(batch_dir)
    if not reports:
        print(f"{batch_dir}/json 下没有 {config.QC_VERSION} 的报告", flush=True)
        return 2
    override = {}
    ov = batch_dir / "人工改判.csv"
    if ov.exists():
        for r in csv.DictReader(ov.open(encoding="utf-8-sig")):
            v = (r.get("人工结论") or "").strip()
            if v:
                override[r["clip_id"]] = v
    n = len(reports)
    human_pass, human_fail, qc_pass, qc_bare_pass = 0, 0, 0, 0
    false_fail, decl_only_fail = [], []
    for cid, r in reports.items():
        human = override.get(cid, "通过")            # 整批是审核通过的交付，默认人工通过
        qc_ok = r["score"] >= PASS
        bare_ok = r.get("score_excluding_declarations", r["score"]) >= PASS
        human_pass += human == "通过"
        human_fail += human != "通过"
        qc_pass += qc_ok
        qc_bare_pass += bare_ok
        if human == "通过" and not qc_ok:
            (decl_only_fail if r.get("declaration_only") else false_fail).append(cid)
    hp = human_pass or 1
    conform = qc_pass and sum(1 for cid, r in reports.items()
                              if override.get(cid, "通过") == "通过" and r["score"] >= PASS)
    conform_bare = sum(1 for cid, r in reports.items()
                       if override.get(cid, "通过") == "通过"
                       and r.get("score_excluding_declarations", r["score"]) >= PASS)
    print(f"批次 {batch_dir.name}：{n} 条，人工认可 {human_pass} 条（人工改判否 {human_fail} 条）")
    print(f"- QC 通过 {qc_pass}；不计声明缺失 QC 通过 {qc_bare_pass}")
    print(f"- 【关键】人工认可的 {human_pass} 条里 QC 也通过 {conform} = {conform * 100 / hp:.1f}%"
          f"（目标 ≥95%，{'达标' if conform * 100 / hp >= 95 else '未达标'}）")
    print(f"- 若只差交付声明不算不合格：{conform_bare} = {conform_bare * 100 / hp:.1f}%"
          f"（{'达标' if conform_bare * 100 / hp >= 95 else '未达标'}）")
    if decl_only_fail:
        print(f"- 人工认可但 QC 仅因缺声明判否 {len(decl_only_fail)} 条：{'、'.join(decl_only_fail[:20])}"
              + ("…" if len(decl_only_fail) > 20 else ""))
    if false_fail:
        print(f"- 人工认可但 QC 因质量项判否 {len(false_fail)} 条（需复核/收紧）：{'、'.join(false_fail[:20])}"
              + ("…" if len(false_fail) > 20 else ""))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="qc.audit", description="抽检与校准")
    sub = ap.add_subparsers(dest="command", required=True)
    cal = sub.add_parser("calibrate", help="对已有人工核验算 QC 符合率")
    cal.add_argument("batch_dir", type=Path)
    s = sub.add_parser("sample", help="抽样并出抽检表（加 --vlm 才跑豆包）")
    s.add_argument("batch_dir", type=Path)
    s.add_argument("-n", type=int, default=40)
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--out", type=Path)
    s.add_argument("--vlm", action="store_true", help="跑豆包的甲方视角抽检（默认不跑）")
    s.add_argument("--population", choices=["passed", "all"], default="passed",
                   help="passed（默认）只从 QC 判通过的里抽，对应甲方的人工抽检；all 从全部里抽")
    t = sub.add_parser("stats", help="人工列填好后统计一致率")
    t.add_argument("sheet", type=Path)
    args = ap.parse_args(argv)
    if args.command == "calibrate":
        return calibrate(args.batch_dir)
    if args.command == "sample":
        out = args.out or args.batch_dir / f"抽检表_{config.QC_VERSION}.csv"
        return sample(args.batch_dir, args.n, args.seed, out, args.vlm, args.population)
    return stats(args.sheet)


if __name__ == "__main__":
    raise SystemExit(main())
