"""(v0.8 R4B) The page of `yb inspect --html`: one file, no network, for a person who has not read any of this. Stdlib only.

Order: the status, the few questions a person has to answer, then everything behind them (all findings with filters, what was checked and what was not,
the numbers, the Blender check). A question never replaces its findings: they are listed in it."""
from __future__ import annotations

import html
import json

from .findinggroups import ELIGIBLE, plain
from .sceneplan import one_shot

E = lambda v: html.escape(str(v), quote=True)
STATUS = {"BLOCKED": ("Blocked", "At least one confirmed serious defect. Do not use this version before it is repaired."),
          "REVIEW_REQUIRED": ("A person has to look", "No confirmed serious defect. The questions below cannot be settled without a person."),
          "INCOMPLETE": ("Incomplete", "Nothing was found, but some required checks had no evidence."), "PASS": ("Passed", "Every required check was made and nothing is open.")}
AUTO = {"SAFE": "It can be repaired automatically.", "TRIAL": "An automatic try is possible; its result must be inspected again.", "HUMAN": "Your answer is needed first.", "UNSUPPORTED": "There is no automatic repair."}
NAME = {"self_penetration": "Body part inside the body", "character_penetration": "Person inside a person", "environment_penetration": "Person inside an object", "floating": "Above the floor", "floor_penetration": "Below the floor",
        "foot_slide": "Sliding foot", "joint_limits": "Impossible joint", "limb_configuration": "Impossible stance", "seat_contact": "Sitting on nothing", "character_visibility": "Person in the wrong place", "part_visibility": "Hidden body part",
        "side_assignment": "Left and right exchanged", "arm_visibility": "Hidden arm", "depth_order": "Wrong person in front", "occlusion": "Person covered", "limb_position": "Limb in the wrong place", "limb_depth": "Depth of a limb open",
        "body_direction": "Body direction", "head_direction": "Head direction", "sudden_change": "Jump", "correction_jump": "Jump made by a correction", "depth_flip": "Limb flips in depth", "vibration": "Shaking", "gesture_timing": "Gesture too early or late",
        "frozen_limb": "Limb stands still", "resting_pose": "Arm rests while it should move", "acceleration": "Impossible acceleration", "object_contact": "Hand and object", "body_contact": "Hand and body", "render_mismatch": "Blender scene differs"}
CSS = """
:root{--bg:#f6f7f8;--card:#fff;--ink:#1c2126;--soft:#5b6670;--line:#d9dee2;--bad:#b3261e;--badbg:#fbe9e7;--ask:#8a5a00;--askbg:#fdf3dc;--good:#1b6e3c;--goodbg:#e4f3ea;--grey:#e9edf0;--accent:#0b5cad}
@media (prefers-color-scheme:dark){:root{--bg:#14181c;--card:#1d2227;--ink:#e7ebee;--soft:#a3adb6;--line:#343c44;--bad:#ff8a80;--badbg:#3a1f1d;--ask:#f0c264;--askbg:#3a2f16;--good:#7fd6a0;--goodbg:#1b3325;--grey:#2a3138;--accent:#7db7f5}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 "Segoe UI",system-ui,sans-serif}main{max-width:1180px;margin:0 auto;padding:24px 20px 60px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:18px;margin:34px 0 10px}h3{font-size:16px;margin:0}.soft{color:var(--soft)}small,.small{font-size:13px}
.status{border:1px solid var(--line);border-left:8px solid var(--ask);background:var(--card);padding:16px 18px;margin:16px 0;border-radius:6px}.status.BLOCKED{border-left-color:var(--bad)}.status.PASS{border-left-color:var(--good)}
.status b.big{font-size:20px;display:block}.facts{display:flex;flex-wrap:wrap;gap:8px 28px;margin-top:10px}.facts span b{font-size:18px;margin-right:5px}
.card{background:var(--card);border:1px solid var(--line);border-radius:6px;padding:14px 16px;margin:0 0 14px}.card header{display:flex;flex-wrap:wrap;gap:6px 10px;align-items:center}
.tag{font-size:12px;border-radius:4px;padding:2px 7px;background:var(--grey);white-space:nowrap}.tag.blocking{background:var(--badbg);color:var(--bad);font-weight:600}.tag.review{background:var(--askbg);color:var(--ask);font-weight:600}
.sw{display:inline-block;width:12px;height:12px;border-radius:3px;border:1px solid var(--line);vertical-align:-1px;margin-right:5px}
img{max-width:100%;height:auto;display:block;border:1px solid var(--line);border-radius:4px;margin-top:10px}ul{margin:8px 0;padding-left:20px}details{margin-top:8px}summary{cursor:pointer;color:var(--accent)}
table{border-collapse:collapse;width:100%;background:var(--card);font-size:14px}th,td{border:1px solid var(--line);padding:5px 8px;text-align:left;vertical-align:top}th{background:var(--grey)}.wide{overflow-x:auto}
.filters{display:flex;flex-wrap:wrap;gap:10px;margin:0 0 12px;padding:10px 12px;background:var(--card);border:1px solid var(--line);border-radius:6px;position:sticky;top:0;z-index:2}.filters label{font-size:13px;color:var(--soft)}
select,input{font:inherit;font-size:14px;padding:3px 6px;border:1px solid var(--line);border-radius:4px;background:var(--bg);color:var(--ink)}input{width:76px}
.bar{position:relative;height:16px;background:var(--grey);border-radius:3px;margin:3px 0}.bar i{position:absolute;top:0;bottom:0;min-width:3px;border-radius:2px;background:var(--ask);opacity:.8}.bar i.blocking{background:var(--bad)}
.time{display:grid;grid-template-columns:210px 1fr;gap:0 10px;align-items:center;font-size:13px}.yes{color:var(--good)}.no{color:var(--bad)}.part{color:var(--ask)}
"""
JS = """
const F=[...document.querySelectorAll('.finding')],q=n=>document.getElementById(n);
function show(){const c=q('who').value,s=q('shot').value,v=q('sev').value,k=q('cat').value,a=+(q('from').value||0),b=+(q('to').value||1e9);let n=0;
for(const e of F){const d=e.dataset,ok=(!c||d.who===c)&&(!s||d.shot===s)&&(!v||d.sev===v)&&(!k||d.cat===k)&&(+d.a<=b)&&(+d.b>=a);e.hidden=!ok;n+=ok}q('n').textContent=n+' of '+F.length+' shown'}
for(const n of ['who','shot','sev','cat','from','to'])q(n).addEventListener('input',show);show();
"""


def _swatch(plan, root):
    m = (plan.get("materials") or {}).get(next((c.get("material") for c in plan["characters"] if c["root"] == root), None)) or {}
    if not m.get("color"):
        return ""
    s = lambda c: round(255 * (c * 12.92 if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055))
    return f'<span class="sw" style="background:rgb({",".join(str(s(max(0.0, min(1.0, c)))) for c in m["color"][:3])})"></span>'


def _when(a, b, fps, start):
    return f"frames {a}-{b} ({a / fps:.2f}-{b / fps:.2f} s)" if b > a else f"frame {a} ({a / fps:.2f} s, Blender {a + start})"


def _numbers(ev):
    out = []
    for k, v in ev.items():
        if isinstance(v, (int, float, str, bool)) and k not in ("worst_value", "note"):
            out.append(f"{E(k.replace('_', ' '))}: {E(v)}")
        elif isinstance(v, dict) and k == "source" and v.get("state"):
            out.append(f"movement of the source: {E(v['state'])}")
        elif k == "causes" and isinstance(v, list):
            out += [f"possible cause: {E(c.get('cause'))} ({E('plausible' if c.get('plausible') else 'not plausible')}{': ' + E(c['note']) if c.get('note') else ''})" for c in v if isinstance(c, dict)]
    return out


def _pictures(rid, pics):
    out = f'<img loading="lazy" alt="source with the detected points, scene, side and top view" src="{pics[rid]}">' if rid in pics else ""
    if f"{rid}_strip" in pics:
        out += f'<img loading="lazy" alt="frames around the worst one, source above, scene below" src="{pics[rid + "_strip"]}">'
    return out


def build(doc: dict, plan: dict, pics: dict) -> str:
    plan = one_shot(plan)
    p, fps, start, rows = doc["policy"], doc["fps"], doc["frame_start"], doc["findings"]
    name, why = STATUS[p["status"]]
    by = {r["id"]: r for r in rows}
    shots = list(dict.fromkeys(s["id"] for s in plan["shots"]))
    people = [c["root"] for c in plan["characters"]]
    H = []
    a = H.append
    a(f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Inspection of {E(plan.get("task_id") or "a scene")}</title><style>{CSS}</style></head><body><main>')
    a(f'<h1>Inspection of {E(plan.get("task_id") or "a scene")}</h1><div class="soft">{E(doc["inputs"]["plan"])}<br>record {E(doc["inputs"].get("record") or "not named")}; {doc["frames"]} frames at {fps:g} per second; inspected in {doc["seconds"]["total_s"]} s</div>')
    miss = p["missing_checks"]
    a(f'<section class="status {E(p["status"])}"><b class="big">{E(name)}</b>{E(why)}<div class="facts"><span><b>{p["blocking_findings"]}</b>serious defects</span>'
      f'<span><b>{len(doc["decisions"])}</b>questions ({p["review_findings"]} findings to look at)</span><span><b>{len(miss)}</b>required checks missing or partial</span></div>'
      '<div class="small soft" style="margin-top:8px">Our own inspection with provisional limits. It is not the official QC and not an approval, and nothing was changed.</div></section>')
    a("<h2>Questions</h2>")
    if not doc["decisions"]:
        a("<p>None.</p>")
    for d in doc["decisions"]:
        lo, hi = min(i[0] for i in d["source_intervals"]), max(i[1] for i in d["source_intervals"])
        fix = list(dict.fromkeys(by[i]["correction"]["method"] for i in d["findings"] if by[i].get("correction")))
        a(f'<article class="card"><header><span class="tag {d["severity"]}">{"serious" if d["severity"] == "blocking" else "look"}</span><h3>{E(d["question"])}</h3></header>'
          f'<div class="soft">{_swatch(plan, d["character"])}{E(d["character"] or "scene")}, {E(d["topic"])}, shot {E(d["shot"])}, {_when(lo, hi, fps, start)}; look at frame {d["worst_frame"]} ({d["worst_seconds"]} s)</div>'
          f'<ul>{"".join(f"<li>{E(t)}</li>" for t in d["reasons"])}</ul>{_pictures(d["lead"], pics)}'
          f'<details><summary>{len(d["findings"])} finding{"s" if len(d["findings"]) > 1 else ""} behind this question, and what could be done</summary><ul>{"".join(f"<li><a href=#{i}>{i}</a> {E(NAME.get(by[i]["detector"], by[i]["detector"]))}: {E(plain(by[i]))}</li>" for i in d["findings"])}</ul>'
          f'<div>Possible repair: {E("; ".join(fix) or "none")}. {E(AUTO[d["eligibility"]])}</div></details></article>')
    a('<h2>Where</h2><div class="card"><div class="time">')
    n = max(1, doc["frames"])
    for root in people:
        bars = "".join(f'<i class="{r["severity"]}" title="{E(r["id"])} {E(NAME.get(r["detector"], r["detector"]))} {r["source_frames"][0]}-{r["source_frames"][1]}" style="left:{100 * r["source_frames"][0] / n:.2f}%;width:{100 * (r["source_frames"][1] - r["source_frames"][0] + 1) / n:.2f}%"></i>'
                       for r in sorted(rows, key=lambda r: r["severity"] == "blocking") if r["character"] == root and r["severity"] != "info")
        a(f'<div>{_swatch(plan, root)}{E(root)}</div><div class="bar">{bars}</div>')
    a(f'<div></div><div class="soft small" style="display:flex;justify-content:space-between"><span>0</span><span>{n // 2} ({n / 2 / fps:.1f} s)</span><span>{n - 1}</span></div></div></div>')
    v = doc.get("render_validation") or {}
    a("<h2>The Blender scene</h2>")
    if v.get("status") in (None, "not_checked"):
        a(f'<p>Not checked: {E(v.get("reason") or "no scene was given")}. Everything on this page is computed from the plan; the rendered scene may differ.</p>')
    else:
        a(f'<p>{ {"agrees": "The saved scene shows what the plan says", "review": "The saved scene differs from the plan in places", "failed": "The saved scene does not show what the plan says"}[v["status"]]} '
          f'on the {len(v["frames"])} frames that were opened ({v["blender_seconds"]} s in Blender {E(v["blender"])}). The frames between them were not opened.</p>')
        if v["problems"]:
            a("<ul>" + "".join(f'<li>{E(b["what"])}{" at frame " + str(b["frame"]) if b["frame"] is not None else ""}{", " + E(b["character"]) if b.get("character") else ""}: {E(b["text"])}</li>' for b in v["problems"][:20]) + "</ul>")
        a('<div class="wide"><table><tr><th>Frame</th><th>Why this one</th><th>Camera shift</th><th>Person</th><th>Largest error of place</th><th>Same picture as the plan</th><th>Overlap with the source</th><th>In the final picture</th></tr>')
        for f in v["frames"]:
            for i, (root, q) in enumerate(f["people"].items()):
                k = len(f["people"])
                first = f'<td rowspan="{k}">{f["source_frame"]}</td><td rowspan="{k}">{E("; ".join(v["chosen"].get(str(f["source_frame"]), [])))}</td><td rowspan="{k}">{f["camera"]["picture_shift_px"]} px</td>' if i == 0 else ""
                share = q.get("final_picture_share")
                a(f'<tr>{first}<td>{_swatch(plan, root)}{E(root)}</td><td>{q.get("largest_corner_error_mm")} mm</td><td>{100 * q.get("person_agreement", 0):.0f} %</td><td>{q.get("source_iou_render", "-")}</td><td>{"-" if share is None else f"{100 * share:.0f} %"}</td></tr>')
        a("</table></div>")
        for f in sorted((int(k[6:]) for k in pics if k.startswith("final_"))):
            a(f'<details><summary>Frame {f}: source and final picture</summary><img loading="lazy" alt="source and final render of frame {f}" src="{pics[f"final_{f}"]}"></details>')
    a("<h2>All findings</h2>")
    opt = lambda vals: '<option value="">all</option>' + "".join(f'<option value="{E(x)}">{E(y)}</option>' for x, y in vals)
    cats = list(dict.fromkeys(r["category"] for r in rows))
    a(f'<div class="filters"><label>Person <select id="who">{opt((r, r) for r in people)}</select></label><label>Shot <select id="shot">{opt((s, s) for s in shots)}</select></label>'
      f'<label>Weight <select id="sev">{opt((("blocking", "serious"), ("review", "to look at"), ("info", "for information")))}</select></label><label>Kind <select id="cat">{opt((c, c) for c in cats)}</select></label>'
      '<label>Frames <input id="from" type="number" min="0" placeholder="from"> <input id="to" type="number" min="0" placeholder="to"></label><span id="n" class="soft small" style="align-self:center"></span></div>')
    for r in rows:
        x, y = r["source_frames"]
        cor = r.get("correction") or {}
        nums = _numbers(r["evidence"])
        a(f'<article class="card finding" id="{r["id"]}" data-who="{E(r["character"] or "")}" data-shot="{E(r["shot"] or "")}" data-sev="{r["severity"]}" data-cat="{E(r["category"])}" data-a="{x}" data-b="{y}">'
          f'<header><span class="tag {r["severity"]}">{ {"blocking": "serious", "review": "look", "info": "information"}[r["severity"]]}</span><h3>{r["id"]} {E(NAME.get(r["detector"], r["detector"]))}</h3></header>'
          f'<div class="soft">{_swatch(plan, r["character"])}{E(r["character"] or "scene")}{", " + E(r["part"].replace("_", " ")) if r["part"] else ""}, shot {E(r["shot"])}, {_when(x, y, fps, start)}{f", worst at {r["worst_frame"]}" if y > x else ""}</div>'
          f'<p>{E(plain(r))}</p><details><summary>Measurements</summary><ul>{"".join(f"<li>{t}</li>" for t in nums) or "<li>none</li>"}</ul><div>Certainty: {E(r["confidence"])}{"; " + E(r["order"]) if r.get("order") else ""}. '
          + (f'Limit: {E(json.dumps(r["threshold"]))}. ' if r.get("threshold") and r["detector"] != "render_mismatch" else "")
          + (f'Suggested: {E(cor["method"])} ({E(cor["eligibility"])}: {E(ELIGIBLE[cor["eligibility"]])}).' if cor else "Nothing to do.") + "</div>"
          + (_pictures(r["id"], pics) if r["id"] in pics else "") + "</details></article>")
    a("<h2>What was checked</h2><div class=\"wide\"><table><tr><th>Check</th><th>State</th><th>Facts</th></tr>")
    mark = {"checked": ("yes", "checked"), "partly_checked": ("part", "partly"), "not_checked": ("no", "not checked"), "not_applicable": ("", "nothing of this kind here")}
    for cat, per in doc["coverage"].items():
        for d, c in per.items():
            k, t = mark[c["status"]]
            facts = [c["reason"]] if c.get("reason") else []
            facts += [f"{w}: " + ", ".join(f"{q.replace('_', ' ')} {z}" for q, z in f.items() if q not in ("status", "reason") and not isinstance(z, (dict, list))) for w, f in (c.get("by_character") or {}).items() if len(f) > 1 and f["status"] == "checked"]
            a(f'<tr><td>{E(NAME.get(d, d.replace("_", " ")))}</td><td class="{k}">{t}</td><td class="small">{E("; ".join(facts))}</td></tr>')
    a("</table></div>")
    if doc.get("measurements"):
        a("<h2>Direction and place, measured separately</h2><p class=\"soft\">Four numbers that do not stand for each other. L2's head is a sphere without a face, so the first one says little about how the head is turned.</p>"
          "<div class=\"wide\"><table><tr><th>Person</th><th>Face points</th><th>Head direction off by</th><th>Body points</th><th>Body direction off by</th><th>Lean (forwards +)</th></tr>")
        for root, m in doc["measurements"].items():
            hd, bd = m.get("head_direction_deg") or {}, m.get("body_direction_deg")
            deg = lambda q: f"{q['error_median']}&deg; (known to &plusmn;{q['uncertainty_median']}&deg;)" if q else "-"
            a(f'<tr><td>{_swatch(plan, root)}{E(root)}</td><td>{E(m["face_points_px"]["median"])} px</td><td>sideways {deg(hd.get("yaw"))}<br>up/down {deg(hd.get("pitch"))}</td><td>{E(m["body_points_px"]["median"])} px</td>'
              f'<td>{f"{bd["difference_median"]}&deg; (known to &plusmn;{bd["uncertainty_median"]}&deg;)" if bd else "not measured"}</td><td>{E(m["torso_lean_deg"]["median"])}&deg; ({E(m["torso_lean_deg"]["min"])} to {E(m["torso_lean_deg"]["max"])})</td></tr>')
        a("</table></div>")
    if doc.get("part_visibility"):
        a("<h2>Body parts seen in the source and in the scene</h2><div class=\"wide\"><table><tr><th>Person</th><th>Part</th><th>Result</th></tr>")
        for root, t in doc["part_visibility"].items():
            for part, q in (t or {}).items():
                a(f'<tr><td>{_swatch(plan, root)}{E(root)}</td><td>{E(part.replace("_", " "))}</td><td class="small">{E(", ".join(f"{k.replace("_", " ")} {v}" for k, v in q.items() if isinstance(v, (int, float, str))) if isinstance(q, dict) else q)}</td></tr>')
        a("</table></div>")
    a(f"</main><script>{JS}</script></body></html>")
    return "\n".join(H)
