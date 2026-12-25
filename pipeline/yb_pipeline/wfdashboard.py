"""(v1.0 MVP) The page of a task: what is done, what is open, the questions, the furniture editor, repairs, official QC and where the files are. Stdlib only.

`write(w)` puts a page for reading into <workspace>/review/index.html after every step. `build(w, live=True)` is the same page with the forms switched on; it is
served by wfserve.py (`yb run --review`). Both come from the same data, so a page never says something the workflow does not know."""
from __future__ import annotations

import html
import json
import os
from pathlib import Path

from .fsutil import read_json
from .inspecthtml import CSS as BASE

E = lambda v: html.escape(str(v), quote=True)
SAY = {"COMPLETED": "done", "SKIPPED": "skipped", "PENDING": "open", "RUNNING": "running", "REVIEW_REQUIRED": "waits for you", "FAILED": "failed", "BLOCKED": "blocked"}
HEAD = {"COMPLETED": ("Finished", "The package is released into the delivery folder. It is not uploaded; that is your step."), "RUNNING": ("Working", "The program is running. This page shows its last finished step."), "PENDING": ("Stopped on the way", "Go on with “Continue”, resume-task.bat or: yb run --resume"),
        "REVIEW_REQUIRED": ("Your answers are needed", "Answer the questions below, then press “Continue”."), "FAILED": ("A step failed", "The cause and what to do are below. Finished steps are kept."), "BLOCKED": ("Stopped: something must be repaired", "Nothing was packed or released past this point. What to do is below.")}
CSS = BASE + """
.steps{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:6px 14px;padding:0;margin:10px 0;list-style:none}.steps li{display:flex;gap:8px;align-items:baseline;font-size:14px}
.steps i{flex:0 0 10px;height:10px;border-radius:50%;background:var(--grey);border:1px solid var(--line)}.steps .COMPLETED i,.steps .SKIPPED i{background:var(--good)}.steps .FAILED i,.steps .BLOCKED i{background:var(--bad)}.steps .REVIEW_REQUIRED i,.steps .RUNNING i{background:var(--ask)}
button{font:inherit;padding:7px 16px;border-radius:5px;border:1px solid var(--accent);background:var(--accent);color:#fff;cursor:pointer}button.plain{background:transparent;color:var(--accent)}button:disabled{opacity:.45;cursor:default}
input[type=text],input[type=number],textarea{width:auto}input[type=checkbox],input[type=radio]{width:auto;min-width:0;margin:0 6px 0 0;vertical-align:middle}input[type=text]{min-width:150px}textarea{font:inherit;width:100%;padding:6px;border:1px solid var(--line);border-radius:4px;background:var(--bg);color:var(--ink)}
.row{display:flex;flex-wrap:wrap;gap:8px 14px;align-items:center;margin:8px 0}.row label{font-size:14px}.pics{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:10px}.pics figure{margin:0;max-width:640px}.pics figcaption{font-size:13px;color:var(--soft)}
video{width:100%;max-height:70vh;background:#000;border-radius:6px}.bar2{position:sticky;top:0;z-index:5;background:var(--card);border:1px solid var(--line);border-radius:6px;padding:10px 14px;display:flex;flex-wrap:wrap;gap:10px 16px;align-items:center}
#stage{position:relative;max-width:100%}#stage img{margin:0;width:100%}#stage svg{position:absolute;inset:0;width:100%;height:100%;cursor:crosshair}#stage line{stroke-width:2;vector-effect:non-scaling-stroke}.path{font-family:Consolas,monospace;font-size:13px;overflow-wrap:anywhere}
.topic{border-top:1px solid var(--line);padding:8px 0 0;margin:10px 0 0}.topic h3{font-size:15px;margin:4px 0}.msg{min-height:1.4em;color:var(--ask)}.msg.bad{color:var(--bad)}pre{white-space:pre-wrap;font-size:13px;background:var(--grey);padding:10px;border-radius:5px;max-height:260px;overflow:auto}td.tight{white-space:nowrap}#objs{table-layout:auto}#objs td:first-child{min-width:230px;max-width:340px}#objs input{width:62px}#objs label{display:inline-block;margin:0 6px 4px 0;white-space:nowrap}#fr{padding:0}"""


def _link(w, p) -> str:
    """The address of a file for a page in <workspace>/review/."""
    from urllib.parse import quote
    try:
        return quote(os.path.relpath(w.abs(p), w.folder / "review").replace("\\", "/"))
    except ValueError:
        return Path(p).as_uri()


def _pics(w, pics) -> str:
    out = []
    for p in pics or []:
        if str(p["path"]).endswith((".jpg", ".png")):
            out.append(f'<figure><a href="{_link(w, p["path"])}" target="_blank"><img src="{_link(w, p["path"])}" alt="{E(p["label"])}"></a><figcaption>{E(p["label"])}</figcaption></figure>')
    links = [f'<a href="{_link(w, p["path"])}" target="_blank">{E(p["label"])}</a>' for p in pics or [] if not str(p["path"]).endswith((".jpg", ".png"))]
    return (f'<div class="pics">{"".join(out)}</div>' if out else "") + (f'<div class="small">{" · ".join(links)}</div>' if links else "")


def _questions(w, qs: list, live: bool) -> str:
    """Every question once; the points about one person in one shot share a card, so that a picture is shown only once."""
    H, done = [], set()
    for q in qs:
        g = (q.get("scope") or {}).get("group")
        if not g:
            H.append(_form(w, q, live))
        elif g not in done:
            done.add(g)
            mine = [x for x in qs if (x.get("scope") or {}).get("group") == g]
            pics = list({p["path"]: p for x in mine for p in x["pictures"]}.values())
            H.append(f'<section class="card"><header><h3>{E(g)}</h3></header>{_pics(w, pics)}{"".join(_form(w, {**x, "pictures": []}, live, part=True) for x in mine)}</section>')
    return "".join(H)


def _form(w, q: dict, live: bool, part: bool = False) -> str:
    qid, k, off = E(q["id"]), q["kind"], "" if live else " disabled"
    old = (w.decisions.latest(q["id"]) or {}).get("answer")
    H = [f'<article class="{"topic" if part else "card"} question" id="q-{qid}" data-id="{qid}" data-kind="{k}"><header><h3>{E(q["title"])}</h3>{"<span class=tag>optional</span>" if q["optional"] else ""}</header><p>{E(q["text"])}</p>{_pics(w, q["pictures"])}']
    if k in ("choice", "set", "release"):
        H.append('<div class="row">' + "".join(f'<label><input type="radio" name="{qid}" value="{E(o["value"])}"{off}> {E(o["label"])}</label>' for o in q["options"]) + "</div>")
    elif k == "contact":
        a, b = q["scope"]["frames"]
        H.append(f'<div class="row"><label><input type="radio" name="{qid}" value="yes"{off}> Yes, on source frames</label><input type="number" class="a" value="{a}"{off}> – <input type="number" class="b" value="{b}"{off}>'
                 f'<label><input type="radio" name="{qid}" value="no"{off}> No</label><label><input type="radio" name="{qid}" value="unknown"{off}> Cannot be seen</label></div>')
    elif k == "align":
        H.append(f'<div class="row"><label><input type="radio" name="{qid}" value="approve"{off}> Approve</label><label><input type="radio" name="{qid}" value="reject"{off}> Reject</label><input type="text" class="reason" size="50" placeholder="what you saw (needed)"{off}></div>')
        if q["scope"].get("low"):
            H.append('<div class="row">' + "".join(f'<label><input type="checkbox" class="low" value="{E(r)}"{off}> accept the low overlap of {E(r)}</label>' for r in q["scope"]["low"]) + "</div>")
    elif k == "cast":
        was = (old or {}).get("people") or {}
        rows = []
        for t in q["tracks"]:
            e = was.get(t["track"]) or {"use": t["proposed"]}
            sel = lambda opts, v, cls: f'<select class="{cls}"{off}>' + "".join(f'<option value="{E(x)}"{" selected" if x == v else ""}>{E(y)}</option>' for x, y in opts) + "</select>"
            rows.append(f'<tr data-track="{E(t["track"])}"><td><b>{E(t["track"])}</b><br><span class="soft small">shot {E(t["shot"])}, frames {t["first"]}-{t["last"]}, seen {t["seen"]}×{"<br>" + E(t["why"]) if t.get("why") else ""}</span></td>'
                        f'<td><label><input type="checkbox" class="use"{" checked" if e.get("use") else ""}{off}> a person of the scene</label></td><td><input type="text" class="name" maxlength="80" placeholder="for example: woman in red" value="{E(e.get("name") or "")}"{off}></td>'
                        f'<td>{sel([("", "not known")] + [(r, r) for r in q["roles"]], e.get("role") or "", "role")}</td><td>{sel([(p, "not known" if p == "unknown" else p) for p in sorted(q["postures"], key=lambda p: p != "unknown")], e.get("posture") or "unknown", "posture")}</td>'
                        f'<td><input type="number" class="height" step="0.01" min="0.5" max="2.3" placeholder="1.70" value="{E(e.get("height_m") or "")}"{off}></td></tr>')
        H.append(f'<div class="wide"><table><tr><th>Box in the pictures</th><th>Is it</th><th>Name</th><th>Role (colour)</th><th>Posture</th><th>Height m, if known</th></tr>{"".join(rows)}</table></div>')
        cuts = "".join(f'<label><input type="checkbox" class="cut" value="{f}"{off}> the cut before frame {f} is wrong</label>' for f in q["cuts"]) or "<span class='soft'>The program found no cut.</span>"
        H.append(f'<div class="row">{cuts}<label>missed cuts, first frame of the new shot: <input type="text" class="more" placeholder="for example 48, 97"{off}></label><label>lens in mm, if known <input type="number" class="lens" min="8" max="400" value="{E((old or {}).get("lens_mm") or "")}"{off}></label></div>')
    H.append('<div class="msg"></div></article>')
    return "".join(H)


def _editor(w, live: bool) -> str:
    from . import envmacros as M
    from . import envpropose as EP
    from . import wfset as WS
    doc = WS.load(w)
    if not doc or not w.out("poses").get("plan"):
        return ""
    objs = doc["inventory"]["objects"]
    n = sum(o["status"] == "user_confirmed" for o in objs)
    rows = "".join(f'<tr><td>{E(q["label"])}</td><td>shot {E(q["shot"])}, source frame {q["frame"]}</td><td>{E(q["why"])}</td></tr>' for q in doc["suggestions"])
    H = [f'<h2 id="set">Furniture and room</h2><p>{len(objs)} objects, {n} confirmed by a person, version {doc["revision"]}. Everything that is not confirmed is an estimate.</p>']
    if rows:
        H.append(f'<details open><summary>{len(doc["suggestions"])} thing(s) seen in the pictures but not placed</summary><div class="wide"><table><tr><th>What</th><th>Where</th><th>Why it was not placed</th></tr>{rows}</table></div></details>')
    if not live:
        H.append("<p class='soft'>To change it: review-task.bat (or yb run --review).</p>")
        return "".join(H)
    shots = w.out("vision")["shots"]
    macros = {k: {"needs": list(v[2]), "may": {a: b for a, b in v[1].items() if isinstance(b, (int, float)) and not isinstance(b, bool)}} for k, v in M.MACROS.items()}
    H.append(f"""<div class="card"><div class="row"><label>Source frame <input type="range" id="fr" min="0" max="{w.out('analyze')['frame_count'] - 1}" value="{shots[-1]['first']}" style="width:320px"></label><b id="frn"></b><span class="soft" id="shotname"></span></div>
<div id="stage"><img id="pic" alt="source picture"><svg id="svg" preserveAspectRatio="none"></svg></div>
<div class="small soft">Lines: where the objects stand in the picture of the source. Click a line or a row to choose an object. While adding: click the two ends of the front edge, or one point at its foot.</div>
<div class="row"><b>Add</b><select id="macro">{"".join(f"<option>{E(m)}</option>" for m in M.macro_names())}</select><input type="text" id="label" placeholder="name (optional)"><span id="sizes"></span></div>
<div class="row"><label>it <select id="where"><option value="floor">stands on the floor</option><option value="edge">edge at a height above the floor (m)</option><option value="on">stands on the chosen object</option><option value="distance">is this far from the camera (m)</option></select></label><input type="number" step="0.05" id="value" value="0.75">
<button class="plain" id="pick">Pick in the picture</button><button id="add" disabled>Add it</button><span class="soft" id="picked"></span></div>
<div class="row"><b>Ready group</b><select id="tpl">{"".join(f'<option value="{E(k)}">{E(k)}: {E(t["description"])}</option>' for k, t in EP.templates().items())}</select><button class="plain" id="usetpl">Put it around the people of this shot</button></div>
<div class="msg" id="setmsg"></div>
<div class="wide"><table id="objs"></table></div>
<div class="row"><button class="plain" id="confirmshot">All objects of this shot are right</button></div></div>
<script>const MACROS={json.dumps(macros)},SHOTS={json.dumps(shots)},FRAMES={json.dumps(w.out("frames")["folder"])};</script>""")
    return "".join(H)


def build(w, *, live: bool = False, token: str = "") -> str:
    running = w.doc["status"] == "RUNNING"
    rows = w.overview(quick=running or not live)
    status = w.doc["status"]
    if live and status in ("COMPLETED", "REVIEW_REQUIRED", "BLOCKED") and any(s == "PENDING" for _, s, _ in rows) and not w.doc["questions"]:
        status = "PENDING"
    big, small = HEAD[status]
    done = sum(s in ("COMPLETED", "SKIPPED") for _, s, _ in rows)
    qs, st = w.doc["questions"], w.doc["stages"]
    t = w.timing()
    H = [f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{E(w.task_id)}</title><style>{CSS}</style></head><body><main><h1>{E(w.task_id)}</h1><div class="soft">{E(w.doc["zip"]["name"])}, started {E(w.doc["created_at"])}'
         f'{", <b>validation run in an isolated workspace, not a client delivery</b>" if w.doc.get("role") != "production" else ""}</div>',
         f'<section class="status {"BLOCKED" if status in ("BLOCKED", "FAILED") else "PASS" if status == "COMPLETED" else ""}"><b class="big">{E(big)}</b>{E(small)}<div class="facts"><span><b>{done} of {len(rows)}</b>steps done</span><span><b>{len([q for q in qs if not q["optional"]])}</b>questions for you</span>'
         f'<span><b>{t["runs_s"] / 60:.0f} min</b>computing time so far</span><span><b>{t["reused_stages"]}</b>steps kept instead of repeated</span></div></section>']
    if live:
        H.append(f'<div class="bar2"><label>Your name <input type="text" id="by" autocomplete="name"></label><button id="save"{" disabled" if not qs else ""}>Save my answers</button><button id="go">Continue</button><span class="msg" id="msg"></span></div>')
    H.append('<ol class="steps">' + "".join(f'<li class="{state}" title="{E(note)}"><i></i><span>{E(s.title)} <span class="soft small">{SAY[state]}{", " + format((st.get(s.name) or {}).get("seconds") or 0, ".0f") + " s" if state == "COMPLETED" else ""}</span></span></li>' for s, state, note in rows) + "</ol>")
    warn = [(s.title, x) for s, state, _ in rows for x in (st.get(s.name) or {}).get("warnings") or []]
    if warn:
        H.append('<section class="card"><h3>Warnings</h3><ul>' + "".join(f"<li><b>{E(a)}</b>: {E(b)}</li>" for a, b in warn) + "</ul></section>")
    for s, state, _ in rows:
        e = (st.get(s.name) or {}).get("error")
        if e and state in ("FAILED", "BLOCKED"):
            H.append(f'<section class="card"><header><span class="tag blocking">{SAY[state]}</span><h3>{E(s.title)}</h3></header><p>{E(e["message"])}</p><b>What to do</b><ul>{"".join(f"<li>{E(a)}</li>" for a in e.get("resume") or [])}</ul></section>')
    r = w.out("render")
    if r.get("side_by_side"):
        H.append(f'<h2>Source and scene</h2><video controls preload="metadata" src="{_link(w, r["side_by_side"])}"></video><div class="soft small">left the source, right the white-model scene; from the render of {E(st["render"]["finished_at"])}</div>')
    if qs:
        H.append(f"<h2>Questions ({len(qs)})</h2>" + ("" if live else "<p class='soft'>To answer: review-task.bat (or yb run --review).</p>") + _questions(w, qs, live))
    H.append(_editor(w, live))
    H.append(_results(w))
    if live:
        H.append(f'<h2>Log</h2><pre id="log">{E(chr(10).join(_tail(w)))}</pre><script>const TOKEN={json.dumps(token)};{JS}</script>')
    H.append("</main></body></html>")
    return "".join(H)


def _tail(w, n: int = 25) -> list:
    p = w.work / "run.log"
    return p.read_text(encoding="utf-8", errors="replace").splitlines()[-n:] if p.is_file() else []


def _results(w) -> str:
    H, c = [], w.out("correct")
    if c:
        H.append(f'<h2>Automatic repairs</h2><p>{c["attempts"]} tried, {c["accepted"]} kept, {c["rejected"]} dropped, {len(c["offers"])} offered to you. Serious defects {c["before"]["blocking"]} → {c["after"]["blocking"]}, points to look at {c["before"]["review"]} → {c["after"]["review"]}. Ended because {E(c["stopped"])}.</p>')
        rep = read_json(w.abs(c["report"])) if w.abs(c["report"]).is_file() else {"attempts": []}
        if rep["attempts"]:
            H.append('<div class="wide"><table><tr><th>Defect</th><th>Who, where</th><th>Result</th><th>Why</th></tr>' + "".join(f'<tr><td>{E(a["defect_type"].replace("_", " "))}</td><td>{E(a["character"])}, {E(str(a["part"]).replace("_", " "))}, source frames {a["interval"][0]}-{a["interval"][1]}</td>'
                     f'<td class="tight {"yes" if a["applied"] else ""}">{"kept" if a["applied"] else {"accepted": "offered", "needs_person": "a person decides", "rejected": "dropped", "failed": "dropped", "refused": "not possible"}[a["state"]]}</td><td>{E("; ".join(a["reasons"])[:400])}</td></tr>' for a in rep["attempts"]) + "</table></div>")
        left = [o for o in rep.get("open") or [] if o["eligibility"] in ("HUMAN", "UNSUPPORTED", "TRIAL")]
        if left:
            H.append(f'<details><summary>{len(left)} point(s) without an automatic repair</summary><ul>' + "".join(f'<li>{E(o["character"] or "scene")}, {E(str(o["body_part"]).replace("_", " "))}, source frames {o["source_interval"][0]}-{o["source_interval"][1]}: {E(o["defect_type"].replace("_", " "))} ({E(o["eligibility_reason"])})</li>' for o in left) + "</ul></details>")
    k = w.out("check")
    if k.get("page"):
        H.append(f'<p><a href="{_link(w, k["page"])}" target="_blank">Inspection with pictures of every finding</a></p>')
    q = w.out("qc")
    if q.get("official"):
        o = q["official"]
        H.append(f'<h2>Official QC</h2><p><b>{E(o.get("status"))}</b>, score {E(o.get("score"))}{", " + E(o["verdict"]) if o.get("verdict") else ""}. Our release check: <b class="{"yes" if q["ready"] else "no"}">{"ready" if q["ready"] else "not ready"}</b>.</p>')
        if q.get("warnings"):
            H.append("<p>Warnings of the official QC (it passed with them, they are not repaired):</p><ul>" + "".join(f"<li>{E(m)}</li>" for m in q["warnings"]) + "</ul>")
        if q.get("blockers"):
            H.append("<ul>" + "".join(f'<li>{E(b["id"])}: {E(b.get("detail") or "")}</li>' for b in q["blockers"]) + "</ul>")
    files = [("Video of the scene", w.out("render").get("video")), ("Blender scene", w.out("build").get("blend")), ("Package", w.out("pack").get("package")), ("Official QC report", q.get("report")), ("Candidate folder", w.out("deliver").get("candidate")), ("Released package", w.out("deliver").get("delivered"))]
    have = [(a, b) for a, b in files if b]
    if have:
        H.append('<h2>Files</h2><div class="wide"><table>' + "".join(f'<tr><th>{E(a)}</th><td class="path">{E(w.abs(b))}</td></tr>' for a, b in have) + "</table></div>")
    rows = w.decisions.load()["answers"]
    if rows:
        H.append(f'<details><summary>{len(rows)} answer(s) kept</summary><div class="wide"><table><tr><th>Question</th><th>Answer</th><th>By</th><th>When</th></tr>' + "".join(f'<tr><td>{E(a["title"])}</td><td>{E(json.dumps(a["answer"], ensure_ascii=False)[:300])}</td><td>{E(a["by"])}{" (validation run, not a person)" if a["source"] != "person" else ""}</td><td class="tight">{E(a["at"])}</td></tr>' for a in rows) + "</table></div></details>")
    t = w.timing()
    if t["by_stage_s"]:
        H.append(f'<details><summary>Time</summary><p>{E(", ".join(f"{k} {v:.0f} s" for k, v in t["by_kind_s"].items()))}</p></details>')
    return "".join(H)


def write(w) -> Path:
    p = w.folder / "review" / "index.html"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".index.{os.getpid()}.tmp")
    tmp.write_text(build(w), encoding="utf-8", newline="\n")
    os.replace(tmp, p)
    return p


JS = r"""
const $=s=>document.querySelector(s),$$=(s,e=document)=>[...e.querySelectorAll(s)],by=$('#by');
try{by.value=localStorage.getItem('yb-name')||''}catch(e){}
by.addEventListener('input',()=>{try{localStorage.setItem('yb-name',by.value)}catch(e){}});
async function api(path,body){const r=await fetch('/api/'+path,{method:'POST',headers:{'Content-Type':'application/json','X-YB-Token':TOKEN},body:JSON.stringify(body||{})});const d=await r.json();if(!r.ok)throw new Error(d.error||r.status);return d}
function say(el,text,bad){el.textContent=text;el.classList.toggle('bad',!!bad)}
function answer(c){const k=c.dataset.kind,v=(c.querySelector('input[type=radio]:checked')||{}).value,num=s=>{const x=c.querySelector(s).value;return x===''?null:+x};
 if(k==='cast'){const people={};for(const r of $$('tr[data-track]',c)){const f=s=>r.querySelector(s).value.trim();const use=r.querySelector('.use').checked;people[r.dataset.track]=use?{use,name:f('.name'),role:f('.role')||null,posture:f('.posture'),height_m:f('.height')?+f('.height'):null}:{use,name:f('.name')}}
  const more=c.querySelector('.more').value.split(/[ ,;]+/).filter(Boolean).map(Number);return{people,wrong_cuts:$$('.cut:checked',c).map(e=>+e.value),missing_cuts:more,lens_mm:num('.lens')}}
 if(!v)return undefined;
 if(k==='contact')return v==='yes'?{touch:'yes',frames:[num('.a'),num('.b')]}:{touch:v};
 if(k==='align')return{decision:v,reason:c.querySelector('.reason').value,accept_low:$$('.low:checked',c).map(e=>e.value)};
 return v}
$('#log').scrollTop=1e9;const touched=new Set();$$('.question').forEach(c=>c.addEventListener('input',()=>touched.add(c)));
$('#save').onclick=async()=>{let n=0,bad=0;for(const c of $$('.question')){const v=answer(c),m=c.querySelector('.msg');if(v===undefined||(c.dataset.kind==='cast'&&!touched.has(c)&&!confirm('Keep the proposed list of people as it is?')))continue;
  try{await api('answer',{id:c.dataset.id,value:v,by:by.value});say(m,'Kept.');n++;c.style.opacity=.6}catch(e){say(m,e.message,1);bad++}}
 say($('#msg'),n+' answer(s) kept'+(bad?', '+bad+' not (see the question)':'')+(n&&!bad?'. Press Continue when nothing is left.':''),bad)};
$('#go').onclick=async()=>{try{await api('continue');say($('#msg'),'Working…');watch()}catch(e){say($('#msg'),e.message,1)}};
let timer;async function watch(){clearTimeout(timer);try{const s=await(await fetch('/api/state')).json();$('#log').textContent=s.log.join('\n');$('#log').scrollTop=1e9;if(s.running){say($('#msg'),'Working: '+(s.step||'…'));$('#go').disabled=true;timer=setTimeout(watch,2500)}else if($('#go').disabled||timer){location.reload()}}catch(e){timer=setTimeout(watch,4000)}}
fetch('/api/state').then(r=>r.json()).then(s=>{if(s.running){$('#go').disabled=true;watch()}});
if($('#stage')){
 let picks=[],picking=false,chosen=null,data=null;const fr=$('#fr'),svg=$('#svg'),pad=n=>String(n).padStart(6,'0'),msg=$('#setmsg');
 const shot=()=>SHOTS.find(s=>+fr.value>=s.first&&+fr.value<=s.last)||SHOTS[0];
 function sizes(){const m=MACROS[$('#macro').value];$('#sizes').innerHTML=m.needs.map(k=>`<label>${k.replaceAll('_',' ')} <input type="number" step="0.01" data-k="${k}" placeholder="${k==='width'?'from the edge':'m'}"></label>`).join(' ')}
 $('#macro').onchange=sizes;sizes();
 function draw(){if(!data)return;svg.setAttribute('viewBox',`0 0 ${data.size[0]} ${data.size[1]}`);let h='';for(const[id,o]of Object.entries(data.objects)){const c=id===chosen?'#ff3b30':o.status==='user_confirmed'?'#27c46b':'#ffd23f';for(const l of o.lines)h+=`<line x1="${l[0]}" y1="${l[1]}" x2="${l[2]}" y2="${l[3]}" stroke="${c}" data-id="${id}"/>`}
  for(const p of picks)h+=`<circle cx="${p[0]}" cy="${p[1]}" r="${data.size[0]/160}" fill="#0ff"/>`;svg.innerHTML=h;
  $('#objs').innerHTML='<tr><th>Object</th><th>State</th><th>Size (m)</th><th>Move by (m): right, away, up; turn by</th><th></th></tr>'+Object.entries(data.objects).map(([id,o])=>`<tr data-id="${id}" ${id===chosen?'style="outline:2px solid #ff3b30"':''}><td><b>${esc(o.label||id)}</b><br><span class="soft small">${id}; ${esc(o.evidence)}${o.assumptions.length?'; assumed: '+esc(o.assumptions.join('; ')):''}</span></td><td>${o.status==='user_confirmed'?'confirmed':'estimate'}</td><td>${MACROS[o.macro].needs.filter(k=>typeof o.params[k]==='number').map(k=>`<label class="small">${k.replaceAll('_',' ')} <input type="number" step="0.01" class="p" data-k="${k}" value="${o.params[k].toFixed(3)}"></label>`).join(' ')}</td><td class="tight"><input type="number" step="0.05" class="m" value="0"><input type="number" step="0.05" class="m" value="0"><input type="number" step="0.05" class="m" value="0"> <input type="number" step="5" class="t" value="0">°</td><td class="tight"><button class="plain b-up">Change</button> <button class="plain b-ok">Right</button> <button class="plain b-rm">Remove</button></td></tr>`).join('')}
 const esc=t=>{const d=document.createElement('i');d.textContent=t;return d.innerHTML};
 async function load(){$('#frn').textContent=fr.value;const s=shot();$('#shotname').textContent='shot '+s.id;$('#pic').src='/'+FRAMES+'/frame_'+pad(fr.value)+'.jpg';try{data=await(await fetch('/api/outlines?frame='+fr.value)).json();if(data.error)throw new Error(data.error);draw()}catch(e){say(msg,e.message,1)}}
 async function op(o){try{const d=await api('set',{op:o,by:by.value});say(msg,'Kept: '+d.what+'. Press Continue to build with it.');picks=[];picking=false;$('#add').disabled=true;$('#picked').textContent='';await load()}catch(e){say(msg,e.message,1)}}
 let wait;fr.oninput=()=>{picks=[];$('#frn').textContent=fr.value;clearTimeout(wait);wait=setTimeout(load,120)};
 $('#pick').onclick=()=>{picks=[];picking=true;$('#picked').textContent='click in the picture';draw()};
 svg.onclick=e=>{const r=svg.getBoundingClientRect(),p=[+((e.clientX-r.left)/r.width*data.size[0]).toFixed(1),+((e.clientY-r.top)/r.height*data.size[1]).toFixed(1)];if(picking&&picks.length<2){picks.push(p);$('#add').disabled=false;$('#picked').textContent=picks.length===1?'one point: this is its foot. A second click makes the front edge.':'front edge picked';draw()}else if(e.target.dataset&&e.target.dataset.id){chosen=e.target.dataset.id;draw()}};
 $('#add').onclick=()=>{const w=$('#where').value,v=+$('#value').value,params={};$$('#sizes input').forEach(i=>{if(i.value)params[i.dataset.k]=+i.value});const o={op:'add',shot:shot().id,macro:$('#macro').value,label:$('#label').value,frame:+fr.value,params};
  if(picks.length===2){picks.sort((a,b)=>a[0]-b[0]);o.left=picks[0];o.right=picks[1]}else o.at=picks[0];if(w==='edge')o.height=v;if(w==='distance')o.distance=v;if(w==='on'){if(!chosen)return say(msg,'Choose the object it stands on first.',1);o.on=chosen}op(o)};
 $('#usetpl').onclick=()=>op({op:'template',name:$('#tpl').value,shot:shot().id});$('#confirmshot').onclick=()=>op({op:'confirm',ids:Object.keys(data.objects)});
 $('#objs').onclick=e=>{const r=e.target.closest('tr[data-id]');if(!r)return;const id=r.dataset.id;if(e.target.matches('.b-ok'))return op({op:'confirm',ids:[id]});if(e.target.matches('.b-rm'))return op({op:'remove',id});
  if(e.target.matches('.b-up')){const o={op:'update',id},params={};$$('.p',r).forEach(i=>{if((+i.value).toFixed(3)!==data.objects[id].params[i.dataset.k].toFixed(3))params[i.dataset.k]=+i.value});if(Object.keys(params).length)o.params=params;const m=$$('.m',r).map(i=>+i.value);if(m.some(v=>v))o.move=m;if(+r.querySelector('.t').value)o.turn=+r.querySelector('.t').value;return op(o)}
  if(!e.target.matches('input')){chosen=id;draw()}};
 load()}
"""
