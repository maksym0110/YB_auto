"""(v1.0 MVP) `yb run` and `yb set`: the command line of the workflow (workflow.py). Stdlib only."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import isolation as ISO
from . import workflow as WF
from .errors import ValidationError
from .fsutil import read_json, sha256_file


def add_parsers(sub) -> None:
    s = sub.add_parser("run", help="(v1.0) the whole workflow of one task ZIP: analyse, solve, build, render, check, pack, official QC; stops where a person is needed and goes on with --resume")
    s.add_argument("zip", nargs="?", help="task ZIP (default: the only new ZIP in the input folder)")
    g = s.add_mutually_exclusive_group()
    g.add_argument("--resume", action="store_true", help="go on with the task that was worked on last (or --task)")
    g.add_argument("--status", action="store_true", help="show every step and what is open; changes nothing")
    g.add_argument("--review", action="store_true", help="open the page of the task in the browser: answer questions, edit the furniture, go on")
    g.add_argument("--answer", action="append", metavar="ID=VALUE", help="answer a question here instead (repeatable). contact: yes:FIRST-LAST | no | unknown; cast: T001=NAME[/ROLE[/POSTURE]],T002=-; or JSON")
    g.add_argument("--answers", metavar="FILE", help="answers from a JSON file {question id: value}")
    g.add_argument("--reopen", metavar="STEP", help="do this step again with the next --resume (cast: be asked again)")
    s.add_argument("--task", help="which task, when it is not the one worked on last")
    s.add_argument("--task-id", help="task ID, when it cannot be read from the ZIP")
    s.add_argument("--by", help="your name (needed for answers)")
    s.add_argument("--note", help="a remark kept with the answer")
    s.add_argument("--until", metavar="STEP", help="stop after this step")
    s.add_argument("--no-browser", action="store_true", help="--review: do not open a browser, only print the address")
    s.add_argument("--json", action="store_true")
    s = sub.add_parser("set", help="(v1.0) furniture of the task in `yb run`: show, add, change, remove, confirm, use a template")
    s.add_argument("--task")
    s.add_argument("--by", help="your name (needed for changes)")
    s.add_argument("--json", action="store_true")
    ss = s.add_subparsers(dest="set_cmd", required=True, metavar="ACTION")
    ss.add_parser("list", help="objects, sizes, and things that were seen but not placed")
    ss.add_parser("macros", help="kinds of furniture and their sizes")
    ss.add_parser("templates", help="ready groups of furniture")
    x = ss.add_parser("add", help="add an object at a place picked in a picture of the source")
    x.add_argument("macro")
    x.add_argument("--shot", required=True)
    x.add_argument("--frame", type=int, required=True, help="source frame of the picture")
    x.add_argument("--at", help="X,Y pixel of the foot of the object")
    x.add_argument("--left", help="X,Y pixel of the left end of its front edge")
    x.add_argument("--right", help="X,Y pixel of the right end of its front edge")
    x.add_argument("--height", type=float, help="the picked edge is this high above the floor (m)")
    x.add_argument("--distance", type=float, help="distance from the camera (m), when it does not stand on the floor")
    x.add_argument("--on", metavar="ID", help="it stands on this object")
    x.add_argument("--turn", type=float)
    x.add_argument("--label")
    x.add_argument("--param", action="append", default=[], metavar="NAME=VALUE", help="size in metres (repeatable)")
    x = ss.add_parser("change", help="size, place or direction of an object")
    x.add_argument("id")
    x.add_argument("--param", action="append", default=[], metavar="NAME=VALUE")
    x.add_argument("--move", metavar="RIGHT,AWAY,UP", help="metres, seen from the camera")
    x.add_argument("--turn", type=float, help="degrees")
    x.add_argument("--label")
    x = ss.add_parser("remove")
    x.add_argument("id")
    x = ss.add_parser("confirm", help="these objects are right")
    x.add_argument("ids", nargs="+", metavar="ID|all")
    x = ss.add_parser("template")
    x.add_argument("name")
    x.add_argument("--shot", required=True)
    x = ss.add_parser("import", help="use an inventory file (yb.environment-inventory/1) instead")
    x.add_argument("file")
    x = ss.add_parser("export", help="write the inventory to a new file")
    x.add_argument("file")


def _pair(text, name):
    try:
        v = [float(q) for q in text.split(",")]
    except (ValueError, AttributeError):
        v = []
    if len(v) < 2:
        raise ValidationError(f"{name}: numbers separated by commas are expected, got {text!r}", code="invalid_args")
    return v


def _params(rows) -> dict:
    out = {}
    for r in rows:
        k, eq, v = r.partition("=")
        if not eq:
            raise ValidationError(f"--param {r}: expected NAME=VALUE", code="invalid_args")
        try:
            out[k.strip()] = json.loads(v)
        except ValueError:
            raise ValidationError(f"--param {r}: {v!r} is not a number", code="invalid_args") from None
    return out


def parse_answer(q: dict, text: str):
    """The short forms of the command line; anything starting with { is JSON."""
    text = text.strip()
    if text.startswith("{"):
        try:
            return json.loads(text)
        except ValueError as e:
            raise ValidationError(f"{q['id']}: not valid JSON: {e}", code="invalid_answer") from None
    if q["kind"] == "contact":
        a, _, b = text.partition(":")
        if a == "yes" and b:
            try:
                x, y = (int(v) for v in b.split("-"))
            except ValueError:
                raise ValidationError(f"{q['id']}: yes:FIRST-LAST in source frames", code="invalid_answer") from None
            return {"touch": "yes", "frames": [x, y]}
        return {"touch": a}
    if q["kind"] == "align":
        a, _, b = text.partition(":")
        return {"decision": a, "reason": b, "accept_low": q["scope"].get("low") or [] if a == "approve" else []}
    if q["kind"] == "cast":
        people = {}
        for part in text.split(","):
            t, eq, v = part.partition("=")
            name, *more = v.split("/")
            if not eq:
                raise ValidationError("cast: T001=NAME[/ROLE[/POSTURE]],T002=-", code="invalid_answer")
            people[t.strip()] = {"use": False} if v.strip() == "-" else {"use": True, "name": name.strip(), **({"role": more[0].strip()} if more and more[0].strip() else {}), **({"posture": more[1].strip()} if len(more) > 1 and more[1].strip() else {})}
        return {"people": people}
    return text


def source_of(cfg) -> str:
    """Answers in an isolated workspace never count as a person's."""
    return "validation" if cfg.isolation.role in ISO.ISOLATED else "person"


def new_zips(cfg) -> list:
    """ZIPs in the input folder that have no workspace yet."""
    folder = WF._dir(cfg, "input_dir")
    known = {read_json(p / "workflow" / "workflow.json")["zip"]["sha256"] for p in WF.workspaces(cfg)}
    return [p for p in sorted(folder.glob("*.zip")) if sha256_file(p) not in known] if folder.is_dir() else []


def finish(w, status: str, js: bool = False) -> int:
    if js:
        print(json.dumps(document(w), ensure_ascii=False, indent=1))
    else:
        print()
        print("\n".join(WF.status_text(w)))
        if status == "REVIEW_REQUIRED":
            print("Next: yb run --review (or review-task.bat)")
        elif status == "FAILED":
            print("Next: resolve the cause above, then yb run --resume (or resume-task.bat)")
    return WF.EXIT.get(status, 0)


def document(w) -> dict:
    return {"task_id": w.task_id, "folder": str(w.folder), "status": w.doc["status"], "stages": [{"name": s.name, "title": s.title, "state": state, "note": note, "seconds": (w.doc["stages"].get(s.name) or {}).get("seconds")} for s, state, note in w.overview()],
            "questions": w.doc["questions"], "timing": w.timing()}


def cmd_run(cfg, ns) -> int:
    echo = (lambda m: print(m, file=sys.stderr, flush=True)) if ns.json else lambda m: print(m, flush=True)
    WF.check_folders(cfg)
    if ns.zip and (ns.resume or ns.status or ns.review or ns.answer or ns.answers or ns.reopen):
        raise ValidationError("Give a ZIP to start a task, or one of --resume, --status, --review, --answer, --reopen for a started one", code="invalid_args")
    if not (ns.resume or ns.status or ns.review or ns.answer or ns.answers or ns.reopen):
        path = ns.zip
        if not path:
            found = new_zips(cfg)
            if len(found) != 1:
                where = WF._dir(cfg, "input_dir")
                raise ValidationError(f"No new task ZIP in {where}. Put one there, or name it: yb run TASK.zip. A task that is started already goes on with resume-task.bat (yb run --resume)" if not found else f"{len(found)} new ZIPs in {where}: {', '.join(p.name for p in found)}. Name one: yb run FILE", code="which_zip")
            path = found[0]
        w = WF.Workflow.create(cfg, path, echo=echo, task_id=ns.task_id)
        echo(f"Task {w.task_id}: {w.folder}")
        return finish(w, w.run(until=ns.until), ns.json)
    w = WF.Workflow.find(cfg, ns.task, echo=echo)
    if ns.status:
        if ns.json:
            print(json.dumps(document(w), ensure_ascii=False, indent=1))
        else:
            print("\n".join(WF.status_text(w)))
        return 0
    if ns.review:
        from . import wfserve
        return wfserve.serve(w, port=cfg.workflow.review_port, browser=not ns.no_browser)
    if ns.reopen:
        w.reopen(ns.reopen)
        print(f"{ns.reopen} is done again with: yb run --resume")
        return 0
    if ns.answer or ns.answers:
        given = {}
        if ns.answers:
            given = read_json(Path(ns.answers))
        for a in ns.answer or []:
            k, eq, v = a.partition("=")
            if not eq:
                raise ValidationError(f"--answer {a}: expected ID=VALUE", code="invalid_args")
            given[k.strip()] = v
        open_ = {q["id"]: q for q in w.doc["questions"]}
        for k, v in given.items():
            w.answer(k, parse_answer(open_[k], v) if isinstance(v, str) and k in open_ else v, ns.by, note=ns.note, source=source_of(cfg))
        left = [q["id"] for q in w.doc["questions"] if not q["optional"]]
        print(f"{len(given)} answer(s) kept. " + (f"Still open: {', '.join(left)}" if left else "Nothing is open; go on with: yb run --resume"))
        return 0
    return finish(w, w.run(until=ns.until), ns.json)


def cmd_set(cfg, ns) -> int:
    from . import envmacros as M
    from . import envpropose as EP
    from . import wfset as WS
    WF.check_folders(cfg)
    if ns.set_cmd == "macros":
        for n in M.macro_names():
            f = M.MACROS[n]
            print(f"{n:18s} needs {', '.join(f[2])}" + (f"; may set {', '.join(f[1])}" if f[1] else ""))
        return 0
    if ns.set_cmd == "templates":
        for n, t in EP.templates().items():
            print(f"{n:18s} {t['description']}")
        return 0
    w = WF.Workflow.find(cfg, ns.task)
    doc = WS.load(w)
    if ns.set_cmd == "export" and doc:
        from .fsutil import write_json_new
        print(f"Written: {write_json_new(Path(ns.file).resolve(), doc['inventory'])}")
        return 0
    if ns.set_cmd != "list":
        c = ns.set_cmd
        num = lambda t, n: _pair(t, n) if t else None
        op = {"add": lambda: {"op": "add", "macro": ns.macro, "shot": ns.shot, "frame": ns.frame, "at": num(ns.at, "--at"), "left": num(ns.left, "--left"), "right": num(ns.right, "--right"), "height": ns.height, "distance": ns.distance, "on": ns.on, "turn": ns.turn,
                              "label": ns.label, "params": _params(ns.param)},
              "change": lambda: {"op": "update", "id": ns.id, "params": _params(ns.param), "move": num(ns.move, "--move"), "turn": ns.turn, "label": ns.label}, "remove": lambda: {"op": "remove", "id": ns.id},
              "confirm": lambda: {"op": "confirm", "ids": "all" if ns.ids == ["all"] else ns.ids}, "template": lambda: {"op": "template", "name": ns.name, "shot": ns.shot}, "import": lambda: {"op": "import", "inventory": read_json(Path(ns.file))}}[c]()
        doc = WS.change(w, op, ns.by or "")
        w.dashboard()
        print(f"Set version {doc['revision']} kept: {doc['log'][-1]['what']}. Build with it: yb run --resume")
    if doc is None:
        print("There is no set yet; run: yb run --resume")
        return 0
    if ns.json:
        print(json.dumps(doc, ensure_ascii=False, indent=1))
        return 0
    if ns.set_cmd == "list":
        from . import envinventory as EI
        for r in EI.place(doc["inventory"], WS.vplan(w))["objects"]:
            size = ", ".join(f"{k} {v:.2f}" for k, v in r["params"].items() if k in M.MACROS[r["macro"]][2] and isinstance(v, (int, float)))
            print(f"{r['id']:22s} shot {r['shot']}  {r['label'] or r['macro']:22s} {'confirmed' if r['status'] == 'user_confirmed' else 'estimate':10s} at {', '.join(f'{v:.2f}' for v in r['origin'])} m; {size}")
        for q in doc["suggestions"]:
            print(f"{'(not placed)':22s} shot {q['shot']}  {q['label']:22s} source frame {q['frame']}, box {', '.join(f'{v:.0f}' for v in q['box'])}: {q['why']}")
    return 0
