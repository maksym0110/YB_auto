"""(v1.0 MVP) `yb run`: one resumable workflow from a company task ZIP to a checked package. Stdlib only.

The controller holds no knowledge about pictures, poses or Blender. It runs the stages of wfstages.py in order and keeps one file per task,
`<workspaces_dir>/<task>/workflow/workflow.json`, written after every change:

    stage state   PENDING | RUNNING | COMPLETED | REVIEW_REQUIRED | FAILED | BLOCKED | SKIPPED
    inputs        a digest per dependency: the `key` of every stage it needs (what that stage produced, by content), its settings, the code
                  it runs, and the answers of a person it uses
    outputs       what it produced, with its own `key`

A stage is run again only when one of its inputs changed or its output is gone. A stage whose output has the same content as before (`key`) leaves
everything after it valid. So a changed render option does not solve poses again, and a changed table does not read the video again.

Every task has its own workspace: a derived configuration with its own task store, so a new ZIP never meets the task of another workspace, and the
folders of the older manual route (tasks\\, upload\\) are not written.

Questions for a person are kept in `workflow/decisions.json` together with a digest of the evidence they were asked about. The same question on the
same evidence is never asked twice; new evidence asks again. An answer needs a name. Nothing here answers for a person."""
from __future__ import annotations

import contextlib
import json
import os
import re
import time
import traceback
from dataclasses import dataclass, field, fields
from pathlib import Path

from .config import SECTIONS, Config, load_config, resolve_path
from .taskid import detect_task_id
from .errors import LockError, PipelineError, StateError, ValidationError
from .findinggroups import digest
from .reconschema import POSTURES
from .fsutil import read_json, sha256_file, stamp, unique_child, utc_now, write_json_atomic, write_json_new
from .ziputil import inspect_zip

SCHEMA = "yb.workflow/1"
DECISIONS = "yb.workflow-decisions/1"
STATES = ("PENDING", "RUNNING", "COMPLETED", "REVIEW_REQUIRED", "FAILED", "BLOCKED", "SKIPPED")
DONE = ("COMPLETED", "SKIPPED")
EXIT = {"COMPLETED": 0, "FAILED": 1, "REVIEW_REQUIRED": 3, "BLOCKED": 4}
PATHLIKE = {"tools": ("ffmpeg", "ffprobe", "blender", "kit_python", "qc_python"), "qc": ("vision_weights",), "build": ("base_model_spec", "appearance_profile"),
            "vision": ("python", "python_gpu", "detector_weights", "pose_weights"), "benchmark": ("reference_context",), "kit": ("pycache_prefix",),
            "workflow": ("input_dir", "workspaces_dir", "delivery_dir")}


class ReviewRequired(Exception):
    """A stage needs answers. `questions` are question documents (see `question`)."""

    def __init__(self, questions: list):
        super().__init__(f"{len(questions)} question(s)")
        self.questions = questions


class Blocked(Exception):
    """A stage must not go on; `actions` tell a person what is needed."""

    def __init__(self, reason: str, actions: list | None = None, outputs: dict | None = None):
        super().__init__(reason)
        self.actions, self.outputs = actions or [], outputs


class Skip(Exception):
    pass


@dataclass(frozen=True)
class Stage:
    name: str
    title: str
    run: object                                     # run(W) -> outputs (a dict with `key`)
    needs: tuple = ()
    config: object = None                           # config(W) -> the settings this stage depends on
    code: tuple = ()                                # module files of yb_pipeline this stage's result depends on
    answers: object = None                          # answers(W) -> the answers it uses
    valid: object = None                            # valid(W, outputs) -> None or why the output is no longer there
    kind: str = "cpu"                               # cpu | gpu | render | pack | qc | person: how its time is counted


# ---------------------------------------------------------------- the workspace of one task

def _dir(cfg: Config, name: str) -> Path:
    return resolve_path(cfg.base_dir, getattr(cfg.workflow, name))


def workspaces(cfg: Config) -> list:
    root = _dir(cfg, "workspaces_dir")
    return sorted((p for p in root.iterdir() if (p / "workflow" / "workflow.json").is_file()), key=lambda p: (p / "workflow" / "workflow.json").stat().st_mtime) if root.is_dir() else []


def check_folders(cfg: Config) -> None:
    """An isolated configuration must not use the workflow folders of the production configuration either."""
    from . import isolation as ISO
    if cfg.isolation.role not in ISO.ISOLATED:
        return
    prod = ISO.production_config()
    if prod is None:
        return
    keep = {**ISO.protected_roots(prod), **{k: ISO._r(_dir(prod, k)) for k in ("workspaces_dir", "delivery_dir")}}
    for k in ("workspaces_dir", "delivery_dir"):
        for name, root in keep.items():
            if ISO._touch(ISO._r(_dir(cfg, k)), root):
                raise ISO.IsolationError(f"[workflow] {k} of the {cfg.isolation.role} configuration touches the production folder {name} ({root}). Nothing was run.")


def derived_config(cfg: Config, folder: Path, task_id: str) -> dict:
    """The settings of `cfg` with absolute paths and the folders of this task's workspace; valid input of Config.from_dict."""
    p = cfg.paths
    out = {"paths": {"workspace": p.workspace, "tasks_dir": folder / "tasks", "archive_dir": folder / "archive", "packing_kit": p.packing_kit, "staging_dir": folder / "staging",
                     "output_dir": _dir(cfg, "delivery_dir") / task_id, "log_dir": folder / "logs", "character_model": p.character_model, "kit_archive": p.kit_archive}}
    out["paths"] = {k: Path(v).as_posix() for k, v in out["paths"].items() if v}
    for name, cls in SECTIONS.items():
        sec = getattr(cfg, name)
        d = {}
        for f in fields(cls):
            v = getattr(sec, f.name)
            if f.name in PATHLIKE.get(name, ()) and v:
                v = resolve_path(cfg.base_dir, v).as_posix()
            d[f.name] = list(v) if isinstance(v, tuple) else v
        out[name] = d
    return out


def to_toml(data: dict) -> str:
    val = lambda v: "true" if v is True else "false" if v is False else json.dumps(v, ensure_ascii=False)
    rows = ["# Written by `yb run` from the main configuration; replaced at every start. For single commands on this task:", "#   yb --config <this file> COMMAND", ""]
    for name, sec in data.items():
        rows += [f"[{name}]"] + [f"{k} = {val(v)}" for k, v in sec.items()] + [""]
    return "\n".join(rows)


def code_sha(names) -> str:
    here = Path(__file__).resolve().parent
    files = sorted(f for n in names for f in ([here / f"{n}.py"] if (here / f"{n}.py").is_file() else sorted((here / n).glob("*.py"))))
    return digest([(f.name, sha256_file(f)) for f in files])


# ---------------------------------------------------------------- questions and answers

def question(qid: str, title: str, text: str, *, kind: str, evidence, stage: str, options=None, scope=None, pictures=None, optional=False, **more) -> dict:
    """kind: cast | choice | set | contact | align | release. `evidence` is what the answer rests on; only its digest is kept."""
    return {"id": qid, "title": title, "text": text, "kind": kind, "stage": stage, "evidence": digest(evidence), "options": options or [], "scope": scope or {}, "pictures": pictures or [], "optional": optional, **more}


class Decisions:
    def __init__(self, path: Path, task_id: str):
        self.path, self.task_id = path, task_id

    def load(self) -> dict:
        return read_json(self.path) if self.path.is_file() else {"schema": DECISIONS, "task_id": self.task_id, "answers": []}

    def get(self, q: dict) -> dict | None:
        """The newest answer to this question on exactly this evidence."""
        return next((a for a in reversed(self.load()["answers"]) if a["question"] == q["id"] and a["evidence"] == q["evidence"]), None)

    def latest(self, qid: str) -> dict | None:
        """The newest answer to this question whatever the evidence was (to fill in a form again, never to decide)."""
        return next((a for a in reversed(self.load()["answers"]) if a["question"] == qid), None)

    def put(self, q: dict, value, by: str, note: str | None = None, source: str = "person") -> dict:
        if not isinstance(by, str) or not by.strip():
            raise ValidationError("An answer needs your name (the field at the top of the page, or --by NAME)", code="name_required")
        if source not in ("person", "validation"):
            raise ValidationError("source must be person or validation")
        check_answer(q, value)
        d = self.load()
        row = {"question": q["id"], "title": q["title"], "evidence": q["evidence"], "scope": q["scope"], "answer": value, "by": by.strip(), "source": source, "note": note or None, "at": utc_now(), "asked_at": q.get("asked_at")}
        d["answers"].append(row)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(self.path, d)
        return row


def check_answer(q: dict, value) -> None:
    """The form of an answer; what it means is checked by the stage that uses it."""
    bad = lambda why: ValidationError(f"{q['id']}: {why}", code="invalid_answer")
    k = q["kind"]
    if k in ("choice", "set", "release"):
        names = [o["value"] for o in q["options"]]
        if value not in names:
            raise bad(f"answer one of {names}")
    elif k == "contact":
        if not isinstance(value, dict) or value.get("touch") not in ("yes", "no", "unknown"):
            raise bad('answer {"touch": "yes" | "no" | "unknown", "frames": [first, last]}')
        if value["touch"] == "yes":
            f, (a, b) = value.get("frames"), q["scope"]["shot_frames"]
            if not (isinstance(f, list) and len(f) == 2 and all(type(v) is int for v in f) and a <= f[0] <= f[1] <= b):
                raise bad(f"`frames` must be [first, last] inside source frames {a}-{b}")
    elif k == "align":
        if not isinstance(value, dict) or value.get("decision") not in ("approve", "reject") or not str(value.get("reason") or "").strip() or not isinstance(value.get("accept_low", []), list):
            raise bad('answer {"decision": "approve" | "reject", "reason": TEXT, "accept_low": [character, ...]}')
    elif k == "cast":
        people = value.get("people") if isinstance(value, dict) else None
        if not isinstance(people, dict) or set(people) != {t["track"] for t in q["tracks"]}:
            raise bad("every track needs an entry in `people`")
        used = {}
        for t, e in people.items():
            if not isinstance(e, dict) or type(e.get("use")) is not bool:
                raise bad(f'{t}: {{"use": true | false, "name": TEXT}}')
            if e["use"]:
                name = str(e.get("name") or "").strip()
                if not name or len(name) > 80:
                    raise bad(f"{t}: a person needs a short name")
                if e.get("posture", "unknown") not in POSTURES:
                    raise bad(f"{t}: posture must be one of {POSTURES}")
                if e.get("role"):
                    if e["role"] not in q["roles"]:
                        raise bad(f"{t}: role must be one of {q['roles']}")
                    if used.setdefault(e["role"], t) != t:
                        raise bad(f"two people have the role {e['role']}")
                h = e.get("height_m")
                if h is not None and not (isinstance(h, (int, float)) and not isinstance(h, bool) and 0.5 <= h <= 2.3):
                    raise bad(f"{t}: height_m must be between 0.5 and 2.3")
        if not any(e["use"] for e in people.values()):
            raise bad("at least one track must be a person of the scene")
        for key in ("wrong_cuts", "missing_cuts"):
            if not all(type(f) is int and f > 0 for f in value.get(key) or []):
                raise bad(f"{key}: a list of source frames")
        lens = value.get("lens_mm")
        if lens is not None and not (isinstance(lens, (int, float)) and not isinstance(lens, bool) and 8 <= lens <= 400):
            raise bad("lens_mm must be between 8 and 400, or left out")
    else:
        raise bad(f"unknown kind of question {k!r}")


# ---------------------------------------------------------------- the controller

@contextlib.contextmanager
def exclusive(path: Path, *, wait_s: float = 0.0, what: str = "", log=None):
    """A lock the operating system gives back when the process ends."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fh, t0, told = open(path, "a+b"), time.time(), False
    try:
        while True:
            try:
                if os.name == "nt":
                    import msvcrt
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.time() - t0 >= wait_s:
                    raise LockError(what or f"{path} is in use by another run") from None
                if log and not told:
                    log(f"waiting: {what}")
                    told = True
                time.sleep(2)
        yield
    finally:
        with contextlib.suppress(OSError):
            if os.name == "nt":
                import msvcrt
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        fh.close()


@dataclass
class Workflow:
    base: Config
    folder: Path
    doc: dict
    stages: tuple
    pipeline_class: object = None                   # tests put their own in
    echo: object = None
    _pipe: object = field(default=None, repr=False)

    # ---- opening

    @classmethod
    def create(cls, cfg: Config, zip_path, *, stages=None, echo=None, task_id: str | None = None, pipeline_class=None) -> "Workflow":
        """The workflow of a ZIP: a new workspace, or the existing one when this very ZIP was started before."""
        from . import isolation as ISO
        from . import wfstages
        ISO.enforce(cfg)
        check_folders(cfg)
        zip_path = Path(zip_path).expanduser().resolve()
        if not zip_path.is_file():
            raise ValidationError(f"Task ZIP not found: {zip_path}")
        report = inspect_zip(zip_path, max_entries=cfg.zip.max_entries, max_total_bytes=cfg.zip.max_total_bytes, max_ratio=cfg.zip.max_ratio)
        tid = detect_task_id(zip_path, report, pattern=cfg.task.id_pattern, explicit=task_id).task_id
        folder = _dir(cfg, "workspaces_dir") / tid
        path = folder / "workflow" / "workflow.json"
        if path.is_file():
            old = read_json(path)
            if old["zip"]["sha256"] != report.sha256:
                raise StateError(f"Task {tid} was started from another ZIP (SHA-256 {old['zip']['sha256'][:12]}, this one {report.sha256[:12]}). Its workspace {folder} is kept as it is. "
                                 f"Move that folder away (for example to YB_Archive) to start this ZIP from the beginning.", code="other_zip")
            return cls.open(cfg, folder, stages=stages, echo=echo, pipeline_class=pipeline_class)
        if folder.exists() and any(folder.iterdir()):
            raise StateError(f"{folder} exists but holds no workflow; nothing was changed")
        doc = {"schema": SCHEMA, "task_id": tid, "zip": {"path": str(zip_path), "name": zip_path.name, "sha256": report.sha256, "size": report.size}, "explicit_task_id": task_id,
               "created_at": utc_now(), "updated_at": utc_now(), "role": cfg.isolation.role, "status": "PENDING", "stages": {}, "questions": [], "runs": []}
        (folder / "workflow").mkdir(parents=True)
        write_json_new(path, doc)
        return cls(cfg, folder, doc, stages or wfstages.STAGES, pipeline_class, echo)

    @classmethod
    def open(cls, cfg: Config, folder: Path, *, stages=None, echo=None, pipeline_class=None) -> "Workflow":
        from . import wfstages
        doc = read_json(Path(folder) / "workflow" / "workflow.json")
        if doc.get("schema") != SCHEMA:
            raise StateError(f"{folder}: unknown workflow schema {doc.get('schema')!r}")
        return cls(cfg, Path(folder), doc, stages or wfstages.STAGES, pipeline_class, echo)

    @classmethod
    def find(cls, cfg: Config, task: str | None = None, **kw) -> "Workflow":
        """The workflow of `task`, or the one that was worked on last."""
        every = workspaces(cfg)
        if task:
            every = [p for p in every if p.name == task]
        if not every:
            raise StateError(f"No task {task!r} in {_dir(cfg, 'workspaces_dir')}" if task else f"No task was started yet. Start one with: yb run TASK.zip (folder {_dir(cfg, 'workspaces_dir')} is empty)", code="no_task")
        return cls.open(cfg, every[-1], **kw)

    # ---- what the stages use

    @property
    def task_id(self) -> str:
        return self.doc["task_id"]

    @property
    def work(self) -> Path:
        return self.folder / "workflow"

    @property
    def cfg(self) -> Config:
        return self.pipe.cfg

    @property
    def pipe(self):
        """The pipeline object of this task's own workspace."""
        if self._pipe is None:
            data = derived_config(self.base, self.folder, self.task_id)
            path = self.folder / "pipeline.toml"
            tmp = path.with_name(f".pipeline.{os.getpid()}.tmp")
            tmp.write_text(to_toml(data), encoding="utf-8", newline="\n")
            os.replace(tmp, path)
            cfg = load_config(path)
            if self.pipeline_class is None:
                from .workspace import Pipeline
                self.pipeline_class = Pipeline
            self._pipe = self.pipeline_class(cfg)
        return self._pipe

    @property
    def task_dir(self) -> Path:
        return self.pipe.store.task_dir(self.task_id)

    @property
    def state(self) -> dict:
        return self.pipe.store.load(self.task_id)

    @property
    def decisions(self) -> Decisions:
        return Decisions(self.work / "decisions.json", self.task_id)

    def out(self, name: str) -> dict:
        r = self.doc["stages"].get(name) or {}
        return r.get("outputs") or {}

    def new_file(self, name: str) -> Path:
        """A path in the workflow folder that does not exist yet."""
        p = self.work / "files"
        p.mkdir(parents=True, exist_ok=True)
        a, dot, b = name.rpartition(".")
        return unique_child(p, f"{a or b}-{stamp()}{dot + b if a else ''}")

    def rel(self, path) -> str:
        try:
            return Path(path).resolve().relative_to(self.folder.resolve()).as_posix()
        except ValueError:
            return str(path)

    def abs(self, rel: str) -> Path:
        p = Path(rel)
        return p if p.is_absolute() else self.folder / rel

    def log(self, text: str) -> None:
        line = f"{utc_now()}  {text}"
        self.work.mkdir(parents=True, exist_ok=True)
        with open(self.work / "run.log", "a", encoding="utf-8", newline="\n") as fh:
            fh.write(line + "\n")
        if self.echo:
            self.echo(text)

    def warn(self, text: str) -> None:
        """Shown now, kept with the running stage and on the page of the task."""
        r = self.doc["stages"].get(self.doc.get("running") or "")
        if r is not None and text not in r.setdefault("warnings", []):
            r["warnings"].append(text)
        self.log(f"WARNING: {text}")

    # ---- state

    def waited(self, seconds: float) -> None:
        """Time the running stage only waited for another task; it is not counted as work."""
        r = self.doc["stages"].get(self.doc.get("running") or "")
        if r and seconds >= 1:
            r["waited_s"] = round(r.get("waited_s", 0) + seconds, 1)

    def save(self) -> None:
        self.doc["updated_at"] = utc_now()
        write_json_atomic(self.work / "workflow.json", self.doc)

    def stage(self, name: str) -> Stage:
        return next(s for s in self.stages if s.name == name)

    def inputs(self, s: Stage) -> dict:
        d = {f"stage:{n}": (self.doc["stages"].get(n) or {}).get("key") for n in s.needs}
        if s.config:
            d["settings"] = digest(s.config(self))
        if s.code:
            d["code"] = code_sha(s.code)
        if s.answers:
            d["answers"] = digest(s.answers(self))
        return d

    def reusable(self, s: Stage) -> tuple:
        """(yes, why not). Nothing is changed."""
        r = self.doc["stages"].get(s.name)
        if not r or r["state"] not in DONE:
            return False, {None: "not run yet", "RUNNING": "interrupted", "FAILED": "failed before", "REVIEW_REQUIRED": "waits for answers", "BLOCKED": "was blocked", "PENDING": "interrupted" if r and r.get("interrupted") else "asked for again"}.get(r and r["state"], "not run yet")
        for n in s.needs:
            if (self.doc["stages"].get(n) or {}).get("state") not in DONE:
                return False, f"{n} is not complete"
        now = self.inputs(s)
        changed = sorted(k for k in {*now, *r["inputs"]} if now.get(k) != r["inputs"].get(k))
        if changed:
            return False, "changed: " + ", ".join(c.replace("stage:", "result of ") for c in changed)
        gone = s.valid(self, r.get("outputs") or {}) if s.valid and r["state"] == "COMPLETED" else None
        return (False, f"its result cannot be used any more: {gone}") if gone else (True, "")

    def overview(self, *, quick: bool = False) -> list:
        """[(stage, state, note)] as they stand now, with stages whose inputs changed shown as PENDING. quick = as stored, nothing is checked again."""
        rows, broken = [], False
        if quick:
            for s in self.stages:
                state = (self.doc["stages"].get(s.name) or {}).get("state", "PENDING")
                rows.append((s, "PENDING" if broken and state in DONE else state, "will be checked again" if broken and state in DONE else ""))
                broken = broken or state not in DONE
            return rows
        for s in self.stages:
            r = self.doc["stages"].get(s.name)
            state, note = (r or {}).get("state", "PENDING"), ""
            if state == "RUNNING" and not self.running():
                state, note = "PENDING", "interrupted; `yb run --resume` runs this stage again"
            elif state in DONE:
                if broken:
                    state, note = "PENDING", "an earlier stage is open"
                else:
                    try:
                        ok, why = self.reusable(s)
                    except (PipelineError, OSError, KeyError, ValueError) as e:
                        ok, why = False, str(e)
                    if not ok:
                        state, note = "PENDING", why
            broken = broken or state not in DONE
            rows.append((s, state, note))
        return rows

    def running(self) -> bool:
        try:
            with exclusive(self.work / ".run.lock"):
                return False
        except LockError:
            return True

    # ---- the run

    def run(self, *, until: str | None = None) -> str:
        """Goes on from the first stage that is not valid. Returns the status of the workflow."""
        with exclusive(self.work / ".run.lock", what=f"task {self.task_id} is being worked on by another `yb run`"):
            self.doc = read_json(self.work / "workflow.json")
            self.pipe                                                          # the configuration is written before the first stage
            me = {"started_at": utc_now(), "ended_at": None, "pid": os.getpid(), "ran": [], "reused": [], "seconds": None, "status": None}
            for name, r in self.doc["stages"].items():
                if r["state"] == "RUNNING":
                    self.log(f"{name}: an earlier run was interrupted here after {r.get('started_at')}")
                    r.update(state="PENDING", interrupted=r.get("interrupted", 0) + 1)
            self.doc["runs"].append(me)
            t0 = time.time()
            status = "COMPLETED"
            try:
                for s in self.stages:
                    ok, why = self.reusable(s)
                    if ok:
                        me["reused"].append(s.name)
                        self.log(f"[{s.name}] kept ({self.doc['stages'][s.name].get('seconds') or 0:.0f} s not repeated)")
                    else:
                        me["ran"].append(s.name)
                        state = self._one(s, why)
                        if state not in DONE:
                            status = state
                            break
                    if s.name == until:
                        status = "PENDING" if s is not self.stages[-1] else "COMPLETED"
                        break
            finally:
                me.update(ended_at=utc_now(), seconds=round(time.time() - t0, 1), status=status)
                self.doc.update(status=status, running=None)
                self.save()
                self.dashboard()
            return status

    def _one(self, s: Stage, why: str) -> str:
        old = self.doc["stages"].get(s.name) or {}
        r = {"state": "RUNNING", "title": s.title, "kind": s.kind, "why": why, "started_at": utc_now(), "finished_at": None, "seconds": None, "inputs": self.inputs(s), "outputs": None, "key": None,
             "warnings": [], "error": None, "runs": old.get("runs", 0) + 1, "interrupted": old.get("interrupted", 0), "earlier": ([{k: old.get(k) for k in ("state", "started_at", "seconds", "key", "why")}] if old else []) + (old.get("earlier") or [])[:9]}
        self.doc["stages"][s.name] = r
        self.doc.update(running=s.name, status="RUNNING")
        asked = {(q["id"], q["evidence"]): q.get("asked_at") for q in self.doc["questions"]}
        self.doc["questions"] = [q for q in self.doc["questions"] if q["stage"] != s.name]
        self.save()
        self.dashboard()
        self.log(f"[{s.name}] {s.title} ({why})")
        same = lambda i: {k: v for k, v in (i or {}).items() if k != "answers"}
        before = old.get("seconds") or 0 if old.get("state") == "REVIEW_REQUIRED" and same(old.get("inputs")) == same(r["inputs"]) else 0    # the work was done before the question; only the answer is new
        t = time.time()
        state, says = "COMPLETED", ""
        try:
            out = s.run(self)
            r["outputs"], r["key"] = out, out.get("key") or digest(out)
            # answers given to this stage while it ran are part of its inputs; settings written by it are not
            r["inputs"] = self.inputs(s)
        except Skip as e:
            state, says = "SKIPPED", str(e)
            r["outputs"], r["key"] = {"skipped": says}, digest({"skipped": says})
        except ReviewRequired as e:
            state = "REVIEW_REQUIRED"
            for q in e.questions:
                q["asked_at"] = asked.get((q["id"], q["evidence"])) or utc_now()
            self.doc["questions"] += e.questions
            says = f"{sum(not q['optional'] for q in e.questions)} question(s) for you"
        except Blocked as e:
            state, says = "BLOCKED", str(e)
            r["outputs"], r["error"] = e.outputs, {"code": "blocked", "message": says, "resume": e.actions}
        except KeyboardInterrupt:
            r.update(state="PENDING", interrupted=r["interrupted"] + 1, finished_at=utc_now(), seconds=round(time.time() - t, 1))
            self.save()
            raise
        except PipelineError as e:
            state, says = "FAILED", str(e)
            r["error"] = {"code": e.code, "message": says, "resume": ["Resolve the cause named above, then run: yb run --resume"]}
        except Exception as e:                                                  # noqa: BLE001 - one broken stage must leave a readable state behind
            state, says = "FAILED", f"{type(e).__name__}: {e}"
            path = self.new_file(f"error-{s.name}.txt")
            path.write_text(traceback.format_exc(), encoding="utf-8")
            r["error"] = {"code": "internal", "message": says, "trace": self.rel(path), "resume": ["This is a fault of the program, not of the task. Details: " + self.rel(path)]}
        r.update(state=state, finished_at=utc_now(), seconds=round(before + time.time() - t, 1))
        self.doc["running"] = None
        self.save()
        self.dashboard()
        self.log(f"[{s.name}] {state}{': ' + says if says else ''} ({r['seconds']:.0f} s)")
        return state

    # ---- questions

    def ask(self, questions: list) -> dict:
        """{question id: answer row}. Raises ReviewRequired as long as a question that is not optional has no answer on its present evidence."""
        got = {q["id"]: self.decisions.get(q) for q in questions}
        if any(got[q["id"]] is None and not q["optional"] for q in questions):
            raise ReviewRequired([q for q in questions if got[q["id"]] is None])
        return {k: v for k, v in got.items() if v}

    def answer(self, qid: str, value, by: str, *, note: str | None = None, source: str = "person") -> dict:
        self.doc = read_json(self.work / "workflow.json")
        q = next((q for q in self.doc["questions"] if q["id"] == qid), None)
        if q is None:
            raise ValidationError(f"No open question {qid!r}. Open: {', '.join(q['id'] for q in self.doc['questions']) or 'none'}", code="no_such_question")
        if self.running():
            raise LockError("The workflow is running; answer when it has stopped")
        row = self.decisions.put(q, value, by, note, source)
        self.doc["questions"] = [x for x in self.doc["questions"] if x["id"] != qid]
        self.save()
        self.log(f"answer to {qid} by {row['by']}: {json.dumps(value, ensure_ascii=False)[:300]}")
        self.dashboard()
        return row

    def reopen(self, stage: str) -> None:
        """Run one stage again although its inputs are the same (a person asked for it)."""
        self.doc = read_json(self.work / "workflow.json")
        if stage not in {s.name for s in self.stages}:
            raise ValidationError(f"No stage {stage!r}; stages: {', '.join(s.name for s in self.stages)}")
        if self.running():
            raise LockError("The workflow is running")
        if stage in self.doc["stages"]:
            self.doc["stages"][stage]["state"] = "PENDING"
            self.save()

    # ---- numbers and page

    def timing(self) -> dict:
        """Seconds per kind of work, of the runs that count now, and what was not repeated."""
        kinds, stages = {}, {}
        for s in self.stages:
            r = self.doc["stages"].get(s.name) or {}
            if r.get("seconds"):
                more = (r.get("outputs") or {}).get("seconds_by_kind") or {}
                if r.get("waited_s"):
                    more = {**more, "waiting": r["waited_s"]}
                rest = r["seconds"] - sum(more.values())
                for k, v in {**more, s.kind: more.get(s.kind, 0) + max(0.0, rest)}.items():
                    kinds[k] = round(kinds.get(k, 0) + v, 1)
                stages[s.name] = r["seconds"]
        rows = self.decisions.load()["answers"]
        wait = [_seconds(a["asked_at"], a["at"]) for a in rows if a.get("asked_at")]
        runs = self.doc["runs"]
        return {"by_kind_s": kinds, "by_stage_s": stages, "runs": len(runs), "runs_s": round(sum(r["seconds"] or 0 for r in runs), 1),
                "reused_stages": sum(len(r["reused"]) for r in runs), "answers": len(rows), "answers_by_person": sum(a["source"] == "person" for a in rows),
                "longest_wait_for_an_answer_s": max(wait, default=0)}

    def dashboard(self) -> None:
        """The page of the task; a fault in it never stops the work."""
        try:
            from . import wfdashboard
            wfdashboard.write(self)
        except Exception as e:                                                  # noqa: BLE001
            if self.echo:
                self.echo(f"(the page of the task could not be written: {type(e).__name__}: {e})")


def _seconds(a: str, b: str) -> int:
    import datetime as dt
    p = lambda v: dt.datetime.fromisoformat(v.replace("Z", "+00:00"))
    return int((p(b) - p(a)).total_seconds())


def status_text(w: Workflow) -> list:
    mark = {"COMPLETED": "done", "SKIPPED": "skipped", "PENDING": "open", "RUNNING": "RUNNING", "REVIEW_REQUIRED": "YOUR ANSWER", "FAILED": "FAILED", "BLOCKED": "BLOCKED"}
    rows = [f"Task {w.task_id}   {w.folder}", ""]
    for i, (s, state, note) in enumerate(w.overview(), 1):
        r = w.doc["stages"].get(s.name) or {}
        t = f"{r['seconds']:.0f} s" if r.get("seconds") and state in DONE else ""
        rows.append(f"{i:>3}. {s.title:<44} {mark[state]:<12} {t:>7}  {note}".rstrip())
        for x in (r.get("warnings") or []) if state != "PENDING" else []:
            rows.append(f"       warning: {x}")
        if r.get("error") and state in ("FAILED", "BLOCKED"):
            rows.append(f"       {r['error']['message']}")
            rows += [f"       -> {a}" for a in r["error"].get("resume") or []]
    open_ = [q for q in w.doc["questions"]]
    if open_:
        rows += ["", f"{len(open_)} question(s) wait for you: yb run --review"]
        rows += [f"  {q['id']}: {q['title']}{' (optional)' if q['optional'] else ''}" for q in open_]
    rows += ["", f"Page: {w.folder / 'review' / 'index.html'}"]
    return rows


SAFE_ID = re.compile(r"^[A-Za-z0-9_.:-]+$")
