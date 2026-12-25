"""(v1.0 MVP) `yb run --review`: the page of a task on this computer only (127.0.0.1), with its forms switched on. Stdlib only.

Everything a form does goes through the same functions as the command line (Workflow.answer, wfset.change, `yb run --resume` in its own process). The page
gets a random token; a request without it, from another site or for another host name is refused. Only files of this task's workspace are served, read only."""
from __future__ import annotations

import json
import mimetypes
import os
import secrets
import subprocess
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from . import wfdashboard as DB
from . import wfset as WS
from .errors import PipelineError
from .fsutil import read_json

SERVED = (".html", ".jpg", ".png", ".mp4", ".json", ".txt", ".log")
MAX_BODY = 1 << 20


class Session:
    """The task a page shows, and the run it may have started."""

    def __init__(self, w):
        self.w, self.token, self.child, self.lock = w, secrets.token_urlsafe(24), None, threading.Lock()

    def reload(self):
        self.w.doc = read_json(self.w.work / "workflow.json")
        return self.w

    def running(self) -> bool:
        return self.child is not None and self.child.poll() is None or self.w.running()

    def start(self) -> None:
        from .errors import LockError
        with self.lock:
            if self.running():
                raise LockError("The workflow is running already")
            entry = Path(__file__).resolve().parents[1] / "yb.py"
            out = open(self.w.work / "continue.log", "a", encoding="utf-8")
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            self.child = subprocess.Popen([sys.executable, "-B", str(entry), "--config", str(self.w.base.source), "run", "--resume", "--task", self.w.task_id], stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, creationflags=flags)
            out.close()


def handler(session: Session):
    from .wfcli import source_of
    root = session.w.folder.resolve()

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "yb"

        def log_message(self, *a):
            pass

        def send(self, code, body, kind="application/json; charset=utf-8", extra=()):
            data = body if isinstance(body, bytes) else (body if isinstance(body, str) else json.dumps(body, ensure_ascii=False)).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            for k, v in extra:
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(data)

        def mine(self) -> bool:
            """Only this address: a web page of another site cannot read or change anything through a name it controls."""
            return self.headers.get("Host") in (f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}")

        def do_GET(self):
            if not self.mine():
                return self.send(403, {"error": "wrong host"})
            u = urlsplit(self.path)
            try:
                if u.path in ("/", "/review/index.html"):
                    if u.path == "/":
                        return self.send(302, "", extra=[("Location", "/review/index.html")])
                    return self.send(200, DB.build(session.reload(), live=True, token=session.token), "text/html; charset=utf-8", [("Content-Security-Policy", "default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'")])
                if u.path == "/favicon.ico":
                    return self.send(204, "")
                if u.path == "/api/state":
                    w = session.reload()
                    return self.send(200, {"running": session.running(), "step": next((s.title for s in w.stages if s.name == w.doc.get("running")), None), "status": w.doc["status"], "log": DB._tail(w)})
                if u.path == "/api/outlines":
                    from . import envpropose as EP
                    w = session.reload()
                    return self.send(200, EP.outlines(WS.vplan(w), WS.load(w)["inventory"], int(parse_qs(u.query)["frame"][0])))
                return self.file(unquote(u.path))
            except (PipelineError, KeyError, ValueError, OSError) as e:
                return self.send(400, {"error": str(e)})

        do_HEAD = do_GET

        def file(self, path):
            p = (root / path.lstrip("/")).resolve()
            if not p.is_relative_to(root) or not p.is_file() or p.suffix.lower() not in SERVED:
                return self.send(404, {"error": "not here"})
            size, a, b, code = p.stat().st_size, 0, None, 200
            r = self.headers.get("Range") or ""
            if r.startswith("bytes=") and "," not in r:                         # a video player asks for parts
                x, _, y = r[6:].partition("-")
                a, b = (int(x), int(y) if y else size - 1) if x else (max(0, size - int(y)), size - 1)
                code = 206
                if a >= size:
                    return self.send(416, "", extra=[("Content-Range", f"bytes */{size}")])
            b = size - 1 if b is None else min(b, size - 1)
            self.send_response(code)
            self.send_header("Content-Type", mimetypes.guess_type(p.name)[0] or "application/octet-stream")
            self.send_header("Content-Length", str(b - a + 1))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("X-Content-Type-Options", "nosniff")
            if code == 206:
                self.send_header("Content-Range", f"bytes {a}-{b}/{size}")
            self.end_headers()
            if self.command == "HEAD":
                return
            with open(p, "rb") as fh:
                fh.seek(a)
                left = b - a + 1
                while left > 0:
                    part = fh.read(min(left, 1 << 18))
                    if not part:
                        break
                    try:
                        self.wfile.write(part)
                    except OSError:                                              # the player closed the connection
                        self.close_connection = True
                        return
                    left -= len(part)

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(n) if 0 < n <= MAX_BODY else b""
            if not self.mine() or not secrets.compare_digest(self.headers.get("X-YB-Token") or "", session.token):
                return self.send(403, {"error": "This page is out of date. Load it again."})
            try:
                d = json.loads(body or b"{}")
                w = session.reload()
                if self.path == "/api/answer":
                    row = w.answer(str(d.get("id")), d.get("value"), d.get("by") or "", source=source_of(w.cfg))
                    return self.send(200, {"ok": True, "at": row["at"]})
                if self.path == "/api/set":
                    doc = WS.change(w, d.get("op") or {}, d.get("by") or "")
                    return self.send(200, {"ok": True, "revision": doc["revision"], "what": doc["log"][-1]["what"]})
                if self.path == "/api/continue":
                    session.start()
                    return self.send(200, {"ok": True})
                return self.send(404, {"error": "unknown"})
            except PipelineError as e:
                return self.send(400, {"error": str(e)})
            except (KeyError, ValueError, TypeError, AttributeError) as e:
                return self.send(400, {"error": f"not understood: {type(e).__name__}: {e}"})
    return H


def make(w, port: int = 0) -> tuple:
    """(server, session); the caller runs and closes it."""
    session = Session(w)
    srv = ThreadingHTTPServer(("127.0.0.1", port), handler(session))
    srv.daemon_threads = True
    return srv, session


def serve(w, *, port: int = 0, browser: bool = True) -> int:
    srv, session = make(w, port)
    url = f"http://127.0.0.1:{srv.server_port}/"
    print(f"Page of task {w.task_id}: {url}\nLeave this window open while you work on the page. Close it with Ctrl+C.", flush=True)
    if browser and os.environ.get("YB_NO_BROWSER") != "1":
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nPage closed." + (" The run it started goes on; see: yb run --status" if session.running() else ""))
    finally:
        srv.server_close()
    return 0
