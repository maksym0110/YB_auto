"""Sets the YB tool up on this computer: checks the files, makes the three Python environments from the stored packages (no internet), tests everything.
Started by setup.bat with Python 3.12. It can be started again at any time: what is ready stays. It writes only into the folder of the tool, and makes the
work folder of the official QC (C:/YB_QC_WORK)."""
import concurrent.futures as cf
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WHEELS, WHEELS_GPU = ROOT / "setup" / "wheels", ROOT / "setup" / "wheels-gpu"   # both hold a torchvision 0.29.1: only the card's environment may see the second
ENV = ROOT / "pipeline" / "env"
VC = "https://aka.ms/vs/17/release/vc_redist.x64.exe"
GB = 1024 ** 3
#            folder             packages                              what it is for                                      test
ENVS = [(".venv", "requirements-kit.lock.txt", "packing and program", "import numpy, zstandard; print(numpy.__version__)"),
        (".venv-vision", "requirements-vision.lock.txt", "official QC", "import torch, torchvision, numpy, zstandard; print(torch.__version__)"),
        (".venv-vision-gpu", "requirements-vision-gpu.lock.txt", "video reading on the graphics card", "import torch, torchvision; print(torch.__version__)")]
lines, todo = [], []


def say(text=""):
    print(text, flush=True)
    lines.append(text)


def problem(text, what):
    say(f"   PROBLEM: {text}")
    say(f"   What to do: {what}")
    todo.append(f"{text} -> {what}")


def clean_env():
    e = {k: v for k, v in os.environ.items() if not k.upper().startswith(("PYTHON", "PIP_", "VIRTUAL_ENV", "YB_"))}
    return {**e, "PIP_CONFIG_FILE": "nul", "PIP_NO_INDEX": "1", "PIP_DISABLE_PIP_VERSION_CHECK": "1", "PYTHONIOENCODING": "utf-8"}


def run(args, timeout=3600):
    try:
        r = subprocess.run([str(a) for a in args], cwd=ROOT, env=clean_env(), capture_output=True, text=True, encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL, timeout=timeout)
        return r.returncode, (r.stdout + r.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as e:
        return 1, f"{type(e).__name__}: {e}"


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def place():
    say("1. This computer")
    say(f"   folder: {ROOT}")
    if sys.version_info[:2] != (3, 12) or struct.calcsize("P") != 8:
        problem(f"this is Python {sys.version.split()[0]}, {struct.calcsize('P') * 8} bit", "start setup.bat, not setup.py; it looks for Python 3.12, 64 bit")
        return False
    if len(str(ROOT)) > 40 or " " in str(ROOT) or not str(ROOT).isascii():
        say("   Note: the tool was tested in short folder names without spaces. D:\\YB or C:\\YB is the safest place.")
    ready = sum((ROOT / e[0] / "setup-complete.json").is_file() for e in ENVS)
    need = {ROOT.anchor: 6 if ready == 3 else 15, "C:\\": 3}
    for drive, gb in need.items():
        free = shutil.disk_usage(drive).free / GB
        say(f"   free on {drive} {free:.0f} GB")
        if free < gb:
            problem(f"only {free:.0f} GB free on {drive}", f"make room: at least {gb} GB are needed there")
    try:
        qc = Path("C:/YB_QC_WORK")
        qc.mkdir(exist_ok=True)
        test = qc / f"setup-test-{os.getpid()}.tmp"
        test.write_text("test")
        test.unlink()
    except OSError as e:
        problem(f"the folder C:\\YB_QC_WORK cannot be written ({e.strerror})", "ask the administrator to create it; the official QC works there")
    for n in ("input", "workspaces", "delivery", "tasks", "archive"):
        (ROOT / n).mkdir(exist_ok=True)
    return not todo


def files():
    say("2. Files complete and unchanged")
    man = json.loads((ROOT / "setup" / "manifest.json").read_text(encoding="utf-8"))["files"]

    def bad(row):
        p = ROOT / row["path"]
        if not p.is_file():
            return f"missing: {row['path']}"
        return None if p.stat().st_size == row["bytes"] and sha(p) == row["sha256"] else f"changed or damaged: {row['path']}"
    with cf.ThreadPoolExecutor(8) as ex:
        wrong = [w for w in ex.map(bad, man) if w]
    for w in wrong[:10]:
        say(f"   {w}")
    if wrong:
        problem(f"{len(wrong)} of {len(man)} files are not as delivered", "copy the whole handover folder again")
        return False
    say(f"   {len(man)} files are right")
    return True


def nvidia():
    exe = shutil.which("nvidia-smi") or shutil.which("nvidia-smi", path=str(Path(os.environ.get("SystemRoot", "C:/Windows")) / "System32"))
    code, out = run([exe, "--query-gpu=name,driver_version", "--format=csv,noheader"], 60) if exe else (1, "")
    return out.splitlines()[0] if code == 0 and out else None


def environment(name, lock, use, test):
    folder, lockfile = ROOT / name, ENV / lock
    py, mark = folder / "Scripts" / "python.exe", folder / "setup-complete.json"
    want = {"lock": sha(lockfile), "folder": str(folder)}                       # an environment works only in the folder it was made in
    if mark.is_file() and json.loads(mark.read_text(encoding="utf-8")) == want and run([py, "-I", "-c", test], 600)[0] == 0:
        say(f"   {name} ({use}): ready")
        return True
    say(f"   {name} ({use}): being made ...")
    t = time.time()
    if folder.exists() and not (folder / "pyvenv.cfg").is_file():
        problem(f"the folder {name} exists but is no Python environment", f"look what is in {folder}; move it away and start setup.bat again")
        return False
    code, out = run([sys.executable, "-I", "-m", "venv", "--clear", folder])
    if code == 0:
        code, out = run([py, "-I", "-m", "pip", "install", "--no-index", "--find-links", WHEELS, *(["--find-links", WHEELS_GPU] if name.endswith("gpu") else []), "--only-binary", ":all:", "--require-hashes", "-r", lockfile])
    if code != 0:
        say("   " + "\n   ".join(out.splitlines()[-6:]))
        problem(f"{name} could not be made", "read the lines above; often the disk is full or a virus scanner blocks the folder. Then start setup.bat again")
        return False
    code, out = run([py, "-I", "-c", test], 600)
    if code != 0:
        say("   " + "\n   ".join(out.splitlines()[-4:]))
        dll = "WinError 126" in out or "WinError 127" in out or "DLL load failed" in out
        problem(f"{name} does not start" + (": a Windows library is missing" if dll else ""), f"install the Microsoft Visual C++ Redistributable (x64) from {VC}, then start setup.bat again" if dll else "send setup\\setup-report.txt to the person who gave you the tool")
        return False
    mark.write_text(json.dumps(want), encoding="utf-8")
    say(f"   {name}: ready ({time.time() - t:.0f} s)")
    return True


def tests(gpu):
    say("4. Test of the whole tool")
    py = ROOT / ".venv" / "Scripts" / "python.exe"
    for title, args in (("programs, packing kit, official QC", ["doctor"]), ("models that find people", ["vision", "doctor", "--load-models"])):
        code, out = run([py, "-B", ROOT / "pipeline" / "yb.py", *args], 1800)
        rows = re.findall(r"^\[?(OK|WARN|FAIL|INFO)\b\s*\]? +(\S.*)$", out, re.M)       # "[OK  ] name: text" and "OK    name   text"
        fails = [r for r in rows if r[0] == "FAIL"]
        warns = [r for r in rows if r[0] == "WARN" and (gpu or not re.match(r"vision_python_gpu|cuda_", r[1]))]
        lines.append(out)
        if code != 0 or fails or not rows:
            for r in fails or [("", out[-600:])]:
                say(f"   {r[1][:300]}")
            problem(f"test failed: {title}", "send setup\\setup-report.txt to the person who gave you the tool")
        else:
            say(f"   {title}: OK ({len(rows)} checks)")
        for r in warns:
            say(f"   Note: {r[1][:300]}")
        if args[0] == "vision":
            return any(r[0] == "OK" and r[1].startswith("cuda_runtime") for r in rows)
    return False


def main():
    t = time.time()
    say("Setup of the YB tool. This takes 5 to 15 minutes. You can start it again at any time; what is ready stays.")
    say()
    card = nvidia()
    good = place() and files()
    if good:
        say("3. Python environments (from the folder setup\\wheels, no internet)")
        if not card:
            say("   No NVIDIA graphics card found: .venv-vision-gpu is left out. The tool works, but reading a video takes much longer.")
        good = all([environment(*e) for e in ENVS if card or e[0] != ".venv-vision-gpu"])
    works = tests(card) if good else False
    say()
    if todo:
        say("NOT READY. Open points:")
        for n, p in enumerate(todo, 1):
            say(f"  {n}. {p}")
    else:
        say(f"READY ({(time.time() - t) / 60:.0f} min).")
        if card and not works:
            say(f"The graphics card ({card}) cannot be used, so reading a video takes much longer. Install the newest NVIDIA driver and start setup.bat again. Cards of the newest generations may not be supported by this version.")
        elif card:
            say(f"Graphics card in use: {card}")
        say("Next: put a task ZIP into the folder 'input' and double-click run-task.bat. The guide is docs\\QUICK_START.html.")
    (ROOT / "setup" / "setup-report.txt").write_text(time.strftime("%Y-%m-%d %H:%M:%S") + "\n" + "\n".join(lines) + "\n", encoding="utf-8")
    return 1 if todo else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
