"""Interface to the official Model3D packing kit (read only; the kit is never modified).

Implemented in v0.1: installation/integrity check, dependency and FFmpeg-compatibility checks, the kit's own
`run.py doctor`, and builders for the exact `pack` and `qc` command lines that the future `pack`/`qc` stages
will run. See docs/PACKING_KIT_ANALYSIS.md for why each rule below exists.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from .errors import PipelineError, ToolError, ValidationError
from .fsutil import is_inside, read_json, sha256_file
from .proc import run_tool, tail

PACK_SCRIPT = "white-model-reference-pack/scripts/run.py"
QC_SCRIPT = "white-model-script-qc/scripts/run_qc.py"
MAKE_PACKAGE = "make_package.py"
PROVENANCE = "white-model-script-qc/references/provenance.json"
FPS_RESTORE_REF = "white-model-script-qc/references/fps-restore.json"
QC_VENDOR = "white-model-script-qc/scripts/vendor"
QC_ADAPTER = "white-model-script-qc/scripts/qc_adapter.py"
FPS_RESTORE = "white-model-script-qc/scripts/fps_restore.py"
REQUIRED_FILES = (MAKE_PACKAGE, PACK_SCRIPT, QC_SCRIPT, PROVENANCE, FPS_RESTORE_REF, QC_ADAPTER, FPS_RESTORE,
                  "white-model-reference-pack/scripts/blender_ops.py",
                  "white-model-reference-pack/scripts/codec_bundle.py")
SHA_RE = re.compile(r"[0-9a-fA-F]{64}")
# Run by the kit's interpreter, inside the kit environment: versions, and what the bare names the kit uses resolve to.
DEPENDENCY_PROBE = (
    "import json, shutil, sys\n"
    "from importlib import metadata\n"
    "def v(n):\n"
    "    try:\n"
    "        return metadata.version(n)\n"
    "    except metadata.PackageNotFoundError:\n"
    "        return None\n"
    "print(json.dumps({'python': sys.version.split()[0], 'executable': sys.executable, 'bits': 64 if sys.maxsize > 2**32 else 32,\n"
    "                  'packages': {'numpy': v('numpy'), 'zstandard': v('zstandard')},\n"
    "                  'which': {'ffmpeg': shutil.which('ffmpeg'), 'ffprobe': shutil.which('ffprobe')}}))\n")
# Variables that would let the caller's environment change what the kit's Python imports or sends.
SCRUBBED_ENV = ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "PYTHONINSPECT", "ARK_API_KEY")


def kit_environment(tool_dirs=(), pycache_prefix: Path | None = None, base: dict | None = None) -> dict:
    """Environment for every kit subprocess (process-local; the global PATH is never changed):
    - tool_dirs first on PATH, because make_package.py and the vendored QC call bare `ffmpeg`/`ffprobe`;
    - UTF-8 mode: the kit prints Chinese text and decodes child output with the locale encoding;
    - no bytecode written into the kit, and with a cache prefix no `__pycache__` read from it either;
    - no PYTHONPATH/PYTHONHOME injection and no cloud-review key (machine mode only)."""
    env = dict(os.environ if base is None else base)
    for key in SCRUBBED_ENV:
        env.pop(key, None)
    dirs = [str(Path(d)) for d in tool_dirs]
    if dirs:
        env["PATH"] = os.pathsep.join(dict.fromkeys([*dirs, *filter(None, env.get("PATH", "").split(os.pathsep))]))
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    if pycache_prefix is not None:
        env["PYTHONPYCACHEPREFIX"] = str(pycache_prefix)
    return env


def _version_tuple(text: str) -> tuple:
    return tuple(int(x) for x in re.findall(r"\d+", text.split("+")[0])[:4])


def parse_requirements(text: str) -> dict[str, list[tuple[str, str]]]:
    """Minimal reader for the kit's requirements.txt (`name>=a,<b` lines). Returns {name: [(op, version)]}."""
    out: dict[str, list[tuple[str, str]]] = {}
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        m = re.fullmatch(r"([A-Za-z0-9_.\-]+)\s*(.*)", line)
        if not m:
            continue
        specs = [tuple(re.fullmatch(r"(==|>=|<=|<|>|!=)\s*([0-9][0-9A-Za-z.]*)", s.strip()).groups())
                 for s in m.group(2).split(",") if s.strip()]
        out[m.group(1).lower()] = specs
    return out


def satisfies(version: str | None, specs) -> bool:
    if version is None:
        return False
    v = _version_tuple(version)
    for op, want in specs:
        w = _version_tuple(want)
        n = max(len(v), len(w))
        a, b = v + (0,) * (n - len(v)), w + (0,) * (n - len(w))
        if not {"==": a == b, "!=": a != b, ">=": a >= b, "<=": a <= b, ">": a > b, "<": a < b}[op]:
            return False
    return True


class PackingKit:
    def __init__(self, root: Path, python: Path, *, pack_entry: str = PACK_SCRIPT, qc_entry: str = QC_SCRIPT,
                 make_package_entry: str = MAKE_PACKAGE, requirements: str = "requirements.txt",
                 tool_dirs=(), pycache_prefix: Path | None = None, python_series: str = ""):
        self.root = Path(root)
        self.python = Path(python)
        self.pack_entry, self.qc_entry, self.make_package_entry = pack_entry, qc_entry, make_package_entry
        self.requirements = requirements
        self.tool_dirs = tuple(Path(d) for d in tool_dirs)
        self.pycache_prefix = Path(pycache_prefix) if pycache_prefix else None
        self.python_series = python_series

    @classmethod
    def from_config(cls, cfg, *, python: Path | None = None) -> "PackingKit":
        """Kit wired to the configured interpreter (or `python`, e.g. the QC/vision venv), FFmpeg/FFprobe folders
        and bytecode cache."""
        dirs = []
        for name in ("ffmpeg", "ffprobe"):
            try:
                dirs.append(cfg.resolve_tool(name).parent)
            except PipelineError:
                pass
        k = cfg.kit
        return cls(cfg.paths.packing_kit, python or cfg.kit_python(), pack_entry=k.pack_entry, qc_entry=k.qc_entry,
                   make_package_entry=k.make_package_entry, requirements=k.requirements, tool_dirs=dirs,
                   pycache_prefix=cfg.kit_pycache_prefix(), python_series=k.python_series)

    def path(self, rel: str) -> Path:
        return self.root.joinpath(*rel.split("/"))

    def environment(self, base: dict | None = None, extra: dict | None = None) -> dict:
        if self.pycache_prefix is not None:
            self.pycache_prefix.mkdir(parents=True, exist_ok=True)
        env = kit_environment(self.tool_dirs, self.pycache_prefix, base)
        env.update(extra or {})
        return env

    def check_against_archive(self, archive: Path) -> dict:
        """R7.1: every file of the kit ZIP must be on disk with identical bytes; on disk, only `__pycache__`
        files may be extra. The ZIP's single top folder (if any) is the kit root."""
        import hashlib
        import zipfile
        archive = Path(archive)
        result = {"archive": str(archive), "checked": 0, "mismatched": [], "missing": [], "extra": [], "ok": False}
        if not archive.is_file():
            result["error"] = "kit archive not found"
            return result
        with zipfile.ZipFile(archive) as zf:
            names = [i.filename for i in zf.infolist() if not i.is_dir()]
            tops = {n.split("/", 1)[0] for n in names}
            prefix = (tops.pop() + "/") if len(tops) == 1 and all("/" in n for n in names) else ""
            expected = set()
            for n in names:
                rel = n[len(prefix):]
                expected.add(rel)
                target = self.root.joinpath(*rel.split("/"))
                result["checked"] += 1
                if not target.is_file():
                    result["missing"].append(rel)
                    continue
                with zf.open(n) as fh:
                    want = hashlib.sha256(fh.read()).hexdigest()
                if sha256_file(target) != want:
                    result["mismatched"].append(rel)
        for path in self.root.rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts:
                rel = path.relative_to(self.root).as_posix()
                if rel not in expected:
                    result["extra"].append(rel)
        result["ok"] = result["checked"] > 0 and not (result["mismatched"] or result["missing"] or result["extra"])
        return result

    # ------------------------------------------------------------ checks

    def check_installation(self) -> dict:
        required = dict.fromkeys([*REQUIRED_FILES, self.pack_entry, self.qc_entry, self.make_package_entry])
        missing = [rel for rel in required if not self.path(rel).is_file()]
        result = {"root": str(self.root), "missing": missing, "vendor_checked": 0, "vendor_mismatched": [],
                  "adapter_ok": None, "fps_restore_ok": None, "qc_version": None}
        if self.path(PROVENANCE).is_file():
            prov = read_json(self.path(PROVENANCE))
            result["qc_version"] = prov.get("qc_version")
            for rel, want in (prov.get("files") or {}).items():
                file = self.path(QC_VENDOR) / rel
                result["vendor_checked"] += 1
                if not file.is_file() or sha256_file(file) != want:
                    result["vendor_mismatched"].append(rel)
            if self.path(QC_ADAPTER).is_file():
                result["adapter_ok"] = sha256_file(self.path(QC_ADAPTER)) == prov.get("adapter_sha256")
        if self.path(FPS_RESTORE_REF).is_file() and self.path(FPS_RESTORE).is_file():
            want = read_json(self.path(FPS_RESTORE_REF)).get("sha256")
            result["fps_restore_ok"] = sha256_file(self.path(FPS_RESTORE)) == want
        result["ok"] = (not missing and result["vendor_checked"] > 0 and not result["vendor_mismatched"]
                        and result["adapter_ok"] is True and result["fps_restore_ok"] is True)
        return result

    def check_python_dependencies(self, *, timeout: float = 120, runner=None) -> dict:
        """The kit's interpreter, inside the kit environment: Python series, 64-bit, numpy/zstandard installed and
        inside the kit's own requirements.txt pins, and where its bare `ffmpeg`/`ffprobe` resolve."""
        run = run_tool([self.python, "-I", "-c", DEPENDENCY_PROBE], timeout=timeout, env=self.environment(),
                       runner=runner)
        data = json.loads(run.stdout.strip().splitlines()[-1])
        pins = {}
        req = self.path(self.requirements)
        if req.is_file():
            pins = parse_requirements(req.read_text(encoding="utf-8-sig"))
        problems = []
        series = ".".join(data["python"].split(".")[:2])
        if self.python_series and series != self.python_series:
            problems.append(f"Python {data['python']} is not the configured series {self.python_series}")
        if _version_tuple(data["python"]) < (3, 11):
            problems.append("the kit needs Python 3.11 or newer")
        if data.get("bits") != 64:
            problems.append("the kit's Python is not 64-bit")
        for name in ("numpy", "zstandard"):
            have, specs = data["packages"].get(name), pins.get(name, [])
            if have is None:
                problems.append(f"{name} is not installed")
            elif not satisfies(have, specs):
                problems.append(f"{name} {have} is outside the kit's pin {','.join(o + v for o, v in specs)}")
        data["pins"] = {k: ",".join(o + v for o, v in s) for k, s in pins.items()}
        data["problems"] = problems
        data["ok"] = not problems
        # compatibility with v0.1 callers
        data["numpy"] = data["packages"].get("numpy") is not None
        data["zstandard"] = data["packages"].get("zstandard") is not None
        return data

    def expected_reconstruct_sha256(self, *, timeout: float = 120, runner=None) -> str:
        """SHA-256 of the reconstruct.py the kit's own codec_bundle generates from its sources (nothing is written).
        A package's reconstruct.py may be approved for the QC rebuild only if it has exactly this hash."""
        scripts = self.path(self.pack_entry).parent
        code = ("import hashlib, sys; sys.dont_write_bytecode = True; sys.path.insert(0, sys.argv[1]); "
                "import codec_bundle; print(hashlib.sha256(codec_bundle.source().encode('utf-8')).hexdigest())")
        run = run_tool([self.python, "-c", code, str(scripts)], timeout=timeout, env=self.environment(),
                       runner=runner)
        digest = run.stdout.strip().splitlines()[-1].strip() if run.stdout.strip() else ""
        if not SHA_RE.fullmatch(digest):
            raise ToolError(f"Could not compute the kit's reconstruct.py hash: {tail(run.stderr, 300)}")
        return digest.lower()

    def check_tool_resolution(self, ffmpeg: Path, ffprobe: Path, deps: dict) -> dict:
        """Bare `ffmpeg`/`ffprobe` inside the kit environment must be the configured executables."""
        which = deps.get("which") or {}
        got = {k: which.get(k) for k in ("ffmpeg", "ffprobe")}
        want = {"ffmpeg": Path(ffmpeg), "ffprobe": Path(ffprobe)}
        ok = all(got[k] and Path(got[k]).resolve() == want[k].resolve() for k in want)
        return {"ok": ok, "resolved": got, "expected": {k: str(v) for k, v in want.items()}}

    @staticmethod
    def check_ffmpeg_vsync(ffmpeg: Path, *, timeout: float = 60, runner=None) -> dict:
        """The kit's QC (vendor pixel.py, effres.py) passes `-vsync 0`; FFmpeg builds that removed it break those checks."""
        argv = [ffmpeg, "-hide_banner", "-nostdin", "-v", "error", "-f", "lavfi",
                "-i", "color=c=black:s=16x16:d=0.1", "-vsync", "0", "-f", "null", "-"]
        run = run_tool(argv, timeout=timeout, check=False, runner=runner)
        return {"supported": run.returncode == 0, "detail": tail(run.stderr, 300).strip()}

    def doctor_command(self, *, blender: Path, ffmpeg: Path, ffprobe: Path) -> list[str]:
        return [str(self.python), str(self.path(self.pack_entry)), "doctor", "--blender", str(blender),
                "--ffmpeg", str(ffmpeg), "--ffprobe", str(ffprobe)]

    def run_doctor(self, *, blender: Path, ffmpeg: Path, ffprobe: Path, timeout: float = 300, runner=None) -> dict:
        """Run the kit's own `run.py doctor` (finds tools; changes nothing). Exit 0 = all found."""
        argv = self.doctor_command(blender=blender, ffmpeg=ffmpeg, ffprobe=ffprobe)
        run = run_tool(argv, timeout=timeout, check=False, env=self.environment(), runner=runner)
        text = run.stdout.strip()
        try:
            report = json.loads(text)
        except ValueError:
            lines = [line for line in text.splitlines() if line.startswith("{")]
            try:
                report = json.loads(lines[-1]) if lines else None
            except ValueError:
                report = None
        if report is None:
            raise ToolError(f"Packing kit doctor gave no JSON (exit {run.returncode}): "
                            f"{tail(run.stderr or run.stdout, 400).strip()}")
        return {"exit_code": run.returncode, "ok": run.returncode == 0, "report": report}

    # ------------------------------------------------------------ command builders (used by future stages)

    def pack_command(self, *, blend: Path, source: Path, task_id: str, out_dir: Path, blender: Path,
                     ffmpeg: Path, ffprobe: Path, white_model: Path | None = None, scene: str | None = None,
                     timeout_s: int | None = None) -> list[str]:
        """`run.py pack` with every input explicit. The kit scans the whole folder holding the .blend for videos
        and refuses an output folder inside it, so the .blend must sit in a clean staging folder."""
        blend, out_dir = Path(blend), Path(out_dir)
        if blend.suffix.lower() != ".blend":
            raise ValidationError(f"Not a .blend file: {blend}")
        if is_inside(blend.parent, out_dir):
            raise ValidationError(f"The kit refuses an output folder inside the .blend's folder: {out_dir}")
        if out_dir.exists():
            raise ValidationError(f"Output folder already exists: {out_dir}")
        argv = [str(self.python), str(self.path(self.pack_entry)), "pack", str(blend), "--source", str(source),
                "--id", task_id, "--out", str(out_dir), "--blender", str(blender), "--ffmpeg", str(ffmpeg),
                "--ffprobe", str(ffprobe)]
        if white_model is not None:
            argv += ["--white-model", str(white_model)]
        if scene:
            argv += ["--scene", scene]
        if timeout_s:
            argv += ["--timeout", str(int(timeout_s))]
        return argv

    def qc_command(self, *, package_zip: Path, out_dir: Path, blender: Path, ffmpeg: Path, ffprobe: Path,
                   approved_sha256: tuple[str, ...] = (), inspect_only: bool = False,
                   clip_timeout_s: int | None = None, native_timeout_s: int | None = None) -> list[str]:
        """`run_qc.py` in machine mode. Without an approved SHA-256 for every .py in the package the kit skips the
        rebuild test (two FATAL rules) and reports `incomplete`. Approve only a reconstruct.py that is byte-identical
        to the kit's own codec_bundle output (see docs/ENVIRONMENT.md §6). Run it with env=self.environment()."""
        out_dir = Path(out_dir)
        if out_dir.exists():
            raise ValidationError(f"QC output folder must not exist yet: {out_dir}")
        bad = [h for h in approved_sha256 if not SHA_RE.fullmatch(h)]
        if bad:
            raise ValidationError(f"Not SHA-256 values: {bad}")
        argv = [str(self.python), str(self.path(self.qc_entry)), str(package_zip), "--out", str(out_dir)]
        if inspect_only:
            return argv + ["--inspect-only"]
        argv += ["--mode", "machine", "--native", "--blender", str(blender), "--ffmpeg", str(ffmpeg),
                 "--ffprobe", str(ffprobe)]
        for digest in approved_sha256:
            argv += ["--approved-script-sha256", digest.lower()]
        if clip_timeout_s:
            argv += ["--clip-timeout", str(int(clip_timeout_s))]
        if native_timeout_s:
            argv += ["--native-timeout", str(int(native_timeout_s))]
        return argv

    def rewrite_code(self) -> str:
        """Python run by the kit's interpreter (kit environment): the kit's own make_package.rewrite(), which puts
        the five folders at the ZIP root and writes the confirmed `actor_links` into meta.json, exactly as
        make_package.py does after its "Who is …?" prompt. argv: make_package.py, source zip, target zip, links.json"""
        return ("import importlib.util, json, sys\n"
                "sys.dont_write_bytecode = True\n"
                "from pathlib import Path\n"
                "spec = importlib.util.spec_from_file_location('_yb_make_package', sys.argv[1])\n"
                "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)\n"
                "links = json.loads(Path(sys.argv[4]).read_text(encoding='utf-8'))\n"
                "out = mod.rewrite(Path(sys.argv[2]), Path(sys.argv[3]), links)\n"
                "print(json.dumps({'package': str(out)}))\n")
