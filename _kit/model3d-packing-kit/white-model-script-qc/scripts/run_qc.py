#!/usr/bin/env python3
"""Portable, isolated runner for the shared, versioned VMP QC implementation."""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import signal
import stat
import subprocess
import sys
import time
import traceback
from zipfile import ZIP_DEFLATED, ZipFile

SCRIPT_DIR = Path(__file__).resolve().parent
SKILL_DIR = SCRIPT_DIR.parent
VENDOR = SCRIPT_DIR / "vendor"
PACKAGE_DIRS = {"target", "white_model", "comparison", "meta", "model_3d"}
LABEL = {"passed": "机器检测通过", "failed": "机器检测不通过", "incomplete": "检测未完成"}
_BLENDER_RUNTIME = None


def blender_runtime():
    global _BLENDER_RUNTIME
    if _BLENDER_RUNTIME is None:
        spec = importlib.util.spec_from_file_location('_qc_blender_runtime', SCRIPT_DIR / 'blender_runtime.py')
        _BLENDER_RUNTIME = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_BLENDER_RUNTIME)
    return _BLENDER_RUNTIME


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_vendor():
    evidence = json.loads((SKILL_DIR / "references/provenance.json").read_text(encoding="utf-8"))
    for rel, want in evidence["files"].items():
        path = VENDOR / rel
        if not path.is_file() or sha256(path) != want:
            raise ValueError(f"当前版本算法文件缺失或被改动：{rel}")
    if sha256(SCRIPT_DIR / 'qc_adapter.py') != evidence['adapter_sha256']:
        raise ValueError('检测适配程序摘要不符，请重新安装完整版本')
    return evidence


def safe_rel(name: str) -> PurePosixPath:
    # Backslashes and colons have platform-specific semantics. Reject, never normalize.
    if not name or "\\" in name or ":" in name or "\x00" in name:
        raise ValueError(f"不安全的路径：{name!r}")
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts or not p.parts:
        raise ValueError(f"路径越界：{name!r}")
    reserved = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
    if any(part.endswith((".", " ")) or part.split(".")[0].upper() in reserved for part in p.parts):
        raise ValueError(f"路径在Windows中不安全：{name!r}")
    return p


def within(root: Path, rel: str, base: Path | None = None):
    # Metadata/hash paths may legitimately contain ../ while remaining inside
    # the package (the supplied README hashes ../<clip>.blend).
    if not rel or "\\" in rel or ":" in rel or "\x00" in rel:
        raise ValueError(f"不安全的引用路径：{rel!r}")
    p = PurePosixPath(rel)
    if p.is_absolute():
        raise ValueError(f"引用不能是绝对路径：{rel}")
    target = (base or root).joinpath(*p.parts).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ValueError(f"路径越界：{rel}")
    return target


def extract(archive: Path, dest: Path, max_bytes: int, max_files: int):
    with ZipFile(archive) as z:
        infos = z.infolist()
        if len(infos) > max_files or sum(i.file_size for i in infos) > max_bytes:
            raise ValueError("ZIP超过操作限额；可明确提高 --max-files / --max-unpacked-gb")
        seen = set()
        entries = []
        for i in infos:
            p = safe_rel(i.filename)
            key = str(p).casefold()
            if key in seen:
                raise ValueError(f"ZIP含重复或大小写冲突路径：{i.filename}")
            seen.add(key)
            mode = (i.external_attr >> 16) & 0o170000
            if mode not in (0, stat.S_IFREG, stat.S_IFDIR):
                raise ValueError(f"ZIP含链接或特殊文件：{i.filename}")
            if i.flag_bits & 1:
                raise ValueError("不接受加密ZIP")
            entries.append((i, dest.joinpath(*p.parts)))
        for i, target in entries:
            if i.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(i) as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)


def copy_package(source: Path, dest: Path, max_bytes: int, max_files: int):
    inventory, size = [], 0
    for base, dirs, files in os.walk(source, followlinks=False):
        for name in dirs + files:
            path = Path(base) / name
            if path.is_symlink():
                raise ValueError(f"交付目录含符号链接：{path.relative_to(source)}")
            rel = path.relative_to(source).as_posix()
            safe_rel(rel)
            if path.is_file():
                size += path.stat().st_size
            elif not path.is_dir():
                raise ValueError(f"交付目录含特殊文件：{rel}")
            inventory.append((path, rel, path.is_dir()))
            if len(inventory) > max_files or size > max_bytes:
                raise ValueError("交付目录超过操作限额")
    seen = set()
    for path, rel, is_dir in inventory:
        if rel.casefold() in seen:
            raise ValueError(f"交付目录含大小写冲突路径：{rel}")
        seen.add(rel.casefold())
        target = dest / rel
        if is_dir:
            target.mkdir(parents=True, exist_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)


def package_like(path: Path) -> bool:
    return path.is_dir() and any((path / n).exists() for n in PACKAGE_DIRS)


def archive_package_root(extracted: Path, archive: Path) -> tuple[Path, str]:
    """Select the named ZIP transport root without repairing package layout.

    The reference packer archives ``clip-id/target/...``. The supplied QC takes
    a clip directory, so that one matching, sole directory is its input. Extra
    wrappers, siblings and differently named roots remain visible to manifest.
    """
    if package_like(extracted):
        return extracted, ""
    children = list(extracted.iterdir())
    if (len(children) == 1 and children[0].is_dir()
            and children[0].name == archive.stem and package_like(children[0])):
        return children[0], children[0].name + "/"
    return extracted, ""


def discover(paths: list[str], kind: str = "auto"):
    results, seen = [], set()
    for raw in paths:
        path = Path(raw).expanduser().absolute()
        if not path.exists() or path.is_file() or kind == "package" or (kind == "auto" and package_like(path)):
            found = [path]
        elif path.is_dir():
            # A direct directory argument is a batch only when immediate children
            # include ZIPs/package roots; never recursively flatten a package ZIP.
            found = [p for p in sorted(path.iterdir()) if (p.is_file() and p.suffix.lower() == ".zip") or (p.is_dir() if kind == "batch" else package_like(p))]
            if kind == "auto" and len(found) == 1 and found[0].is_dir():
                # One directory nested inside another is exactly the supplied
                # wrapper_dirs condition. Preserve it unless batch was explicit.
                found = [path]
            if not found:
                found = [path]
        else:
            found = [path]
        for p in found:
            key = str(p.resolve())
            if key not in seen:
                seen.add(key)
                results.append(p)
    return results


def audit_scripts(package: Path, out: Path):
    scripts = []
    for script in sorted(package.rglob("*.py")):
        raw = script.read_bytes()
        text = raw.decode("utf-8-sig", errors="replace")
        imports, flags = [], []
        try:
            tree = ast.parse(text)
            for node in ast.walk(tree):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    imports.extend(a.name for a in node.names) if isinstance(node, ast.Import) else imports.append(node.module or "")
                if isinstance(node, ast.Call):
                    call = ast.unparse(node.func)
                    if any(k in call for k in ("exec", "eval", "compile", "__import__", "subprocess", "system", "popen", "socket", "urlopen", "requests", "remove", "unlink", "rmtree", "write", "save", "open")):
                        flags.append({"line": node.lineno, "call": call})
            syntax_error = None
        except SyntaxError as exc:
            syntax_error = str(exc)
        scripts.append({"path": script.relative_to(package).as_posix(), "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw), "imports": sorted(set(imports)), "review_hints": flags, "syntax_error": syntax_error})
    audit = {"note": "静态提示不构成安全证明；执行前人工读取完整源码及所调用的本地模块，按精确SHA-256批准。disable-autoexec不能限制显式Python脚本权限。", "scripts": scripts}
    write_json(out / "script-audit.json", audit)
    lines = ["# 包内脚本审查材料", "", audit["note"], ""]
    for item in scripts:
        lines.extend([f"## {item['path']}", f"SHA-256: {item['sha256']}", "", "```python", (package / item["path"]).read_text(encoding="utf-8-sig", errors="replace"), "```", ""])
    (out / "script-review.md").write_text("\n".join(lines), encoding="utf-8")
    return audit


def preflight_references(package: Path):
    meta = package / "meta/meta.json"
    if meta.exists():
        try:
            payload = json.loads(meta.read_text(encoding="utf-8"))
        except ValueError:
            payload = {}
        if isinstance(payload, dict) and payload.get("scene_json_path"):
            within(package, str(payload["scene_json_path"]))
    # The original hash function follows declared paths. Bound those reads to the copy.
    for rel in ("model_3d/reconstruction/checksums.sha256", "meta/checksums.sha256"):
        p = package / rel
        if p.exists():
            for name in re.findall(r"^[0-9a-f]{64}\s+\*?(.+)$", p.read_text(encoding="utf-8", errors="replace"), re.M):
                within(package, name.strip())
    readme = package / "model_3d/reconstruction/README.md"
    if readme.exists():
        for name in re.findall(r"`([^`]+)`:\s*`[0-9a-f]{64}`", readme.read_text(encoding="utf-8", errors="replace")):
            within(package, name, readme.parent)


def kill_tree(proc):
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def launch_worker(config: Path, timeout: int, log: Path):
    kwargs = {"start_new_session": True} if os.name != "nt" else {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    with log.open("wb") as stream:
        proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "_worker", str(config)], cwd=config.parent, stdout=stream, stderr=subprocess.STDOUT, **kwargs)
        try:
            code = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            kill_tree(proc)
            proc.wait()
            return {"error": f"单包超过 {timeout}s，已终止整个进程树", "timeout": True}
    result = config.parent / "worker-result.json"
    if result.exists():
        return json.loads(result.read_text(encoding="utf-8"))
    return {"error": f"检测子进程退出码 {code}，未产生报告", "timeout": False}


def adapter():
    spec = importlib.util.spec_from_file_location('_qc094_adapter', SCRIPT_DIR / 'qc_adapter.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def raw_run(clip: Path, cfg: dict):
    """Use the exact official layer order through the shared portable adapter."""
    sys.path.insert(0, str(VENDOR))
    return adapter().run_clip(clip, qc_package='qc', output=Path(cfg['out']),
        native=cfg['native'], do_rebuild=cfg['rebuild'],
        use_vlm=cfg['mode'] == 'full' and cfg['has_key'],
        native_timeout=cfg['native_timeout'], blender=cfg.get('blender'),
        ffmpeg=cfg.get('ffmpeg'), ffprobe=cfg.get('ffprobe'))


def fps_repair_module():
    spec = importlib.util.spec_from_file_location('_qc_fps_repair', SCRIPT_DIR / 'fps_repair.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_with_fps_repair(clip: Path, cfg: dict):
    raw = raw_run(clip, cfg)
    repair = fps_repair_module()
    if not repair.needed(raw):
        return raw
    out = Path(cfg['out'])
    write_json(out / 'before-fps-repair.qc.json', raw)
    correction = repair.restore(clip, out, cfg)
    write_json(out / 'fps-restore-state.json', correction)
    if correction['status'] == 'repaired':
        checked = Path(correction['checked_clip'])
        preflight_references(checked)
        # Fresh output and native checks; never reuse the old verdict or caches.
        rerun = {**cfg, 'clip': str(checked), 'out': str(out / 'fps-recheck')}
        write_json(out / 'fps-recheck-config.json', rerun)
        raw = raw_run(checked, rerun)
        write_json(out / 'after-fps-repair.qc.json', raw)
        correction['rechecked'] = True
        if repair.needed(raw):
            correction.update(status='incomplete', reason='修复后仍检测到重复帧问题；已停止自动重试，请查看修复报告')
        write_json(out / 'fps-restore-state.json', correction)
    raw['fps_restore'] = correction
    return raw


def write_repaired_zip(clip: Path, target: Path, prefix: str):
    target.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(target, 'x', compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(clip.rglob('*')):
            if path.is_symlink():
                raise ValueError('修复副本含符号链接，未生成交付包')
            if path.is_file():
                relative = path.relative_to(clip).as_posix()
                safe_rel(relative)
                archive.write(path, prefix + relative)
    with ZipFile(target) as archive:
        bad = archive.testzip()
        if bad:
            raise ValueError('修复包回读校验失败：' + bad)
    return {'path': str(target), 'sha256': sha256(target), 'bytes': target.stat().st_size,
            'operation': 'fps_restore'}


def worker(config_path: Path):
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    temp_root = config_path.parent / "native-temp"
    temp_root.mkdir(exist_ok=True)
    import tempfile
    tempfile.tempdir = str(temp_root)
    # Secrets are supplied only through the inherited environment, never serialized.
    try:
        verify_vendor()
        raw = run_with_fps_repair(Path(cfg["clip"]), cfg)
        write_json(config_path.parent / "raw.qc.json", raw)
        write_json(config_path.parent / "worker-result.json", {"raw": "raw.qc.json"})
        return 0
    except BaseException as exc:
        traceback.print_exc()
        write_json(config_path.parent / "worker-result.json", {"error": f"{type(exc).__name__}: {exc}"})
        return 2


def classify(raw: dict | None, cfg: dict, error: str | None = None, execution_issues: list | None = None):
    if error or not raw:
        reason = error or '未产生原始检测报告'
        return {'status': 'incomplete', 'machine_status': 'incomplete', 'algorithm_exit_code': 2,
                'reasons': [reason], 'incomplete_reasons': [reason]}
    try:
        machine_status = adapter().report_status(raw)
    except ValueError as exc:
        return {'status': 'incomplete', 'machine_status': 'incomplete', 'algorithm_exit_code': 2,
                'reasons': [str(exc)], 'incomplete_reasons': [str(exc)]}
    reasons = [f"{f['id']}：{f['msg']}" for f in raw['findings'] if f.get('level') in ('fail', 'warn')]
    missing = []
    correction = raw.get('fps_restore') or {}
    if correction and (correction.get('status') != 'repaired' or not correction.get('rechecked')):
        missing.append(correction.get('reason') or '重复帧修复尚未完成')
    if not cfg.get('native'):
        missing.append('未启用 Blender，当前仅完成基础检测')
    elif not cfg.get('rebuild'):
        missing.append('恢复脚本尚未审查并批准，未执行重建')
    if cfg['mode'] == 'full' and not raw.get('reviewed_by_vlm') and not raw.get('fatal'):
        missing.append('本次请求完整视觉评审，但视觉评审没有完成')
    status = 'incomplete' if missing and machine_status != 'failed' else machine_status
    # Individual rebuild timeouts and missing alignment caches are official
    # warnings, not replacement rules. A whole-worker failure is handled above.
    return {'status': status, 'machine_status': machine_status,
            'needs_review': raw.get('needs_review', []),
            'algorithm_exit_code': {'passed': 0, 'failed': 1, 'incomplete': 2}[status],
            'reasons': reasons, 'incomplete_reasons': missing}


def summarize(output: Path, items: list[dict], provenance: dict, mode: str):
    counts = {key: sum(i["status"] == key for i in items) for key in LABEL}
    write_json(output / "summary.json", {"runner_version": "1.4.4", "mode": mode, "source": provenance, "counts": counts, "items": items})
    with (output / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["序号", "输入路径", "状态", "中文状态", "机器状态", "原始分数", "原始结论", "QC版本", "视觉评审完成", "问题原因", "未完成原因", "报告目录", "Blender版本", "Blender程序"])
        for i in items:
            runtime = i.get("blender_runtime", {})
            writer.writerow([i["index"], i["input"], i["status"], LABEL[i["status"]], i.get("machine_status"), i.get("score"), i.get("verdict"), provenance["qc_version"], i.get("reviewed_by_vlm", False), "；".join(i.get("reasons", [])), "；".join(i.get("incomplete_reasons", [])), i["report_dir"], runtime.get("version"), runtime.get("path")])
    lines = [f"# 交付包检测结果（{mode}）", "", f"基础源码ZIP标签 {provenance['archive_label_version']}；当前QC规则 {provenance['qc_version']}；Python包版本 {provenance['package_version']}。", "", f"机器通过 {counts['passed']}；不通过 {counts['failed']}；未完成 {counts['incomplete']}。", "", "与系统使用共享 QC 0.9.7（基于 0.9.4，原片有效分辨率与放大严格按原版判定）；告警与待复核项保留原文，按既定策略不单独阻断。未执行原生检查或整条任务中断记为未完成。machine 不调用豆包视觉。", ""]
    for i in items:
        lines.extend([f"## {i['index']}. {Path(i['input']).name}", "", f"状态：{LABEL[i['status']]}（{i['status']}），机器状态：{i.get('machine_status')}。原始分数：{i.get('score', '无')}；原始结论：{i.get('verdict', '无')}。", ""])
        if i.get("blender_runtime", {}).get("path"):
            runtime = i["blender_runtime"]
            lines.extend([f"Blender：{runtime['version']}；程序：{runtime['path']}。", ""])
        if i.get('corrected_package'):
            package = i['corrected_package']
            operation = '已修复重复帧并重新检测' if package.get('operation') == 'fps_restore' else '已自动补全声明'
            lines.extend([f"{operation}，请使用交付包：`{package['path']}`。",
                          f"此包检测结果：{LABEL[i['status']]}；SHA-256：`{package['sha256']}`。", ""])
        if i.get('fps_restore'):
            repair = i['fps_restore']
            lines.extend([f"重复帧处理：{repair['status']}；修复记录：`{repair.get('report', '')}`。", ""])
        lines.extend(f"- {r}" for r in i.get("reasons", []))
        lines.extend(f"- 未完成：{r}" for r in i.get("incomplete_reasons", []))
        lines.extend(["", f"报告目录：`{i['report_dir']}`", ""])
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description="共享QC算法白模交付包自检；单包或多包，源包只读，默认机器模式")
    parser.add_argument("inputs", nargs="+", help="ZIP、交付目录、包含多个包的目录或多个路径")
    parser.add_argument("--input-kind", choices=("auto", "package", "batch"), default="auto", help="目录歧义：package按原根检测；batch枚举直接子包；auto保留只有一层子包的包装目录")
    parser.add_argument("--out", type=Path, required=True, help="新输出目录；必须不存在")
    parser.add_argument("--mode", choices=("machine", "full"), default="machine", help="full会向官方方舟API发送原片和白模；machine完全不调用VLM")
    parser.add_argument("--config", type=Path, help="可选JSON配置，仅支持 ark_api_key 字段，环境变量优先")
    parser.add_argument("--inspect-only", action="store_true", help="仅安全复制/解压并输出所有包内Python源码和哈希，不执行算法")
    parser.add_argument("--native", action="store_true", help="启用原生Blender骨骼探测及已审查脚本重建，串行运行")
    parser.add_argument("--blender", help="Blender可执行文件路径；需要 --native")
    parser.add_argument("--blender-config", type=Path, help="可选 Blender 多版本配置 JSON；原生检测逐包自动匹配版本")
    parser.add_argument("--ffmpeg", help="ffmpeg可执行文件路径")
    parser.add_argument("--ffprobe", help="ffprobe可执行文件路径")
    parser.add_argument("--approved-script-sha256", action="append", default=[], metavar="SHA256", help="人工读完完整重建脚本及本地模块后批准的精确哈希，可重复")
    parser.add_argument("--clip-timeout", type=int, default=1800, help="单包整个进程树超时秒数，默认1800")
    parser.add_argument("--native-timeout", type=int, default=600, help="每次Blender子进程超时秒数，默认600")
    parser.add_argument("--max-unpacked-gb", type=float, default=100, help="复制/解压体积操作限额，不是QC阈值")
    parser.add_argument("--max-files", type=int, default=100000, help="单包文件操作限额，不是QC阈值")
    args = parser.parse_args(argv)
    if args.clip_timeout <= 0 or args.native_timeout <= 0 or args.max_unpacked_gb <= 0 or args.max_files <= 0:
        parser.error("超时和操作限额必须大于0")
    if any(not re.fullmatch(r"[0-9a-fA-F]{64}", h) for h in args.approved_script_sha256):
        parser.error("批准哈希必须是64位十六进制SHA-256")
    for field in ("blender", "ffmpeg", "ffprobe"):
        option = getattr(args, field)
        if option:
            executable = Path(option).expanduser().resolve()
            if not executable.is_file():
                parser.error(f"可执行文件不存在：{option}")
            setattr(args, field, str(executable))
    if (args.blender or args.blender_config) and not args.native:
        parser.error("--blender / --blender-config 需要 --native")
    output = args.out.expanduser().resolve()
    if output.exists():
        parser.error("--out 必须是不存在的新目录，以避免覆盖此前结果")
    inputs = discover(args.inputs, args.input_kind)
    for p in inputs:
        if p.is_dir() and output.is_relative_to(p.resolve()):
            parser.error("输出目录不能位于输入交付目录内")
    try:
        provenance = verify_vendor()
        if args.config:
            config = json.loads(args.config.read_text(encoding="utf-8"))
            if set(config) - {"ark_api_key"}:
                parser.error("配置只支持 ark_api_key；模型、评分与阈值保持原版")
            if not os.environ.get("ARK_API_KEY") and config.get("ark_api_key"):
                os.environ["ARK_API_KEY"] = str(config["ark_api_key"])
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    output.mkdir(parents=True)
    write_json(output / "run.json", {"runner_version": "1.4.4", "inputs": [str(p) for p in inputs], "mode": args.mode, "native": args.native, "secret_logged": False, "source_archive_sha256": provenance["source_archive_sha256"], "qc_version": provenance["qc_version"], "duplicate_frame_repair": "fps_restore.py; once then fresh QC"})
    approved = {h.lower() for h in args.approved_script_sha256}
    items = []
    for index, source in enumerate(inputs, 1):
        name = re.sub(r"[^\w.-]+", "_", source.stem)[:80] or "package"
        report_dir = output / f"{index:04d}_{name}"
        report_dir.mkdir()
        child_name = source.stem if source.is_file() else source.name
        try:
            safe_rel(child_name)
        except ValueError:
            child_name = "package"
        clip = report_dir / "input-copy" / child_name
        base = {"index": index, "input": str(source), "report_dir": str(report_dir), "input_sha256": None, "score": None, "verdict": None, "reviewed_by_vlm": False}
        try:
            clip.mkdir(parents=True)
            if source.is_symlink():
                raise ValueError("输入路径不能是符号链接")
            if source.is_file() and source.suffix.lower() == ".zip":
                base["input_sha256"] = sha256(source)
                extract(source, clip, int(args.max_unpacked_gb * 1024**3), args.max_files)
                clip, prefix = archive_package_root(clip, source)
                base["archive_prefix"] = prefix
            elif source.is_dir():
                copy_package(source, clip, int(args.max_unpacked_gb * 1024**3), args.max_files)
            else:
                raise ValueError("输入不存在或不是ZIP/交付目录")
            preflight_references(clip)
            audit = audit_scripts(clip, report_dir)
            recon = next((s for s in audit["scripts"] if s["path"] == "model_3d/reconstruction/reconstruct.py"), None)
            rebuild = bool(args.native and recon and all(not s["syntax_error"] and s["sha256"] in approved for s in audit["scripts"]))
            selected = args.blender
            if args.native and not args.inspect_only:
                runtime = blender_runtime()
                selection = runtime.select(runtime.requirements(clip), explicit=args.blender,
                                           config_path=args.blender_config, search_roots=(SKILL_DIR / "tools",))
                selected = selection["path"]
                base["blender_runtime"] = selection
                write_json(report_dir / "blender-runtime.json", selection)
            cfg = {"clip": str(clip), "out": str(report_dir), "mode": args.mode, "native": args.native, "blender": selected, "ffmpeg": args.ffmpeg, "ffprobe": args.ffprobe, "has_key": bool(os.environ.get("ARK_API_KEY", "").strip()), "rebuild": rebuild, "approved_script_sha256": sorted(approved), "rebuild_reason": "未启用native或重建脚本未按完整源码审查并批准SHA-256", "native_timeout": args.native_timeout}
            write_json(report_dir / "worker-config.json", cfg)
            if args.inspect_only:
                result = classify(None, cfg, "仅生成审查材料，未执行QC")
            else:
                outcome = launch_worker(report_dir / "worker-config.json", args.clip_timeout, report_dir / "worker.log")
                raw_path = report_dir / "raw.qc.json"
                raw = json.loads(raw_path.read_text(encoding="utf-8")) if raw_path.exists() else None
                issues_path = report_dir / "execution-issues.json"
                issues = json.loads(issues_path.read_text(encoding="utf-8")) if issues_path.exists() else []
                result = classify(raw, cfg, outcome.get("error"), issues)
                if raw:
                    base.update(score=raw.get("score"), verdict=raw.get("verdict"), reviewed_by_vlm=raw.get("reviewed_by_vlm", False))
                    correction = raw.get('fps_restore') or {}
                    if correction:
                        base['fps_restore'] = correction
                    supplement = raw.get('declaration_supplement') or {}
                    if correction.get('status') == 'repaired' and correction.get('rechecked'):
                        corrected_path = report_dir / 'fps-repaired' / (child_name + '.zip')
                        corrected = write_repaired_zip(Path(correction['checked_clip']), corrected_path, base.get('archive_prefix', ''))
                        base['corrected_package'] = {**corrected, 'qc_status': result['status']}
                        base['checked_package_sha256'] = corrected['sha256']
                    elif not correction and supplement.get('status') == 'applied':
                        corrected_dir = report_dir / 'supplemented'
                        corrected_dir.mkdir()
                        corrected_path = corrected_dir / (child_name + '.zip')
                        original_zip = source
                        temporary_zip = None
                        try:
                            if source.is_dir():
                                # Build this only for declaration corrections;
                                # verify the original metadata against the
                                # recorded pre-QC hash before promoting bytes.
                                temporary_zip = report_dir / 'directory-original.zip'
                                with ZipFile(temporary_zip, 'x') as z:
                                    for member in sorted(source.rglob('*')):
                                        if member.is_symlink():
                                            raise ValueError('原目录含符号链接，未生成补全包')
                                        if member.is_file():
                                            z.write(member, member.relative_to(source).as_posix())
                                original_zip = temporary_zip
                            corrected = adapter().write_supplemented_zip(original_zip, clip,
                                corrected_path, supplement, prefix=base.get('archive_prefix', ''))
                            base['corrected_package'] = {**corrected, 'path': str(corrected_path),
                                                         'qc_status': result['status']}
                            base['checked_package_sha256'] = corrected['sha256']
                        finally:
                            if temporary_zip:
                                temporary_zip.unlink(missing_ok=True)
        except Exception as exc:
            if getattr(exc, "status", None):
                base["runtime_error_status"] = exc.status
                base["blender_runtime"] = {"error": str(exc), **getattr(exc, "details", {})}
            result = classify(None, {}, f"准备或运行失败：{type(exc).__name__}: {exc}")
        item = {**base, **result}
        write_json(report_dir / "result.json", item)
        items.append(item)
        summarize(output, items, provenance, args.mode)
        print(f"[{index}/{len(inputs)}] [{args.mode}] {source.name}：{LABEL[item['status']]}；原始分数 {item.get('score')}；原始结论 {item.get('verdict')}", flush=True)
        if item.get('corrected_package'):
            print(f"使用检测后的副本：{item['corrected_package']['path']}（{LABEL[item['status']]}）", flush=True)
    print(f"报告：{output / 'report.md'}", flush=True)
    return 1 if any(i["status"] == "failed" for i in items) else (2 if any(i["status"] == "incomplete" for i in items) else 0)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "_worker":
        raise SystemExit(worker(Path(sys.argv[2])))
    raise SystemExit(main())
