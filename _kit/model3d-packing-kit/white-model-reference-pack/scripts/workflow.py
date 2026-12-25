#!/usr/bin/env python3
"""One portable command entry for three separate white-model operations."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys


HELP = """白模打包、自检、上传：三个步骤独立执行。

  python white-model.py pack 工程.blend --source 原片.mp4 --out 打包输出
  python white-model.py qc 交付包.zip --mode machine --out 新检测目录
  python white-model.py configure
  python white-model.py inspect --package 交付包.zip
  python white-model.py upload --package 交付包.zip --metadata-file 电影资料.json

可用 --from-pack 打包运行目录/result.json 代替再次寻找 ZIP：
  python white-model.py qc --from-pack 打包运行目录 --mode machine --out 新检测目录
  python white-model.py upload --from-pack 打包运行目录 --metadata-file 电影资料.json

pack 只检查文件和 JSON；qc 使用提供的原算法；upload 不重复完整 QC。
打包和原生自检按每包工程版本选择 Blender；默认 5.2.3。
自检分数和原结论保留；机器检测执行完成不等于完整验收通过。
每个命令后加 --help 查看该步骤全部参数。
其他命令：plan、verify、doctor、profiles、status。
"""


def skills_directory() -> Path:
    location = Path(__file__).resolve()
    if location.parent.name == 'scripts' and location.parent.parent.name == 'white-model-reference-pack':
        return location.parent.parent.parent
    return location.parent


def package_from_result(raw: str) -> Path:
    report_file = Path(raw).expanduser().resolve()
    if report_file.is_dir():
        report_file /= 'result.json'
    try:
        report = json.loads(report_file.read_text(encoding='utf-8-sig'))
        if report.get('schema') != 'bingzi.reference-package-result/1':
            raise ValueError('不是标准样包打包记录。')
        if report.get('status') != 'packaged' or report.get('packaged') is not True:
            raise ValueError('打包尚未成功，请先完成打包。')
        package = report['package']
        path = Path(package['path']).expanduser()
        if not path.is_absolute():
            raise ValueError('打包记录中的 ZIP 路径不完整，请直接使用实际 ZIP 路径。')
        if not path.is_file() or path.suffix.lower() != '.zip':
            raise ValueError('打包记录对应的 ZIP 已移动或不存在，请直接使用实际 ZIP 路径。')
        if type(package['bytes']) is not int or package['bytes'] <= 0 or path.stat().st_size != package['bytes']:
            raise ValueError('ZIP 与打包记录不一致，请确认后使用实际 ZIP 路径。')
        value = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                value.update(block)
        if value.hexdigest() != package['sha256']:
            raise ValueError('ZIP 在打包后被修改，请确认文件后重新打包。')
        return path.resolve()
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError('无法读取完整打包记录，请直接使用实际 ZIP 路径。') from exc


def approved_reconstruction_hashes(root):
    """Trust local paired recovery programs, never a candidate's declaration."""
    scripts = Path(root) / 'white-model-reference-pack/scripts'
    spec = importlib.util.spec_from_file_location('_white_model_trusted_codec_bundle', scripts/'codec_bundle.py')
    if not spec or not spec.loader:
        raise ValueError('恢复程序缺失，请重新安装完整打包技能。')
    bundle = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bundle)
    legacy = hashlib.sha256((scripts/'scene_codec.py').read_bytes()).hexdigest()
    current = hashlib.sha256(bundle.source().encode('utf-8')).hexdigest()
    return list(dict.fromkeys([legacy, current]))


def build_command(argv, *, skills_root=None, python=None):
    args = list(argv)
    if not args:
        raise ValueError('请选择 pack、qc 或 upload。')
    action = args.pop(0)
    root = Path(skills_root) if skills_root is not None else skills_directory()
    if action in {'pack', 'plan', 'verify', 'doctor'}:
        skill, entry, prefix = 'white-model-reference-pack', 'run.py', [action]
    elif action == 'qc':
        skill, entry, prefix = 'white-model-script-qc', 'run_qc.py', []
    elif action in {'upload', 'configure', 'inspect', 'status', 'profiles'}:
        skill, entry = 'white-model-upload-verified', 'run.py'
        prefix = ['submit' if action == 'upload' else action]
    else:
        raise ValueError('未知步骤：' + action + '。可用 pack、qc、upload；加 --help 查看说明。')
    if '--from-pack' in args:
        if action not in {'qc', 'upload', 'inspect'}:
            raise ValueError('--from-pack 只用于 qc、upload 或 inspect。')
        if args.count('--from-pack') != 1:
            raise ValueError('--from-pack 只能指定一次。')
        offset = args.index('--from-pack')
        if offset + 1 >= len(args) or args[offset + 1].startswith('--'):
            raise ValueError('--from-pack 后需要打包运行目录或 result.json。')
        raw = args[offset + 1]
        del args[offset:offset + 2]
        if action in {'upload', 'inspect'} and any(a == '--package' or a.startswith('--package=') for a in args):
            raise ValueError('--from-pack 与 --package 只选一个。')
        package = str(package_from_result(raw))
        args = ([package] if action == 'qc' else ['--package', package]) + args
    script = root / skill / 'scripts' / entry
    if not script.is_file():
        raise ValueError('缺少 ' + skill + '，请将三个技能并列安装或保留分发包中的目录结构。')
    if action == 'qc' and not any(a in {'-h', '--help', '--inspect-only'} for a in args):
        for value in approved_reconstruction_hashes(root):
            args += ['--approved-script-sha256', value]
    return [python or sys.executable, str(script), *prefix, *args]


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in {'-h', '--help'}:
        print(HELP)
        return 0
    try:
        command = build_command(args)
        return subprocess.run(command, env={**os.environ, 'PYTHONUTF8': '1', 'PYTHONDONTWRITEBYTECODE': '1'}, check=False).returncode
    except (ValueError, OSError) as exc:
        print(json.dumps({'status': '未执行', 'reason': str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
