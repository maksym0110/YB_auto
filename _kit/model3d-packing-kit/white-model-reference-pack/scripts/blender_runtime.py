"""Select a locally trusted Blender by input version; never change QC or data.

This file is also shipped verbatim with the independent QC runner. Executable
paths come only from the operator's config, CLI, PATH and installation roots.
Package metadata supplies version numbers, never a program path.
"""
from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

DEFAULT_VERSION = '5.2.3'
_PROBES = {}


class RuntimeSelectionError(ValueError):
    def __init__(self, message, status='needs_matching_blender', details=None):
        super().__init__(message)
        self.status = status
        self.details = details or {}


def version(value):
    match = re.fullmatch(r'(?:Blender\s+)?(\d+)\.(\d+)(?:\.(\d+))?(?:\s+LTS)?', str(value).strip())
    if not match:
        raise RuntimeSelectionError('Blender 版本资料无法识别：' + str(value), 'version_metadata_invalid')
    return tuple(int(x) if x is not None else None for x in match.groups())


def version_text(value):
    return '.'.join(str(x) for x in value if x is not None)


def blend_version(path):
    """Read only a decompressed header, including the newer 17-byte format."""
    with Path(path).open('rb') as raw:
        prefix = raw.read(4)
        raw.seek(0)
        if prefix.startswith(b'\x1f\x8b'):
            with gzip.GzipFile(fileobj=raw) as stream:
                header = stream.read(32)
        elif prefix == b'\x28\xb5\x2f\xfd':
            try:
                import zstandard
            except ImportError:
                raise RuntimeSelectionError(
                    '读取压缩工程的版本需要 zstandard，请先安装本技能 requirements.txt 中的运行依赖。',
                    'needs_tool') from None
            with zstandard.ZstdDecompressor().stream_reader(raw) as stream:
                header = stream.read(32)
        else:
            header = raw.read(32)
    match = re.match(rb'^BLENDER.{0,8}?v(\d{4}|\d{3})', header)
    if not match:
        return None
    digits = match.group(1).decode('ascii')
    return (int(digits[:-2]), int(digits[-2:]), None)


def _json(path):
    try:
        data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    except (OSError, ValueError, UnicodeError) as exc:
        raise RuntimeSelectionError('无法读取版本资料：' + str(path), 'version_metadata_invalid') from exc
    if not isinstance(data, dict):
        raise RuntimeSelectionError('版本资料应为 JSON 对象：' + str(path), 'version_metadata_invalid')
    return data


def _inside(root, relative):
    if not isinstance(relative, str) or '\\' in relative or ':' in relative:
        raise RuntimeSelectionError('包内版本资料的引用路径无效。', 'version_metadata_invalid')
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise RuntimeSelectionError('包内版本资料引用了交付目录之外的文件。', 'version_metadata_invalid')
    return path


def requirements(root=None, blend=None):
    """Compare declarations to the selected file header without opening Blender."""
    root = Path(root).resolve() if root is not None else None
    blend = Path(blend).resolve() if blend is not None else None
    roots = [root] if root else []
    if blend:
        roots += [blend.parent]
        if blend.parent.name == 'model_3d':
            roots.append(blend.parent.parent)
    roots = list(dict.fromkeys(roots))
    package = next((p for p in roots if (p / 'meta/meta.json').is_file()), root)
    records = []

    def add(source, value):
        if value is not None and value != '':
            records.append({'source': str(source), 'version': version_text(version(value))})

    scene = None
    if package:
        meta_path = package / 'meta/meta.json'
        if meta_path.is_file():
            meta = _json(meta_path)
            add(meta_path, meta.get('blender_version'))
            if meta.get('scene_json_path'):
                scene = _inside(package, meta['scene_json_path'])
            if blend is None and isinstance(meta.get('model_3d'), str):
                candidate = _inside(package, meta['model_3d'])
                if candidate.is_file():
                    blend = candidate
        if scene is None:
            scene = package / 'model_3d/reconstruction/scene.json'
    if blend:
        sibling = blend.parent / 'reconstruction/scene.json'
        if scene is None or not scene.is_file():
            scene = sibling
    if scene and scene.is_file():
        add(scene, _json(scene).get('blender'))
    if blend is None and package and (package / 'model_3d').is_dir():
        files = list((package / 'model_3d').glob('*.blend'))
        if len(files) == 1:
            blend = files[0]
    if blend and blend.is_file():
        try:
            header = blend_version(blend)
        except RuntimeSelectionError:
            raise
        except (OSError, EOFError, ValueError) as exc:
            raise RuntimeSelectionError('无法读取工程版本，请检查工程是否完整：' + str(blend),
                                        'version_metadata_invalid') from exc
        if header:
            add(blend, version_text(header))
    series = {version(row['version'])[:2] for row in records}
    if len(series) > 1:
        raise RuntimeSelectionError('工程、JSON 或元数据声明的 Blender 版本不一致，请先核对配套文件。',
                                    'version_conflict', {'evidence': records})
    preferred = next((r['version'] for r in reversed(records) if version(r['version'])[2] is not None), None)
    return {'series': version_text((*next(iter(series)), None)) if series else None,
            'preferred_version': preferred, 'evidence': records}


def load_config(path=None):
    explicit = path or os.environ.get('WHITE_MODEL_BLENDER_CONFIG')
    config = Path(explicit).expanduser() if explicit else Path.home() / '.white-model/blender-runtimes.json'
    config = config.resolve()
    if not config.exists() and not explicit:
        return {'default': DEFAULT_VERSION, 'runtimes': {}, 'config_path': None}
    data = _json(config)
    if set(data) - {'default', 'runtimes'} or not isinstance(data.get('runtimes', {}), dict):
        raise RuntimeSelectionError('Blender 配置只支持 default 和 runtimes。', 'invalid_runtime_config')
    default = data.get('default', DEFAULT_VERSION)
    version(default)
    paths = {}
    for label, raw in data.get('runtimes', {}).items():
        version(label)
        if not isinstance(raw, str) or not raw.strip():
            raise RuntimeSelectionError('请为每个 Blender 版本填写本机程序路径。', 'invalid_runtime_config')
        target = Path(raw).expanduser()
        paths[label] = str(target if target.is_absolute() else config.parent / target)
    return {'default': default, 'runtimes': paths, 'config_path': str(config)}


def _executable(raw):
    path = Path(raw).expanduser()
    if path.suffix == '.app':
        path = path / 'Contents/MacOS/Blender'
    elif path.is_dir():
        path = path / ('blender.exe' if os.name == 'nt' else 'blender')
    return path.resolve()


def _candidates(config, search_roots=()):
    values = [(p, label) for label, p in config['runtimes'].items()]
    values += [(os.environ.get('BLENDER_BIN'), None), (shutil.which('blender'), None)]
    for base in [Path('/Applications'), Path.home() / 'Applications']:
        values.extend((p, None) for p in sorted(base.glob('Blender*.app')))
    for var in ('ProgramFiles', 'ProgramFiles(x86)', 'LOCALAPPDATA'):
        if os.environ.get(var):
            base = Path(os.environ[var])
            for pattern in ('Blender Foundation/Blender */blender.exe',
                            'Programs/Blender Foundation/Blender */blender.exe'):
                values.extend((p, None) for p in sorted(base.glob(pattern)))
    for base in map(Path, search_roots):
        values.extend((base / name, None) for name in ('blender', 'blender.exe', 'Blender.app'))
        for pattern in ('Blender*.app', 'blender*/blender', 'blender*/blender.exe'):
            values.extend((p, None) for p in sorted(base.glob(pattern)))
    values.extend((Path(p), None) for p in ('/usr/local/bin/blender', '/opt/homebrew/bin/blender',
                                          '/usr/bin/blender', '/snap/bin/blender'))
    seen = set()
    for raw, label in values:
        if not raw:
            continue
        path = _executable(raw)
        key = os.path.normcase(str(path))
        if path.is_file() and key not in seen:
            seen.add(key)
            yield path, label


def probe(path):
    path = _executable(path)
    if not path.is_file():
        raise RuntimeSelectionError('找不到 Blender 程序：' + str(path), 'needs_tool')
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    if key not in _PROBES:
        kwargs = {'creationflags': getattr(subprocess, 'CREATE_NO_WINDOW', 0)} if os.name == 'nt' else {}
        try:
            result = subprocess.run([str(path), '--version'], stdin=subprocess.DEVNULL,
                                    capture_output=True, timeout=15,
                                    env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'}, **kwargs)
            match = re.search(rb'(?m)^Blender (\d+\.\d+\.\d+)(?:\s|$)', result.stdout)
            if result.returncode or not match:
                raise RuntimeSelectionError('Blender 无法启动或没有返回版本号：' + str(path), 'needs_tool')
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeSelectionError('Blender 启动失败或被系统拦截：' + str(path), 'needs_tool') from exc
        _PROBES[key] = {'path': str(path), 'version': match.group(1).decode('ascii')}
    return dict(_PROBES[key])


def inventory(config_path=None, *, explicit=None, search_roots=()):
    config = load_config(config_path)
    rows, errors = [], []
    choices = [(_executable(explicit), None)] if explicit else _candidates(config, search_roots)
    for path, label in choices:
        try:
            row = probe(path)
            if label and version(row['version'])[:2] != version(label)[:2]:
                raise RuntimeSelectionError('配置写的是 ' + label + '，实际程序是 ' + row['version'],
                                            'invalid_runtime_config')
            rows.append(row)
        except RuntimeSelectionError as exc:
            errors.append({'path': str(path), 'reason': str(exc)})
    return {'default': config['default'], 'config_path': config['config_path'],
            'available': rows, 'unavailable': errors}


def select(required=None, *, explicit=None, config_path=None, search_roots=()):
    required = required or {'series': None, 'preferred_version': None, 'evidence': []}
    found = inventory(config_path, explicit=explicit, search_roots=search_roots)
    preferred = required.get('preferred_version') or (found['default'] if not required.get('series') else None)
    if explicit and not required.get('evidence') and found['available']:
        preferred = found['available'][0]['version']
    series = version(required['series'] or preferred)[:2]
    matches = [r for r in found['available'] if version(r['version'])[:2] == series]
    # With no source-version evidence, retain the configured exact default.
    if not explicit and not required.get('evidence') and version(found['default'])[2] is not None:
        matches = [r for r in matches if r['version'] == found['default']]
    if not matches:
        want = required.get('preferred_version') or required.get('series') or found['default']
        available = '、'.join(r['version'] for r in found['available']) or '未找到可用版本'
        message = ('这份材料需要 Blender ' + want + '，当前可用：' + available +
                   '。请安装配套版本或在 blender-runtimes.json 中配置已有程序；这是运行环境未匹配，不表示交付包损坏。')
        raise RuntimeSelectionError(message, 'needs_matching_blender',
                                    {**found, 'required': required})
    matches.sort(key=lambda r: (r['version'] == preferred, version(r['version'])), reverse=True)
    chosen = matches[0]
    return {'path': chosen['path'], 'version': chosen['version'], 'required': required,
            'selection': 'explicit' if explicit else ('exact' if chosen['version'] == preferred else 'same_series'),
            'default': found['default'], 'config_path': found['config_path'],
            'fallback_to_other_series': False}
