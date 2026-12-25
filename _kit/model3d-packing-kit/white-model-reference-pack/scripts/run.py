#!/usr/bin/env python3
"""Build a reference-shaped delivery using only Python, Blender and FFmpeg."""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import uuid
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SCHEMA = 'bingzi.reference-package-result/1'
_BLENDER_RUNTIME = None
ACTOR_LINK_KEYS = ('actor_links', 'actors', 'people', 'persons')
FRAME_MAP_KEYS = ('source_frames_0based', 'source_frame_range', 'frame_mapping', 'frame_offset', 'source_frame_start')
PICTURE_MAP_KEYS = ('logo_crop', 'crop', 'letterbox', 'padding', 'picture_mapping')


def blender_runtime():
    global _BLENDER_RUNTIME
    if _BLENDER_RUNTIME is None:
        spec = importlib.util.spec_from_file_location('_reference_blender_runtime', HERE / 'blender_runtime.py')
        _BLENDER_RUNTIME = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_BLENDER_RUNTIME)
    return _BLENDER_RUNTIME


def select_blender(root=None, blend=None, explicit=None, config=None):
    runtime = blender_runtime()
    try:
        return runtime.select(runtime.requirements(root, blend), explicit=explicit, config_path=config,
                              search_roots=(ROOT / 'tools',))
    except runtime.RuntimeSelectionError as exc:
        raise Stop(str(exc), exc.status) from exc


class Stop(Exception):
    def __init__(self, reason, status='needs_material'):
        super().__init__(reason)
        self.status = status


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    with Path(path).open(encoding='utf-8-sig') as stream:
        return json.load(stream)


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write('\n')


def sha(path):
    with Path(path).open('rb') as stream:
        value = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(chunk)
        return value.hexdigest()


def bound(path):
    path = Path(path).resolve()
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': sha(path)}


def toolkit():
    return {p.relative_to(ROOT).as_posix(): sha(p) for folder in ('scripts', 'references')
            for p in sorted((ROOT / folder).rglob('*'))
            if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py', '.json', '.md')}


def tool(name, explicit=None):
    if name == 'blender':
        return select_blender(explicit=explicit)['path']
    if explicit:
        path = Path(explicit).expanduser()
        if path.is_file():
            return str(path.resolve())
        raise Stop('找不到指定程序：' + str(path), 'needs_tool')
    value = shutil.which(name)
    if value:
        return value
    guesses = []
    if name == 'blender':
        guesses.append(Path('/Applications/Blender.app/Contents/MacOS/Blender'))
        for var in ('ProgramFiles', 'ProgramFiles(x86)', 'LOCALAPPDATA'):
            base = Path(os.environ.get(var, '/__missing__'))
            guesses.extend(sorted(base.glob('Blender Foundation/Blender */blender.exe'), reverse=True))
            guesses.extend(sorted(base.glob('Programs/Blender Foundation/Blender */blender.exe'), reverse=True))
    for base in [ROOT / 'tools', Path.home() / 'scoop/apps/ffmpeg/current/bin',
                 Path('/usr/local/bin'), Path('/opt/homebrew/bin')]:
        guesses.extend((base / name, base / (name + '.exe')))
    for path in guesses:
        if path.is_file():
            return str(path)
    raise Stop('请安装或指定 ' + name + '；当前电脑未找到该程序。', 'needs_tool')


def call(args, log, timeout=1800, stdout_path=None):
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('xb') as errors:
        output = Path(stdout_path).open('xb') if stdout_path else errors
        kwargs = {'creationflags': getattr(subprocess, 'CREATE_NO_WINDOW', 0)} if os.name == 'nt' else {}
        try:
            proc = subprocess.run([str(x) for x in args], stdin=subprocess.DEVNULL,
                                  stdout=output, stderr=errors, timeout=timeout,
                                  env={**os.environ, 'OMP_NUM_THREADS': '1', 'PYTHONDONTWRITEBYTECODE': '1'}, **kwargs)
        except subprocess.TimeoutExpired:
            raise Stop('处理超过等待时间，记录已保留：' + str(log), 'incomplete')
        finally:
            if output is not errors:
                output.close()
    if proc.returncode:
        tail = log.read_text(errors='replace')[-2000:]
        raise Stop('工具没有完成本步骤，请查看记录：' + str(log) + '\n' + tail, 'tool_error')


def command_json(args, log):
    target = Path(str(log) + '.json')
    call(args, log, stdout_path=target)
    return read(target)


def safe_members(archive):
    names = set()
    total = 0
    for info in archive.infolist():
        name = info.filename
        path = PurePosixPath(name)
        if ('\\' in name or ':' in name or path.is_absolute() or '..' in path.parts
                or not path.parts or (info.external_attr >> 16) & 0o170000 == 0o120000):
            raise Stop('压缩包含有不安全的文件路径：' + name, 'invalid_input')
        key = path.as_posix().casefold().rstrip('/')
        if key in names:
            raise Stop('压缩包有重名文件，在 Windows 上会相互覆盖：' + name, 'invalid_input')
        names.add(key)
        total += info.file_size
    return total


def unpack(path, target):
    with zipfile.ZipFile(path) as archive:
        total = safe_members(archive)
        if shutil.disk_usage(target.parent).free < total + 128 * 1024**2:
            raise Stop('空间不足，完整解压需要至少 ' + str(round(total / 1024**3, 2)) + ' GiB。', 'needs_space')
        archive.extractall(target)


def candidates(root, suffix):
    return sorted(p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in suffix
                  and not p.name.startswith(('._', '.')) and '__MACOSX' not in p.parts)


def choose_explicit(explicit, base):
    if not explicit:
        return None
    path = Path(explicit).expanduser()
    if not path.is_absolute():
        path = base / path
    if not path.is_file():
        raise Stop('找不到输入文件：' + str(path))
    return path.resolve()


def discovery(ns, work=None):
    source = Path(ns.input).expanduser().resolve()
    if not source.exists():
        raise Stop('输入不存在：' + str(source))
    if source.is_file() and source.suffix.lower() == '.zip':
        if work is None:
            with zipfile.ZipFile(source) as archive:
                total = safe_members(archive)
                return {'input': str(source), 'archive': True, 'expanded_bytes': total,
                        'entries': len(archive.infolist()), 'next': 'pack 命令会在新的工作目录解压并识别材料'}
        root = work / 'input'
        root.mkdir()
        unpack(source, root)
    elif source.is_file() and source.suffix.lower() == '.blend':
        root = source.parent
    elif source.is_dir():
        root = source
    else:
        raise Stop('请选择 Blender 工程、交付目录或 ZIP。')
    blend = choose_explicit(getattr(ns, 'blend', None), root)
    if blend is None and source.suffix.lower() == '.blend' and source.is_file():
        blend = source
    if blend is None:
        options = candidates(root, {'.blend'})
        if len(options) != 1:
            raise Stop('找到 ' + str(len(options)) + ' 个 Blender 工程，请用 --blend 指定主工程。')
        blend = options[0]
    videos = candidates(root, {'.mp4', '.mov', '.mkv', '.avi', '.m4v'})
    source_video = choose_explicit(getattr(ns, 'source', None), root)
    white = choose_explicit(getattr(ns, 'white_model', None), root)

    def match(names, directory):
        exact = [p for p in videos if p.name.lower() in names]
        if len(exact) == 1:
            return exact[0]
        scoped = [p for p in videos if p.parent.name.lower() == directory]
        return scoped[0] if len(scoped) == 1 else None

    source_video = source_video or match({'original.mp4', 'source.mp4', '原片.mp4', '原视频.mp4'}, 'target')
    white = white or match({'blendervid.mp4', 'white_model.mp4', '白模.mp4', '白模视频.mp4'}, 'white_model')
    if source_video is None:
        remaining = [p for p in videos if p != white and 'comparison' not in p.name.lower()
                     and '对比' not in p.name]
        if len(remaining) == 1:
            source_video = remaining[0]
    if source_video is None:
        raise Stop('没有唯一识别到原视频，请用 --source 指定；不会把对比视频当原片。')
    package_id = getattr(ns, 'package_id', None) or blend.stem
    if (not package_id or package_id in ('.', '..') or re.search(r'[\\/:*?"<>|\x00-\x1f]', package_id)
            or package_id.endswith((' ', '.')) or package_id.upper() in {'CON', 'PRN', 'AUX', 'NUL'}
            or re.fullmatch(r'(?:COM|LPT)[1-9]', package_id.upper())):
        raise Stop('包名含有 Windows 不支持的字符，请用 --id 设置。')
    return {'input': str(source), 'root': str(root), 'blend': str(blend.resolve()),
            'source': str(source_video.resolve()), 'white_model': str(white.resolve()) if white else None,
            'id': package_id, 'will_render_white_model': white is None,
            'will_create': ['comparison/comparison.mp4', 'meta/meta.json', 'meta/README.md',
                            'model_3d/reconstruction/scene.json', 'model_3d/reconstruction/reconstruct.py',
                            'model_3d/reconstruction/README.md']}


def native(tools, blend, action, output, logs, scene=None, timeout=1800):
    cmd = [tools['blender'], '--background', '--factory-startup', '--disable-autoexec',
           '--threads', '1', '--python-exit-code', '1', str(blend),
           '--python', str(HERE / 'blender_ops.py'), '--', action, '--out', str(output)]
    if scene:
        cmd += ['--scene', scene]
    call(cmd, logs, timeout)


def media(path, tools, log):
    d = command_json([tools['ffprobe'], '-v', 'error', '-select_streams', 'v:0', '-count_frames',
                      '-show_streams', '-show_frames', '-show_entries',
                      'stream=width,height,avg_frame_rate,r_frame_rate,time_base,nb_read_frames,duration,sample_aspect_ratio:'
                      'frame=best_effort_timestamp_time', '-of', 'json', str(path)], log)
    if len(d.get('streams', [])) != 1:
        raise Stop('视频中没有可读画面：' + str(path), 'invalid_media')
    stream = d['streams'][0]
    stamps = [float(f['best_effort_timestamp_time']) for f in d.get('frames', [])
              if 'best_effort_timestamp_time' in f]
    count = int(stream.get('nb_read_frames', len(stamps)))
    if not stamps or len(stamps) != count or any(not math.isfinite(x) for x in stamps):
        raise Stop('视频帧时间无法完整读取：' + str(path), 'invalid_media')
    if any(b <= a for a, b in zip(stamps, stamps[1:])):
        raise Stop('视频画面时间顺序异常：' + str(path), 'invalid_media')
    stamp0 = stamps[0]
    audio = command_json([tools['ffprobe'], '-v', 'error', '-select_streams', 'a:0', '-show_streams',
                          '-of', 'json', str(path)], Path(str(log) + '.audio'))
    return {'width': stream['width'], 'height': stream['height'], 'frames': count,
            'fps': stream.get('avg_frame_rate'), 'sample_aspect_ratio': stream.get('sample_aspect_ratio', '1:1'),
            'timestamps': stamps, 'time_base': stream.get('time_base'), 'audio': audio.get('streams', []),
            'duration': float(stream.get('duration', 0) or 0)}


def sample_ratio(video):
    value = video.get('sample_aspect_ratio')
    if value in (None, '', 'N/A', '0:1'):
        return Fraction(1)
    try:
        ratio = Fraction(str(value).replace(':', '/'))
        if ratio <= 0:
            raise ValueError('nonpositive ratio')
        return ratio
    except (ValueError, ZeroDivisionError):
        raise Stop('视频的像素宽高比无法读取，请检查配套素材。', 'invalid_media')


def media_equal(a, b):
    # Packaging correspondence only: fields directly observed in the reference metadata.
    return (a['width'], a['height'], a['frames'], Fraction(a['fps']), sample_ratio(a)) == \
        (b['width'], b['height'], b['frames'], Fraction(b['fps']), sample_ratio(b))


def remux_white(white, original, output, tools, logs, timeout):
    # Keep white video frames; replace its audio with the actual source track.
    call([tools['ffmpeg'], '-v', 'error', '-nostdin', '-threads', '1', '-i', str(white), '-i', str(original),
          '-map', '0:v:0', '-map', '1:a:0?', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k',
          '-map_metadata', '-1', '-movflags', '+faststart', '-n', str(output)], logs, timeout)


def validate_embedded_paths(data, destination):
    base = Path(destination).resolve()
    for relative in data.get('embedded_files', {}):
        value = relative[2:] if relative.startswith('//') else relative
        path = PurePosixPath(value)
        if (not path.parts or path.is_absolute() or '..' in path.parts
                or ':' in value or '\\' in value):
            raise Stop('嵌入资源路径越出了独立恢复目录，需先修正打包路径。', 'needs_adapter')
        target = base.joinpath(*path.parts)
        if not target.resolve().is_relative_to(base) or target.exists():
            raise Stop('嵌入资源不能覆盖已有文件。', 'needs_adapter')


def validate_scene(data):
    """Validate only the actual reference format and its internal references."""
    def need(condition, message):
        if not condition:
            raise Stop('JSON 结构不完整：' + message, 'invalid_scene_json')

    need(isinstance(data, dict), '根节点应为对象')
    expected = {'id': str, 'source_blend': str, 'source_blend_sha256': str,
                'format': str, 'version': int, 'blender': str, 'scene': dict,
                'world': (dict, type(None)), 'collections': dict, 'materials': dict,
                'meshes': dict, 'cameras': dict, 'lights': dict, 'armatures': dict,
                'objects': list, 'custom': dict, 'texts': dict, 'embedded_files': dict}
    for key, kind in expected.items():
        need(key in data and isinstance(data[key], kind), key + ' 缺失或类型不同')
    need(data['format'] == 'clay-scene-json' and type(data['version']) is int
         and data['version'] in (1, 2), '不支持的恢复格式或版本')
    objects = {}
    for obj in data['objects']:
        need(isinstance(obj, dict) and isinstance(obj.get('name'), str), '物体缺少名称')
        need(obj['name'] not in objects, '物体重名：' + obj['name'])
        objects[obj['name']] = obj
    tables = {'MESH': data['meshes'], 'CAMERA': data['cameras'],
              'LIGHT': data['lights'], 'ARMATURE': data['armatures']}
    if data['version'] == 2:
        need(isinstance(data.get('extensions'), dict), '新版 JSON 缺少扩展表')
        need(isinstance(data['extensions'].get('curves'), dict), '新版 JSON 缺少曲线表')
        tables['CURVE'] = data['extensions']['curves']
        tables['FONT'] = data['extensions']['curves']
    for name, obj in objects.items():
        need(obj.get('type') in {*tables, 'EMPTY'}, name + ' 的类型不能由原重建器恢复')
        if obj['type'] in tables:
            need(obj.get('data') in tables[obj['type']], name + ' 缺少实际模型数据')
        need(not obj.get('parent') or obj['parent'] in objects, name + ' 缺少父物体')
        for key in ('mpi', 'basis', 'props', 'slots', 'mods', 'anim', 'drivers'):
            need(key in obj, name + ' 缺少 ' + key)
    for name, mesh in data['meshes'].items():
        for key in ('v', 'lt', 'pv', 'mi', 'smooth', 'edges', 'mats', 'anim'):
            need(isinstance(mesh.get(key), list), name + ' 缺少网格数组 ' + key)
        need(len(mesh['v']) % 3 == 0, name + ' 顶点坐标不完整')
        need(sum(mesh['lt']) == len(mesh['pv']), name + ' 面与顶点索引数量不符')
        need(len(mesh['lt']) == len(mesh['mi']) == len(mesh['smooth']), name + ' 面属性数量不符')
        need(all(isinstance(v, int) and 0 <= v < len(mesh['v']) // 3 for v in mesh['pv']),
             name + ' 引用了不存在的顶点')
        need(all(v is None or v in data['materials'] for v in mesh['mats']), name + ' 缺少材质')
    linked = set()

    def collection(tree):
        need(isinstance(tree.get('objects'), list) and isinstance(tree.get('children'), list), '集合结构不完整')
        for name in tree['objects']:
            need(name in objects, '集合引用不存在的物体：' + name)
            linked.add(name)
        for child in tree['children']:
            collection(child)

    collection(data['collections'])
    need(all(o.get('unlinked') or name in linked for name, o in objects.items()), '存在丢失集合归属的物体')
    scene = data['scene']
    for key in ('name', 'props', 'render', 'eevee', 'view', 'display_settings', 'display',
                'shading', 'camera', 'markers', 'anim'):
        need(key in scene, '场景缺少 ' + key)
    need(scene['camera'] in objects and objects[scene['camera']]['type'] == 'CAMERA', '场景摄影机引用无效')

    def finite(value):
        if isinstance(value, float):
            need(math.isfinite(value), '存在 NaN 或 Infinity')
        elif isinstance(value, dict):
            for item in value.values():
                finite(item)
        elif isinstance(value, list):
            for item in value:
                finite(item)

    finite(data)
    if data['version'] == 2:
        spec = importlib.util.spec_from_file_location('_scene_validation', HERE / 'scene_validation.py')
        validator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(validator)
        try:
            validator.validate_extensions(data, need)
        except (KeyError, TypeError, IndexError, AttributeError) as exc:
            raise Stop('JSON 扩展结构不完整：' + str(exc), 'invalid_scene_json') from exc
    for relative in data['embedded_files']:
        value = relative[2:] if relative.startswith('//') else relative
        path = PurePosixPath(value)
        need(bool(path.parts) and not path.is_absolute() and '..' not in path.parts
             and ':' not in value and '\\' not in value, '嵌入资源路径越界：' + relative)
    return {'passed': True, 'format': data['format'], 'version': data['version'],
            'objects': len(objects), 'meshes': len(data['meshes']),
            'basis': 'reference schema and internal references only; not an added QC algorithm'}


def file_map(root):
    return {p.relative_to(root).as_posix(): {'bytes': p.stat().st_size, 'sha256': sha(p)}
            for p in sorted(root.rglob('*')) if p.is_file()}


def write_reconstructor(path):
    """Generate the matching restorer from trusted tool files, never from an input package."""
    source = HERE / 'codec_bundle.py'
    spec = importlib.util.spec_from_file_location('_reference_codec_bundle', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.write_reconstructor(Path(path))


def reusable_reconstruction(plan, inspection, blend_sha256, work):
    """Read known, source-bound recovery material without importing or running its script."""
    folder = Path(plan['blend']).parent / 'reconstruction'
    scene_path, script_path = folder / 'scene.json', folder / 'reconstruct.py'
    decision = {'requested': True, 'reused': False}

    def decline(reason):
        decision['reason'] = reason
        return None, decision

    if not scene_path.is_file() or not script_path.is_file():
        return decline('工程旁没有完整的 scene.json 和 reconstruct.py')
    try:
        raw_scene, raw_script = scene_path.read_bytes(), script_path.read_bytes()
        data = json.loads(raw_scene.decode('utf-8-sig'))
        validate_scene(data)
        if data.get('source_blend_sha256') != blend_sha256:
            return decline('已有恢复资料对应的工程与本次工程不同')
        if data['scene']['name'] != inspection['scene']:
            return decline('已有恢复资料保存的场景与本次选择的场景不同')
        script_sha = hashlib.sha256(raw_script).hexdigest()
        if data['version'] == 1:
            expected_sha = sha(HERE / 'scene_codec.py')
        else:
            expected_path = Path(work) / 'expected-reconstruct.py'
            write_reconstructor(expected_path)
            expected_sha = sha(expected_path)
        if script_sha != expected_sha:
            return decline('已有恢复脚本不是本工具对应版本，不能直接保留')
    except (Stop, OSError, UnicodeError, ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
        return decline('已有恢复资料未通过文件和 JSON 检查：' + str(exc))
    source_inputs = {}
    for key, path, raw in (('reconstruction_json', scene_path, raw_scene),
                           ('reconstruction_script', script_path, raw_script)):
        source_inputs[key] = {'path': str(path.resolve()), 'bytes': len(raw),
                              'sha256': hashlib.sha256(raw).hexdigest()}
    decision.update(reused=True, version=data['version'], script_sha256=script_sha,
                    reason='工程、场景、恢复脚本版本及 JSON 结构一致')
    return {'scene': data, 'script_bytes': raw_script, 'inputs': source_inputs}, decision


def check_input_unchanged(inputs):
    return all(Path(v['path']).is_file() and Path(v['path']).stat().st_size == v['bytes']
               and sha(v['path']) == v['sha256'] for v in inputs.values())


def source_declarations(plan, inspection):
    """Use declarations only from the package that owns these exact inputs."""
    blend, source = Path(plan['blend']).resolve(), Path(plan['source']).resolve()
    boundary = Path(plan['root']).resolve()
    for root in blend.parents:
        if not root.is_relative_to(boundary):
            continue
        meta_path = root / 'meta/meta.json'
        if not meta_path.is_file():
            continue
        try:
            meta = read(meta_path)
            if not isinstance(meta, dict):
                continue
            declared_blend = meta.get('model_3d')
            declared_source = meta.get('source')
            blend_path = (root / declared_blend if isinstance(declared_blend, str)
                          else root / 'model_3d' / blend.name).resolve()
            source_path = (root / declared_source if isinstance(declared_source, str)
                           else root / 'target/original.mp4').resolve()
            # Do not attach another package's declarations when --blend or
            # --source points outside the package being repacked.
            if (blend_path != blend or source_path != source
                    or not blend_path.is_relative_to(root) or not source_path.is_relative_to(root)):
                continue
            prior_scene = root / str(meta.get('scene_json_path') or 'model_3d/reconstruction/scene.json')
            if not prior_scene.resolve().is_relative_to(root.resolve()) or not prior_scene.is_file():
                continue
            doc = read(prior_scene)
            if (not isinstance(doc, dict) or not isinstance(doc.get('scene'), dict)
                    or doc['scene'].get('name') != inspection['scene']
                    or doc.get('source_blend_sha256') != sha(blend)):
                continue
            return meta, {'meta': bound(meta_path), 'scene': bound(prior_scene)}
        except (OSError, UnicodeError, ValueError, TypeError, KeyError):
            continue
    return {}, {}


def check_package(archive):
    safe_members(archive)
    bad = archive.testzip()
    if bad:
        raise Stop('压缩包中的文件无法完整读取：' + bad, 'invalid_package')
    scenes = [name for name in archive.namelist()
              if name.endswith('/model_3d/reconstruction/scene.json')]
    if len(scenes) != 1:
        raise Stop('交付包内 scene.json 缺失或不唯一。', 'invalid_package')
    prefix = scenes[0][:-len('/model_3d/reconstruction/scene.json')]
    if '/' in prefix or not prefix:
        raise Stop('交付目录应直接位于包名目录下。', 'invalid_package')
    required = ['target/original.mp4', 'white_model/blendervid.mp4',
                'comparison/comparison.mp4', 'model_3d/' + prefix + '.blend',
                'model_3d/reconstruction/scene.json', 'model_3d/reconstruction/reconstruct.py',
                'model_3d/reconstruction/README.md', 'meta/meta.json', 'meta/README.md']
    missing = []
    for rel in required:
        try:
            item = archive.getinfo(prefix + '/' + rel)
            if item.is_dir() or item.file_size == 0:
                missing.append(rel)
        except KeyError:
            missing.append(rel)
    if missing:
        raise Stop('交付包缺少文件或文件为空：' + '、'.join(missing), 'invalid_package')
    try:
        data = json.loads(archive.read(scenes[0]),
                          parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    except (ValueError, UnicodeError) as exc:
        raise Stop('scene.json 格式不正确：' + str(exc), 'invalid_scene_json')
    return {'required_files': len(required), 'json_structure': validate_scene(data)}


def make_docs(package, plan, inspection, original, prior=None):
    count = inspection['frames']
    fps = inspection['fps'] / inspection['fps_base']
    width, height = inspection['resolution']
    metadata = {'id': plan['id'], 'paths_base': '.', 'source': 'target/original.mp4',
                'white_model': 'white_model/blendervid.mp4', 'comparison': 'comparison/comparison.mp4',
                'model_3d': 'model_3d/' + plan['id'] + '.blend',
                'scene_json_path': 'model_3d/reconstruction/scene.json',
                'blender_version': inspection['blender_version'],
                'frame_start': inspection['frame_start'], 'frame_end': inspection['frame_end'],
                'frames': count, 'fps': inspection['fps'], 'fps_base': inspection['fps_base'],
                'duration': count / fps, 'duration_basis': 'frames / (fps / fps_base)',
                'source_frames_0based': [0, count - 1],
                'video_resolution': {'source': [width, height], 'white_model': [width, height],
                                     'comparison': [width, height * 2]},
                'audio': 'source track included' if original['audio'] else 'source contains no audio',
                'title': plan['id']}
    # Preserve source-bound declarations, never manufacture actor identities
    # from object names. Missing associations are filled by the QC stage using
    # its actual sampled masks, not by this packaging-only stage.
    prior = prior or {}
    for key in ACTOR_LINK_KEYS:
        if key in prior:
            metadata[key] = copy.deepcopy(prior[key])
    prior_mapping = {key: copy.deepcopy(prior[key]) for key in FRAME_MAP_KEYS if prior.get(key) is not None}
    if prior_mapping:
        metadata.pop('source_frames_0based', None)
        metadata.update(prior_mapping)
    for key in PICTURE_MAP_KEYS:
        if key in prior:
            metadata[key] = copy.deepcopy(prior[key])
    metadata['frame_mapping_basis'] = {
        'source': 'target/original.mp4',
        'scene_frame_start': inspection['frame_start'], 'scene_frame_end': inspection['frame_end'],
        'source_frames': original['frames'], 'source_fps': original['fps'],
        'origin': 'preserved_same_source_declaration' if prior_mapping else 'paired_scene_and_delivered_clip'}
    if not prior_mapping:
        metadata['frame_mapping_basis']['source_index_base'] = 0
    return metadata


def package(ns):
    out = Path(ns.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    work = out / ('run-' + datetime.now().strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:8])
    work.mkdir()
    logs = work / 'logs'
    report = {'schema': SCHEMA, 'started_at': now(), 'status': 'incomplete', 'packaged': False,
              'standard': 'f_tt3520216_61-reference', 'run_dir': str(work), 'repairs': [],
              'checks': {}, 'official_qc': 'not_performed',
              'uploaded': False, 'tools_source_sha256': toolkit()}
    try:
        plan = discovery(ns, work)
        save(work / 'plan.json', plan)
        selection = select_blender(plan['root'], plan['blend'], getattr(ns, 'blender', None),
                                   getattr(ns, 'blender_config', None))
        report['blender_runtime'] = selection
        tools = {name: tool(name, getattr(ns, name, None)) for name in ('ffmpeg', 'ffprobe')}
        tools['blender'] = selection['path']
        report['tools'] = tools
        inputs = {key: bound(plan[key]) for key in ('blend', 'source', 'white_model') if plan.get(key)}
        if Path(ns.input).is_file() and Path(ns.input).suffix.lower() == '.zip':
            inputs['archive'] = bound(ns.input)
        report['inputs'] = inputs
        # Keep output outside the source tree, including future rendering and batch discovery.
        root = Path(plan['root'])
        if out.is_relative_to(root):
            raise Stop('输出目录位于输入目录内，请把 --out 指向单独的目录。', 'invalid_input')
        print('正在读取工程', flush=True)
        inspect_path = work / 'inspection.json'
        native(tools, plan['blend'], 'inspect', inspect_path, logs / '01-inspect.log', ns.scene, ns.timeout)
        inspection = read(inspect_path)
        report['inspection'] = inspection
        if not inspection['mesh_objects'] or not inspection['polygons']:
            scenes = [s['name'] for s in inspection['scenes'] if s['meshes']]
            raise Stop('当前场景没有模型。' + ('模型在这些场景中：' + '、'.join(scenes) + '；请用 --scene 选择。' if scenes else '工程中未发现模型。'))
        if inspection['scene_count'] != 1 and not ns.scene:
            raise Stop('工程包含多个场景，请用 --scene 选择本次交付场景，避免遗漏。')
        if not inspection['camera']:
            raise Stop('当前场景没有摄影机，无法确定交付画面。')
        report['checks']['native_open_and_geometry'] = {'passed': True, 'scope': inspection['scene']}
        original = media(plan['source'], tools, logs / '02-source-probe.log')
        project_rate = Fraction(inspection['fps'] / inspection['fps_base']).limit_denominator(100000)
        if Fraction(original['fps']) != project_rate:
            raise Stop('工程与原片播放速度不同，需要对应素材；不会擅自改变速度。')
        if original['frames'] != inspection['frames']:
            raise Stop('工程和原片帧数不同，需要同一片段；不会自动删帧或补帧。')
        if [original['width'], original['height']] != inspection['resolution']:
            raise Stop('原片尺寸与工程输出尺寸不同；请提供同一片段的工程或明确调整输出，不能靠拉伸凑尺寸。')
        pixel_aspect = inspection.get('pixel_aspect', [1, 1])
        project_aspect = (Fraction(str(pixel_aspect[0])) / Fraction(str(pixel_aspect[1]))).limit_denominator(100000)
        if not math.isclose(float(project_aspect), float(sample_ratio(original)), rel_tol=1e-6):
            raise Stop('工程与原片的显示比例不同，请统一配套工程和素材的画幅；不会拉伸或补黑边。')
        kept = None
        if getattr(ns, 'keep_reconstruction', False):
            kept, decision = reusable_reconstruction(plan, inspection, inputs['blend']['sha256'], work)
            report['reconstruction_source'] = decision
            if kept is not None:
                inputs.update(kept['inputs'])
                print('保留与当前工程和场景匹配的恢复材料', flush=True)
            else:
                message = '未保留旧恢复材料：' + decision['reason'] + '；将重新生成。'
                print(message, flush=True)
                report['repairs'].append(message)
        if kept is None and inspection['reconstruction_adapters_needed']:
            raise Stop('现有重建器尚不能完整保存这些工程内容；这是工具兼容待补齐，不等于工程损坏：\n' +
                       '\n'.join(inspection['reconstruction_adapters_needed']), 'needs_adapter')
        payload = work / 'payload' / plan['id']
        for folder in ('target', 'white_model', 'comparison', 'model_3d/reconstruction', 'meta'):
            (payload / folder).mkdir(parents=True, exist_ok=True)
        delivered_blend = payload / ('model_3d/' + plan['id'] + '.blend')
        original_path = payload / 'target/original.mp4'
        white_path = payload / 'white_model/blendervid.mp4'
        compare_path = payload / 'comparison/comparison.mp4'
        shutil.copy2(plan['blend'], delivered_blend)
        shutil.copy2(plan['source'], original_path)
        reconstruction = payload / 'model_3d/reconstruction'
        if kept is not None:
            (reconstruction / 'reconstruct.py').write_bytes(kept['script_bytes'])
            generated_scene = kept['scene']
        else:
            write_reconstructor(reconstruction / 'reconstruct.py')
            print('正在生成独立重建材料', flush=True)
            native(tools, delivered_blend, 'export', reconstruction / 'scene.json', logs / '03-export.log', ns.scene, ns.timeout)
            generated_scene = read(reconstruction / 'scene.json')
        generated_scene.update(id=plan['id'], source_blend=delivered_blend.name, source_blend_sha256=inputs['blend']['sha256'])
        report['checks']['scene_json_structure'] = validate_scene(generated_scene)
        report['checks']['paired_reconstructor'] = {
            'scene_json_version': generated_scene['version'],
            'sha256': sha(reconstruction / 'reconstruct.py')}
        (reconstruction / 'scene.json').write_text(json.dumps(generated_scene, ensure_ascii=False, allow_nan=False, separators=(',', ':')), encoding='utf-8')
        white_input = Path(plan['white_model']) if plan.get('white_model') else None
        if white_input:
            info = media(white_input, tools, logs / '04-white-probe.log')
            if not media_equal(original, info):
                report['repairs'].append('现有白模视频的尺寸、显示比例、帧率或帧数不匹配，改由工程重新渲染。')
                white_input = None
        if white_input is None:
            if ns.no_render:
                raise Stop('需要从工程生成白模视频；去掉 --no-render 后可以自动完成。')
            frames = work / 'rendered'
            print('正在从工程生成白模视频', flush=True)
            native(tools, delivered_blend, 'render', frames, logs / '05-render.log', ns.scene, ns.timeout)
            white_input = work / 'rendered-white.mp4'
            fps = Fraction(inspection['fps'] / inspection['fps_base']).limit_denominator(100000)
            aspect = sample_ratio(original)
            call([tools['ffmpeg'], '-v', 'error', '-nostdin', '-threads', '1', '-framerate', str(fps),
                  '-start_number', str(inspection['frame_start']), '-i', str(frames / 'frame-%04d.png'),
                  '-frames:v', str(inspection['frames']), '-c:v', 'libx264', '-threads', '1', '-crf', '18',
                  '-vf', 'setsar=' + str(aspect.numerator) + '/' + str(aspect.denominator),
                  '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '-n', str(white_input)],
                 logs / '06-encode-white.log', ns.timeout)
            report['repairs'].append('由实际工程渲染并生成缺失或不匹配的白模视频。')
        remux_white(white_input, original_path, white_path, tools, logs / '07-white-audio.log', ns.timeout)
        print('正在生成上下对比视频', flush=True)
        call([tools['ffmpeg'], '-v', 'error', '-nostdin', '-threads', '1', '-i', str(original_path),
              '-i', str(white_path), '-filter_complex_threads', '1', '-filter_complex',
              '[0:v]setpts=PTS-STARTPTS[top];[1:v]setpts=PTS-STARTPTS[bottom];[top][bottom]vstack=inputs=2[v]',
              '-map', '[v]', '-map', '0:a:0?', '-c:v', 'libx264', '-threads', '1', '-crf', '18',
              '-pix_fmt', 'yuv420p', '-fps_mode', 'passthrough', '-c:a', 'aac', '-b:a', '192k',
              '-movflags', '+faststart', '-n', str(compare_path)], logs / '08-comparison.log', ns.timeout)
        report['repairs'].append('自动生成原片在上、白模在下的对比视频，并附原片声音。')
        previous_meta, declaration_inputs = source_declarations(plan, inspection)
        inputs.update({'declarations_' + key: value for key, value in declaration_inputs.items()})
        metadata = make_docs(payload, plan, inspection, original, previous_meta)
        actor_key = next((key for key in ACTOR_LINK_KEYS if metadata.get(key)), None)
        report['checks']['qc094_declarations'] = {
            'fps_and_scene_range': 'written_from_project',
            'source_frame_mapping': metadata['frame_mapping_basis']['origin'],
            'actor_links': 'preserved_for_qc_check' if actor_key else 'awaiting_qc_association',
            'picture_mapping': [key for key in PICTURE_MAP_KEYS if metadata.get(key)],
            'note': '未确定的演员关联和黑边不猜测；由独立 QC 的实际计算结果补全。'}
        save(payload / 'meta/meta.json', metadata)
        controls = inspection['animated_controls']
        doc = ('# ' + plan['id'] + ' 交付说明\n\n'
               + '主工程：`' + metadata['model_3d'] + '`。Blender ' + inspection['blender_version'] + '。\n\n'
               + '场景：' + inspection['scene'] + '；帧范围：' + str(inspection['frame_start']) + '–'
               + str(inspection['frame_end']) + '；共 ' + str(inspection['frames']) + ' 帧。\n\n'
               + '保留原工程的模型、集合、材质、摄影机和编辑方式。实际有关键帧的对象：\n\n'
               + ('\n'.join('- ' + c['object'] + '（' + str(c['channels']) + ' 条动画通道）' for c in controls)
                  if controls else '- 本工程没有对象级关键帧；请按实际数据编辑。')
               + '\n\n对比视频为上下排列，原片在上，白模在下。\n')
        (payload / 'meta/README.md').write_text(doc, encoding='utf-8')
        (reconstruction / 'README.md').write_text(
            '# 独立恢复\n\n将此目录的 scene.json 和 reconstruct.py 取出，在新目录执行：\n\n'
            + '```sh\nblender --background --factory-startup --disable-autoexec --python-exit-code 1 '
            + '--python reconstruct.py -- scene.json rebuilt.blend\n```\n\n'
            + '无需原 .blend、插件或网络。重建输出必须是新文件；嵌入资源只写入输出工程所在目录。\n'
            + '该 JSON 保存本次选择场景；主工程原件保留全部内容。导出时的 Blender 版本：'
            + inspection['blender_version'] + '。恢复时请使用配套的 '
            + selection['version'] + ' 系列程序，不要直接用其他大版本恢复。\n', encoding='utf-8')
        before = file_map(payload)
        candidate = work / (plan['id'] + '.unverified.zip')
        print('正在打包并检查文件与 JSON', flush=True)
        with zipfile.ZipFile(candidate, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=4) as archive:
            for rel in before:
                archive.write(payload / rel, plan['id'] + '/' + rel)
        with zipfile.ZipFile(candidate) as archive:
            packaged_checks = check_package(archive)
        final_root = work / 'zip-readback'
        final_root.mkdir()
        unpack(candidate, final_root)
        final = final_root / plan['id']
        if before != file_map(final):
            raise Stop('压缩包回读后文件发生变化。', 'invalid_package')
        report['checks']['zip_readback'] = {'passed': True, 'files': len(before), 'members': before}
        report['checks']['required_files'] = packaged_checks['required_files']
        report['checks']['zip_scene_json_structure'] = packaged_checks['json_structure']
        report['reconstruction'] = 'not_executed'
        delivered = final / metadata['model_3d']
        if not check_input_unchanged(inputs):
            raise Stop('处理期间输入文件发生变化，请重新打包。', 'input_changed')
        if sha(delivered) != inputs['blend']['sha256']:
            raise Stop('交付工程与输入工程字节不一致。', 'input_changed')
        report['checks']['originals_preserved'] = {'passed': True, 'input_files': len(inputs),
                                                  'blend_bytes_preserved': True}
        # Keep the sample's ZIP name, with separate version directories for repeated runs.
        delivery = out / 'delivery' / work.name
        delivery.mkdir(parents=True, exist_ok=False)
        output = delivery / (plan['id'] + '.zip')
        if output.exists():
            raise Stop('输出已存在，不覆盖历史交付。', 'invalid_input')
        candidate.rename(output)
        report.update(status='packaged', packaged=True, finished_at=now(), package=bound(output),
                      reasons=[], success_label='打包成功', inputs_unchanged=True)
        save(work / 'result.json', report)
    except (Stop, Exception) as exc:
        if (work / 'result.json').exists():
            raise
        report.update(status=exc.status if isinstance(exc, Stop) else 'tool_error', packaged=False,
                      finished_at=now(), reasons=[str(exc)], success_label='打包未完成',
                      inputs_unchanged=check_input_unchanged(report.get('inputs', {})))
        save(work / 'result.json', report)
    if report['packaged']:
        print(json.dumps({'status': '打包成功', 'package': report['package']['path']}, ensure_ascii=False))
    else:
        print(json.dumps({'status': '打包失败', 'reasons': report['reasons']}, ensure_ascii=False))
    return 0 if report['packaged'] else 2


def verify(path):
    report = read(Path(path) / 'result.json')
    if report.get('packaged') is not True or report.get('status') != 'packaged':
        raise Stop('这个目录没有已完成的交付包。', 'invalid_package')
    item = report['package']
    if bound(item['path']) != item:
        raise Stop('交付包文件已改变，请重新打包。', 'invalid_package')
    with zipfile.ZipFile(item['path']) as archive:
        check_package(archive)
    print(json.dumps({'status': '文件与 JSON 检查通过', 'package': item['path']}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    doctor = sub.add_parser('doctor', help='自动寻找 Blender、FFmpeg 和 FFprobe')
    doctor.add_argument('--blender-config', help='可选 Blender 多版本配置 JSON')
    for name in ('blender', 'ffmpeg', 'ffprobe'):
        doctor.add_argument('--' + name)
    for name in ('plan', 'pack'):
        cmd = sub.add_parser(name)
        cmd.add_argument('input')
        for option in ('blend', 'source', 'white-model', 'scene', 'blender', 'ffmpeg', 'ffprobe'):
            cmd.add_argument('--' + option)
        cmd.add_argument('--id', dest='package_id')
        cmd.add_argument('--blender-config', help='可选 Blender 多版本配置 JSON；默认按输入版本选择')
        cmd.add_argument('--out', required=name == 'pack')
        cmd.add_argument('--timeout', type=int, default=1800)
        cmd.add_argument('--no-render', action='store_true')
        cmd.add_argument('--keep-reconstruction', action='store_true',
                         help='保留可核对的本工具恢复材料；不匹配时说明原因并重新生成')
    checker = sub.add_parser('verify', help='复核已生成交付包的文件和 JSON 结构')
    checker.add_argument('run_dir')
    ns = parser.parse_args()
    if ns.command == 'doctor':
        values = {}
        for name in ('blender', 'ffmpeg', 'ffprobe'):
            try:
                if name == 'blender':
                    selection = select_blender(explicit=ns.blender, config=ns.blender_config)
                    values[name] = {'found': True, **selection,
                                    'runtimes': blender_runtime().inventory(ns.blender_config)['available']}
                else:
                    values[name] = {'found': True, 'path': tool(name, getattr(ns, name))}
            except Stop as exc:
                values[name] = {'found': False, 'reason': str(exc)}
        print(json.dumps(values, ensure_ascii=False, indent=2))
        return 0 if all(x['found'] for x in values.values()) else 2
    if ns.command == 'plan':
        plan = discovery(ns)
        if plan.get('blend'):
            plan['blender_requirement'] = blender_runtime().requirements(plan['root'], plan['blend'])
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0
    if ns.command == 'verify':
        verify(ns.run_dir)
        return 0
    return package(ns)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (Stop, blender_runtime().RuntimeSelectionError) as exc:
        print(json.dumps({'passed': False, 'status': exc.status, 'reasons': [str(exc)]}, ensure_ascii=False))
        raise SystemExit(2)
